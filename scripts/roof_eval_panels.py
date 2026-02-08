from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torchvision

from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import yaml


## YAML + small utilities
def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def as_path(x: Any) -> Path:
    return x if isinstance(x, Path) else Path(str(x))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


## Model loading
def load_class_mapping(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "class_to_idx" in obj and "idx_to_class" in obj:
        class_to_idx = {str(k): int(v) for k, v in obj["class_to_idx"].items()}
        idx_to_class = {int(k): str(v) for k, v in obj["idx_to_class"].items()}
        return class_to_idx, idx_to_class

    class_to_idx = {str(k): int(v) for k, v in obj.items()}
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    return class_to_idx, idx_to_class


def build_model(num_classes: int, ckpt_path: Path, device: torch.device) -> nn.Module:
    model = torchvision.models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    cleaned = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    model.to(device)
    return model


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device)[:, None, None]
    return (x - mean) / std


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)


def uncertainty_metrics(probs: np.ndarray) -> Tuple[float, float, float]:
    """
    Returns:
      max_prob: highest class prob
      margin: top1 - top2
      ent_norm: entropy normalized to [0..1]
    """
    p_sorted = np.sort(probs)[::-1]
    max_prob = float(p_sorted[0])
    margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) > 1 else float(p_sorted[0])

    eps = 1e-12
    ent = -float(np.sum(probs * np.log(probs + eps)))
    ent_norm = ent / math.log(len(probs) + eps)
    return max_prob, margin, ent_norm


## Patch + mask
def load_patch_rgb(path: Path, img_size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((img_size, img_size), resample=Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def load_mask(path: Path, img_size: int) -> np.ndarray:
    m = np.load(path)  # expected float H,W
    if m.ndim != 2:
        raise ValueError(f"Mask must be 2D. Got shape={m.shape} for {path.name}")

    if m.shape[0] != img_size or m.shape[1] != img_size:
        mm = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
        mm = mm.resize((img_size, img_size), resample=Image.NEAREST)
        m = np.asarray(mm).astype(np.float32) / 255.0

    return np.clip(m.astype(np.float32), 0.0, 1.0)


def apply_soft_mask_multiply(rgb01: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return rgb01 * mask[..., None]


def to_model_tensor(rgb01: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(rgb01.astype(np.float32)).permute(2, 0, 1)
    t = imagenet_normalize(t)
    return t.unsqueeze(0).to(device)


@torch.no_grad()
def predict_one(
    model: nn.Module,
    rgb01: np.ndarray,
    device: torch.device,
) -> Tuple[int, np.ndarray, float, float, float]:
    x = to_model_tensor(rgb01, device)
    logits = model(x)
    probs = softmax_probs(logits).cpu().numpy()[0]
    pred_id = int(np.argmax(probs))
    max_prob, margin, ent = uncertainty_metrics(probs)
    return pred_id, probs, max_prob, margin, ent


## Selection logic
def is_uncertain(max_prob: float, margin: float, ent: float, conf_thr: float, margin_thr: float, ent_thr: float) -> bool:
    return (max_prob < conf_thr) or (margin < margin_thr) or (ent > ent_thr)


def pick_examples(
    df: pd.DataFrame,
    model: nn.Module,
    idx_to_class: Dict[int, str],
    device: torch.device,
    img_size: int,
    use_mask: bool,
    conf_thr: float,
    margin_thr: float,
    ent_thr: float,
    n_per_bucket: int,
    k_per_class: int,
    max_candidates: int,
) -> Tuple[Dict[str, List[Dict[str, Any]]], pd.DataFrame]:
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "uncertain": [],
        "borderline": [],
        "highconf_wrong": [],
        "typical_per_class": [],
        "low_corecov": [],
    }

    best_per_class: Dict[str, List[Dict[str, Any]]] = {}

    cand = df.copy()
    cand = cand.sample(frac=1.0, random_state=0).reset_index(drop=True)
    if max_candidates > 0:
        cand = cand.iloc[:max_candidates].copy()

    for _, row in cand.iterrows():
        img_path = as_path(row["image_path"])
        if not img_path.exists():
            continue

        true_class = str(row.get("material_class", ""))
        mask_path = as_path(row["mask_path"]) if use_mask and "mask_path" in row.index else None

        try:
            rgb = load_patch_rgb(img_path, img_size)
            if use_mask and mask_path is not None:
                if not mask_path.exists():
                    continue
                m = load_mask(mask_path, img_size)
                rgb_in = apply_soft_mask_multiply(rgb, m)
            else:
                m = None
                rgb_in = rgb

            pred_id, probs, max_p, mar, ent = predict_one(model, rgb_in, device)
        except Exception:
            continue

        pred_class = idx_to_class.get(int(pred_id), str(pred_id))
        correct = (true_class != "") and (pred_class == true_class)

        core_cov = None
        if "core_cov" in row.index:
            cc = pd.to_numeric(row.get("core_cov", np.nan), errors="coerce")
            core_cov = float(cc) if cc == cc else None

        rec = {
            "image_path": str(img_path),
            "mask_path": str(mask_path) if (use_mask and mask_path is not None) else "",
            "split": str(row.get("split", "")),
            "true_class": true_class,
            "pred_class": pred_class,
            "pred_id": int(pred_id),
            "pred_prob": float(max_p),
            "pred_margin": float(mar),
            "pred_entropy": float(ent),
            "uncertain": int(is_uncertain(max_p, mar, ent, conf_thr, margin_thr, ent_thr)),
            "correct": int(bool(correct)),
            "core_cov": core_cov if core_cov is not None else np.nan,
            "top2": ",".join([idx_to_class[int(i)] for i in np.argsort(probs)[::-1][:2].tolist()]),
        }

        if len(buckets["uncertain"]) < n_per_bucket and rec["uncertain"] == 1:
            buckets["uncertain"].append(rec)

        if len(buckets["borderline"]) < n_per_bucket and float(rec["pred_margin"]) < margin_thr:
            buckets["borderline"].append(rec)

        if len(buckets["highconf_wrong"]) < n_per_bucket:
            if (true_class != "") and (rec["correct"] == 0) and (float(rec["pred_prob"]) >= 0.90):
                buckets["highconf_wrong"].append(rec)

        if len(buckets["low_corecov"]) < n_per_bucket and core_cov is not None:
            if core_cov < 0.10:
                buckets["low_corecov"].append(rec)

        if true_class:
            best_per_class.setdefault(true_class, [])
            if correct:
                best_per_class[true_class].append(rec)

    typical: List[Dict[str, Any]] = []
    for cls, lst in best_per_class.items():
        lst_sorted = sorted(lst, key=lambda r: float(r["pred_prob"]), reverse=True)
        typical.extend(lst_sorted[:k_per_class])
    buckets["typical_per_class"] = typical

    picked_rows = []
    for bname, items in buckets.items():
        for r in items:
            rr = dict(r)
            rr["bucket"] = bname
            picked_rows.append(rr)

    picked_df = pd.DataFrame(picked_rows)
    return buckets, picked_df


## Plot panels (3 columns)
def _overlay_mask_contours(ax: plt.Axes, mask: np.ndarray) -> None:
    """
    Overlays ring and core boundaries on the original patch.
    """
    try:
        ax.contour(mask, levels=[0.3], colors="cyan", linewidths=1.0, alpha=0.9)
        ax.contour(mask, levels=[0.99], colors="lime", linewidths=1.2, alpha=0.9)
    except Exception:
        pass


def plot_bucket_panel(
    bucket_name: str,
    items: List[Dict[str, Any]],
    out_png: Path,
    img_size: int,
    use_mask: bool,
    cmap_mask: str = "viridis",
) -> None:
    if len(items) == 0:
        return

    sns.set_theme(style="white")
    n = len(items)

    # 3 columns: Original | Mask | Masked
    fig, axes = plt.subplots(nrows=n, ncols=3, figsize=(13.5, max(3.0, 2.7 * n)), dpi=200)
    if n == 1:
        axes = np.array([axes])

    mask_im = None

    for i, rec in enumerate(items):
        img_path = Path(rec["image_path"])
        rgb = load_patch_rgb(img_path, img_size)

        mask = None
        if use_mask and rec.get("mask_path", ""):
            mask = load_mask(Path(rec["mask_path"]), img_size)
            rgb_in = apply_soft_mask_multiply(rgb, mask)
        else:
            rgb_in = rgb

        ax0, ax1, ax2 = axes[i, 0], axes[i, 1], axes[i, 2]

        ax0.imshow(rgb)
        ax0.set_axis_off()
        if mask is not None:
            _overlay_mask_contours(ax0, mask)
        ax0.set_title(f"Original\ntrue: {rec.get('true_class','')}", fontsize=10)

        ax1.set_axis_off()
        if mask is None:
            ax1.text(0.5, 0.5, "No mask", ha="center", va="center", fontsize=11)
            ax1.set_title("Mask", fontsize=10)
        else:
            mask_im = ax1.imshow(mask, vmin=0.0, vmax=1.0, cmap=cmap_mask)
            ax1.set_title("Mask heatmap (0, 0.3 ring, 1.0 core)", fontsize=10)

        ax2.imshow(rgb_in)
        ax2.set_axis_off()

        core_cov = rec.get("core_cov", np.nan)
        core_txt = f"core_cov={core_cov:.2f}" if isinstance(core_cov, (int, float)) and core_cov == core_cov else "core_cov=NA"

        ax2.set_title(
            "Masked (model input)\n"
            f"pred: {rec.get('pred_class','')} | p={rec.get('pred_prob',0):.2f} | "
            f"m={rec.get('pred_margin',0):.2f} | H={rec.get('pred_entropy',0):.2f}\n"
            f"{core_txt} | top2: {rec.get('top2','')}",
            fontsize=10,
        )

    fig.suptitle(f"Qualitative panels — {bucket_name}", fontsize=14, y=0.995)

    fig.tight_layout(rect=[0.0, 0.0, 0.88, 0.98])

    if use_mask and mask_im is not None:
        cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
        cbar = fig.colorbar(mask_im, cax=cax)
        cbar.set_label("mask weight", rotation=90)
        cbar.set_ticks([0.0, 0.3, 1.0])

    plt.savefig(out_png, dpi=300)
    plt.close(fig)



def main() -> None:
    ap = argparse.ArgumentParser(description="Build qualitative side-by-side panels (Original | Mask | Masked).")
    ap.add_argument("--config", type=str, default="config/pipeline.yaml")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--n-per-bucket", type=int, default=12)
    ap.add_argument("--k-per-class", type=int, default=4)
    ap.add_argument("--max-candidates", type=int, default=1200, help="How many rows to scan for filling buckets.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mask-cmap", type=str, default="viridis")
    args = ap.parse_args()

    cfg = read_yaml(Path(args.config))
    seed_everything(int(args.seed))

    manifest_path = Path(cfg["paths"]["active_manifest"])
    df = pd.read_csv(manifest_path)

    if args.split != "all":
        df = df[df["split"].astype(str) == args.split].copy()

    use_mask = bool(cfg.get("train", {}).get("use_mask", cfg.get("model", {}).get("use_mask", True)))
    img_size = int(cfg.get("train", {}).get("img_size", cfg.get("inference", {}).get("img_size", 224)))

    required = {"image_path", "material_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    if use_mask and "mask_path" not in df.columns:
        raise ValueError("use_mask=true but manifest has no 'mask_path' column.")

    ckpt_path = Path(cfg["model"]["checkpoint_path"])
    class_map_path = Path(cfg["model"]["class_mapping_json"])
    class_to_idx, idx_to_class = load_class_mapping(class_map_path)

    conf_thr = float(cfg.get("inference", {}).get("conf_threshold", 0.70))
    margin_thr = float(cfg.get("inference", {}).get("margin_threshold", 0.20))
    ent_thr = float(cfg.get("inference", {}).get("entropy_threshold", 0.65))

    if args.out_dir.strip():
        out_dir = Path(args.out_dir)
    else:
        fig_dir = Path(cfg.get("outputs", {}).get("figures_dir", "outputs/figures"))
        out_dir = fig_dir / "qual_panels"
    ensure_dir(out_dir)

    out_csv = out_dir / f"qual_panels_selected_{args.split}.csv"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(num_classes=len(class_to_idx), ckpt_path=ckpt_path, device=device)

    buckets, picked_df = pick_examples(
        df=df,
        model=model,
        idx_to_class=idx_to_class,
        device=device,
        img_size=img_size,
        use_mask=use_mask,
        conf_thr=conf_thr,
        margin_thr=margin_thr,
        ent_thr=ent_thr,
        n_per_bucket=int(args.n_per_bucket),
        k_per_class=int(args.k_per_class),
        max_candidates=int(args.max_candidates),
    )

    picked_df.to_csv(out_csv, index=False)

    for bucket_name, items in buckets.items():
        out_png = out_dir / f"panels_{bucket_name}_{args.split}.png"
        plot_bucket_panel(
            bucket_name=bucket_name,
            items=items,
            out_png=out_png,
            img_size=img_size,
            use_mask=use_mask,
            cmap_mask=str(args.mask_cmap),
        )

    print(f"Wrote: {out_csv}")
    print(f"Wrote panels to: {out_dir}")


if __name__ == "__main__":
    main()
