# scripts/patches_evaluator.py
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torchvision

from PIL import Image
import matplotlib.pyplot as plt

import yaml


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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

    cleaned = {}
    for k, v in state.items():
        cleaned[k.replace("module.", "")] = v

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
    p_sorted = np.sort(probs)[::-1]
    max_prob = float(p_sorted[0])
    margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) > 1 else float(p_sorted[0])

    eps = 1e-12
    ent = -float(np.sum(probs * np.log(probs + eps)))
    ent_norm = ent / math.log(len(probs) + eps)
    return max_prob, margin, ent_norm


def load_patch_rgb(path: Path, img_size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    img = img.resize((img_size, img_size), resample=Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3,H,W)


def load_mask(path: Path, img_size: int) -> np.ndarray:
    # Match training: float mask, nearest resize, clip 0..1
    m = np.load(path).astype(np.float32)
    if m.ndim != 2:
        raise ValueError(f"Mask must be 2D. Got shape={m.shape} for {path.name}")

    if m.shape[0] != img_size or m.shape[1] != img_size:
        m_img = Image.fromarray(m.astype(np.float32))
        m_img = m_img.resize((img_size, img_size), resample=Image.NEAREST)
        m = np.asarray(m_img).astype(np.float32)

    return np.clip(m, 0.0, 1.0)


def apply_soft_mask(rgb: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    m = torch.from_numpy(mask).to(rgb.device, dtype=rgb.dtype)[None, :, :]  # (1,H,W)
    return rgb * m


def confusion_matrix(y_true: List[int], y_pred: List[int], k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def plot_cm(cm: np.ndarray, idx_to_class: Dict[int, str], out_png: Path) -> None:
    plt.figure(figsize=(9, 7))
    plt.imshow(cm)
    plt.title("Confusion matrix (rows=true, cols=pred)")
    plt.colorbar()
    labels = [idx_to_class[i] for i in range(cm.shape[0])]
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/pipeline.yaml")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    args = ap.parse_args()

    cfg = read_yaml(Path(args.config))

    manifest_path = Path(cfg["paths"]["manifest_splits"])
    fig_dir = Path(cfg["outputs"]["figures_dir"])
    tbl_dir = Path(cfg["outputs"]["tables_dir"])
    ensure_dir(fig_dir)
    ensure_dir(tbl_dir)

    class_map_path = Path(cfg["model"]["class_mapping_json"])
    ckpt_path = Path(cfg["model"]["checkpoint_path"])
    use_mask = bool(cfg["model"].get("use_mask", True))
    img_size = int(cfg["inference"].get("img_size", 224))

    class_to_idx, idx_to_class = load_class_mapping(class_map_path)
    k = len(class_to_idx)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(k, ckpt_path, device)

    df = pd.read_csv(manifest_path)
    if args.split != "all":
        df = df[df["split"].astype(str) == args.split].copy()

    required = ["image_path", "material_class"]
    if use_mask:
        required.append("mask_path")
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Manifest missing required column: {col}")

    y_true: List[int] = []
    y_pred: List[int] = []

    rows = []
    for i, r in df.iterrows():
        img_p = Path(str(r["image_path"]))
        msk_p = Path(str(r["mask_path"])) if use_mask else None

        cls_name = str(r["material_class"])
        if cls_name not in class_to_idx:
            # class not in training mapping (e.g., dropped class)
            continue

        x = load_patch_rgb(img_p, img_size).to(device)
        if use_mask:
            m = load_mask(msk_p, img_size)
            x = apply_soft_mask(x, m)

        x = imagenet_normalize(x).unsqueeze(0)  # (1,3,H,W)

        with torch.no_grad():
            logits = model(x)
            probs = softmax_probs(logits).cpu().numpy()[0]

        pred_id = int(np.argmax(probs))
        true_id = int(class_to_idx[cls_name])

        max_prob, margin, ent = uncertainty_metrics(probs)

        y_true.append(true_id)
        y_pred.append(pred_id)

        rows.append(
            {
                "row_id": int(i),
                "image_path": str(img_p),
                "mask_path": str(msk_p) if use_mask else "",
                "split": str(r.get("split", "")),
                "material_class": cls_name,
                "true_id": true_id,
                "pred_id": pred_id,
                "pred_class": idx_to_class[pred_id],
                "pred_prob": max_prob,
                "pred_margin": margin,
                "pred_entropy": ent,
            }
        )

    out_csv = tbl_dir / f"eval_per_patch_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    cm = confusion_matrix(y_true, y_pred, k)
    out_png = fig_dir / f"confusion_matrix_{args.split}.png"
    plot_cm(cm, idx_to_class, out_png)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_png}")


if __name__ == "__main__":
    main()
