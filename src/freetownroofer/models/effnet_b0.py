# src/freetownroofer/models/effnet_b0.py
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from PIL import Image
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from tqdm.auto import tqdm

import yaml

import matplotlib.pyplot as plt
import seaborn as sns



### Utilities
def _read_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _as_path(x: Any) -> Path:
    return x if isinstance(x, Path) else Path(str(x))


def _auto_device(cfg_train: Dict[str, Any]) -> torch.device:
    dev = str(cfg_train.get("device", "cpu")).lower()
    if dev == "auto":
        # Defaults to cpu -> training ran on Intel macOS system without Nvidia.
        return torch.device("cpu")
    return torch.device(dev)


def _compute_class_weights(
    df_train: pd.DataFrame,
    class_to_idx: Dict[str, int],
    mode: str = "inv_sqrt",
    normalize: bool = True,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
) -> torch.Tensor:
    """
    Computes class weights from TRAIN split only.

    mode:
      - "inv_freq":  weight ~ 1 / count
      - "inv_sqrt":  weight ~ 1 / sqrt(count)
      - "none":      all ones

    normalise:
      - if True: rescales weights so mean(weight)=1

    clamp:
      - prevents extreme weights that can destabilize training
    """
    mode = str(mode).strip().lower()

    counts = Counter(df_train["material_class"].astype(str).tolist())

    n_classes = len(class_to_idx)
    w = np.ones(n_classes, dtype=np.float32)

    # counts are guaranteed >0 because classes are derived from train,
    eps = 1e-6

    for cls, idx in class_to_idx.items():
        c = float(counts.get(cls, 0))
        if mode == "inv_freq":
            w[idx] = 1.0 / (c + eps)
        elif mode == "inv_sqrt":
            w[idx] = 1.0 / (math.sqrt(c) + eps)
        else:
            w[idx] = 1.0

    if normalize:
        w = w * (float(n_classes) / max(eps, float(w.sum())))

    # clamping to avoid extreme gradients
    w = np.clip(w, float(clamp_min), float(clamp_max)).astype(np.float32)

    return torch.tensor(w, dtype=torch.float32)


def _next_run_name(runs_dir: Path, dataset_tag: str) -> str:
    """
    Sets run name logic: run_001_AOC, run_002_AOC etc.
    """
    _ensure_dir(runs_dir)

    max_id = 0
    for p in runs_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if not name.startswith("run_"):
            continue
        parts = name.split("_")
        if len(parts) < 2:
            continue
        try:
            run_id = int(parts[1])
        except ValueError:
            continue
        max_id = max(max_id, run_id)

    new_id = max_id + 1
    return f"run_{new_id:03d}_{dataset_tag}"


def _make_run_dirs(run_root: Path, tb_enabled: bool, tb_subdir: str) -> Dict[str, Path]:
    """
    Establishes run layout.
    """
    checkpoints = run_root / "checkpoints"
    logs = run_root / "logs"
    eval_fig = run_root / "eval" / "figures"
    eval_tab = run_root / "eval" / "tables"

    _ensure_dir(checkpoints)
    _ensure_dir(logs)
    _ensure_dir(eval_fig)
    _ensure_dir(eval_tab)

    tb_dir = logs / tb_subdir
    if tb_enabled:
        _ensure_dir(tb_dir)

    return {
        "run_root": run_root,
        "checkpoints": checkpoints,
        "logs": logs,
        "tb_dir": tb_dir,
        "eval_fig": eval_fig,
        "eval_tab": eval_tab,
    }


def _write_config_snapshot(cfg: Dict[str, Any], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def _write_json(obj: Dict[str, Any], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


## Dataset
class RoofPatchDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: Dict[str, int],
        img_size: int,
        split: str,
        use_mask: bool,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.img_size = int(img_size)
        self.split = split
        self.use_mask = bool(use_mask)

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, path: Path) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        img = img.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32) / 255.0
        return arr

    def _load_mask(self, path: Path) -> np.ndarray:
        m = np.load(path)  # expected = H,W float weights (core=1, ring=0.3, outside=0)
        # Resizes mask to match img_size if needed
        if m.shape[0] != self.img_size or m.shape[1] != self.img_size:
            m_img = Image.fromarray(m.astype(np.float32))
            m_img = m_img.resize((self.img_size, self.img_size), resample=Image.NEAREST)
            m = np.asarray(m_img).astype(np.float32)
        m = np.clip(m, 0.0, 1.0)
        return m

    def _apply_soft_mask_weights(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Applies  soft-mask weights to image:
          - core pixels at w=1.0
          - ring pixels at w=0.3
          - outside pixels at w=0.0
        """
        w = np.clip(mask.astype(np.float32), 0.0, 1.0)  # H,W
        out = img * w[..., None]                        # H,W,3
        return out

    def _augment_train(self, img: np.ndarray) -> np.ndarray:
        """
        Lightweight augmentation in-line with computing recourses.
        """
        # flipping
        if random.random() < 0.5:
            img = np.flip(img, axis=1).copy()  # horizontal
        if random.random() < 0.2:
            img = np.flip(img, axis=0).copy()  # vertical

        # colour jitter
        if random.random() < 0.5:
            b = 1.0 + random.uniform(-0.15, 0.15)
            c = 1.0 + random.uniform(-0.15, 0.15)
            img = np.clip(img * c + (b - 1.0), 0.0, 1.0)

        return img

    def _normalize(self, img: np.ndarray) -> np.ndarray:
        return (img - self.mean) / self.std

    def _label_conf_to_weight(self, v: Any) -> float:
        """
        Label confidence linked to training sample weight:
          High -> 1.0
          Med  -> 0.6
          Low  -> 0.3
        """
        if v is None:
            return 1.0

        try:
            if isinstance(v, float) and math.isnan(v):
                return 1.0
        except Exception:
            pass

        s = str(v).strip().lower()

        # string mapping
        if s in {"high", "h"}:
            return 1.0
        if s in {"medium", "med", "m"}:
            return 0.6
        if s in {"low", "l"}:
            return 0.3

        # numeric mapping (common: 3/2/1)
        try:
            f = float(s)
            if f >= 2.5:
                return 1.0
            if f >= 1.5:
                return 0.6
            if f > 0:
                return 0.3
        except Exception:
            pass

        return 1.0

    def _get_sample_weight(self, row: pd.Series) -> float:
        """
        Uses weights from manifest; if not present falls back to label_conf mapping.
        - Prefers 'w_conf'
        """
        if self.split != "train":
            return 1.0

        if "w_conf" in row.index:
            try:
                return float(row.get("w_conf", 1.0))
            except Exception:
                return 1.0

        if "label_conf" in row.index:
            return self._label_conf_to_weight(row.get("label_conf", None))

        return 1.0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]

        img_path = _as_path(row["image_path"])
        img = self._load_image(img_path)

        if self.use_mask:
            mask_path = _as_path(row["mask_path"])
            mask = self._load_mask(mask_path)
            img = self._apply_soft_mask_weights(img, mask)

        if self.split == "train":
            img = self._augment_train(img)

        img = self._normalize(img)

        x = torch.from_numpy(img.transpose(2, 0, 1)).float()

        y_name = str(row["material_class"])
        y = torch.tensor(self.class_to_idx[y_name], dtype=torch.long)

        w = self._get_sample_weight(row)
        sample_weight = torch.tensor(float(w), dtype=torch.float32)
        return x, y, sample_weight


## Model & training
def _build_model(num_classes: int) -> nn.Module:
    """
    Loads EfficientNet-B0 pretrained backbone.
    """
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def _set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """
    Freeze/unfreeze everything except the classifier head.
    """
    for name, p in model.named_parameters():
        if "classifier" in name:
            p.requires_grad = True
        else:
            p.requires_grad = bool(trainable)


def _epoch_loop(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    split: str,
    log_interval: int,
) -> Tuple[float, float, float]:
    """
    One epoch for train or eval.
    """
    is_train = optimizer is not None
    model.train(is_train)

    all_y: List[int] = []
    all_pred: List[int] = []

    total_loss_sum = 0.0     # accumulates weighted (or unweighted) loss sums
    total_weight_sum = 0.0   # accumulates sum of weights (or number of samples)

    pbar = tqdm(loader, desc=f"{split} epoch {epoch}", leave=False)
    for step, batch in enumerate(pbar, start=1):
        # batch can be (x, y) or (x, y, w)
        if len(batch) == 3:
            x, y, w = batch
            w = w.to(device).float().view(-1)
        else:
            x, y = batch
            w = None

        x = x.to(device)
        y = y.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        # criterion = reduction="none" for per-sample losses
        losses = criterion(logits, y)  # shape (bs,)

        if is_train and w is not None:
            # weighted mean loss -> only used for training
            loss_sum = float((losses * w).sum().item())
            w_sum = float(w.sum().item())
            loss = (losses * w).sum() / (w.sum() + 1e-8)
        else:
            # standard mean loss -> for validation and test
            loss_sum = float(losses.sum().item())
            w_sum = float(y.size(0))
            loss = losses.mean()

        if is_train:
            loss.backward()
            optimizer.step()

        total_loss_sum += loss_sum
        total_weight_sum += w_sum

        preds = torch.argmax(logits, dim=1)
        all_y.extend(y.detach().cpu().tolist())
        all_pred.extend(preds.detach().cpu().tolist())

        if step % max(1, int(log_interval)) == 0:
            avg_loss = total_loss_sum / max(1e-8, total_weight_sum)
            pbar.set_postfix(loss=f"{avg_loss:.4f}")

    loss_avg = total_loss_sum / max(1e-8, total_weight_sum)
    acc = float(accuracy_score(all_y, all_pred))
    macro = float(f1_score(all_y, all_pred, average="macro"))
    return float(loss_avg), acc, macro


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_score: float,
    out_path: Path,
) -> None:
    payload = {
        "epoch": epoch,
        "best_score": best_score,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(payload, out_path)


def _append_log_row(csv_path: Path, row: Dict[str, Any]) -> None:
    df = pd.DataFrame([row])
    header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", index=False, header=header)


def _plot_training_curves(train_log_csv: Path, out_dir: Path, fmt: str) -> None:
    df = pd.read_csv(train_log_csv)

    sns.set_theme(style="whitegrid")

    # Loss curves
    plt.figure(figsize=(7.5, 4.5))
    sns.lineplot(data=df, x="epoch", y="loss", hue="split", marker="o")
    plt.title("Training curves: Loss")
    plt.tight_layout()
    plt.savefig(out_dir / f"curves_loss.{fmt}", dpi=300)
    plt.close()

    # Macro-F1 curves
    plt.figure(figsize=(7.5, 4.5))
    sns.lineplot(data=df, x="epoch", y="macro_f1", hue="split", marker="o")
    plt.title("Training curves: Macro-F1")
    plt.tight_layout()
    plt.savefig(out_dir / f"curves_macro_f1.{fmt}", dpi=300)
    plt.close()


def _plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    title: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    cmn = cm.astype(np.float32) / np.maximum(1.0, cm.sum(axis=1, keepdims=True).astype(np.float32))

    sns.set_theme(style="white")
    plt.figure(figsize=(7.2, 6.0))
    ax = sns.heatmap(
        cmn,
        annot=True,
        fmt=".2f",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        square=True,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


@torch.no_grad()
def _predict_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: List[int] = []
    ps: List[int] = []
    for batch in tqdm(loader, desc="predict", leave=False):
        if len(batch) == 3:
            x, y, _w = batch
        else:
            x, y = batch

        x = x.to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1).detach().cpu().numpy()
        ys.extend(y.numpy().tolist())
        ps.extend(pred.tolist())
    return np.array(ys, dtype=np.int64), np.array(ps, dtype=np.int64)


def _prepare_manifest(
    manifest_csv: Path,
    use_mask: bool,
    drop_classes: List[str],
    min_core_cov: Optional[float],
) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)

    required = {"image_path", "material_class", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    if use_mask and "mask_path" not in df.columns:
        raise ValueError("use_mask=true but manifest has no 'mask_path' column.")

    df["material_class"] = df["material_class"].astype(str)
    df["split"] = df["split"].astype(str)

    # Drops unwanted classes
    if drop_classes:
        df = df[~df["material_class"].isin(drop_classes)].copy()

    # Training-time QC filter
    if min_core_cov is not None:
        if "core_cov" in df.columns:
            df = df[pd.to_numeric(df["core_cov"], errors="coerce").fillna(0.0) >= float(min_core_cov)].copy()

    # Drops missing files
    def _exists(p: Any) -> bool:
        try:
            return _as_path(p).exists()
        except Exception:
            return False

    df = df[df["image_path"].apply(_exists)].copy()
    if use_mask:
        df = df[df["mask_path"].apply(_exists)].copy()

    # Enforces known splits
    allowed = {"train", "val", "test"}
    df = df[df["split"].isin(allowed)].copy()

    return df


### Public API
def train_from_yaml(config_path: Path) -> Path:
    """
    Entry point for script.
    """
    cfg = _read_yaml(config_path)

    paths_cfg = cfg.get("paths", {})
    train_cfg = cfg.get("train", {})
    log_cfg = cfg.get("logging", {})

    runs_dir = _as_path(paths_cfg.get("runs_dir", "model/runs"))
    dataset_tag = str(train_cfg.get("dataset_tag", "RUN"))

    reuse_run = bool(train_cfg.get("reuse_run", False))
    run_name = train_cfg.get("run_name", None)

    if reuse_run:
        if not run_name:
            raise ValueError("reuse_run=true but train.run_name is null/empty.")
        run_root = runs_dir / str(run_name)
        if not run_root.exists():
            raise FileNotFoundError(f"Requested run folder does not exist: {run_root}")
    else:
        if not run_name:
            run_name = _next_run_name(runs_dir, dataset_tag)
        run_root = runs_dir / str(run_name)
        _ensure_dir(run_root)

    tb_cfg = log_cfg.get("tensorboard", {}) or {}
    tb_enabled = bool(tb_cfg.get("enabled", False)) and (SummaryWriter is not None)
    tb_subdir = str(tb_cfg.get("subdir", "tb"))

    run_paths = _make_run_dirs(run_root, tb_enabled=tb_enabled, tb_subdir=tb_subdir)

    # Seed
    seed = int(train_cfg.get("seed", 42))
    _seed_everything(seed)

    # Snapshot config & class mapping later
    _write_config_snapshot(cfg, run_root / "config_snapshot.yaml")

    # Load manifest & filter
    manifest_csv = _as_path(paths_cfg["active_manifest"])
    use_mask = bool(train_cfg.get("use_mask", True))
    drop_classes = list(train_cfg.get("drop_classes", []))
    min_core_cov = train_cfg.get("min_core_cov", None)
    min_core_cov = float(min_core_cov) if min_core_cov is not None else None

    df = _prepare_manifest(
        manifest_csv=manifest_csv,
        use_mask=use_mask,
        drop_classes=drop_classes,
        min_core_cov=min_core_cov,
    )

    # Split frames
    df_train = df[df["split"] == "train"].copy()
    df_val = df[df["split"] == "val"].copy()
    df_test = df[df["split"] == "test"].copy()

    if len(df_train) == 0 or len(df_val) == 0:
        raise ValueError(f"Need non-empty train and val splits. Got train={len(df_train)}, val={len(df_val)}")

    # Build class mapping from train
    classes = sorted(df_train["material_class"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {str(i): c for c, i in class_to_idx.items()}

    _write_json(
        {"class_to_idx": class_to_idx, "idx_to_class": idx_to_class},
        run_root / "class_mapping.json",
    )

    # Device
    device = _auto_device(train_cfg)

    # Datasets / loaders
    img_size = int(train_cfg.get("img_size", 224))
    batch_size = int(train_cfg.get("batch_size", 16))

    num_workers = int(train_cfg.get("num_workers", 0))
    num_workers = max(0, num_workers)

    train_ds = RoofPatchDataset(df_train, class_to_idx, img_size, split="train", use_mask=use_mask)
    val_ds = RoofPatchDataset(df_val, class_to_idx, img_size, split="val", use_mask=use_mask)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    # Model
    model = _build_model(num_classes=len(classes)).to(device)

    # Optimiser / loss
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Optional class weights ->  from TRAIN only
    cw_cfg = train_cfg.get("class_weights", {}) or {}
    cw_enabled = bool(cw_cfg.get("enabled", False))

    class_weights = None
    if cw_enabled:
        cw_mode = str(cw_cfg.get("mode", "inv_sqrt"))
        cw_norm = bool(cw_cfg.get("normalize", True))
        cw_clamp_min = float(cw_cfg.get("clamp_min", 0.25))
        cw_clamp_max = float(cw_cfg.get("clamp_max", 4.0))

        class_weights = _compute_class_weights(
            df_train=df_train,
            class_to_idx=class_to_idx,
            mode=cw_mode,
            normalize=cw_norm,
            clamp_min=cw_clamp_min,
            clamp_max=cw_clamp_max,
        ).to(device)

    # Note: use reduction="none" -> enables per-sample weighting in training loss
    criterion = nn.CrossEntropyLoss(reduction="none", weight=class_weights)

    # Freeze
    freeze_epochs = int(train_cfg.get("freeze_epochs", 0))
    _set_backbone_trainable(model, trainable=False)

    # Logging setup
    train_log_csv = run_paths["logs"] / str(log_cfg.get("csv_name", "train_log.csv"))
    log_interval = int(log_cfg.get("log_interval", 10))

    writer = None
    if tb_enabled:
        writer = SummaryWriter(log_dir=str(run_paths["tb_dir"]))

    # Early stopping config
    early_cfg = train_cfg.get("early_stopping", {}) or {}
    early_enabled = bool(early_cfg.get("enabled", True))
    early_patience = int(early_cfg.get("patience", 8))
    early_min_delta = float(early_cfg.get("min_delta", 0.001))
    best_score = -1e9
    epochs_no_improve = 0

    max_epochs = int(train_cfg.get("epochs", 50))

    ckpt_best = run_paths["checkpoints"] / "best.pt"
    ckpt_last = run_paths["checkpoints"] / "last.pt"

    # Training loop
    t0 = time.time()
    epoch_pbar = tqdm(range(1, max_epochs + 1), desc="training", leave=True)

    for epoch in epoch_pbar:
        epoch_start = time.time()

        # unfreeze backbone after freeze_epochs
        if epoch == freeze_epochs + 1:
            _set_backbone_trainable(model, trainable=True)

        train_loss, train_acc, train_f1 = _epoch_loop(
            model=model,
            loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            epoch=epoch,
            split="train",
            log_interval=log_interval,
        )

        val_loss, val_acc, val_f1 = _epoch_loop(
            model=model,
            loader=val_loader,
            device=device,
            criterion=criterion,
            optimizer=None,
            epoch=epoch,
            split="val",
            log_interval=log_interval,
        )

        epoch_time = time.time() - epoch_start
        lr_now = float(optimizer.param_groups[0]["lr"])

        # Status / eta
        epoch_pbar.set_postfix(
            train_loss=f"{train_loss:.3f}",
            val_loss=f"{val_loss:.3f}",
            val_f1=f"{val_f1:.3f}",
            lr=f"{lr_now:.1e}",
            time=f"{epoch_time:.1f}s",
        )

        # CSV logs
        _append_log_row(
            train_log_csv,
            {
                "epoch": epoch,
                "split": "train",
                "loss": train_loss,
                "accuracy": train_acc,
                "macro_f1": train_f1,
                "lr": lr_now,
                "epoch_time_s": epoch_time,
                "n_samples": len(train_ds),
            },
        )
        _append_log_row(
            train_log_csv,
            {
                "epoch": epoch,
                "split": "val",
                "loss": val_loss,
                "accuracy": val_acc,
                "macro_f1": val_f1,
                "lr": lr_now,
                "epoch_time_s": epoch_time,
                "n_samples": len(val_ds),
            },
        )

        # TensorBoard
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("macro_f1/train", train_f1, epoch)
            writer.add_scalar("macro_f1/val", val_f1, epoch)
            writer.add_scalar("lr", lr_now, epoch)
            writer.add_scalar("weight_decay", weight_decay, epoch)
            if class_weights is not None:
                for i, cls in enumerate(classes):
                    writer.add_scalar(f"class_weight/{cls}", float(class_weights[i].detach().cpu().item()), epoch)

        _save_checkpoint(model, optimizer, epoch, best_score, ckpt_last)

        # Best checkpoint determined by val_macro_f1
        improved = (val_f1 - best_score) > early_min_delta
        if improved:
            best_score = val_f1
            epochs_no_improve = 0
            _save_checkpoint(model, optimizer, epoch, best_score, ckpt_best)
        else:
            epochs_no_improve += 1

        # Early stopping
        if early_enabled and epochs_no_improve >= early_patience:
            print(f"Early stopping at epoch {epoch} (no val_macro_f1 improvement for {early_patience} epochs)!")
            break

    total_time = time.time() - t0
    if writer is not None:
        writer.flush()
        writer.close()

    ### Diagnostics & plots
    save_plots = bool(log_cfg.get("save_plots", True))
    plot_fmt = str(log_cfg.get("plot_format", "pdf")).lower()

    if save_plots and train_log_csv.exists():
        _plot_training_curves(train_log_csv, run_paths["eval_fig"], fmt=plot_fmt)

    # Evaluates best checkpoint on val and test and writes tables/figures
    if ckpt_best.exists():
        payload = torch.load(ckpt_best, map_location="cpu")
        model.load_state_dict(payload["model_state_dict"])

    # VAL confusion matrix
    yv, pv = _predict_split(model, val_loader, device=device)
    if save_plots:
        _plot_confusion(
            y_true=yv,
            y_pred=pv,
            labels=classes,
            title="Confusion Matrix (VAL, normalized)",
            out_path=run_paths["eval_fig"] / f"confusion_val.{plot_fmt}",
        )

    # TEST eval
    if len(df_test) > 0:
        test_ds = RoofPatchDataset(df_test, class_to_idx, img_size, split="test", use_mask=use_mask)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )

        yt, pt = _predict_split(model, test_loader, device=device)

        # Per-class metrics table
        report = classification_report(
            yt, pt,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        rep_df = pd.DataFrame(report).T
        rep_df.to_csv(run_paths["eval_tab"] / "per_class_metrics_test.csv", index=True)

        # Predictions table
        pred_df = df_test.reset_index(drop=True).copy()
        pred_df["y_true"] = yt
        pred_df["y_pred"] = pt
        pred_df["true_class"] = [classes[i] for i in yt.tolist()]
        pred_df["pred_class"] = [classes[i] for i in pt.tolist()]
        pred_df.to_csv(run_paths["eval_tab"] / "test_predictions.csv", index=False)

        # Confusion matrix plot
        if save_plots:
            _plot_confusion(
                y_true=yt,
                y_pred=pt,
                labels=classes,
                title="Confusion Matrix (TEST, normalized)",
                out_path=run_paths["eval_fig"] / f"confusion_test.{plot_fmt}",
            )

    # Writes short run summary
    summary = {
        "run_name": run_root.name,
        "best_val_macro_f1": float(best_score),
        "device": str(device),
        "total_time_s": float(total_time),
        "n_train": int(len(df_train)),
        "n_val": int(len(df_val)),
        "n_test": int(len(df_test)),
        "classes": classes,
    }
    _write_json(summary, run_paths["eval_tab"] / "run_summary.json")

    print(f"\nRun finished: {run_root}")
    print(f"Best val_macro_f1: {best_score:.4f}")
    print(f"Artifacts:")
    print(f"  checkpoints: {run_paths['checkpoints']}")
    print(f"  logs:        {run_paths['logs']}")
    print(f"  eval figs:   {run_paths['eval_fig']}")
    print(f"  eval tables: {run_paths['eval_tab']}")

    return run_root
