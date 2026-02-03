"""
Splits AOC dataset into train/validation (80%/20%) and uses Grand Cru as test dataset. Script uses spatial block
splitting to mitigate bias caused by spatial autocorrelation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def label_conf_cat_numeric(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(pd.Series(s), errors="coerce").round().astype("Int64")
    return s.map({1: "Low", 2: "Medium", 3: "High"}).fillna("Unknown")


def pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in cols if isinstance(c, str)}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def apply_filters(
    df: pd.DataFrame,
    min_core_cov: float,
    drop_classes: List[str],
    drop_qa: List[str],
) -> pd.DataFrame:
    out = df.copy()

    # Core coverage column
    core_col = pick_col(out.columns.tolist(), ["core_cov"])
    if core_col is not None:
        out = out[out[core_col].fillna(0.0) >= float(min_core_cov)].copy()

    # Material class column
    cls_col = pick_col(out.columns.tolist(), ["material_class"])
    if cls_col is not None and drop_classes:
        out = out[~out[cls_col].isin(drop_classes)].copy()

    # QA flag column
    qa_col = pick_col(out.columns.tolist(), ["qa_flag", "qa flag", "qaflag", "QA Flag"])
    if qa_col is not None and drop_qa:
        out = out[~out[qa_col].isin(drop_qa)].copy()

    return out


def assign_train_val_split(
    df: pd.DataFrame,
    val_frac: float,
    seed: int,
    block_size_m: float,
) -> pd.DataFrame:
    """
    Split = train/val using a spatial block split.
    """
    out = df.copy()
    out["split"] = "train"

    if block_size_m <= 0:
        raise ValueError("--block-size-m must be > 0")

    if "cx" not in out.columns or "cy" not in out.columns:
        raise ValueError("Missing cx/cy columns! Cannot do spatial block split.")

    if not out["cx"].notna().any() or not out["cy"].notna().any():
        raise ValueError("cx/cy are present but all values are NaN! Cannot do spatial block split.")

    rng = np.random.default_rng(seed)

    bx = np.floor(out["cx"].astype(float) / float(block_size_m)).astype(int)
    by = np.floor(out["cy"].astype(float) / float(block_size_m)).astype(int)
    out["block_id"] = bx.astype(str) + "_" + by.astype(str)

    blocks = out["block_id"].dropna().unique().tolist()
    rng.shuffle(blocks)

    n_blocks = len(blocks)
    n_val = int(round(n_blocks * float(val_frac)))

    if n_blocks >= 2:
        n_val = max(1, min(n_val, n_blocks - 1))
    else:
        n_val = 0

    val_blocks = set(blocks[:n_val])
    out.loc[out["block_id"].isin(val_blocks), "split"] = "val"
    return out

def add_block_id(df: pd.DataFrame, block_size_m: float) -> pd.DataFrame:
    """
    Computes block_id from cx/cy for Grand Cru.
    """
    out = df.copy()

    if block_size_m <= 0:
        raise ValueError("--block-size-m must be > 0")

    if "cx" not in out.columns or "cy" not in out.columns:
        out["block_id"] = pd.NA
        return out

    if not out["cx"].notna().any() or not out["cy"].notna().any():
        out["block_id"] = pd.NA
        return out

    bx = np.floor(out["cx"].astype(float) / float(block_size_m)).astype(int)
    by = np.floor(out["cy"].astype(float) / float(block_size_m)).astype(int)
    out["block_id"] = bx.astype(str) + "_" + by.astype(str)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--aoc-manifest", type=str, required=True,
                    help="AOC manifest CSV (patches already extracted)")
    ap.add_argument("--grandcru-manifest", type=str, default="",
                    help="Optional GrandCru manifest CSV. If provided, it becomes split=test (100%).")

    ap.add_argument("--out", type=str, required=True,
                    help="Output combined manifest CSV")

    # Train/val for AOC
    ap.add_argument("--val-frac", type=float, default=0.20,
                    help="Fraction of AOC to use as validation (default 0.20 => 80/20).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--block-size-m", type=float, default=200.0,
                    help="Spatial block size in meters using cx/cy (default 200m).")

    # Filters
    ap.add_argument("--min-core-cov", type=float, default=0.10)
    ap.add_argument("--drop-classes", type=str, default="thatch")
    ap.add_argument("--drop-qa", type=str, default="",)

    args = ap.parse_args()

    aoc_path = Path(args.aoc_manifest)
    if not aoc_path.exists():
        raise FileNotFoundError(f"AOC manifest not found: {aoc_path}")

    out_path = Path(args.out)
    ensure_dir(out_path.parent)

    drop_classes = [c.strip() for c in args.drop_classes.split(",") if c.strip()]
    drop_qa = [q.strip() for q in args.drop_qa.split(",") if q.strip()]

    # AOC: train/val
    aoc = pd.read_csv(aoc_path)

    if "label_conf" in aoc.columns and "label_conf_cat" not in aoc.columns:
        aoc["label_conf_cat"] = label_conf_cat_numeric(aoc["label_conf"])

    aoc = apply_filters(aoc, args.min_core_cov, drop_classes, drop_qa)
    aoc = assign_train_val_split(aoc, args.val_frac, args.seed, args.block_size_m)

    # GrandCru: test
    frames = [aoc]
    gc_path_str = args.grandcru_manifest.strip()
    if gc_path_str:
        gc_path = Path(gc_path_str)
        if not gc_path.exists():
            raise FileNotFoundError(f"GrandCru manifest not found: {gc_path}")

        gc = pd.read_csv(gc_path)

        if "label_conf" in gc.columns and "label_conf_cat" not in gc.columns:
            gc["label_conf_cat"] = label_conf_cat_numeric(gc["label_conf"])

        gc = apply_filters(gc, args.min_core_cov, drop_classes, drop_qa)
        gc = add_block_id(gc, args.block_size_m)
        gc["split"] = "test"
        frames.append(gc)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(out_path, index=False)

    print(f"Wrote: {out_path}")
    print("\nSplit counts:")
    print(combined["split"].value_counts(dropna=False))

    cls_col = pick_col(combined.columns.tolist(), ["material_class", "material", "class"])
    if cls_col is not None:
        print("\nClass counts (overall):")
        print(combined[cls_col].value_counts(dropna=False))

        print("\nClass by split:")
        print(combined.groupby(["split", cls_col]).size())


if __name__ == "__main__":
    main()
