# scripts/manifest_generator.py
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in cols if isinstance(c, str)}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


_TAGGED_RE = re.compile(r"roof_([a-zA-Z0-9]+)_(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)


def parse_sample(path: Path) -> Optional[Tuple[str, int]]:
    m = _TAGGED_RE.match(path.name)
    if not m:
        return None
    tag = m.group(1)
    rid = int(m.group(2))
    return tag, rid


def conf_to_weight(label_conf: Any) -> float:
    try:
        v = int(round(float(label_conf)))
    except Exception:
        return 0.0
    return {1: 0.3, 2: 0.6, 3: 1.0}.get(v, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-gpkg", type=str, required=True)
    ap.add_argument("--labels-layer", type=str, required=True)
    ap.add_argument("--images-dir", type=str, required=True)
    ap.add_argument("--masks-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--dataset-tag", type=str, default="")
    ap.add_argument("--id-col", type=str, default="")
    args = ap.parse_args()

    labels_gpkg = Path(args.labels_gpkg)
    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)
    out_csv = Path(args.out)

    if not labels_gpkg.exists():
        raise FileNotFoundError(f"Labels gpkg not found: {labels_gpkg}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks dir not found: {masks_dir}")

    ensure_dir(out_csv.parent)

    dataset_filter = args.dataset_tag.strip().replace(" ", "")
    if dataset_filter:
        print(f"Dataset filter: {dataset_filter}")

    print("Loading labels...")
    gdf = gpd.read_file(labels_gpkg, layer=args.labels_layer)

    cls_col = pick_col(gdf.columns.tolist(), ["material_class"])
    conf_col = pick_col(gdf.columns.tolist(), ["label_conf"])
    qa_col = pick_col(gdf.columns.tolist(), ["QA Flag", "qa_flag", "qa", "qaflag"])

    if cls_col is None or conf_col is None:
        raise ValueError(
            "Labels layer must contain material_class and label_conf!\n"
            f"Found columns: {gdf.columns.tolist()}"
        )

    gdf = gdf.reset_index(drop=True)

    # Scan images and parse ids + dataset tags
    img_paths: List[Tuple[str, int, Path]] = []
    for p in images_dir.glob("roof_*.*"):
        parsed = parse_sample(p)
        if parsed is None:
            continue
        tag, rid = parsed
        if dataset_filter and tag.lower() != dataset_filter.lower():
            continue
        img_paths.append((tag, rid, p))

    # Sort by rid
    img_paths.sort(key=lambda x: x[1])

    if not img_paths:
        raise ValueError(
            f"No matching roof images found in {images_dir} for dataset_tag={dataset_filter or '(all)'}"
        )

    max_id = max(rid for _, rid, _ in img_paths)
    print(f"Found {len(img_paths)} image patches. Max roof_id = {max_id}.")
    print(f"Labels rows in layer = {len(gdf)}.")

    if max_id >= len(gdf):
        print("WARNING: max roof_id is >= number of label rows.")

    rows: List[Dict[str, Any]] = []
    missing_label = 0
    missing_mask = 0

    for tag, rid, img_path in img_paths:
        sample_id = f"roof_{tag}_{rid}"
        mask_path = masks_dir / f"{sample_id}.npy"

        material_class = None
        label_conf = None
        qa_flag = None
        src_id = None
        cx = None
        cy = None

        if rid < len(gdf):
            row = gdf.iloc[rid]
            material_class = row.get(cls_col, None)
            label_conf = row.get(conf_col, None)
            qa_flag = row.get(qa_col, None) if qa_col else None
            if args.id_col and args.id_col in gdf.columns:
                src_id = row.get(args.id_col, None)

            if row.geometry is not None and not row.geometry.is_empty:
                c = row.geometry.centroid
                cx = float(c.x)
                cy = float(c.y)
        else:
            missing_label += 1

        patch_px = None
        core_cov = None
        roof_cov = None
        if mask_path.exists():
            m = np.load(mask_path, mmap_mode="r")
            if m.ndim >= 2:
                patch_px = int(m.shape[0])
            m2 = np.asarray(m)
            core_cov = float(np.mean(m2 == 1.0))
            roof_cov = float(np.mean(m2 > 0.0))
        else:
            missing_mask += 1

        rows.append(
            {
                "dataset": tag,
                "sample_id": sample_id,
                "roof_id": rid,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "mask_exists": bool(mask_path.exists()),
                "material_class": material_class,
                "label_conf": label_conf,
                "w_conf": conf_to_weight(label_conf),
                "qa_flag": qa_flag,
                "core_cov": core_cov,
                "roof_cov": roof_cov,
                "patch_px": patch_px,
                "cx": cx,
                "cy": cy,
                "src_id": src_id,
            }
        )

    df = pd.DataFrame(rows)

    print(f"Rows written: {len(df)}")
    print(f"Missing label rows (roof_id outside labels): {missing_label}")
    print(f"Missing mask files: {missing_mask}")

    if df["material_class"].isna().any():
        n = int(df["material_class"].isna().sum())
        print(f"WARNING: {n} rows have no material_class. Check label matching / label file version.")

    df.to_csv(out_csv, index=False)
    print(f"Wrote manifest CSV: {out_csv}")


if __name__ == "__main__":
    main()


