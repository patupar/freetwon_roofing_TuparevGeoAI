# scripts/patches_extracter.py
"""
Calculates area m2 statistics for roofs from extracted OSM building footprints. Statistics are employed to select
appropriate patch sizes for training downstream.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.features import rasterize
from pyproj import Transformer


def pct(x: np.ndarray, p: float) -> float:
    return float(np.nanpercentile(x, p))


def choose_bucket(required_px: float, buckets: List[int]) -> int:
    for b in buckets:
        if required_px <= b:
            return b
    return buckets[-1]


def safe_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return np.clip(img / 256.0, 0, 255).astype(np.uint8)
    if np.issubdtype(img.dtype, np.floating):
        m = np.nanmax(img)
        if m <= 1.5:  # assume [0..1]
            return np.clip(img * 255.0, 0, 255).astype(np.uint8)
        return np.clip(img, 0, 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_png(path: Path, img_chw_uint8: np.ndarray) -> None:
    img_hwc = np.transpose(img_chw_uint8[:3], (1, 2, 0))
    try:
        from PIL import Image  # pillow
        Image.fromarray(img_hwc).save(path)
    except Exception:
        np.save(path.with_suffix(".npy"), img_hwc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract roof patches and calculate soft masks from labeled polygons.")
    ap.add_argument("--gpkg", type=Path, required=True)
    ap.add_argument("--layer", type=str, default="labels_AOC")
    ap.add_argument("--dataset-tag", type=str, required=True, help="Dataset name for filenames: AOC or GrandCru")
    ap.add_argument("--tif", type=Path, required=True, help="data/raw/uav/freetown_uav.tif.")

    ap.add_argument("--label-col", type=str, default="material_class")
    ap.add_argument("--conf-col", type=str, default="label_conf")
    ap.add_argument("--qa-col", type=str, default="QA Flag")

    ap.add_argument(
        "--exclude-qa",
        type=str,
        default="",
    )

    ap.add_argument("--out-dir", type=Path, default=Path("data/derived/patches"))

    # Patch selection
    ap.add_argument("--gsd", type=float, default=0.03945, help="m/px used for area->pixels conversion")
    ap.add_argument("--ring-dilate-m", type=float, default=1.5)
    ap.add_argument("--jitter-px", type=float, default=20.0)
    ap.add_argument("--buckets", type=str, default="256,320,448")

    # Soft mask
    ap.add_argument("--core-erode-m", type=float, default=0.5)
    ap.add_argument("--ring-weight", type=float, default=0.3)

    # QC
    ap.add_argument("--min-core-coverage", type=float, default=0.05)
    ap.add_argument("--max-core-coverage", type=float, default=0.85)

    # Debug / dev
    ap.add_argument("--max-n", type=int, default=0)

    args = ap.parse_args()

    dataset_tag = args.dataset_tag.strip().replace(" ", "")
    if not dataset_tag:
        raise SystemExit("--dataset-tag must be non-empty (e.g. AOC or GrandCru)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.out_dir / "images"
    msk_dir = args.out_dir / "masks"
    meta_dir = args.out_dir / "meta"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    buckets = [int(s.strip()) for s in args.buckets.split(",") if s.strip()]
    if not buckets:
        raise SystemExit("No valid buckets.")

    excl = [s.strip().lower() for s in args.exclude_qa.split(",") if s.strip()]

    # Load polygons
    gdf = gpd.read_file(args.gpkg, layer=args.layer)
    if gdf.empty:
        raise SystemExit("Layer empty!")

    # Keep only labeled
    if args.label_col not in gdf.columns:
        raise SystemExit(f"Missing label column: {args.label_col}")
    gdf = gdf[gdf[args.label_col].notna()].copy()

    # Opens raster
    if not args.tif.exists():
        raise SystemExit(f"Raster not found: {args.tif}")

    with rasterio.open(args.tif) as ds:
        raster_crs = ds.crs
        if raster_crs is None:
            raise SystemExit("Raster CRS is None; cannot align polygons to raster.")

        res_x, res_y = ds.res
        if abs(abs(res_x) - args.gsd) / args.gsd > 0.10:
            print(f"WARNING: raster res_x={res_x} differs from --gsd={args.gsd} by >10%.")

        work_crs = 32628
        gdf_work = gdf.to_crs(work_crs)

        # Transformers
        to_raster = Transformer.from_crs(work_crs, raster_crs, always_xy=True)

        # Precomputes areas in m2
        area_m2 = gdf_work.geometry.area.to_numpy(dtype="float64")
        eq_side_px = (np.sqrt(area_m2) / args.gsd).astype("float64")

        ring_dilate_px = args.ring_dilate_m / args.gsd
        margin_px = ring_dilate_px + args.jitter_px

        def required_patch_px(roof_eq_px: float) -> float:
            return float(roof_eq_px + 2.0 * margin_px)

        records = []
        saved = 0
        skipped = 0

        reasons = {
            "qa_excluded": 0,
            "geom_empty": 0,
            "index_fail": 0,
            "img_shape": 0,
            "bands_lt3": 0,
            "core_or_outer_empty": 0,
            "ring_empty": 0,
            "corecov_fail": 0,
        }

        for i, row in gdf_work.iterrows():
            label = row.get(args.label_col, None)
            if label is None:
                continue

            qa_val = str(row.get(args.qa_col, "") or "")
            qa_low = qa_val.lower()
            if any(tok in qa_low for tok in excl):
                reasons["qa_excluded"] += 1
                skipped += 1
                continue

            geom = row.geometry
            if geom is None or geom.is_empty:
                reasons["geom_empty"] += 1
                skipped += 1
                continue

            # Adaptive patch size
            roof_px = float(np.sqrt(float(geom.area)) / args.gsd)
            req_px = required_patch_px(roof_px)
            patch_px = choose_bucket(req_px, buckets)

            # Center = centroid
            cx, cy = geom.centroid.x, geom.centroid.y
            cx_r, cy_r = to_raster.transform(cx, cy)

            # Convert center to raster row/col (row first, then col)
            try:
                row_pix, col = ds.index(cx_r, cy_r)
            except Exception:
                reasons["index_fail"] += 1
                skipped += 1
                continue

            half = patch_px // 2
            win = Window(col - half, row_pix - half, patch_px, patch_px)

            img = ds.read(window=win, boundless=True, fill_value=0)
            if img.shape[1] != patch_px or img.shape[2] != patch_px:
                reasons["img_shape"] += 1
                skipped += 1
                continue

            if img.shape[0] < 3:
                reasons["bands_lt3"] += 1
                skipped += 1
                continue

            img_u8 = safe_uint8(img)

            # Builds core + ring polygons (now ring_poly is defined correctly)
            core_poly = geom.buffer(-args.core_erode_m)
            outer_poly = geom.buffer(args.ring_dilate_m)

            if core_poly.is_empty or outer_poly.is_empty:
                reasons["core_or_outer_empty"] += 1
                skipped += 1
                continue

            ring_poly = outer_poly.difference(core_poly)
            if ring_poly.is_empty:
                reasons["ring_empty"] += 1
                skipped += 1
                continue

            core_g = gpd.GeoSeries([core_poly], crs=work_crs).to_crs(raster_crs).iloc[0]
            ring_g = gpd.GeoSeries([ring_poly], crs=work_crs).to_crs(raster_crs).iloc[0]

            win_transform = ds.window_transform(win)

            core_mask = rasterize(
                [(core_g, 1)],
                out_shape=(patch_px, patch_px),
                transform=win_transform,
                fill=0,
                dtype="uint8",
            )
            ring_mask = rasterize(
                [(ring_g, 1)],
                out_shape=(patch_px, patch_px),
                transform=win_transform,
                fill=0,
                dtype="uint8",
            )

            core_cov = float(core_mask.sum() / (patch_px * patch_px))
            if core_cov < args.min_core_coverage or core_cov > args.max_core_coverage:
                reasons["corecov_fail"] += 1
                skipped += 1
                continue

            # Soft weights: core=1.0, ring=ring_weight, else 0
            weights = (core_mask.astype("float32") * 1.0) + (ring_mask.astype("float32") * float(args.ring_weight))
            weights = np.clip(weights, 0.0, 1.0).astype("float32")

            rid = int(i)
            sample_id = f"roof_{dataset_tag}_{rid}"
            img_path = img_dir / f"{sample_id}.png"
            msk_path = msk_dir / f"{sample_id}.npy"

            write_png(img_path, img_u8)
            np.save(msk_path, weights)

            records.append(
                {
                    "dataset": dataset_tag,
                    "roof_id": rid,
                    "sample_id": sample_id,
                    "label": str(label),
                    "label_conf": row.get(args.conf_col, None),
                    "qa_flag": qa_val,
                    "area_m2": float(geom.area),
                    "patch_px": int(patch_px),
                    "core_coverage": core_cov,
                    "centroid_x_raster": float(cx_r),
                    "centroid_y_raster": float(cy_r),
                    "image_path": str(img_path),
                    "mask_path": str(msk_path),
                }
            )

            saved += 1
            if args.max_n and saved >= args.max_n:
                break

        print("Skip breakdown:")
        for k, v in reasons.items():
            print(f"  {k}: {v}")

        df = pd.DataFrame(records)
        out_csv = meta_dir / f"patches_metadata_{dataset_tag}.csv"
        df.to_csv(out_csv, index=False)

        print("=== Done ===")
        print(f"Saved:   {saved}")
        print(f"Skipped: {skipped}")
        print(f"Metadata: {out_csv}")


if __name__ == "__main__":
    main()
