# scripts/roof_size_stats.py
"""
Calculates area m2 statistics for roofs from extracted OSM building footprints. Statistics are employed to select
appropriate patch sizes for training downstream.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import geopandas as gpd


def pct(x: np.ndarray, p: float) -> float:
    return float(np.nanpercentile(x, p))


def choose_bucket(required_px: float, buckets: List[int]) -> int:
    for b in buckets:
        if required_px <= b:
            return b
    return buckets[-1]


def fmt(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Roof size stats + patch suggestion.")
    ap.add_argument(
        "--gpkg",
        type=Path,
        default=Path(
            "/Users/joda/Desktop/uni/geographie/11semester/GeoAI/FreetownRoofer/data/interim/labels/building_labels.gpkg"
        ),
        help="Path to GeoPackage with building polygons.",
    )
    ap.add_argument("--layer", type=str, default="building_labels")
    ap.add_argument("--crs", type=int, default=32628)
    ap.add_argument("--gsd", type=float, default=0.03945, help="m/px")
    ap.add_argument("--ring-dilate-m", type=float, default=1.5)
    ap.add_argument("--jitter-px", type=float, default=20.0)
    ap.add_argument("--buckets", type=str, default="256,320,448,512,640")
    args = ap.parse_args()

    buckets = [int(s.strip()) for s in args.buckets.split(",") if s.strip()]
    if not buckets:
        raise SystemExit("No valid buckets provided.")

    if not args.gpkg.exists():
        raise SystemExit(f"GPKG not found: {args.gpkg}")

    gdf = gpd.read_file(args.gpkg, layer=args.layer)
    if gdf.empty:
        raise SystemExit("Layer empty.")

    gdf = gdf.to_crs(args.crs)

    area_m2 = gdf.geometry.area.to_numpy(dtype="float64")
    area_m2 = area_m2[np.isfinite(area_m2) & (area_m2 > 0)]
    if area_m2.size == 0:
        raise SystemExit("No valid areas.")

    eq_side_m = np.sqrt(area_m2)
    eq_side_px = eq_side_m / args.gsd

    ring_dilate_px = args.ring_dilate_m / args.gsd
    margin_px = ring_dilate_px + args.jitter_px

    def required_patch_px(roof_eq_px: float) -> float:
        return float(roof_eq_px + 2.0 * margin_px)

    a_mean = float(np.mean(area_m2))
    a_med = float(np.median(area_m2))
    a_p25 = pct(area_m2, 25)
    a_p75 = pct(area_m2, 75)
    a_p90 = pct(area_m2, 90)

    def area_to_eq_px(a: float) -> float:
        return float(np.sqrt(a) / args.gsd)

    eq_p25 = area_to_eq_px(a_p25)
    eq_med = area_to_eq_px(a_med)
    eq_p75 = area_to_eq_px(a_p75)

    rec_p25 = choose_bucket(required_patch_px(eq_p25), buckets)
    rec_med = choose_bucket(required_patch_px(eq_med), buckets)
    rec_p75 = choose_bucket(required_patch_px(eq_p75), buckets)

    print("=== Roof area stats (m²) ===")
    print(f"n:               {area_m2.size}")
    print(f"mean:            {fmt(a_mean)}")
    print(f"median:          {fmt(a_med)}")
    print(f"P25 / P75 / P90: {fmt(a_p25)} / {fmt(a_p75)} / {fmt(a_p90)}")
    print()
    print("=== Equivalent-square side ===")
    print(f"eq_side_px P25:  {fmt(eq_p25)}")
    print(f"eq_side_px Med:  {fmt(eq_med)}")
    print(f"eq_side_px P75:  {fmt(eq_p75)}")
    print()
    print("=== Patch recommendation ===")
    print(f"GSD:             {args.gsd} m/px")
    print(f"ring_dilate:     {args.ring_dilate_m} m -> {fmt(ring_dilate_px)} px")
    print(f"jitter:          {args.jitter_px} px")
    print(f"margin/side:     {fmt(margin_px)} px")
    print("Rule: required_px = eq_side_px + 2*(ring_dilate_px + jitter_px)")
    print(f"Required (P25):  {fmt(required_patch_px(eq_p25))} px -> {rec_p25}")
    print(f"Required (Med):  {fmt(required_patch_px(eq_med))} px -> {rec_med}")
    print(f"Required (P75):  {fmt(required_patch_px(eq_p75))} px -> {rec_p75}")
    print()
    print("Notes:")
    print("- P25 bucket = small-roof-friendly.")


if __name__ == "__main__":
    main()

