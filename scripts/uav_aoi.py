from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import shapes
import yaml
from affine import Affine
from shapely.geometry import shape
from shapely.ops import unary_union


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _save_yaml(path: Path, cfg: dict) -> None:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _pick_out_shape(width: int, height: int, target_max_dim: int) -> tuple[int, int]:
    max_dim = max(width, height)
    if max_dim <= target_max_dim:
        return height, width

    ratio = max_dim / float(target_max_dim)
    out_w = max(1, int(round(width / ratio)))
    out_h = max(1, int(round(height / ratio)))
    return out_h, out_w


def _valid_mask_downsampled(
    src: rasterio.io.DatasetReader,
    treat_black_as_nodata: bool,
    out_h: int,
    out_w: int,
) -> np.ndarray:
    m = src.read_masks(1, out_shape=(out_h, out_w), resampling=Resampling.nearest)
    valid = (m > 0)

    if treat_black_as_nodata:
        if src.count < 3:
            raise ValueError("Raster has <3 bands, cannot apply RGB black-mask rule.")
        rgb = src.read([1, 2, 3], out_shape=(3, out_h, out_w), resampling=Resampling.nearest)
        black = np.all(rgb == 0, axis=0)  # exact black (0,0,0)
        valid = valid & (~black)

    return valid.astype(np.uint8)


def _mask_transform(src: rasterio.io.DatasetReader, out_h: int, out_w: int) -> Affine:
    scale_x = src.width / float(out_w)
    scale_y = src.height / float(out_h)
    return src.transform * Affine.scale(scale_x, scale_y)


def _footprint_from_mask(valid01: np.ndarray, transform: Affine, crs) -> gpd.GeoDataFrame:
    geoms = []
    for geom, val in shapes(valid01, mask=(valid01 == 1), transform=transform):
        if val != 1:
            continue
        geoms.append(shape(geom))

    if not geoms:
        raise RuntimeError(
            "No valid pixels found -> run --treat-black-as-nodata."
        )

    merged = unary_union(geoms)
    return gpd.GeoDataFrame(geometry=[merged], crs=crs)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Creates AOI footprint from UAV orthomosaic and updates YAML osm.bbox."
    )
    ap.add_argument("--uav", type=Path, required=True, help="Path to UAV orthomosaic GeoTIFF.")
    ap.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"), help="Path to pipeline YAML.")
    ap.add_argument("--aoi-out", type=Path, default=Path("config/aoi.geojson"), help="Output AOI GeoJSON path.")
    ap.add_argument(
        "--treat-black-as-nodata",
        action="store_true",
        help="Exclude pixels where RGB is exactly 0,0,0.",
    )
    ap.add_argument(
        "--target-max-dim",
        type=int,
        default=4000,
        help="Downsample AOI extraction so max(width,height) <= this (reduces RAM).",
    )
    ap.add_argument(
        "--simplify-m",
        type=float,
        default=5.0,
        help="Simplify footprint geometry in meters (EPSG:3857 simplify, then back to EPSG:4326).",
    )
    args = ap.parse_args()

    with rasterio.open(args.uav) as src:
        if src.crs is None:
            raise ValueError("UAV raster has no CRS. Assign CRS first.")

        out_h, out_w = _pick_out_shape(src.width, src.height, args.target_max_dim)
        print(f"Downsampling for AOI: {src.width}x{src.height} -> {out_w}x{out_h}")

        valid01 = _valid_mask_downsampled(
            src,
            treat_black_as_nodata=args.treat_black_as_nodata,
            out_h=out_h,
            out_w=out_w,
        )
        tr = _mask_transform(src, out_h, out_w)
        fp = _footprint_from_mask(valid01, tr, src.crs)

    fp_4326 = fp.to_crs("EPSG:4326")

    if args.simplify_m and args.simplify_m > 0:
        fp_3857 = fp_4326.to_crs("EPSG:3857")
        fp_3857["geometry"] = fp_3857.geometry.simplify(args.simplify_m, preserve_topology=True)
        fp_4326 = fp_3857.to_crs("EPSG:4326")

    args.aoi_out.parent.mkdir(parents=True, exist_ok=True)
    fp_4326.to_file(args.aoi_out, driver="GeoJSON")
    print("Wrote AOI footprint:", args.aoi_out)

    minx, miny, maxx, maxy = fp_4326.total_bounds
    bbox = [float(minx), float(miny), float(maxx), float(maxy)]
    print("AOI bounds bbox for Overpass:", bbox)

    cfg = _load_yaml(args.config)
    cfg.setdefault("paths", {})
    cfg.setdefault("osm", {})
    cfg["paths"]["aoi_geojson"] = str(args.aoi_out)
    cfg["osm"]["bbox"] = bbox
    _save_yaml(args.config, cfg)
    print("Updated YAML:", args.config)


if __name__ == "__main__":
    main()
