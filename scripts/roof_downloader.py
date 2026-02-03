"""Download OSM building footprints using Overpass API."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import geopandas as gpd  # NEW
import yaml
from shapely.ops import unary_union  # NEW

from freetownroofer.osm.overpass import OverpassSettings, download_buildings, save_outputs


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _require_bbox(osm_cfg: dict) -> Sequence[float]:
    bbox = osm_cfg.get("bbox", None)
    if bbox is None:
        raise ValueError(
            "Missing osm.bbox in YAML. Expected:\n"
            "osm:\n"
            "  bbox: [min_lon, min_lat, max_lon, max_lat]"
        )
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("osm.bbox must be a list of 4 numbers: [min_lon, min_lat, max_lon, max_lat]")

    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox]

    if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
        raise ValueError("osm.bbox lon values look wrong (expected within [-180, 180])")
    if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
        raise ValueError("osm.bbox lat values look wrong (expected within [-90, 90])")
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError("osm.bbox must satisfy min_lon < max_lon and min_lat < max_lat")

    return [min_lon, min_lat, max_lon, max_lat]


def _clip_to_aoi(buildings: gpd.GeoDataFrame, aoi_path: Path) -> gpd.GeoDataFrame:
    if buildings.empty:
        return buildings

    if not aoi_path.exists():
        raise FileNotFoundError(f"AOI file not found: {aoi_path}")

    aoi = gpd.read_file(aoi_path)
    if aoi.empty:
        raise ValueError(f"AOI file is empty: {aoi_path}")

    aoi = aoi.to_crs(buildings.crs)
    aoi_geom = unary_union(aoi.geometry.values)

    sidx = buildings.sindex
    idx = list(sidx.query(aoi_geom, predicate="intersects"))
    if not idx:
        return buildings.iloc[0:0].copy()

    cand = buildings.iloc[idx].copy()
    cand = cand[cand.intersects(aoi_geom)]
    cand["geometry"] = cand.geometry.intersection(aoi_geom)

    # Cleanup
    cand = cand[~cand.is_empty]
    cand["geometry"] = cand.geometry.buffer(0)
    cand = cand[~cand.is_empty]

    return cand


def main() -> None:
    p = argparse.ArgumentParser(description="Download building footprints from Overpass using bbox from YAML only.")
    p.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"), help="Path to pipeline YAML config.")
    args = p.parse_args()

    cfg = _load_config(args.config)

    osm_cfg = cfg.get("osm", {}) or {}
    paths = cfg.get("paths", {}) or {}

    bbox = _require_bbox(osm_cfg)

    endpoints = osm_cfg.get("endpoints", osm_cfg.get("endpoint", "https://overpass-api.de/api/interpreter"))
    if isinstance(endpoints, str):
        endpoints = [endpoints]

    settings = OverpassSettings(
        endpoints=endpoints,
        timeout_s=int(osm_cfg.get("timeout_s", 180)),
        max_retries=int(osm_cfg.get("max_retries", 3)),
        backoff_base_s=float(osm_cfg.get("backoff_base_s", 2.0)),
        user_agent=str(osm_cfg.get("user_agent", "freetownroofer/0.1 (osm buildings downloader)")),
    )

    json_path = Path(paths.get("osm_raw_json", "data/raw/osm/buildings_raw.json"))
    gpkg_path = Path(paths.get("osm_raw_gpkg", "data/raw/osm/buildings_raw.gpkg"))
    layer = str(paths.get("osm_raw_layer", "buildings_raw"))

    json_path.parent.mkdir(parents=True, exist_ok=True)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    payload, gdf = download_buildings(bbox=bbox, settings=settings)
    save_outputs(payload, gdf, str(json_path), str(gpkg_path), layer)

    # NEW: create a clean buildings layer clipped to the UAV AOI footprint
    aoi_path = Path(paths.get("aoi_geojson", "config/aoi.geojson"))
    clean_gpkg = Path(paths.get("osm_clean_gpkg", "data/interim/osm/buildings_clean.gpkg"))
    clean_layer = str(paths.get("osm_clean_layer", "buildings_clean"))
    clean_gpkg.parent.mkdir(parents=True, exist_ok=True)

    try:
        gdf_clean = _clip_to_aoi(gdf, aoi_path)
        if not gdf_clean.empty:
            gdf_clean.to_file(clean_gpkg, driver="GPKG", layer=clean_layer)
        print(f"Saved CLEAN GPKG: {clean_gpkg} (layer={clean_layer})")
        print(f"Buildings after AOI clip: {len(gdf_clean)}")
    except Exception as e:
        print(f"WARNING: AOI clipping skipped/failed: {e}")

    print(f"bbox used: {bbox}  (min_lon, min_lat, max_lon, max_lat)")
    print(f"Saved JSON: {json_path}")
    print(f"Saved RAW GPKG: {gpkg_path} (layer={layer})")
    print(f"Buildings parsed (raw): {len(gdf)}")


if __name__ == "__main__":
    main()
