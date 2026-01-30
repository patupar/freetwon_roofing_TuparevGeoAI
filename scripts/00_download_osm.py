"""Download OSM building footprints for Freetown via Overpass API."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from freetownroofer.osm.overpass import OverpassSettings, download_buildings, save_outputs


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download building footprints with Overpass API.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/pipeline.yaml"),
        help="Path to pipeline YAML config.",
    )
    parser.add_argument(
        "--area-name",
        type=str,
        default=None,
        help="Override the area name for the Overpass query.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Override the raw JSON output path.",
    )
    parser.add_argument(
        "--gpkg-out",
        type=Path,
        default=None,
        help="Override the raw GPKG output path.",
    )
    args = parser.parse_args()

    config = _load_config(args.config)
    osm_cfg = config.get("osm", {})
    paths = config.get("paths", {})

    area_name = args.area_name or osm_cfg.get("area_name", "Freetown, Sierra Leone")
    json_path = args.json_out or Path(paths.get("osm_raw_json", "data/raw/osm/buildings_raw.json"))
    gpkg_path = args.gpkg_out or Path(paths.get("osm_raw_gpkg", "data/raw/osm/buildings_raw.gpkg"))

    json_path.parent.mkdir(parents=True, exist_ok=True)
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    settings = OverpassSettings(
        endpoint=osm_cfg.get("endpoint", "https://overpass-api.de/api/interpreter"),
        timeout_s=osm_cfg.get("timeout_s", 180),
        max_retries=osm_cfg.get("max_retries", 3),
    )

    payload, gdf = download_buildings(area_name, settings)
    save_outputs(payload, gdf, str(json_path), str(gpkg_path))

    print(f"Saved raw JSON to {json_path}")
    print(f"Saved GPKG with {len(gdf)} buildings to {gpkg_path}")


if __name__ == "__main__":
    main()
