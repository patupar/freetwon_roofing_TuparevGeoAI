"""Overpass API Helper for downloading OSM building footprints using bbox from pipeline.yaml."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import geopandas as gpd
import requests
from shapely.geometry import Polygon


@dataclass(frozen=True)
class OverpassSettings:
    endpoints: Sequence[str] = ("https://overpass-api.de/api/interpreter",)
    timeout_s: int = 300
    max_retries: int = 6
    backoff_base_s: float = 2.0
    user_agent: str = "freetownroofer/1.0 (osm buildings downloader)"


def build_buildings_query_bbox(bbox: Sequence[float], timeout_s: int) -> str:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must be [min_lon, min_lat, max_lon, max_lat]")

    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox]

    return (
        f"[out:json][timeout:{timeout_s}];\n"
        "(\n"
        f'  way["building"]({min_lat},{min_lon},{max_lat},{max_lon});\n'
        f'  relation["building"]({min_lat},{min_lon},{max_lat},{max_lon});\n'
        ");\n"
        "out body geom;\n"
        ">;\n"
        "out skel qt;\n"
    )


def _request_with_retries(query: str, settings: OverpassSettings) -> dict[str, Any]:
    headers = {"User-Agent": settings.user_agent}
    last_error: Optional[Exception] = None

    for endpoint in settings.endpoints:
        for attempt in range(1, settings.max_retries + 1):
            try:
                resp = requests.post(
                    endpoint,
                    data={"data": query},
                    headers=headers,
                    timeout=settings.timeout_s,
                )

                if not resp.ok:
                    detail = resp.text[:5000]
                    raise RuntimeError(f"HTTP {resp.status_code} from Overpass.\nResponse:\n{detail}")

                return resp.json()

            except Exception as e:  # noqa: BLE001
                last_error = e
                if attempt < settings.max_retries:
                    time.sleep(settings.backoff_base_s ** attempt)
                else:
                    break

    raise RuntimeError(f"Overpass request failed. Last error: {last_error}") from last_error


def _polygon_from_way(coords: Iterable[dict[str, float]]) -> Optional[Polygon]:
    pts = [(c["lon"], c["lat"]) for c in coords if "lon" in c and "lat" in c]
    if len(pts) < 4:
        return None
    if pts[0] != pts[-1]:
        pts.append(pts[0])

    poly = Polygon(pts)
    if poly.is_empty:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or not poly.is_valid:
        return None

    return poly


def parse_buildings(overpass_json: dict[str, Any]) -> gpd.GeoDataFrame:
    """Parses Overpass JSON into a gdf of building polygons, only using ways."""
    records: list[dict[str, Any]] = []

    for el in overpass_json.get("elements", []):
        if el.get("type") != "way":
            continue

        tags = el.get("tags") or {}
        if "building" not in tags:
            continue

        osm_id = el.get("id")
        if not isinstance(osm_id, int):
            continue

        poly = _polygon_from_way(el.get("geometry", []) or [])
        if poly is None:
            continue

        records.append(
            {
                "building_id": f"osm_way_{osm_id}",
                "osm_id": osm_id,
                "osm_type": "way",
                "building": tags.get("building"),
                "name": tags.get("name"),
                "geometry": poly,
            }
        )

    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")


def download_buildings(
    *,
    bbox: Sequence[float],
    settings: OverpassSettings,
) -> tuple[dict[str, Any], gpd.GeoDataFrame]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must be [min_lon, min_lat, max_lon, max_lat]")

    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bbox]

    if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
        raise ValueError("bbox lon values out of range (expected within [-180, 180])")
    if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
        raise ValueError("bbox lat values out of range (expected within [-90, 90])")
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError("bbox must satisfy min_lon < max_lon and min_lat < max_lat")

    query = build_buildings_query_bbox(
        bbox=[min_lon, min_lat, max_lon, max_lat],
        timeout_s=settings.timeout_s,
    )

    payload = _request_with_retries(query, settings)
    gdf = parse_buildings(payload)
    return payload, gdf

def clip_buildings_to_aoi(buildings: gpd.GeoDataFrame, aoi_path: str) -> gpd.GeoDataFrame:
    """
    Keeping buildings only intersecting with AOI footprint.
    """
    if buildings.empty:
        return buildings

    aoi = gpd.read_file(aoi_path)
    if aoi.empty:
        raise ValueError(f"AOI file is empty: {aoi_path}")

    aoi = aoi.to_crs(buildings.crs)
    aoi_geom = aoi.unary_union

    sidx = buildings.sindex
    idx = list(sidx.query(aoi_geom, predicate="intersects"))
    if not idx:
        return buildings.iloc[0:0].copy()

    cand = buildings.iloc[idx].copy()
    cand = cand[cand.intersects(aoi_geom)]

    cand["geometry"] = cand.geometry.intersection(aoi_geom)

    cand = cand[~cand.is_empty]
    cand["geometry"] = cand.geometry.buffer(0)
    cand = cand[~cand.is_empty]

    return cand


def save_outputs(payload: dict[str, Any], gdf: gpd.GeoDataFrame, json_path: str, gpkg_path: str, layer: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    if not gdf.empty:
        gdf.to_file(gpkg_path, driver="GPKG", layer=layer)
