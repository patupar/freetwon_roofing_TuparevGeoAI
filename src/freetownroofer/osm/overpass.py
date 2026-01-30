"""Overpass API utilities for downloading OSM building footprints."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Iterable

import geopandas as gpd
import requests
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import polygonize, unary_union


@dataclass(frozen=True)
class OverpassSettings:
    endpoint: str
    timeout_s: int = 180
    max_retries: int = 3


def build_buildings_query(area_name: str, timeout_s: int) -> str:
    """Build an Overpass QL query for buildings inside a named area."""
    return (
        f"[out:json][timeout:{timeout_s}];\n"
        f'area["name"="{area_name}"];\n'
        "(\n"
        "  way[\"building\"](area);\n"
        "  relation[\"building\"](area);\n"
        ");\n"
        "out body geom;\n"
        ">;\n"
        "out skel qt;\n"
    )


def _fetch_overpass_json(query: str, settings: OverpassSettings) -> dict[str, Any]:
    """Fetch JSON data from the Overpass API with retries."""
    for attempt in range(1, settings.max_retries + 1):
        response = requests.post(settings.endpoint, data={"data": query}, timeout=settings.timeout_s)
        if response.ok:
            return response.json()
        if attempt < settings.max_retries:
            time.sleep(2**attempt)
    response.raise_for_status()
    raise RuntimeError("Overpass request failed without raising status.")


def _polygon_from_way(coords: Iterable[dict[str, float]]) -> Polygon | None:
    points = [(c["lon"], c["lat"]) for c in coords]
    if len(points) < 4:
        return None
    if points[0] != points[-1]:
        points.append(points[0])
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.is_empty:
        return None
    return polygon


def _polygons_from_relation(member_way_geoms: list[list[tuple[float, float]]]) -> Polygon | MultiPolygon | None:
    if not member_way_geoms:
        return None
    lines = [LineString(coords) for coords in member_way_geoms if len(coords) >= 2]
    if not lines:
        return None
    merged = unary_union(lines)
    polygons = list(polygonize(merged))
    if not polygons:
        return None
    if len(polygons) == 1:
        return polygons[0]
    return MultiPolygon(polygons)


def _collect_elements(overpass_json: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, float]]]]:
    ways: list[dict[str, Any]] = []
    way_geoms: dict[int, list[dict[str, float]]] = {}
    relations: list[dict[str, Any]] = []

    for element in overpass_json.get("elements", []):
        if element.get("type") == "way":
            ways.append(element)
            if "geometry" in element:
                way_geoms[element["id"]] = element["geometry"]
        elif element.get("type") == "relation":
            relations.append(element)

    return ways + relations, way_geoms


def parse_buildings(overpass_json: dict[str, Any]) -> gpd.GeoDataFrame:
    """Parse Overpass JSON into a GeoDataFrame of building polygons."""
    elements, way_geoms = _collect_elements(overpass_json)
    records: list[dict[str, Any]] = []

    for element in elements:
        element_type = element.get("type")
        osm_id = element.get("id")
        tags = element.get("tags", {})
        geometry = None

        if element_type == "way":
            geometry = _polygon_from_way(element.get("geometry", []))
        elif element_type == "relation":
            member_ids = [member["ref"] for member in element.get("members", []) if member.get("role") == "outer"]
            member_geoms = []
            for member_id in member_ids:
                if member_id in way_geoms:
                    coords = [(c["lon"], c["lat"]) for c in way_geoms[member_id]]
                    member_geoms.append(coords)
            geometry = _polygons_from_relation(member_geoms)

        if geometry is None:
            continue

        records.append(
            {
                "building_id": f"osm_{element_type}_{osm_id}",
                "osm_id": osm_id,
                "osm_type": element_type,
                "building": tags.get("building"),
                "name": tags.get("name"),
                "geometry": geometry,
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    return gdf


def download_buildings(
    area_name: str,
    settings: OverpassSettings,
) -> tuple[dict[str, Any], gpd.GeoDataFrame]:
    """Download building footprints for a named area and parse them."""
    query = build_buildings_query(area_name, settings.timeout_s)
    payload = _fetch_overpass_json(query, settings)
    gdf = parse_buildings(payload)
    return payload, gdf


def save_outputs(payload: dict[str, Any], gdf: gpd.GeoDataFrame, json_path: str, gpkg_path: str) -> None:
    """Save raw Overpass JSON and parsed GeoPackage outputs."""
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file)
    if not gdf.empty:
        gdf.to_file(gpkg_path, driver="GPKG")
