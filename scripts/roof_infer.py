# scripts/roof_infer.py
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import geopandas as gpd

import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from rasterio.features import rasterize

from shapely.geometry import Polygon

import torch
import torch.nn as nn
import torchvision

import yaml
import matplotlib.pyplot as plt
import seaborn as sns


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_class_mapping(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "class_to_idx" in obj and "idx_to_class" in obj:
        class_to_idx = {str(k): int(v) for k, v in obj["class_to_idx"].items()}
        idx_to_class = {int(k): str(v) for k, v in obj["idx_to_class"].items()}
        return class_to_idx, idx_to_class

    class_to_idx = {str(k): int(v) for k, v in obj.items()}
    idx_to_class = {int(v): str(k) for k, v in class_to_idx.items()}
    return class_to_idx, idx_to_class


def build_model(num_classes: int, ckpt_path: Path, device: torch.device) -> nn.Module:
    model = torchvision.models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    cleaned = {}
    for k, v in state.items():
        cleaned[k.replace("module.", "")] = v

    model.load_state_dict(cleaned, strict=True)
    model.eval()
    model.to(device)
    return model


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype, device=x.device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype, device=x.device)[:, None, None]
    return (x - mean) / std


def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)


def uncertainty_metrics(probs: np.ndarray) -> Tuple[float, float, float]:
    p_sorted = np.sort(probs)[::-1]
    max_prob = float(p_sorted[0])
    margin = float(p_sorted[0] - p_sorted[1]) if len(p_sorted) > 1 else float(p_sorted[0])

    eps = 1e-12
    ent = -float(np.sum(probs * np.log(probs + eps)))
    ent_norm = ent / math.log(len(probs) + eps)
    return max_prob, margin, ent_norm


def pick_id_col(cols: List[str]) -> Optional[str]:
    candidates = ["osm_id", "osmid", "@id", "id", "building_id", "fid", "objectid"]
    lower = {c.lower(): c for c in cols if isinstance(c, str)}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def choose_patch_side_px(area_m2: float, cfg: dict) -> int:
    s = int(cfg["inference"]["patch_small"])
    m = int(cfg["inference"]["patch_med"])
    l = int(cfg["inference"]["patch_large"])
    a_s = float(cfg["inference"]["area_small_m2"])
    a_l = float(cfg["inference"]["area_large_m2"])

    if area_m2 <= a_s:
        return s
    if area_m2 >= a_l:
        return l
    return m


def read_rgb_window(ds: rasterio.DatasetReader, window: Window, out_h: int, out_w: int) -> np.ndarray:
    arr = ds.read(indexes=[1, 2, 3], window=window, boundless=True, fill_value=0)
    arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[0] != out_h or arr.shape[1] != out_w:
        arr = arr[:out_h, :out_w, :]
    return arr


def make_soft_mask(
    geom: Polygon,
    out_shape: Tuple[int, int],
    transform,
    core_erode_m: float,
    ring_dilate_m: float,
    ring_weight: float,
) -> Tuple[np.ndarray, float]:
    ring = geom.buffer(ring_dilate_m)
    core = geom.buffer(-core_erode_m)
    if core.is_empty:
        core = geom

    base = rasterize(
        [(ring, float(ring_weight))],
        out_shape=out_shape,
        transform=transform,
        fill=0.0,
        dtype="float32",
        all_touched=False,
    )
    core_arr = rasterize(
        [(core, 1.0)],
        out_shape=out_shape,
        transform=transform,
        fill=0.0,
        dtype="float32",
        all_touched=False,
    )
    soft = np.maximum(base, core_arr)
    core_cov = float(core_arr.mean())
    return soft, core_cov


def apply_soft_mask(rgb01: np.ndarray, soft: np.ndarray) -> np.ndarray:
    # Matches training: multiply-only soft mask (no mean-color fill)
    return rgb01 * soft[..., None]


def to_tensor(img01: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(img01.astype(np.float32)).permute(2, 0, 1)
    t = t.unsqueeze(0).to(device)

    if t.shape[-1] != img_size or t.shape[-2] != img_size:
        t = torch.nn.functional.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)

    t = imagenet_normalize(t[0]).unsqueeze(0)
    return t


# -----------------------------
# Diagnostics plotting helpers
# -----------------------------
def load_aoi_outline(cfg: dict, target_crs) -> Optional[gpd.GeoDataFrame]:
    aoi_path = cfg.get("paths", {}).get("aoi_geojson", None)
    if not aoi_path:
        return None
    p = Path(str(aoi_path))
    if not p.exists():
        return None

    aoi = gpd.read_file(p)
    if aoi.empty:
        return None
    if aoi.crs != target_crs:
        aoi = aoi.to_crs(target_crs)
    return aoi


def plot_corecov_hist(pred_df: pd.DataFrame, out_png: Path) -> None:
    x = pd.to_numeric(pred_df.get("core_cov", pd.Series([], dtype=float)), errors="coerce").dropna()
    if len(x) == 0:
        return

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7.5, 4.5))
    sns.histplot(x=x, bins=35, kde=False, edgecolor="white", linewidth=0.5)
    plt.title("Core coverage (core_cov) distribution")
    plt.xlabel("core_cov (fraction of patch covered by core roof mask)")
    plt.ylabel("count")
    sns.despine()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_corecov_vs_entropy(pred_df: pd.DataFrame, out_png: Path) -> None:
    dfp = pred_df.copy()
    dfp["core_cov"] = pd.to_numeric(dfp.get("core_cov", np.nan), errors="coerce")
    dfp["pred_entropy"] = pd.to_numeric(dfp.get("pred_entropy", np.nan), errors="coerce")
    dfp = dfp.dropna(subset=["core_cov", "pred_entropy"])
    if len(dfp) == 0:
        return

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7.5, 4.5))
    sns.scatterplot(data=dfp, x="core_cov", y="pred_entropy", s=18, alpha=0.35, edgecolor=None)
    sns.regplot(data=dfp, x="core_cov", y="pred_entropy", scatter=False, lowess=True)
    plt.title("Core Coverage compared to Prediction Entropy")
    plt.xlabel("core_cov")
    plt.ylabel("Entropy (Normalised)")
    sns.despine()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def plot_entropy_map(buildings_gdf: gpd.GeoDataFrame, aoi: Optional[gpd.GeoDataFrame], out_png: Path) -> None:
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(10, 6))

    if aoi is not None:
        aoi.boundary.plot(ax=ax, color="0.35", linewidth=1.2, zorder=1)

    buildings_gdf.plot(
        ax=ax,
        column="pred_entropy",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        legend=True,
        legend_kwds={"shrink": 0.9, "label": "Entropy (0 Confident → 1 Uncertain)"},
        linewidth=0.0,
        zorder=2,
    )

    ax.set_title("Prediction Entropy (Normalised)")
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_uncertainty_grid(grid_gdf: gpd.GeoDataFrame, aoi: Optional[gpd.GeoDataFrame], out_png: Path, cell_m: int) -> None:
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(10, 6))

    if aoi is not None:
        aoi.boundary.plot(ax=ax, color="0.35", linewidth=1.2, zorder=1)

    grid_gdf.plot(
        ax=ax,
        column="uncertain_rate",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        legend=True,
        legend_kwds={"shrink": 0.9, "label": "uncertain rate (0–1)"},
        linewidth=0.2,
        edgecolor=(0, 0, 0, 0.15),
        zorder=2,
    )

    ax.set_title(f"Uncertain rate per {cell_m} m grid cell")
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)


def build_grid(bounds, cell_size_m: float, crs) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = bounds
    xs = np.arange(minx, maxx, cell_size_m)
    ys = np.arange(miny, maxy, cell_size_m)

    polys = []
    ids = []
    cid = 0
    for x in xs:
        for y in ys:
            polys.append(
                Polygon([(x, y), (x + cell_size_m, y), (x + cell_size_m, y + cell_size_m), (x, y + cell_size_m)])
            )
            ids.append(cid)
            cid += 1

    return gpd.GeoDataFrame({"cell_id": ids}, geometry=polys, crs=crs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/pipeline.yaml")
    ap.add_argument("--max-buildings", type=int, default=2000, help="Testing limiter. Set -1 for all.")
    ap.add_argument("--grid-cell-m", type=float, default=250.0, help="Aggregation grid cell size in meters.")
    args = ap.parse_args()

    cfg = read_yaml(Path(args.config))

    uav_tif = Path(cfg["paths"]["uav_tif"])
    b_gpkg = Path(cfg["paths"]["buildings_gpkg"])
    b_layer = str(cfg["paths"]["buildings_layer"])

    pred_dir = Path(cfg["outputs"]["predictions_dir"])
    fig_dir = Path(cfg["outputs"]["figures_dir"])
    tbl_dir = Path(cfg["outputs"]["tables_dir"])
    ensure_dir(pred_dir)
    ensure_dir(fig_dir)
    ensure_dir(tbl_dir)

    out_gpkg = Path(cfg["paths"].get("predictions_gpkg", str(pred_dir / "buildings_pred.gpkg")))
    out_layer = "buildings_pred"

    ckpt_path = Path(cfg["model"]["checkpoint_path"])
    class_map_path = Path(cfg["model"]["class_mapping_json"])
    use_mask = bool(cfg["model"].get("use_mask", True))

    conf_thr = float(cfg["inference"].get("conf_threshold", 0.70))
    margin_thr = float(cfg["inference"].get("margin_threshold", 0.20))
    ent_thr = float(cfg["inference"].get("entropy_threshold", 0.65))

    img_size = int(cfg["inference"].get("img_size", 224))
    core_erode_m = float(cfg["inference"].get("core_erode_m", 0.5))
    ring_dilate_m = float(cfg["inference"].get("ring_dilate_m", 1.5))
    ring_weight = float(cfg["inference"].get("ring_weight", 0.3))

    class_to_idx, idx_to_class = load_class_mapping(class_map_path)
    k = len(class_to_idx)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(k, ckpt_path, device)

    buildings = gpd.read_file(b_gpkg, layer=b_layer)
    if buildings.empty:
        raise RuntimeError("Buildings layer is empty.")

    id_col = pick_id_col(list(buildings.columns))
    if id_col is None:
        buildings["building_id"] = buildings.index.astype(int)
        id_col = "building_id"

    with rasterio.open(uav_tif) as ds:
        raster_crs = ds.crs
        if buildings.crs != raster_crs:
            buildings = buildings.to_crs(raster_crs)

        n = len(buildings)
        if args.max_buildings is not None and args.max_buildings > 0:
            n = min(n, args.max_buildings)
            buildings = buildings.iloc[:n].copy()

        rows = []
        for _i, row in buildings.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            area_m2 = float(getattr(geom, "area", 0.0))
            side_px = choose_patch_side_px(area_m2, cfg)

            cx, cy = geom.centroid.x, geom.centroid.y
            r, c = ds.index(cx, cy)  # row, col

            half = side_px // 2
            win = Window(c - half, r - half, side_px, side_px)

            rgb = read_rgb_window(ds, win, side_px, side_px).astype(np.float32) / 255.0

            if use_mask:
                w_transform = window_transform(win, ds.transform)
                soft, core_cov = make_soft_mask(
                    geom=geom,
                    out_shape=(side_px, side_px),
                    transform=w_transform,
                    core_erode_m=core_erode_m,
                    ring_dilate_m=ring_dilate_m,
                    ring_weight=ring_weight,
                )
                rgb = apply_soft_mask(rgb, soft)
            else:
                core_cov = np.nan

            x = to_tensor(rgb, img_size, device)

            with torch.no_grad():
                logits = model(x)
                probs = softmax_probs(logits).cpu().numpy()[0]

            pred_id = int(np.argmax(probs))
            pred_class = idx_to_class[pred_id]
            max_prob, margin, ent = uncertainty_metrics(probs)

            uncertain = int((max_prob < conf_thr) or (margin < margin_thr) or (ent > ent_thr))

            rows.append(
                {
                    id_col: row[id_col],
                    "pred_id": pred_id,
                    "pred_class": pred_class,
                    "pred_prob": float(max_prob),
                    "pred_margin": float(margin),
                    "pred_entropy": float(ent),
                    "uncertain": uncertain,
                    "core_cov": float(core_cov) if core_cov == core_cov else np.nan,
                }
            )

    pred_df = pd.DataFrame(rows)
    out_csv = pred_dir / "buildings_pred.csv"
    pred_df.to_csv(out_csv, index=False)

    out = buildings.merge(pred_df, on=id_col, how="left")
    out.to_file(out_gpkg, layer=out_layer, driver="GPKG")

    summary = (
        pred_df.groupby("pred_class")
        .agg(
            n=("pred_class", "size"),
            mean_prob=("pred_prob", "mean"),
            mean_entropy=("pred_entropy", "mean"),
            uncertain_rate=("uncertain", "mean"),
        )
        .sort_values("n", ascending=False)
        .reset_index()
    )
    summary["frac"] = summary["n"] / float(len(pred_df))
    out_summary = tbl_dir / "pred_summary.csv"
    summary.to_csv(out_summary, index=False)

    cent = out.copy()
    cent["geometry"] = cent.geometry.centroid

    grid = build_grid(cent.total_bounds, float(args.grid_cell_m), cent.crs)
    joined = gpd.sjoin(
        cent[["pred_entropy", "uncertain", "geometry"]],
        grid[["cell_id", "geometry"]],
        predicate="within",
        how="left",
    )

    grid_stats = (
        joined.dropna(subset=["cell_id"])
        .groupby("cell_id")
        .agg(
            n=("uncertain", "size"),
            mean_entropy=("pred_entropy", "mean"),
            uncertain_rate=("uncertain", "mean"),
        )
        .reset_index()
    )
    grid_out = grid.merge(grid_stats, on="cell_id", how="left")
    grid_out_gpkg = pred_dir / "uncertainty_grid.gpkg"
    grid_out.to_file(grid_out_gpkg, layer="uncertainty_grid", driver="GPKG")

    aoi = load_aoi_outline(cfg, out.crs)

    fig_core = fig_dir / "corecov_hist.png"
    plot_corecov_hist(pred_df, fig_core)

    fig_scatter = fig_dir / "corecov_vs_entropy.png"
    plot_corecov_vs_entropy(pred_df, fig_scatter)

    fig1 = fig_dir / "map_entropy.png"
    plot_entropy_map(out, aoi, fig1)

    fig2 = fig_dir / "map_uncertain_rate_grid.png"
    plot_uncertainty_grid(grid_out, aoi, fig2, int(args.grid_cell_m))

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_gpkg} (layer={out_layer})")
    print(f"Wrote: {out_summary}")
    print(f"Wrote: {grid_out_gpkg} (layer=uncertainty_grid)")
    print(f"Wrote: {fig_core}")
    print(f"Wrote: {fig_scatter}")
    print(f"Wrote: {fig1}")
    print(f"Wrote: {fig2}")


if __name__ == "__main__":
    main()
