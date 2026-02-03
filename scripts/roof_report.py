# scripts/roof_report.py
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def pick_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in cols if isinstance(c, str)}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def normalise_label_conf(series: pd.Series) -> pd.Series:
    """
    Normalises numeric label_conf into categorical strings.
    """
    s = pd.to_numeric(series, errors="coerce")

    s_int = s.round().astype("Int64")

    mapping = {1: "Low", 2: "Medium", 3: "High"}
    out = s_int.map(mapping).fillna("Unknown")

    # Orders categorically
    cat = pd.CategoricalDtype(categories=["Low", "Medium", "High", "Unknown"], ordered=True)
    return out.astype(cat)


def conf_weight_from_label_conf(series: pd.Series) -> pd.Series:
    """
    Converts numeric label_conf into different per-sample weights.
    """
    s = pd.to_numeric(series, errors="coerce").round().astype("Int64")
    w = s.map({1: 0.3, 2: 0.6, 3: 1.0})
    return w.fillna(0.0).astype(float)


def compute_counts(df: pd.DataFrame, col: str) -> pd.DataFrame:
    vc = df[col].fillna("NULL").value_counts(dropna=False)
    out = vc.rename_axis(col).reset_index(name="count")
    out["pct"] = (out["count"] / len(df) * 100.0).round(2)
    return out


def crosstab(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    tab = pd.crosstab(df[a].fillna("NULL"), df[b].fillna("NULL"))
    return tab


def corecov_summary(df: pd.DataFrame, col: str) -> pd.DataFrame:
    s = pd.to_numeric(df[col], errors="coerce")
    stats = {
        "n_total": len(df),
        "n_valid": int(s.notna().sum()),
        "n_nan": int(s.isna().sum()),
        "min": float(np.nanmin(s)) if s.notna().any() else np.nan,
        "p05": float(np.nanpercentile(s, 5)) if s.notna().any() else np.nan,
        "p25": float(np.nanpercentile(s, 25)) if s.notna().any() else np.nan,
        "median": float(np.nanpercentile(s, 50)) if s.notna().any() else np.nan,
        "p75": float(np.nanpercentile(s, 75)) if s.notna().any() else np.nan,
        "p95": float(np.nanpercentile(s, 95)) if s.notna().any() else np.nan,
        "max": float(np.nanmax(s)) if s.notna().any() else np.nan,
        "mean": float(np.nanmean(s)) if s.notna().any() else np.nan,
    }
    return pd.DataFrame([stats])


def plot_corecov_hist(df: pd.DataFrame, col: str, out_png: Path) -> None:
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    plt.figure()
    plt.hist(s, bins=30)
    plt.xlabel(col)
    plt.ylabel("count")
    plt.title("Core Coverage Histogram")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def check_files(df: pd.DataFrame, image_col: str, mask_col: Optional[str]) -> pd.DataFrame:
    missing_rows = []

    for i, row in df.iterrows():
        img = row.get(image_col, None)
        msk = row.get(mask_col, None) if mask_col else None

        img_ok = True
        msk_ok = True

        if isinstance(img, str) and img.strip():
            img_ok = Path(img).exists()
        else:
            img_ok = False

        if mask_col:
            if isinstance(msk, str) and msk.strip():
                msk_ok = Path(msk).exists()
            else:
                msk_ok = False

        if not img_ok or (mask_col and not msk_ok):
            missing_rows.append({
                "row_index": i,
                "image_path": img,
                "image_exists": img_ok,
                "mask_path": msk if mask_col else None,
                "mask_exists": msk_ok if mask_col else None,
            })

    return pd.DataFrame(missing_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, required=True, help="Path to manifest.csv")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for report files")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)

    # Detects key columns
    cls_col = pick_col(df.columns.tolist(), ["material_class"])
    conf_col = pick_col(df.columns.tolist(), ["label_conf"])
    qa_col = pick_col(df.columns.tolist(), ["QA Flag", "qa_flag"])
    core_col = pick_col(df.columns.tolist(), ["core_cov", "corecov"])
    img_col = pick_col(df.columns.tolist(), ["image_path", "img_path", "image"])
    mask_col = pick_col(df.columns.tolist(), ["mask_path", "msk_path", "mask"])

    if conf_col is not None:
        df["label_conf_cat"] = normalise_label_conf(df[conf_col])
        df["w_conf"] = conf_weight_from_label_conf(df[conf_col])

    # Setting requirements for report
    missing = []
    if cls_col is None:
        missing.append("material_class")
    if img_col is None:
        missing.append("image_path")
    if missing:
        raise ValueError(
            "Manifest is missing required column(s): "
            + ", ".join(missing)
            + "\nFound columns: " + ", ".join(df.columns.astype(str).tolist())
        )

    # Normalise label_conf
    if conf_col is not None:
        df[conf_col] = normalise_label_conf(df[conf_col])

    # Basic counts
    class_counts = compute_counts(df, cls_col)
    class_counts.to_csv(out_dir / "class_counts.csv", index=False)

    if conf_col is not None:
        conf_counts = compute_counts(df, conf_col)
        conf_counts.to_csv(out_dir / "conf_counts.csv", index=False)

        tab = crosstab(df, cls_col, conf_col)
        tab.to_csv(out_dir / "class_by_conf.csv")

    if qa_col is not None:
        qa_counts = compute_counts(df, qa_col)
        qa_counts.to_csv(out_dir / "qa_counts.csv", index=False)

        tab = crosstab(df, cls_col, qa_col)
        tab.to_csv(out_dir / "class_by_qa.csv")

    if core_col is not None:
        core_stats = corecov_summary(df, core_col)
        core_stats.to_csv(out_dir / "corecov_summary.csv", index=False)
        plot_corecov_hist(df, core_col, out_dir / "corecov_hist.png")

    # Missing files check (useful early)
    missing_files = check_files(df, img_col, mask_col)
    if len(missing_files) > 0:
        missing_files.to_csv(out_dir / "missing_files.csv", index=False)

    # Writes summary
    lines = []
    lines.append(f"Manifest: {manifest_path}")
    lines.append(f"Rows: {len(df)}")
    lines.append("")
    lines.append(f"class column: {cls_col}")
    if conf_col: lines.append(f"conf column:  {conf_col}")
    if qa_col:   lines.append(f"QA column:    {qa_col}")
    if core_col: lines.append(f"core_cov col: {core_col}")
    lines.append("")
    lines.append("Top classes:")
    lines.extend(class_counts.head(15).to_string(index=False).splitlines())

    if conf_col:
        lines.append("")
        lines.append("Label confidence counts:")
        lines.extend(pd.read_csv(out_dir / "conf_counts.csv").to_string(index=False).splitlines())

    if qa_col:
        lines.append("")
        lines.append("QA Flag counts:")
        lines.extend(pd.read_csv(out_dir / "qa_counts.csv").to_string(index=False).splitlines())

    if core_col:
        lines.append("")
        lines.append("core_cov summary:")
        lines.extend(pd.read_csv(out_dir / "corecov_summary.csv").to_string(index=False).splitlines())

    if len(missing_files) > 0:
        lines.append("")
        lines.append(f"WARNING: missing files found: {len(missing_files)} (see missing_files.csv)")

    (out_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
