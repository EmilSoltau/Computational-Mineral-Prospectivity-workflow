"""
export.py
=========
H3 aggregation, GIS-ready CSV exports, and validation against ground truth.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import os


def h3_aggregate(df, h3_col="h3_cell", pc_cols=None, residual_cols=None, cluster_col="cluster_label"):
    """
    Aggregate sample-level results to H3 cells.

    Returns
    -------
    h3_agg : pd.DataFrame with per-cell statistics
    """
    if pc_cols is None:
        pc_cols = ["PC1", "PC2", "PC3"]
    if residual_cols is None:
        residual_cols = ["residual_Ni_ppm"]

    agg_dict = {"sample_id": "count"}

    # PC means
    for pc in pc_cols:
        if pc in df.columns:
            agg_dict[pc] = "mean"

    # Residual means
    for rc in residual_cols:
        if rc in df.columns:
            agg_dict[rc] = "mean"

    # Max residual
    if "max_residual" in df.columns:
        agg_dict["max_residual"] = "max"

    # Cluster label mode
    if cluster_col in df.columns:
        agg_dict[cluster_col] = lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else -1

    h3_agg = df.groupby(h3_col).agg(agg_dict).reset_index()

    # Rename columns
    rename = {"sample_id": "n_samples"}
    for pc in pc_cols:
        if pc in df.columns:
            rename[pc] = f"{pc}_mean"
    for rc in residual_cols:
        if rc in df.columns:
            rename[rc] = f"{rc}_mean"
    if "max_residual" in df.columns:
        rename["max_residual"] = "max_residual_cell"
    if cluster_col in df.columns:
        rename[cluster_col] = "cluster_mode"

    h3_agg = h3_agg.rename(columns=rename)

    # Outlier fraction
    if cluster_col in df.columns:
        outlier_frac = df.groupby(h3_col)[cluster_col].apply(
            lambda x: (x == -1).mean()
        ).reset_index()
        outlier_frac.columns = [h3_col, "outlier_frac"]
        h3_agg = h3_agg.merge(outlier_frac, on=h3_col, how="left")

    # Add h3_res
    if "h3_res" in df.columns:
        h3_agg["h3_res"] = df["h3_res"].iloc[0]

    print(f"H3 aggregation: {len(h3_agg)} cells from {len(df)} samples")
    return h3_agg


def export_points(df, outpath="data/results_points.csv"):
    """Export sample-level results to CSV."""
    # Required columns (keep what exists)
    desired = [
        "sample_id", "lat", "lon", "h3_cell", "h3_res", "domain",
        "PC1", "PC2", "PC3",
    ]
    # Add dynamic columns
    for col in df.columns:
        if col.startswith("pred_") or col.startswith("residual_"):
            desired.append(col)
    desired += ["max_residual", "cluster_label"]
    # Truth columns
    desired += ["truth_anomaly_flag", "truth_anomaly_type", "truth_cluster_id"]

    # Filter to columns that exist
    cols = [c for c in desired if c in df.columns]
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    df[cols].to_csv(outpath, index=False)
    print(f"Exported {len(df)} rows to {outpath}")


def export_h3(h3_agg, outpath="data/results_h3_cells.csv"):
    """Export H3 aggregated results to CSV."""
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    h3_agg.to_csv(outpath, index=False)
    print(f"Exported {len(h3_agg)} H3 cells to {outpath}")


def validate(df, residual_col="max_residual", truth_col="truth_anomaly_flag", percentile=90):
    """
    Validate anomaly detection against ground truth.
    Uses max_residual thresholding at the given percentile.

    Prints confusion matrix and precision/recall/F1.
    """
    threshold = np.percentile(df[residual_col], percentile)
    y_true = df[truth_col].astype(int).values
    y_pred = (df[residual_col] >= threshold).astype(int).values

    cm = confusion_matrix(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("\n" + "=" * 60)
    print(f"VALIDATION  (threshold = {percentile}th percentile = {threshold:.4f})")
    print("=" * 60)
    print(f"Confusion matrix (rows=true, cols=pred):")
    print(f"  TN={cm[0,0]:6d}   FP={cm[0,1]:6d}")
    print(f"  FN={cm[1,0]:6d}   TP={cm[1,1]:6d}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  True anomalies:     {y_true.sum()}")
    print(f"  Predicted anomalies:{y_pred.sum()}")
    print("=" * 60)

    return {"precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}
