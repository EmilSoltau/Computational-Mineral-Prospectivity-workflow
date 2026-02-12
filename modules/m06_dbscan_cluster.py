"""
dbscan_cluster.py

DBSCAN clustering on scaled residuals, cluster summary & ranking,
and spatial cluster maps (point + H3 hex).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import h3
import os


def run_dbscan(df_clean, residual_cols, eps=1.2, min_samples=20):
    """
    Scale residual features and run DBSCAN.
    Adds 'cluster_label' column to df_clean in-place.

    Returns
    -------
    labels : np.ndarray
    """
    Z = StandardScaler().fit_transform(df_clean[residual_cols].values)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
    df_clean["cluster_label"] = labels

    unique, counts = np.unique(labels, return_counts=True)
    print("DBSCAN results:")
    for lbl, cnt in zip(unique, counts):
        tag = "noise" if lbl == -1 else f"cluster {lbl}"
        print(f"  {tag}: {cnt} samples")

    return labels


def cluster_summary(df, residual_cols):
    """Compute and print per-cluster summary statistics, ranked by max anomaly."""
    clusters = df[df["cluster_label"] != -1].copy()
    if clusters.empty:
        print("No clusters found (all noise).")
        return None

    summary = clusters.groupby("cluster_label").agg(
        n_samples=("cluster_label", "size"),
        max_residual_max=("max_residual", "max"),
        max_residual_mean=("max_residual", "mean"),
        **{f"{rc}_mean": (rc, "mean") for rc in residual_cols},
    ).reset_index()

    summary = summary.sort_values("max_residual_max", ascending=False)
    print("\n" + "=" * 60)
    print("CLUSTER SUMMARY (ranked by max anomaly)")
    print("=" * 60)
    print(summary.to_string(index=False))
    print("=" * 60)
    return summary


def _h3_polygons(h3_cells, values, ax, cmap="tab10"):
    """Draw H3 hex polygons colored by values."""
    patches = []
    vals = []
    for cell, val in zip(h3_cells, values):
        boundary = h3.cell_to_boundary(cell)
        poly_coords = [(lng, lat) for lat, lng in boundary]
        patches.append(MplPolygon(poly_coords, closed=True))
        vals.append(val)
    pc = PatchCollection(patches, cmap=cmap, edgecolor="grey", linewidth=0.3, alpha=0.85)
    pc.set_array(np.array(vals))
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return pc


def plot_dbscan_maps(df, h3_agg, fig_dir="figures"):
    """
    Produce:
      - Point map of DBSCAN cluster labels
      - H3 hex map of cluster_mode / outlier_frac
      - H3 hex map of max_residual_cell
    """
    os.makedirs(fig_dir, exist_ok=True)

    # --- Point map: cluster labels ---
    fig, ax = plt.subplots(figsize=(8, 7))
    noise = df["cluster_label"] == -1
    clustered = ~noise

    # Background noise in grey
    ax.scatter(df.loc[noise, "lon"], df.loc[noise, "lat"],
               c="lightgrey", s=2, alpha=0.3, label="Noise (-1)")
    if clustered.any():
        sc = ax.scatter(df.loc[clustered, "lon"], df.loc[clustered, "lat"],
                        c=df.loc[clustered, "cluster_label"],
                        cmap="tab10", s=6, alpha=0.7)
        fig.colorbar(sc, ax=ax, label="Cluster label")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("DBSCAN Clusters — Point Map")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "map_dbscan_clusters_points.png"), dpi=150)
    plt.close(fig)

    # H3 hex map: cluster mode
    if h3_agg is not None and "cluster_mode" in h3_agg.columns:
        fig, ax = plt.subplots(figsize=(8, 7))
        pc = _h3_polygons(h3_agg["h3_cell"], h3_agg["cluster_mode"], ax, cmap="tab10")
        fig.colorbar(pc, ax=ax, label="Cluster mode")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("DBSCAN Cluster Mode — H3 Hex Map")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "map_dbscan_clusters_h3.png"), dpi=150)
        plt.close(fig)

    # H3 hex map: max residual
    if h3_agg is not None and "max_residual_cell" in h3_agg.columns:
        fig, ax = plt.subplots(figsize=(8, 7))
        pc = _h3_polygons(h3_agg["h3_cell"], h3_agg["max_residual_cell"], ax, cmap="YlOrRd")
        fig.colorbar(pc, ax=ax, label="Max residual")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Max Residual — H3 Hex Map")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "map_max_residual_h3.png"), dpi=150)
        plt.close(fig)

    print(f"Saved DBSCAN maps to {fig_dir}/")
