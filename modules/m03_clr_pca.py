"""
clr_pca.py

Centered log-ratio (CLR) transform and PCA analysis with diagnostic plots
and spatial maps (point + H3 hex).
"""

import numpy as np
import pandas as pd
from scipy.stats import gmean
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import h3
import os

ELEMENT_COLS = [
    "Cu_ppm", "Ni_ppm", "Zn_ppm", "Co_ppm", "Pb_ppm",
    "Fe_pct", "Mn_ppm", "Au_ppb", "Mg_pct", "Mo_ppm",
]


def clr_transform(df, element_cols=None):
    """
    Centered log-ratio transform.
    All values must be > 0 (call preprocess.clean_data first).

    Returns
    -------
    clr_df : pd.DataFrame with CLR-transformed columns
    """
    if element_cols is None:
        element_cols = ELEMENT_COLS

    data = df[element_cols].values.astype(float)
    gm = gmean(data, axis=1)
    clr = np.log(data / gm[:, None])

    clr_df = pd.DataFrame(clr, columns=[f"clr_{c}" for c in element_cols], index=df.index)

    # Sanity check
    n_nan = clr_df.isna().sum().sum()
    n_inf = np.isinf(clr_df.values).sum()
    if n_nan > 0 or n_inf > 0:
        print(f"WARNING: CLR contains {n_nan} NaNs, {n_inf} Infs — check input data")
    else:
        print("CLR transform OK — no NaN/Inf")

    return clr_df


def run_pca(clr_df, n_components=3):
    """
    Fit PCA on CLR data.

    Returns
    -------
    pca_df : pd.DataFrame with PC1..PCn
    pca    : fitted PCA object
    """
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(clr_df.values)
    pc_cols = [f"PC{i+1}" for i in range(n_components)]
    pca_df = pd.DataFrame(scores, columns=pc_cols, index=clr_df.index)

    print(f"PCA explained variance: {pca.explained_variance_ratio_}")
    print(f"Total explained:        {pca.explained_variance_ratio_.sum():.3f}")
    return pca_df, pca


def plot_pca_diagnostics(pca, clr_df, pca_df, element_cols=None, fig_dir="figures"):
    """Save PCA diagnostic plots: variance explained, scatter, loadings."""
    if element_cols is None:
        element_cols = ELEMENT_COLS
    os.makedirs(fig_dir, exist_ok=True)

    n_comp = pca.n_components_
    clr_cols = clr_df.columns.tolist()

    # --- Variance explained ---
    fig, ax = plt.subplots(figsize=(7, 4))
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    ax.bar(range(1, n_comp + 1), pca.explained_variance_ratio_,
           color="#42A5F5", edgecolor="white", label="Individual")
    ax.plot(range(1, n_comp + 1), cumvar, "o-", color="#E53935", label="Cumulative")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance Explained")
    ax.set_title("PCA — Variance Explained")
    ax.legend()
    ax.set_xticks(range(1, n_comp + 1))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pca_variance_explained.png"), dpi=150)
    plt.close(fig)

    # --- PC1 vs PC2 scatter ---
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(pca_df["PC1"], pca_df["PC2"], c=pca_df["PC1"],
                    cmap="RdYlBu_r", s=4, alpha=0.5)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA — PC1 vs PC2")
    fig.colorbar(sc, ax=ax, label="PC1")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pca_scatter_pc1_pc2.png"), dpi=150)
    plt.close(fig)

    # --- Loadings ---
    loadings = pd.DataFrame(
        pca.components_.T,
        index=clr_cols,
        columns=[f"PC{i+1}" for i in range(n_comp)],
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(clr_cols))
    width = 0.25
    colors = ["#1976D2", "#388E3C", "#F57C00"]
    for i in range(n_comp):
        ax.bar(x + i * width, loadings[f"PC{i+1}"], width,
               label=f"PC{i+1}", color=colors[i % len(colors)], edgecolor="white")
    ax.set_xticks(x + width)
    ax.set_xticklabels([c.replace("clr_", "") for c in clr_cols], rotation=45, ha="right")
    ax.set_ylabel("Loading")
    ax.set_title("PCA Loadings")
    ax.legend()
    ax.axhline(0, color="grey", lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "pca_loadings.png"), dpi=150)
    plt.close(fig)

    print(f"Saved PCA diagnostics to {fig_dir}/")
    return loadings


def _h3_polygons(h3_cells, values, ax, cmap="RdYlBu_r", label="value"):
    """Draw H3 hex polygons colored by values."""
    patches = []
    vals = []
    for cell, val in zip(h3_cells, values):
        boundary = h3.cell_to_boundary(cell)
        # boundary is list of (lat, lng) tuples; flip to (lng, lat) for plotting
        poly_coords = [(lng, lat) for lat, lng in boundary]
        patches.append(MplPolygon(poly_coords, closed=True))
        vals.append(val)
    pc = PatchCollection(patches, cmap=cmap, edgecolor="grey", linewidth=0.3, alpha=0.85)
    pc.set_array(np.array(vals))
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return pc


def plot_pca_maps(df, pca_df, h3_agg=None, fig_dir="figures"):
    """
    Spatial maps of PC1:
      - Point scatter colored by PC1
      - H3 hex map of mean PC1
    """
    os.makedirs(fig_dir, exist_ok=True)

    # Point map
    fig, ax = plt.subplots(figsize=(8, 7))
    sc = ax.scatter(df["lon"], df["lat"], c=pca_df["PC1"], cmap="RdYlBu_r", s=3, alpha=0.5)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("PC1 — Point Map")
    fig.colorbar(sc, ax=ax, label="PC1")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "map_pc1_points.png"), dpi=150)
    plt.close(fig)

    # H3 hex map
    if h3_agg is not None and "PC1_mean" in h3_agg.columns:
        fig, ax = plt.subplots(figsize=(8, 7))
        pc = _h3_polygons(h3_agg["h3_cell"], h3_agg["PC1_mean"], ax, cmap="RdYlBu_r")
        fig.colorbar(pc, ax=ax, label="PC1 mean")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("PC1 Mean — H3 Hex Map")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "map_pc1_h3.png"), dpi=150)
        plt.close(fig)

    print(f"Saved PCA maps to {fig_dir}/")
