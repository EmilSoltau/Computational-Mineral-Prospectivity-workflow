"""
regression_residuals.py

Linear regression of element concentrations against PCA scores,
residual computation, and spatial residual maps.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import h3
import os


def fit_residuals(df_clean, pca_df, targets=None):
    """
    For each target element, fit LinearRegression(X=PC scores, y=target)
    and compute predicted + residual columns.

    Modifies df_clean in-place.

    Returns
    -------
    residual_cols : list of residual column names added
    """
    if targets is None:
        targets = ["Ni_ppm"]

    pc_cols = [c for c in pca_df.columns if c.startswith("PC")]
    X = pca_df[pc_cols].values
    residual_cols = []

    for target in targets:
        y = df_clean[target].values
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
        residual = y - y_pred

        pred_col = f"pred_{target}"
        resid_col = f"residual_{target}"
        df_clean[pred_col] = y_pred
        df_clean[resid_col] = residual
        residual_cols.append(resid_col)

        r2 = model.score(X, y)
        print(f"  {target}: R²={r2:.4f}  residual mean={residual.mean():.4f}  "
              f"std={residual.std():.4f}")

    return residual_cols


def compute_max_residual(df_clean, residual_cols):
    """Compute max |residual| across multiple targets per sample."""
    abs_resid = df_clean[residual_cols].abs()
    df_clean["max_residual"] = abs_resid.max(axis=1)
    print(f"  max_residual range: {df_clean['max_residual'].min():.4f} — "
          f"{df_clean['max_residual'].max():.4f}")


def _h3_polygons(h3_cells, values, ax, cmap="RdYlBu_r"):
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


def plot_residual_maps(df, h3_agg, targets=None, fig_dir="figures"):
    """
    Produce point and H3 maps of residuals for each target.
    Currently generates maps for the first target (Ni_ppm by default).
    """
    if targets is None:
        targets = ["Ni_ppm"]
    os.makedirs(fig_dir, exist_ok=True)

    for target in targets:
        resid_col = f"residual_{target}"
        if resid_col not in df.columns:
            continue

        # --- Point map ---
        fig, ax = plt.subplots(figsize=(8, 7))
        vmax = df[resid_col].abs().quantile(0.98)
        sc = ax.scatter(df["lon"], df["lat"], c=df[resid_col],
                        cmap="RdBu_r", s=3, alpha=0.5, vmin=-vmax, vmax=vmax)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Residual {target} — Point Map")
        fig.colorbar(sc, ax=ax, label=f"Residual {target}")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"map_residual_{target.split('_')[0]}_points.png"), dpi=150)
        plt.close(fig)

        # --- H3 hex map ---
        resid_mean_col = f"residual_{target}_mean"
        if h3_agg is not None and resid_mean_col in h3_agg.columns:
            fig, ax = plt.subplots(figsize=(8, 7))
            vmax_h3 = h3_agg[resid_mean_col].abs().quantile(0.98)
            pc = _h3_polygons(h3_agg["h3_cell"], h3_agg[resid_mean_col], ax, cmap="RdBu_r")
            pc.set_clim(-vmax_h3, vmax_h3)
            fig.colorbar(pc, ax=ax, label=f"Mean residual {target}")
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            ax.set_title(f"Residual {target} Mean — H3 Hex Map")
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, f"map_residual_{target.split('_')[0]}_h3.png"), dpi=150)
            plt.close(fig)

    print(f"Saved residual maps to {fig_dir}/")
