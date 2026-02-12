"""
preprocess.py

Data cleaning, sanity checks, and histogram plotting for geochemical data.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


ELEMENT_COLS = [
    "Cu_ppm", "Ni_ppm", "Zn_ppm", "Co_ppm", "Pb_ppm",
    "Fe_pct", "Mn_ppm", "Au_ppb", "Mg_pct", "Mo_ppm",
]

COORD_COLS = ["sample_id", "lat", "lon", "h3_cell", "h3_res", "domain"]
EPS = 1e-9


def run_sanity_checks(df, element_cols=None):
    """Print sanity-check diagnostics for the raw dataset."""
    if element_cols is None:
        element_cols = ELEMENT_COLS

    print("=" * 60)
    print("SANITY CHECKS")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nDtypes:\n{df.dtypes}")
    print(f"\nMissing values per column:\n{df.isnull().sum()}")
    print(f"\nElement statistics:")
    for col in element_cols:
        if col in df.columns:
            s = df[col]
            n_zero = (s <= 0).sum()
            print(f"  {col:12s}  min={s.min():12.4f}  max={s.max():12.2f}  "
                  f"NaN={s.isna().sum():5d}  zeros/neg={n_zero:5d}")
    print("=" * 60)


def clean_data(df, element_cols=None, eps=EPS):
    """
    Clean the geochemical data:
      - Replace inf/-inf with NaN
      - Fill NaN with column mean
      - Replace values <= 0 with eps

    Returns a copy.
    """
    if element_cols is None:
        element_cols = ELEMENT_COLS

    df_clean = df.copy()

    for col in element_cols:
        if col not in df_clean.columns:
            continue
        # Replace inf
        df_clean[col] = df_clean[col].replace([np.inf, -np.inf], np.nan)
        # Fill NaN with column mean
        col_mean = df_clean[col].mean()
        df_clean[col] = df_clean[col].fillna(col_mean)
        # Replace zeros/negatives with eps
        df_clean.loc[df_clean[col] <= 0, col] = eps

    return df_clean


def plot_histograms(df, element_cols=None, outpath="figures/hist_raw_elements.png"):
    """Save a grid of histograms for raw element distributions."""
    if element_cols is None:
        element_cols = ELEMENT_COLS

    cols = [c for c in element_cols if c in df.columns]
    n = len(cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=60, color="#2196F3", edgecolor="white", alpha=0.85)
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Raw Element Distributions", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved histogram: {outpath}")


if __name__ == "__main__":
    df = pd.read_csv("data/synthetic_geochem_points.csv")
    run_sanity_checks(df)
    df_clean = clean_data(df)
    plot_histograms(df, outpath="figures/hist_raw_elements.png")
