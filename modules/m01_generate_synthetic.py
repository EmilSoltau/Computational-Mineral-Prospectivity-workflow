"""
generate_synthetic.py
=====================
Generate a synthetic geochemical dataset with spatial structure,
domain-based background model, and injected anomalies (cluster, point, halo).
"""

import numpy as np
import pandas as pd
import h3
import os

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
N_SAMPLES = 10_000
LON_RANGE = (-45.0, -44.0)
LAT_RANGE = (60.0, 61.0)
H3_RES = 7

ELEMENT_COLS = [
    "Cu_ppm", "Ni_ppm", "Zn_ppm", "Co_ppm", "Pb_ppm",
    "Fe_pct", "Mn_ppm", "Au_ppb", "Mg_pct", "Mo_ppm",
]

# Realistic background means (log-scale)
BG_LOG_MEANS = np.array([
    3.0,   # Cu  ~20 ppm
    3.2,   # Ni  ~25 ppm
    3.9,   # Zn  ~50 ppm
    2.3,   # Co  ~10 ppm
    2.6,   # Pb  ~13 ppm
    0.7,   # Fe  ~2 %
    5.5,   # Mn  ~250 ppm
    1.6,   # Au  ~5 ppb
    0.3,   # Mg  ~1.3 %
    1.1,   # Mo  ~3 ppm
])

FACTOR_LOADINGS = np.array([
    # F1     F2     F3
    [1.80,  0.00,  0.00],  # Cu  — perfectly correlated mafic core
    [1.80,  0.00,  0.00],  # Ni  — perfectly correlated mafic core
    [0.10,  0.75,  0.05],  # Zn  — base-metal
    [1.80,  0.00,  0.00],  # Co  — perfectly correlated mafic core
    [0.05,  0.70,  0.10],  # Pb  — base-metal
    [1.60,  0.10,  0.00],  # Fe  — mafic
    [0.15,  0.55,  0.05],  # Mn  — base-metal
    [0.05,  0.05,  0.60],  # Au  — precious
    [1.60,  0.05,  0.00],  # Mg  — mafic
    [0.05,  0.10,  0.50],  # Mo  — precious / incompatible
])

# Domain offsets (4 domains x 10 elements), applied in log-space
# Amplified to further separate lithological populations along PC1
DOMAIN_OFFSETS = np.array([
    [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.6,  0.6,  0.0,  0.6, -0.1,  0.5,  0.0, -0.1,  0.5,  0.0],
    [-0.3, -0.3,  0.5, -0.3,  0.6, -0.2,  0.4,  0.1, -0.3,  0.2],
    [ 0.1,  0.1,  0.1,  0.1,  0.1,  0.0,  0.1,  0.4,  0.0,  0.5],
])

# Element-specific noise scale (heteroscedastic)
# Reduced noise for mafic elements to ensure tight vector bundling
NOISE_SCALE = np.array([0.10, 0.10, 0.25, 0.10, 0.25, 0.12, 0.20, 0.40, 0.12, 0.40])


# Anomaly specifications
CLUSTER_ANOMALIES = [
    {"center_lon": -44.7, "center_lat": 60.3, "radius": 0.08, "n_pts": 150,
     "signature": {"Cu_ppm": 1.2, "Ni_ppm": 1.5, "Co_ppm": 1.0, "Au_ppb": 0.8}},
    {"center_lon": -44.3, "center_lat": 60.7, "radius": 0.06, "n_pts": 100,
     "signature": {"Cu_ppm": 1.0, "Ni_ppm": 1.3, "Co_ppm": 0.8, "Au_ppb": 1.2}},
    {"center_lon": -44.5, "center_lat": 60.5, "radius": 0.10, "n_pts": 200,
     "signature": {"Cu_ppm": 0.9, "Ni_ppm": 1.1, "Zn_ppm": 0.7, "Co_ppm": 0.6}},
    {"center_lon": -44.8, "center_lat": 60.8, "radius": 0.05, "n_pts": 80,
     "signature": {"Ni_ppm": 1.8, "Cu_ppm": 1.4, "Co_ppm": 1.2, "Fe_pct": 0.4}},
]

N_POINT_ANOMALIES = 50

HALO_ANOMALIES = [
    {"center_lon": -44.6, "center_lat": 60.2, "max_radius": 0.12, "peak_add": 1.5,
     "elements": ["Ni_ppm", "Cu_ppm"]},
    {"center_lon": -44.2, "center_lat": 60.9, "max_radius": 0.10, "peak_add": 1.2,
     "elements": ["Au_ppb", "Mo_ppm"]},
]


def _assign_domains(lons, lats):
    """Assign lithology domain (0-3) based on spatial quadrants with noise."""
    mid_lon = np.mean(LON_RANGE)
    mid_lat = np.mean(LAT_RANGE)
    domains = np.zeros(len(lons), dtype=int)
    domains[(lons >= mid_lon) & (lats < mid_lat)] = 1
    domains[(lons < mid_lon) & (lats >= mid_lat)] = 2
    domains[(lons >= mid_lon) & (lats >= mid_lat)] = 3
    return domains


def _generate_background(rng, n, domains):
    """Generate background geochemistry from latent factor model."""
    factors = rng.normal(0, 1, size=(n, 3))
    log_conc = factors @ FACTOR_LOADINGS.T + BG_LOG_MEANS
    # Domain offsets
    for d in range(4):
        mask = domains == d
        log_conc[mask] += DOMAIN_OFFSETS[d]
    # Heteroscedastic noise
    noise = rng.normal(0, 1, size=(n, len(ELEMENT_COLS))) * NOISE_SCALE
    log_conc += noise
    return np.exp(log_conc)


def _inject_cluster_anomalies(rng, df, conc):
    """Inject spatial cluster anomalies."""
    anomaly_flags = np.zeros(len(df), dtype=int)
    anomaly_types = np.full(len(df), "", dtype=object)
    cluster_ids = np.full(len(df), -1, dtype=int)

    for cid, spec in enumerate(CLUSTER_ANOMALIES):
        dists = np.sqrt(
            (df["lon"].values - spec["center_lon"]) ** 2
            + (df["lat"].values - spec["center_lat"]) ** 2
        )
        candidates = np.where(dists < spec["radius"])[0]
        if len(candidates) > spec["n_pts"]:
            candidates = rng.choice(candidates, spec["n_pts"], replace=False)
        for elem, add_log in spec["signature"].items():
            col_idx = ELEMENT_COLS.index(elem)
            conc[candidates, col_idx] *= np.exp(add_log)
        anomaly_flags[candidates] = 1
        anomaly_types[candidates] = "cluster"
        cluster_ids[candidates] = cid

    return anomaly_flags, anomaly_types, cluster_ids


def _inject_point_anomalies(rng, conc, n_anomalies, anomaly_flags, anomaly_types, cluster_ids):
    """Inject random isolated point anomalies."""
    n = conc.shape[0]
    bg_indices = np.where(anomaly_flags == 0)[0]
    chosen = rng.choice(bg_indices, min(n_anomalies, len(bg_indices)), replace=False)
    for idx in chosen:
        # Spike 1-2 random elements
        n_elems = rng.choice([1, 2])
        spike_cols = rng.choice(len(ELEMENT_COLS), n_elems, replace=False)
        for col in spike_cols:
            conc[idx, col] *= np.exp(rng.uniform(1.5, 3.0))
        anomaly_flags[idx] = 1
        anomaly_types[idx] = "point"
        cluster_ids[idx] = -1
    return anomaly_flags, anomaly_types, cluster_ids


def _inject_halo_anomalies(rng, df, conc, anomaly_flags, anomaly_types, cluster_ids, next_cid):
    """Inject halo anomalies with radial decay."""
    for hid, spec in enumerate(HALO_ANOMALIES):
        dists = np.sqrt(
            (df["lon"].values - spec["center_lon"]) ** 2
            + (df["lat"].values - spec["center_lat"]) ** 2
        )
        mask = dists < spec["max_radius"]
        decay = 1.0 - (dists[mask] / spec["max_radius"])  # linear decay 1→0
        for elem in spec["elements"]:
            col_idx = ELEMENT_COLS.index(elem)
            conc[mask, col_idx] *= np.exp(spec["peak_add"] * decay)
        new_anom = mask & (anomaly_flags == 0)
        anomaly_flags[new_anom] = 1
        anomaly_types[new_anom] = "halo"
        cluster_ids[new_anom] = next_cid + hid
    return anomaly_flags, anomaly_types, cluster_ids


def _add_data_quality_issues(rng, conc, miss_frac=0.03, zero_frac=0.01):
    """Inject missing values and near-zero values."""
    n_total = conc.size
    # Missing values (set to NaN)
    n_miss = int(n_total * miss_frac)
    miss_idx = rng.choice(n_total, n_miss, replace=False)
    conc.ravel()[miss_idx] = np.nan
    # Near-zero values
    valid_mask = ~np.isnan(conc.ravel())
    valid_indices = np.where(valid_mask)[0]
    n_zero = int(len(valid_indices) * zero_frac)
    zero_idx = rng.choice(valid_indices, n_zero, replace=False)
    conc.ravel()[zero_idx] = rng.uniform(0, 1e-6, n_zero)
    return conc


def generate_dataset(seed=SEED, n_samples=N_SAMPLES, h3_res=H3_RES, output_dir="data"):
    """
    Generate full synthetic geochem dataset and save to CSV.

    Returns
    -------
    df : pd.DataFrame  — full dataset including truth labels
    """
    rng = np.random.default_rng(seed)

    # Spatial coordinates
    lons = rng.uniform(*LON_RANGE, n_samples)
    lats = rng.uniform(*LAT_RANGE, n_samples)
    domains = _assign_domains(lons, lats)

    df = pd.DataFrame({
        "sample_id": np.arange(n_samples),
        "lat": lats,
        "lon": lons,
        "domain": domains,
    })

    # Background concentrations
    conc = _generate_background(rng, n_samples, domains)

    # Inject anomalies
    aflags, atypes, cids = _inject_cluster_anomalies(rng, df, conc)
    aflags, atypes, cids = _inject_point_anomalies(rng, conc, N_POINT_ANOMALIES, aflags, atypes, cids)
    next_cid = len(CLUSTER_ANOMALIES)
    aflags, atypes, cids = _inject_halo_anomalies(rng, df, conc, aflags, atypes, cids, next_cid)

    # Data quality issues
    conc = _add_data_quality_issues(rng, conc)

    # Assemble dataframe
    for i, col in enumerate(ELEMENT_COLS):
        df[col] = conc[:, i]

    df["truth_anomaly_flag"] = aflags
    df["truth_anomaly_type"] = atypes
    df["truth_cluster_id"] = cids

    # H3 indexing
    df["h3_cell"] = [h3.latlng_to_cell(lat, lon, h3_res) for lat, lon in zip(df["lat"], df["lon"])]
    df["h3_res"] = h3_res

    # Save
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "synthetic_geochem_points.csv"), index=False)

    truth_df = df[["sample_id", "truth_anomaly_flag", "truth_anomaly_type", "truth_cluster_id"]]
    truth_df.to_csv(os.path.join(output_dir, "synthetic_geochem_truth.csv"), index=False)

    print(f"Generated {len(df)} samples with {aflags.sum()} anomalies")
    print(f"  Cluster: {(atypes == 'cluster').sum()}")
    print(f"  Point:   {(atypes == 'point').sum()}")
    print(f"  Halo:    {(atypes == 'halo').sum()}")
    print(f"Saved to {output_dir}/")

    return df


if __name__ == "__main__":
    generate_dataset()
