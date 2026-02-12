# Geochemical Anomaly Detection Workflow

A complete Mineral Prospectivity Mapping (MPM) workflow for detecting geochemical anomalies using multivariate statistics and spatial clustering. 

This project simulates multi-element exploration data (Cu, Ni, Au, etc.) with realistic lithological patterns, applies Centered Log-Ratio (CLR) transformation and Principal Component Analysis (PCA) to isolate background geology, and uses DBSCAN clustering on regression residuals to identify significant anomalies. Results are visualized on high-resolution H3 hexagonal grids.

## Features

- **Synthetic Data Generation**: Creates realistic geochemical datasets with multi-element correlations (e.g., strong mafic Ni-Cu-Co-Fe-Mg association).
- **Compositional Data Analysis**: Uses CLR transform to handle closure effects in geochemical data.
- **Dimensionality Reduction**: PCA with biplots to interpret lithological drivers and element associations.
- **Anomaly Detection**: Regression residuals to remove the "background" geological signal, followed by DBSCAN clustering to find spatially coherent anomalies.
- **High-Res Visualization**: Hexagonal binning (H3 Level 8) and vector maps to display results clearly over OpenStreetMap basemaps.

## Installation

1.  Clone the repository.
2.  Create a Python virtual environment (recommended).
3.  Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main Jupyter Notebook to execute the entire workflow:

```bash
jupyter notebook 01_geochem_anomaly_workflow.ipynb
```

The notebook will:
1.  Generate synthetic data in `data/`.
2.  Perform analysis (CLR, PCA, Regression, DBSCAN).
3.  Save plots and maps in `figures/`.

## Project Structure

- **`01_geochem_anomaly_workflow.ipynb`**: Main driver notebook.
- **`modules/`**: Python modules for each step:
    - `m01_generate_synthetic.py`: Synthetic data generation.
    - `m02_preprocess.py`: Data cleaning and sanity checks.
    - `m03_clr_pca.py`: CLR transform and PCA.
    - `m04_export.py`: H3 aggregation and data export.
    - `m05_regression_residuals.py`: Residual computation.
    - `m06_dbscan_cluster.py`: DBSCAN clustering.
- **`data/`**: Generated CSV data.
- **`figures/`**: Output maps and plots.
