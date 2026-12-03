# MalariaScope — Hierarchical Clustering of Malaria Surveillance & Entomological Data

A Streamlit machine learning application for discovering **malaria transmission-pattern regions** from epidemiological surveillance and entomological vector datasets using agglomerative hierarchical clustering.

## Features

1. **Data** — Upload `.csv` or `.xlsx`/`.xls` files, or click **Use sample data** to generate a realistic ~100-district synthetic dataset with surveillance, entomological, and environmental indicators (`district`, `latitude`, `longitude`, `confirmed_cases`, `incidence_per_1000`, `test_positivity_rate`, `anopheles_density`, `biting_rate`, `sporozoite_rate`, `EIR`, `larval_habitat_count`, `insecticide_resistance_pct`, `rainfall_mm`, `temperature_c`, `humidity_pct`).
2. **Preprocessing** — Impute missing values (`median`, `mean`, `knn`), detect and optionally cap 1.5×IQR outliers, derive an `entomological_risk_index`, apply `StandardScaler` / `MinMaxScaler` / `RobustScaler`, and optionally reduce dimensions with PCA (with variance-explained chart).
3. **EDA** — Interactive Plotly histograms, correlation heatmap with automated top-correlation insights, two-variable scatter plots, and box plots.
4. **Clustering** — SciPy agglomerative hierarchical clustering (`ward`, `complete`, `average`, `single`) with `euclidean`, `manhattan`, or `cosine` distance, an interactive Plotly dendrogram with a slider cut-off line, and a 2D PCA cluster scatter plot.
5. **Validation** — Evaluates Silhouette score, Davies-Bouldin index, Calinski-Harabasz index across $k = 2$ to $10$, recommends optimal $k$, and benchmarks all linkage methods with Cophenetic correlation.
6. **Region Profiles** — Standardized feature heatmap, cluster radar chart, rule-based transmission-pattern labels, and expandable district lists per cluster.
7. **Map** — Interactive Folium map colored by cluster with district popups, legend, and cluster filter.
8. **Export** — Download clustered dataset (`.csv`), region profiles (`.csv`), dendrogram & diagnostic charts (`.png`), run config (`.json`), and a self-contained summary report (`.html`).

## Project Structure

```text
├── app.py                      # Main Streamlit entry point & sidebar navigation
├── requirements.txt            # Python dependencies
├── .streamlit/
│   └── config.toml             # Custom cream & obsidian theme configuration
├── assets/
│   └── styles.css              # Bento UI styling
├── data/
│   ├── raw/                    # Raw input datasets
│   └── processed/              # Processed & clustered outputs
├── src/
│   ├── config.py               # Constants, feature groups & palette tokens
│   ├── data_loader.py          # CSV/Excel ingestion, schema check & sample generator
│   ├── preprocessing.py        # Imputation, IQR capping, ERI, scaling & PCA
│   ├── clustering.py           # SciPy linkage, cophenetic r & AgglomerativeClustering
│   ├── validation.py           # Silhouette, Calinski-Harabasz, Davies-Bouldin sweeps
│   ├── profiling.py            # Cluster centroids & transmission-pattern archetypes
│   ├── reporting.py            # Self-contained HTML summary report generator
│   ├── visualizations.py       # Plotly, Matplotlib/Seaborn & Folium builders
│   └── ui_components.py        # Top pill shell, KPI counters & workflow checklist
├── views/
│   ├── data_page.py            # Data
│   ├── preprocessing_page.py   # Preprocessing
│   ├── eda_page.py             # EDA
│   ├── clustering_page.py      # Clustering
│   ├── validation_page.py      # Validation
│   ├── region_profiles_page.py # Region Profiles
│   ├── map_page.py             # Map
│   └── export_page.py          # Export
└── tests/
    └── test_pipeline.py        # End-to-end ML pipeline smoke test
```

## Local Setup

1. **Clone or open the project folder**:
   ```powershell
   cd "C:\Users\Shash\Documents\New folder (2)"
   ```
2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `source .venv/bin/activate`)*
3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
4. **Launch the Streamlit app**:
   ```powershell
   streamlit run app.py
   ```

## Deploying to Streamlit Community Cloud

1. **Push this project to a GitHub repository** (ensure `app.py`, `requirements.txt`, `.streamlit/config.toml`, `assets/`, `src/`, and `views/` are committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account.
3. Click **New app** and select:
   - **Repository**: `<your-username>/<your-repo>`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. *(Optional)* Under **Advanced settings**, choose Python `3.11` or `3.12`.
5. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and launch the live app automatically.
