"""Data ingestion (CSV/Excel), validation, and synthetic malaria surveillance generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ALL_NUMERIC_FEATURES, GEO_COLUMNS, ID_COLUMNS


REGIMES = [
    {
        "name": "Hyperendemic Perennial (Humid Lowlands)",
        "prefix": "Lowland",
        "lat_center": 4.8,
        "lon_center": 11.2,
        "cases": (4200, 950),
        "incidence": (185.0, 42.0),
        "tpr": (46.0, 8.0),
        "anoph": (28.0, 6.5),
        "biting": (18.5, 4.2),
        "sporo": (3.8, 0.8),
        "eir": (68.0, 16.0),
        "larval": (48, 12),
        "resist": (58.0, 11.0),
        "rain": (2150.0, 260.0),
        "temp": (27.4, 1.1),
        "hum": (82.0, 5.0),
    },
    {
        "name": "Seasonal Epidemic (Savanna Belt)",
        "prefix": "Savanna",
        "lat_center": 9.4,
        "lon_center": 13.8,
        "cases": (2100, 520),
        "incidence": (96.0, 26.0),
        "tpr": (31.0, 7.0),
        "anoph": (16.5, 4.2),
        "biting": (11.0, 3.0),
        "sporo": (2.2, 0.6),
        "eir": (26.0, 8.0),
        "larval": (26, 8),
        "resist": (44.0, 10.0),
        "rain": (1050.0, 180.0),
        "temp": (29.2, 1.3),
        "hum": (61.0, 7.0),
    },
    {
        "name": "Highland Fringe (Low-Moderate)",
        "prefix": "Highland",
        "lat_center": 6.6,
        "lon_center": 15.6,
        "cases": (480, 180),
        "incidence": (22.0, 9.0),
        "tpr": (11.0, 4.0),
        "anoph": (4.2, 1.7),
        "biting": (2.8, 1.1),
        "sporo": (0.85, 0.35),
        "eir": (3.4, 1.5),
        "larval": (9, 4),
        "resist": (25.0, 8.0),
        "rain": (1420.0, 200.0),
        "temp": (20.3, 1.4),
        "hum": (73.0, 6.0),
    },
    {
        "name": "Urban & Peri-Urban Resistance Hotspot",
        "prefix": "Metro",
        "lat_center": 5.9,
        "lon_center": 10.1,
        "cases": (1650, 420),
        "incidence": (64.0, 19.0),
        "tpr": (24.0, 6.0),
        "anoph": (12.0, 3.4),
        "biting": (8.5, 2.5),
        "sporo": (1.9, 0.5),
        "eir": (18.5, 5.8),
        "larval": (34, 9),
        "resist": (82.0, 7.5),
        "rain": (1620.0, 190.0),
        "temp": (25.8, 1.0),
        "hum": (76.0, 5.5),
    },
]


def generate_synthetic_malaria_dataset(
    n_sites: int = 100,
    seed: int = 42,
    missing_rate: float = 0.02,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset of ~100 districts with surveillance & entomology indicators."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    per_regime = np.array_split(np.arange(n_sites), len(REGIMES))

    counter = 1
    for regime, indices in zip(REGIMES, per_regime):
        for _ in indices:
            lat = regime["lat_center"] + rng.normal(0, 0.65)
            lon = regime["lon_center"] + rng.normal(0, 0.75)

            rows.append(
                {
                    "district": f"{regime['prefix']} District {counter:03d}",
                    "latitude": round(float(lat), 4),
                    "longitude": round(float(lon), 4),
                    "confirmed_cases": int(np.clip(rng.normal(*regime["cases"]), 25, 12000)),
                    "incidence_per_1000": round(float(np.clip(rng.normal(*regime["incidence"]), 1.5, 450.0)), 2),
                    "test_positivity_rate": round(float(np.clip(rng.normal(*regime["tpr"]), 1.0, 85.0)), 2),
                    "anopheles_density": round(float(np.clip(rng.normal(*regime["anoph"]), 0.3, 65.0)), 2),
                    "biting_rate": round(float(np.clip(rng.normal(*regime["biting"]), 0.2, 45.0)), 2),
                    "sporozoite_rate": round(float(np.clip(rng.normal(*regime["sporo"]), 0.05, 10.0)), 2),
                    "EIR": round(float(np.clip(rng.normal(*regime["eir"]), 0.1, 160.0)), 2),
                    "larval_habitat_count": int(np.clip(rng.normal(*regime["larval"]), 1, 120)),
                    "insecticide_resistance_pct": round(float(np.clip(rng.normal(*regime["resist"]), 2.0, 99.0)), 1),
                    "rainfall_mm": round(float(np.clip(rng.normal(*regime["rain"]), 250.0, 3400.0)), 1),
                    "temperature_c": round(float(np.clip(rng.normal(*regime["temp"]), 14.0, 35.0)), 2),
                    "humidity_pct": round(float(np.clip(rng.normal(*regime["hum"]), 25.0, 98.0)), 1),
                }
            )
            counter += 1

    df = pd.DataFrame(rows)

    if missing_rate > 0:
        for col in ALL_NUMERIC_FEATURES:
            mask = rng.random(len(df)) < missing_rate
            df.loc[mask, col] = np.nan

    return df


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read a user-uploaded CSV or Excel file into a DataFrame."""
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file)


def inspect_dataset_schema(df: pd.DataFrame) -> dict:
    """Summarize columns, missingness, numeric candidates, and spatial readiness."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    missing_counts = df.isna().sum()
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "numeric_cols": numeric_cols,
        "categorical_cols": [c for c in df.columns if c not in numeric_cols],
        "has_coordinates": "latitude" in df.columns and "longitude" in df.columns,
        "missing_total": int(missing_counts.sum()),
        "missing_by_col": missing_counts[missing_counts > 0].to_dict(),
        "has_standard_ids": all(c in df.columns for c in ID_COLUMNS),
        "has_standard_geo": all(c in df.columns for c in GEO_COLUMNS),
    }
