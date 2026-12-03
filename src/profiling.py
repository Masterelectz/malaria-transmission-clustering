"""Cluster profiling and epidemiological transmission-pattern classification."""

from __future__ import annotations

import pandas as pd


def assign_transmission_archetype(row: pd.Series) -> str:
    """Assign an interpretable malaria transmission pattern label using rule-based logic on cluster means."""
    incidence = row.get("incidence_per_1000", 0.0)
    eir = row.get("EIR", 0.0)
    anoph = row.get("anopheles_density", 0.0)
    resist = row.get("insecticide_resistance_pct", 0.0)
    rain = row.get("rainfall_mm", 0.0)

    if incidence >= 130 or eir >= 45 or anoph >= 22:
        return "High-transmission / high vector density"
    if resist >= 70:
        return "High-resistance / peri-urban hotspot"
    if incidence >= 50 and rain < 1350:
        return "Moderate seasonal"
    if incidence < 40 and eir < 10:
        return "Low-transmission"
    return "Moderate perennial"


def build_cluster_profiles(
    raw_df: pd.DataFrame,
    labels: pd.Series | list[int],
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute cluster-level means/medians, site counts, and standardized z-score signatures."""
    tagged = raw_df.copy()
    tagged["cluster_id"] = labels

    mean_profile = tagged.groupby("cluster_id")[feature_cols].mean().round(2)
    counts = tagged.groupby("cluster_id").size().rename("site_count")
    mean_profile.insert(0, "site_count", counts)

    # Assign descriptive archetype labels when key indicators exist
    mean_profile["transmission_archetype"] = mean_profile.apply(
        assign_transmission_archetype, axis=1
    )

    # Z-score signature relative to overall dataset mean/std
    global_mean = raw_df[feature_cols].mean()
    global_std = raw_df[feature_cols].std().replace(0, 1)
    z_profile = ((tagged.groupby("cluster_id")[feature_cols].mean() - global_mean) / global_std).round(2)

    return mean_profile, z_profile
