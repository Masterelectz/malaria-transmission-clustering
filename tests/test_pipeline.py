"""Smoke tests for the malaria surveillance & entomological clustering pipeline."""

from __future__ import annotations

from src.config import ALL_NUMERIC_FEATURES
from src.clustering import fit_hierarchical_clustering
from src.data_loader import generate_synthetic_malaria_dataset
from src.preprocessing import run_preprocessing
from src.profiling import build_cluster_profiles
from src.validation import benchmark_linkage_methods, evaluate_k_range


def test_end_to_end_pipeline() -> None:
    df = generate_synthetic_malaria_dataset(n_sites=80, seed=7, missing_rate=0.03)
    assert len(df) == 80

    prep = run_preprocessing(df, ALL_NUMERIC_FEATURES, imputation_method="median", scaler_method="standard")
    assert prep.processed_df.isna().sum().sum() == 0

    clust = fit_hierarchical_clustering(prep.processed_df, n_clusters=4, linkage_method="ward")
    assert len(clust.labels) == 80
    assert clust.cophenetic_r > 0.5

    eval_df = evaluate_k_range(prep.processed_df, k_min=2, k_max=5)
    assert len(eval_df) == 4

    bench_df = benchmark_linkage_methods(prep.processed_df, n_clusters=4)
    assert len(bench_df) == 4

    mean_profile, z_profile = build_cluster_profiles(df, clust.labels, ALL_NUMERIC_FEATURES)
    assert len(mean_profile) == 4
    assert z_profile.shape == (4, len(ALL_NUMERIC_FEATURES))
