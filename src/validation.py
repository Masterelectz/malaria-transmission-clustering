"""Cluster validation metrics across k values and linkage methods."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from src.clustering import LINKAGE_METHODS


def evaluate_k_range(
    features: pd.DataFrame | np.ndarray,
    linkage_method: str = "ward",
    metric: str = "euclidean",
    k_min: int = 2,
    k_max: int = 8,
) -> pd.DataFrame:
    """Compute Silhouette, Calinski-Harabasz, and Davies-Bouldin across a range of k."""
    X = np.asarray(features, dtype=float)
    effective_metric = "euclidean" if linkage_method == "ward" else metric
    Z = linkage(pdist(X, metric=effective_metric), method=linkage_method)

    rows = []
    max_feasible_k = min(k_max, len(X) - 1)
    for k in range(k_min, max_feasible_k + 1):
        labels = fcluster(Z, t=k, criterion="maxclust")
        if len(np.unique(labels)) < 2:
            continue
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(X, labels, metric=effective_metric)),
                "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
                "davies_bouldin": float(davies_bouldin_score(X, labels)),
            }
        )
    return pd.DataFrame(rows)


def benchmark_linkage_methods(
    features: pd.DataFrame | np.ndarray,
    n_clusters: int = 4,
    metric: str = "euclidean",
) -> pd.DataFrame:
    """Compare cophenetic correlation and clustering quality across linkage methods."""
    X = np.asarray(features, dtype=float)
    rows = []
    for method in LINKAGE_METHODS:
        effective_metric = "euclidean" if method == "ward" else metric
        dist_vec = pdist(X, metric=effective_metric)
        Z = linkage(dist_vec, method=method)
        coph_r, _ = cophenet(Z, dist_vec)
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")
        sil = (
            float(silhouette_score(X, labels, metric=effective_metric))
            if len(np.unique(labels)) > 1
            else np.nan
        )
        ch = float(calinski_harabasz_score(X, labels)) if len(np.unique(labels)) > 1 else np.nan
        db = float(davies_bouldin_score(X, labels)) if len(np.unique(labels)) > 1 else np.nan
        rows.append(
            {
                "linkage_method": method,
                "metric": effective_metric,
                "cophenetic_r": round(float(coph_r), 4),
                "silhouette": round(sil, 4) if not np.isnan(sil) else np.nan,
                "calinski_harabasz": round(ch, 2) if not np.isnan(ch) else np.nan,
                "davies_bouldin": round(db, 4) if not np.isnan(db) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compute_sample_silhouettes(
    features: pd.DataFrame | np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """Return per-sample silhouette coefficients."""
    X = np.asarray(features, dtype=float)
    return silhouette_samples(X, labels, metric=metric)
