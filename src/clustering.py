"""Hierarchical clustering engine using SciPy linkage and scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering


LINKAGE_METHODS = ["ward", "complete", "average", "single"]
DISTANCE_METRICS = ["euclidean", "manhattan", "cosine"]


def _scipy_metric_name(metric: str) -> str:
    return "cityblock" if metric == "manhattan" else metric


@dataclass
class ClusteringResult:
    linkage_matrix: np.ndarray
    labels: np.ndarray
    n_clusters: int
    linkage_method: str
    metric: str
    cophenetic_r: float


def fit_hierarchical_clustering(
    features: pd.DataFrame | np.ndarray,
    n_clusters: int = 4,
    linkage_method: str = "ward",
    metric: str = "euclidean",
) -> ClusteringResult:
    """Fit agglomerative hierarchical clustering and compute SciPy linkage & cophenetic correlation."""
    X = np.asarray(features, dtype=float)
    effective_metric = "euclidean" if linkage_method == "ward" else metric
    scipy_metric = _scipy_metric_name(effective_metric)

    dist_vector = pdist(X, metric=scipy_metric)
    Z = linkage(dist_vector, method=linkage_method)
    coph_corr, _ = cophenet(Z, dist_vector)

    # Keep scikit-learn AgglomerativeClustering consistent with SciPy cut
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
        metric=effective_metric,
    )
    labels = model.fit_predict(X) + 1  # 1-indexed clusters for human readability

    # Ensure fallback alignment if singletons occur
    if len(np.unique(labels)) != n_clusters:
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")

    return ClusteringResult(
        linkage_matrix=Z,
        labels=labels,
        n_clusters=n_clusters,
        linkage_method=linkage_method,
        metric=effective_metric,
        cophenetic_r=float(coph_corr),
    )
