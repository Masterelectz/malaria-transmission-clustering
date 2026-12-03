"""Hierarchical Clustering execution, interactive dendrogram, and PCA cluster projection page."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.clustering import DISTANCE_METRICS, LINKAGE_METHODS, fit_hierarchical_clustering
from src.visualizations import plot_interactive_dendrogram, plot_pca_clusters


def render() -> None:
    raw_df = st.session_state.get("raw_df")
    prep = st.session_state.get("prep_result")
    feature_matrix = st.session_state.get("final_feature_matrix")
    if feature_matrix is None and prep is not None:
        feature_matrix = prep.processed_df

    if raw_df is None or feature_matrix is None:
        st.warning("Complete **Data** and **Preprocessing** before fitting hierarchical clustering.")
        return

    c_ctrl, c_kpi = st.columns([1.3, 1.0], gap="large")
    with c_ctrl:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Agglomerative Clustering Parameters")
        p1, p2, p3 = st.columns(3)
        linkage_method = p1.selectbox(
            "Linkage method",
            LINKAGE_METHODS,
            index=0,
            help="Ward minimizes within-cluster variance (Euclidean only); Complete, Average, and Single support custom metrics.",
        )
        metric_options = ["euclidean"] if linkage_method == "ward" else DISTANCE_METRICS
        metric = p2.selectbox(
            "Distance metric",
            metric_options,
            index=0,
            help="Pairwise dissimilarity metric used to construct the distance matrix.",
        )
        n_clusters = p3.slider(
            "Number of clusters (k)",
            2,
            min(10, len(raw_df) - 1),
            4,
            help="Target number of transmission-pattern regions to cut from the dendrogram.",
        )
        truncate_p = st.slider("Dendrogram visible leaves (0 = full)", 0, 50, 24)

        if st.button("Fit Hierarchical Clustering", use_container_width=True):
            try:
                with st.spinner("Computing pairwise distances and fitting linkage tree..."):
                    result = fit_hierarchical_clustering(
                        features=feature_matrix,
                        n_clusters=n_clusters,
                        linkage_method=linkage_method,
                        metric=metric,
                    )
                st.session_state["clustering_result"] = result
                st.success(
                    f"Fitted {result.linkage_method} linkage ({result.metric}, k={result.n_clusters}, "
                    f"cophenetic r={result.cophenetic_r:.3f})."
                )
            except Exception as exc:
                st.error(f"Clustering failed: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    clust = st.session_state.get("clustering_result")
    with c_kpi:
        st.markdown('<div class="bento-card-dark">', unsafe_allow_html=True)
        st.markdown(
            '<div class="bento-card-header"><span class="bento-card-title" style="color:#fff;">'
            "Cluster Fit Diagnostics</span></div>",
            unsafe_allow_html=True,
        )
        if clust is None:
            st.info("Click **Fit Hierarchical Clustering** to build the linkage tree.")
        else:
            unique, counts = np.unique(clust.labels, return_counts=True)
            st.write(f"**Cophenetic Correlation:** `{clust.cophenetic_r:.4f}`")
            st.write(f"**Linkage / Metric:** `{clust.linkage_method}` / `{clust.metric}`")
            for cid, cnt in zip(unique, counts):
                st.write(f"• **Region {cid}:** {cnt} districts")
        st.markdown("</div>", unsafe_allow_html=True)

    if clust is not None:
        Z = clust.linkage_matrix
        max_dist = float(Z[:, 2].max())
        cut_idx = len(Z) - clust.n_clusters + 1
        default_cut = float((Z[cut_idx - 1, 2] + Z[cut_idx, 2]) / 2.0) if 0 < cut_idx < len(Z) else max_dist * 0.5

        cut_height = st.slider(
            "Dendrogram cut-off line height",
            min_value=0.0,
            max_value=round(max_dist * 1.05, 3),
            value=round(default_cut, 3),
            step=max(round(max_dist / 100.0, 3), 0.01),
        )

        fig_dendro = plot_interactive_dendrogram(Z, truncate_p=truncate_p, cut_height=cut_height)
        st.plotly_chart(fig_dendro, use_container_width=True)

        site_col = raw_df["district"] if "district" in raw_df.columns else None
        fig_pca = plot_pca_clusters(feature_matrix, clust.labels, site_names=site_col)
        st.plotly_chart(fig_pca, use_container_width=True)
