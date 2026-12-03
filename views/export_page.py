"""Export clustered datasets (CSV), dendrogram & charts (PNG), and summary report (HTML)."""

from __future__ import annotations

import json
import streamlit as st

from src.profiling import build_cluster_profiles
from src.reporting import build_html_report
from src.visualizations import (
    figure_to_png_bytes,
    plot_cluster_profile_png,
    plot_correlation_heatmap,
    plot_dendrogram,
)


def render() -> None:
    raw_df = st.session_state.get("raw_df")
    prep = st.session_state.get("prep_result")
    clust = st.session_state.get("clustering_result")
    val_df = st.session_state.get("validation_df")

    if raw_df is None:
        st.warning("Load a dataset on the **Data** page before exporting.")
        return

    export_df = raw_df.copy()
    mean_profile = None
    z_profile = None
    feature_cols: list[str] = []

    if prep is not None and clust is not None:
        feature_cols = [c for c in prep.feature_names if c in raw_df.columns]
        if feature_cols:
            mean_profile, z_profile = build_cluster_profiles(raw_df, clust.labels, feature_cols)
            archetype_map = mean_profile["transmission_archetype"].to_dict()
            export_df["cluster_id"] = clust.labels
            export_df["transmission_archetype"] = export_df["cluster_id"].map(archetype_map)
        else:
            export_df["cluster_id"] = clust.labels

    dendrogram_png: bytes | None = None
    profile_png: bytes | None = None
    corr_png: bytes | None = None

    with st.spinner("Preparing downloadable charts and report..."):
        try:
            if clust is not None:
                Z = clust.linkage_matrix
                cut_idx = len(Z) - clust.n_clusters + 1
                cut_height = (
                    float((Z[cut_idx - 1, 2] + Z[cut_idx, 2]) / 2.0)
                    if 0 < cut_idx < len(Z)
                    else None
                )
                dendrogram_png = figure_to_png_bytes(
                    plot_dendrogram(Z, truncate_p=24, color_threshold=cut_height)
                )
            if z_profile is not None and not z_profile.empty:
                profile_png = figure_to_png_bytes(plot_cluster_profile_png(z_profile))
            corr_candidates = feature_cols or raw_df.select_dtypes(include="number").columns.tolist()[:12]
            if len(corr_candidates) >= 2:
                corr_png = figure_to_png_bytes(plot_correlation_heatmap(raw_df, corr_candidates))
        except Exception as exc:
            st.error(f"Could not render export charts: {exc}")

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("1. Clustered Dataset (CSV)")
        st.write(f"Rows: **{len(export_df)}** • Columns: **{export_df.shape[1]}**")
        st.download_button(
            label="Download Clustered CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="malaria_transmission_clusters.csv",
            mime="text/csv",
            use_container_width=True,
            help="Download all districts with their assigned cluster_id and transmission_archetype.",
        )
        if mean_profile is not None:
            st.download_button(
                label="Download Region Profiles CSV",
                data=mean_profile.to_csv().encode("utf-8"),
                file_name="transmission_region_profiles.csv",
                mime="text/csv",
                use_container_width=True,
                help="Download mean indicator values and site counts per cluster.",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("2. Dendrogram & Charts (PNG)")
        if dendrogram_png:
            st.download_button(
                label="Download Dendrogram (PNG)",
                data=dendrogram_png,
                file_name="hierarchical_dendrogram.png",
                mime="image/png",
                use_container_width=True,
                help="High-resolution PNG of the agglomerative dendrogram.",
            )
        else:
            st.caption("Fit clustering to export the dendrogram PNG.")

        if profile_png:
            st.download_button(
                label="Download Cluster Profile Chart (PNG)",
                data=profile_png,
                file_name="cluster_profile_heatmap.png",
                mime="image/png",
                use_container_width=True,
                help="Standardized z-score heatmap across clusters.",
            )

        if corr_png:
            st.download_button(
                label="Download Correlation Heatmap (PNG)",
                data=corr_png,
                file_name="correlation_heatmap.png",
                mime="image/png",
                use_container_width=True,
                help="Pairwise correlation matrix PNG.",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="bento-card-dark">', unsafe_allow_html=True)
        st.markdown(
            '<div class="bento-card-header"><span class="bento-card-title" style="color:#fff;">'
            "3. Summary Report (HTML)</span></div>",
            unsafe_allow_html=True,
        )
        st.write("Self-contained HTML report with pipeline parameters, cluster profiles, validation metrics, and embedded PNG figures.")

        html_report = build_html_report(
            raw_df=raw_df,
            prep_result=prep,
            clust_result=clust,
            mean_profile=mean_profile,
            validation_df=val_df,
            dendrogram_png=dendrogram_png,
            profile_png=profile_png,
            corr_png=corr_png,
        )
        st.download_button(
            label="Download Summary Report (HTML)",
            data=html_report.encode("utf-8"),
            file_name="malaria_clustering_report.html",
            mime="text/html",
            use_container_width=True,
            help="Open in any browser or print to PDF via Ctrl+P / Cmd+P.",
        )

        if prep is not None and clust is not None:
            metadata = {
                "imputation": prep.imputation_method,
                "scaler": prep.scaler_method,
                "log_transformed_cols": prep.log_transformed_cols,
                "derived_features": prep.derived_features,
                "pca_applied": prep.pca_applied,
                "features": prep.feature_names,
                "linkage_method": clust.linkage_method,
                "metric": clust.metric,
                "n_clusters": clust.n_clusters,
                "cophenetic_r": round(clust.cophenetic_r, 4),
            }
            st.download_button(
                label="Download Run Metadata (JSON)",
                data=json.dumps(metadata, indent=2).encode("utf-8"),
                file_name="clustering_run_config.json",
                mime="application/json",
                use_container_width=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Export Dataset Preview")
    st.dataframe(export_df.head(25), use_container_width=True)
