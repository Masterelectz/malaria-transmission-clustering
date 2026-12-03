"""Interactive Folium geospatial map of malaria transmission-pattern regions."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from src.profiling import build_cluster_profiles
from src.visualizations import build_transmission_map


def render() -> None:
    raw_df = st.session_state.get("raw_df")
    prep = st.session_state.get("prep_result")
    clust = st.session_state.get("clustering_result")

    if raw_df is None or prep is None or clust is None:
        st.warning("Fit hierarchical clustering on the **Clustering** page before viewing the map.")
        return

    if "latitude" not in raw_df.columns or "longitude" not in raw_df.columns:
        st.error("Dataset must include `latitude` and `longitude` columns to render the spatial map.")
        return

    mean_profile, _ = build_cluster_profiles(raw_df, clust.labels, prep.feature_names)
    archetype_map = mean_profile["transmission_archetype"].to_dict()

    mapped_df = raw_df.copy()
    mapped_df["cluster_id"] = clust.labels
    mapped_df["transmission_archetype"] = mapped_df["cluster_id"].map(archetype_map)
    mapped_df = mapped_df.dropna(subset=["latitude", "longitude"])

    selected_clusters = st.multiselect(
        "Filter displayed transmission regions",
        options=sorted(mapped_df["cluster_id"].unique()),
        default=sorted(mapped_df["cluster_id"].unique()),
    )

    filtered_df = mapped_df[mapped_df["cluster_id"].isin(selected_clusters)]
    if filtered_df.empty:
        st.info("Select at least one cluster to display sites on the map.")
        return

    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    try:
        with st.spinner("Rendering geospatial transmission map..."):
            fmap = build_transmission_map(filtered_df, cluster_col="cluster_id")
            st_folium(fmap, width=None, height=540, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not render Folium map: {exc}")
    st.markdown("</div>", unsafe_allow_html=True)
