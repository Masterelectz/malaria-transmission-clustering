"""Epidemiological & entomological cluster profiles page."""

from __future__ import annotations

import streamlit as st

from src.profiling import build_cluster_profiles
from src.visualizations import plot_cluster_radar_chart, plot_cluster_radar_or_heatmap


def render() -> None:
    raw_df = st.session_state.get("raw_df")
    prep = st.session_state.get("prep_result")
    clust = st.session_state.get("clustering_result")

    if raw_df is None or prep is None or clust is None:
        st.warning("Fit hierarchical clustering on the **Clustering** page first.")
        return

    feature_cols = [c for c in prep.feature_names if c in raw_df.columns]
    mean_profile, z_profile = build_cluster_profiles(
        raw_df=raw_df,
        labels=clust.labels,
        feature_cols=feature_cols,
    )
    st.session_state["mean_profile_df"] = mean_profile
    st.session_state["z_profile_df"] = z_profile

    st.markdown("### Discovered Transmission-Pattern Archetypes")
    cols = st.columns(min(4, len(mean_profile)))
    for idx, (cid, row) in enumerate(mean_profile.iterrows()):
        with cols[idx % len(cols)]:
            inc_txt = f"{row['incidence_per_1000']:.1f}" if "incidence_per_1000" in row else "N/A"
            eir_txt = f"{row['EIR']:.1f}" if "EIR" in row else "N/A"
            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-card-header">
                        <span class="bento-card-title">Region {cid}</span>
                        <span class="status-chip">{int(row['site_count'])} districts</span>
                    </div>
                    <div style="font-size:0.86rem;font-weight:600;color:#232325;margin-bottom:0.5rem;">
                        {row['transmission_archetype']}
                    </div>
                    <div style="font-size:0.78rem;color:#6E6D68;">
                        Mean Incidence: <b>{inc_txt}</b> • Mean EIR: <b>{eir_txt}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    tab_heat, tab_radar = st.tabs(["Feature Mean Heatmap", "Cluster Radar Chart"])
    with tab_heat:
        st.plotly_chart(plot_cluster_radar_or_heatmap(z_profile), use_container_width=True)
    with tab_radar:
        st.plotly_chart(plot_cluster_radar_chart(z_profile), use_container_width=True)

    st.markdown("### Mean Indicator Profile per Cluster")
    st.dataframe(mean_profile, use_container_width=True)

    st.markdown("### Districts in Each Cluster")
    district_col = "district" if "district" in raw_df.columns else raw_df.columns[0]
    tagged = raw_df[[district_col]].copy()
    tagged["cluster_id"] = clust.labels
    for cid, row in mean_profile.iterrows():
        districts = sorted(tagged.loc[tagged["cluster_id"] == cid, district_col].astype(str).tolist())
        with st.expander(f"Region {cid} — {row['transmission_archetype']} ({len(districts)} districts)"):
            st.write(", ".join(districts))
