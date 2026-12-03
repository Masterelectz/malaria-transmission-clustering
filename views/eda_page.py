"""Exploratory Data Analysis page with interactive Plotly visuals."""

from __future__ import annotations

import streamlit as st

from src.visualizations import (
    plot_box_plots,
    plot_correlation_heatmap_plotly,
    plot_feature_distribution,
    plot_scatter_pair,
    summarize_top_correlations,
)


def render() -> None:
    df = st.session_state.get("cleaned_df")
    if df is None:
        df = st.session_state.get("raw_df")
    if df is None:
        st.warning("Please load or generate a dataset on the **Data** page first.")
        return

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    selected_feats = [
        c for c in st.session_state.get("selected_features", numeric_cols) if c in numeric_cols
    ]

    tab_hist, tab_corr, tab_scatter, tab_box = st.tabs(
        ["Histograms", "Correlation Heatmap", "Scatter Plot", "Box Plots"]
    )

    with tab_hist:
        c1, c2 = st.columns([1.0, 2.2], gap="large")
        with c1:
            st.markdown('<div class="bento-card">', unsafe_allow_html=True)
            col_choice = st.selectbox("Select variable", options=numeric_cols, index=0)
            series = df[col_choice].dropna()
            st.metric("Mean", f"{series.mean():.2f}")
            st.metric("Median", f"{series.median():.2f}")
            st.metric("Skewness", f"{series.skew():.2f}")
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.plotly_chart(plot_feature_distribution(df, col_choice), use_container_width=True)

    with tab_corr:
        corr_cols = st.multiselect(
            "Features in correlation heatmap",
            options=numeric_cols,
            default=selected_feats[:12],
        )
        if len(corr_cols) >= 2:
            fig_corr = plot_correlation_heatmap_plotly(df, corr_cols)
            st.plotly_chart(fig_corr, use_container_width=True)
            st.info(summarize_top_correlations(df, corr_cols, top_n=3))
        else:
            st.info("Select at least 2 numeric columns to render the correlation heatmap.")

    with tab_scatter:
        s1, s2 = st.columns(2)
        x_col = s1.selectbox("X-axis variable", options=numeric_cols, index=0)
        y_col = s2.selectbox("Y-axis variable", options=numeric_cols, index=min(1, len(numeric_cols) - 1))
        hover_col = "district" if "district" in df.columns else None
        st.plotly_chart(plot_scatter_pair(df, x_col, y_col, hover_col=hover_col), use_container_width=True)

    with tab_box:
        box_cols = st.multiselect(
            "Select indicators for box plots",
            options=numeric_cols,
            default=selected_feats[:5],
        )
        if box_cols:
            st.plotly_chart(plot_box_plots(df, box_cols), use_container_width=True)
        else:
            st.info("Select at least 1 indicator to display box plots.")
