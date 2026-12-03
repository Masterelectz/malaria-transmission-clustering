"""Internal cluster validation & linkage benchmarking page."""

from __future__ import annotations

import streamlit as st

from src.clustering import LINKAGE_METHODS
from src.validation import benchmark_linkage_methods, evaluate_k_range
from src.visualizations import plot_validation_curves


def render() -> None:
    prep = st.session_state.get("prep_result")
    feature_matrix = st.session_state.get("final_feature_matrix")
    if feature_matrix is None and prep is not None:
        feature_matrix = prep.processed_df

    if feature_matrix is None:
        st.warning("Run **Preprocessing** first to evaluate cluster validity.")
        return

    c1, c2 = st.columns([1.2, 1.0], gap="large")
    with c1:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Validation Sweep Configuration")
        linkage_choice = st.selectbox(
            "Linkage method for k-sweep",
            LINKAGE_METHODS,
            index=0,
            help="Linkage criterion evaluated across k = 2 to 10.",
        )
        k_range = st.slider("Range of k to benchmark", 2, 10, (2, 10))
        bench_k = st.slider("Reference k for linkage comparison", 2, 10, 4)

        if st.button("Run Validation Benchmarks", use_container_width=True):
            try:
                with st.spinner("Evaluating Silhouette, Davies-Bouldin, Calinski-Harabasz, and Cophenetic r..."):
                    eval_df = evaluate_k_range(
                        feature_matrix,
                        linkage_method=linkage_choice,
                        k_min=k_range[0],
                        k_max=k_range[1],
                    )
                    bench_df = benchmark_linkage_methods(feature_matrix, n_clusters=bench_k)
                st.session_state["validation_df"] = eval_df
                st.session_state["linkage_bench_df"] = bench_df
                st.session_state["validation_linkage"] = linkage_choice
                st.success("Validation sweep completed.")
            except Exception as exc:
                st.error(f"Validation failed: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    eval_df = st.session_state.get("validation_df")
    bench_df = st.session_state.get("linkage_bench_df")

    with c2:
        st.markdown('<div class="bento-card-dark">', unsafe_allow_html=True)
        st.markdown(
            '<div class="bento-card-header"><span class="bento-card-title" style="color:#fff;">'
            "Optimal k Recommendation</span></div>",
            unsafe_allow_html=True,
        )
        if eval_df is not None and not eval_df.empty:
            best_row = eval_df.loc[eval_df["silhouette"].idxmax()]
            st.metric("Recommended k (Best Silhouette)", f"k = {int(best_row['k'])}")
            st.write(f"**Silhouette Score:** `{best_row['silhouette']:.4f}`")
            st.write(f"**Calinski-Harabasz:** `{best_row['calinski_harabasz']:.2f}`")
            st.write(f"**Davies-Bouldin:** `{best_row['davies_bouldin']:.4f}`")
            if bench_df is not None and not bench_df.empty:
                sel_linkage = st.session_state.get("validation_linkage", "ward")
                coph_row = bench_df[bench_df["linkage_method"] == sel_linkage]
                if not coph_row.empty:
                    st.write(f"**Cophenetic Correlation ({sel_linkage}):** `{coph_row.iloc[0]['cophenetic_r']:.4f}`")
        else:
            st.info("Run validation benchmarks to identify the optimal number of transmission regions.")
        st.markdown("</div>", unsafe_allow_html=True)

    if eval_df is not None and not eval_df.empty:
        fig = plot_validation_curves(eval_df)
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("#### Metrics Across k")
            st.dataframe(eval_df.round(4), use_container_width=True)
        with col_b:
            if bench_df is not None:
                st.markdown("#### Linkage Comparison (Cophenetic & Separation)")
                st.dataframe(bench_df, use_container_width=True)
