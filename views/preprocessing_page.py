"""Feature selection, imputation, IQR outlier detection/capping, and scaling page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.preprocessing import detect_iqr_outliers, run_preprocessing
from src.visualizations import plot_pca_variance_explained


def render() -> None:
    df = st.session_state.get("raw_df")
    if df is None:
        st.warning("Please load or generate a dataset on the **Data** page first.")
        return

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    default_feats = [
        c for c in st.session_state.get("selected_features", numeric_cols) if c in numeric_cols
    ]

    c1, c2 = st.columns([1.25, 1.0], gap="large")
    with c1:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Feature & Cleaning Controls")
        selected_cols = st.multiselect(
            "Select features to include",
            options=numeric_cols,
            default=default_feats,
        )

        p1, p2 = st.columns(2)
        imputation_method = p1.selectbox(
            "Missing-value imputation",
            ["median", "mean", "knn"],
            help="Strategy used to fill missing numeric indicators before scaling.",
        )
        scaler_method = p2.selectbox(
            "Feature scaling",
            ["standard", "robust", "minmax"],
            help="StandardScaler (z-score), RobustScaler (median/IQR), or MinMaxScaler ([0, 1]).",
        )

        p3, p4 = st.columns(2)
        clip_iqr = p3.checkbox(
            "Cap outliers using IQR (1.5×IQR)",
            value=True,
            help="Winsorize extreme values beyond Q1 - 1.5×IQR and Q3 + 1.5×IQR.",
        )
        apply_log1p = p4.checkbox(
            "Log1p transform skewed rates",
            value=True,
            help="Apply log(1+x) to right-skewed non-negative indicators before scaling.",
        )

        p5, p6 = st.columns(2)
        create_eri = p5.checkbox(
            "Derive Entomological Risk Index",
            value=True,
            help="Create a 0–100 composite index from vector density, biting rate, sporozoite rate, EIR, and resistance.",
        )
        apply_pca = p6.checkbox(
            "Apply PCA dimensionality reduction",
            value=False,
            help="Project scaled features onto orthogonal principal components before clustering.",
        )

        pca_components = None
        if apply_pca and len(selected_cols) >= 2:
            max_pcs = len(selected_cols) + (1 if create_eri else 0)
            pca_components = st.slider("Number of PCA components", 2, max_pcs, min(5, max_pcs))

        skew_threshold = st.slider(
            "Skewness threshold for log1p", 0.5, 2.5, 1.0, step=0.1, disabled=not apply_log1p
        )

        if st.button("Run Preprocessing Pipeline", use_container_width=True):
            if len(selected_cols) < 2:
                st.error("Select at least 2 numeric features to proceed.")
            else:
                try:
                    with st.spinner("Cleaning, scaling, and preparing feature matrix..."):
                        result = run_preprocessing(
                            df=df,
                            feature_cols=selected_cols,
                            imputation_method=imputation_method,
                            scaler_method=scaler_method,
                            apply_log1p=apply_log1p,
                            skew_threshold=skew_threshold,
                            clip_iqr=clip_iqr,
                            create_eri=create_eri,
                            apply_pca=apply_pca,
                            pca_components=pca_components,
                        )
                    st.session_state["selected_features"] = selected_cols
                    st.session_state["cleaned_df"] = result.cleaned_df
                    st.session_state["final_feature_matrix"] = result.processed_df
                    st.session_state["prep_result"] = result
                    st.session_state.pop("clustering_result", None)
                    st.session_state.pop("validation_df", None)
                    st.success("Final feature matrix saved in `st.session_state`.")
                except Exception as exc:
                    st.error(f"Preprocessing failed: {exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="bento-card-dark">', unsafe_allow_html=True)
        st.markdown(
            '<div class="bento-card-header"><span class="bento-card-title" style="color:#fff;">'
            "IQR Outlier & Missingness Scan</span></div>",
            unsafe_allow_html=True,
        )
        if len(selected_cols) >= 1:
            pre_outliers = detect_iqr_outliers(df, selected_cols)
            total_missing_before = int(df[selected_cols].isna().sum().sum())
            total_outliers_before = int(pre_outliers["outlier_count"].sum())
            st.write(f"**Missing Values (Before):** `{total_missing_before}`")
            st.write(f"**IQR Outliers Detected (Before):** `{total_outliers_before}`")
            prep = st.session_state.get("prep_result")
            if prep is not None:
                total_missing_after = int(prep.cleaned_df.isna().sum().sum())
                total_outliers_after = int(prep.outliers_after["outlier_count"].sum())
                st.write(f"**Missing Values (After):** `{total_missing_after}`")
                st.write(f"**IQR Outliers (After):** `{total_outliers_after}`")
        else:
            st.info("Select at least 1 feature to scan.")
        st.markdown("</div>", unsafe_allow_html=True)

    prep = st.session_state.get("prep_result")
    if prep is not None:
        tab_ba, tab_outliers, tab_scaled = st.tabs(
            ["Before vs. After Summary", "IQR Outlier Report", "Scaled Matrix Preview"]
        )

        with tab_ba:
            before_stats = prep.raw_selected.agg(["count", "mean", "std", "min", "max"]).T
            before_stats.columns = [f"before_{c}" for c in before_stats.columns]
            after_stats = prep.cleaned_df.agg(["count", "mean", "std", "min", "max"]).T
            after_stats.columns = [f"after_{c}" for c in after_stats.columns]
            summary_df = pd.concat([before_stats, after_stats], axis=1).round(3)
            st.dataframe(summary_df, use_container_width=True)

        with tab_outliers:
            merged_outliers = prep.outliers_before[["feature", "lower_bound", "upper_bound", "outlier_count"]].merge(
                prep.outliers_after[["feature", "outlier_count"]],
                on="feature",
                suffixes=("_before", "_after"),
            )
            st.dataframe(merged_outliers, use_container_width=True)

        with tab_scaled:
            if prep.pca_applied and prep.pca_variance_ratio:
                st.plotly_chart(
                    plot_pca_variance_explained(prep.pca_variance_ratio),
                    use_container_width=True,
                )
            st.dataframe(prep.processed_df.head(30).round(3), use_container_width=True, height=300)
