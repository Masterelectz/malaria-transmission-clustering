"""Data ingestion (CSV/Excel upload & sample data generator) and schema inspection page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import ALL_NUMERIC_FEATURES
from src.data_loader import (
    generate_synthetic_malaria_dataset,
    inspect_dataset_schema,
    load_uploaded_file,
)


def _reset_downstream_state() -> None:
    for key in ["prep_result", "clustering_result", "validation_df", "linkage_bench_df"]:
        st.session_state.pop(key, None)


def render() -> None:
    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Upload Dataset or Use Sample Data")

        uploaded = st.file_uploader(
            "Upload CSV or Excel file (.csv, .xlsx, .xls)",
            type=["csv", "xlsx", "xls"],
        )
        if uploaded is not None:
            try:
                df = load_uploaded_file(uploaded)
                st.session_state["raw_df"] = df
                numeric_candidates = df.select_dtypes(include="number").columns.tolist()
                st.session_state["selected_features"] = [
                    c for c in numeric_candidates if c not in {"latitude", "longitude"}
                ] or numeric_candidates
                _reset_downstream_state()
                st.success(f"Loaded `{uploaded.name}` ({df.shape[0]} rows × {df.shape[1]} columns).")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

        st.markdown("---")
        c1, c2 = st.columns([1.4, 1.0])
        n_districts = c1.slider("Sample districts", 60, 200, 100, step=10)
        if c2.button("Use sample data", use_container_width=True):
            df = generate_synthetic_malaria_dataset(n_sites=n_districts, seed=42, missing_rate=0.02)
            st.session_state["raw_df"] = df
            st.session_state["selected_features"] = [
                c for c in ALL_NUMERIC_FEATURES if c in df.columns
            ]
            _reset_downstream_state()
            st.success(f"Generated synthetic dataset with {df.shape[0]} districts × {df.shape[1]} columns.")
        st.markdown("</div>", unsafe_allow_html=True)

    df = st.session_state.get("raw_df")
    with col_right:
        if df is not None:
            schema = inspect_dataset_schema(df)
            st.markdown(
                f"""
                <div class="bento-card-dark">
                    <div class="bento-card-header">
                        <span class="bento-card-title" style="color:#FFFFFF;">Dataset Shape & Health</span>
                        <span style="color:#F5CA44;font-weight:600;">{df.shape[0]} × {df.shape[1]}</span>
                    </div>
                    <div class="check-row">
                        <span class="check-title">Shape (Rows × Columns)</span>
                        <span style="color:#F5CA44;font-weight:600;">{schema['n_rows']} × {schema['n_cols']}</span>
                    </div>
                    <div class="check-row">
                        <span class="check-title">Numeric Indicators</span>
                        <span>{len(schema['numeric_cols'])} cols</span>
                    </div>
                    <div class="check-row">
                        <span class="check-title">Missing Cells</span>
                        <span>{schema['missing_total']}</span>
                    </div>
                    <div class="check-row">
                        <span class="check-title">Spatial Coordinates (Lat/Lon)</span>
                        <span>{'Available ✓' if schema['has_coordinates'] else 'Missing'}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Upload a CSV/Excel file or click **Use sample data** to begin.")

    if df is not None:
        tab_preview, tab_dtypes = st.tabs(["Data Preview", "Data Types & Shape"])

        with tab_preview:
            st.caption(f"Showing preview of {df.shape[0]} rows × {df.shape[1]} columns")
            st.dataframe(df.head(50), use_container_width=True, height=340)

        with tab_dtypes:
            dtypes_df = pd.DataFrame(
                {
                    "Column": df.columns,
                    "Data Type": df.dtypes.astype(str).values,
                    "Non-Null Count": df.notna().sum().values,
                    "Missing Count": df.isna().sum().values,
                }
            )
            st.dataframe(dtypes_df, use_container_width=True, height=340)
