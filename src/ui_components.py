"""Reusable UI layout helpers mirroring the Crextio-inspired cream/obsidian/amber design."""

from __future__ import annotations

import streamlit as st

from src.config import APP_TITLE, PAGE_META, PAGES


def render_top_shell(active_page: str) -> None:
    """Render the top pill bar, page hero header, pipeline progress strip, and oversized KPI counters."""
    raw_df = st.session_state.get("raw_df")
    prep = st.session_state.get("prep_result")
    clust = st.session_state.get("clustering_result")

    n_sites = len(raw_df) if raw_df is not None else 0
    n_features = len(prep.feature_names) if prep is not None else (
        len(st.session_state.get("selected_features", []))
    )
    n_clusters = clust.n_clusters if clust is not None else 0

    # Pipeline completion percentage (4 core stages: Data, Preprocessing, Clustering, Validation/Profiles)
    done_stages = sum(
        [
            raw_df is not None,
            prep is not None,
            clust is not None,
            st.session_state.get("validation_df") is not None,
        ]
    )
    pct_done = int((done_stages / 4) * 100)

    stage_pills_html = "".join(
        f'<span class="stage-pill {"active" if p == active_page else ""}">{p}</span>'
        for p in PAGES
    )

    st.markdown(
        f"""
        <div class="top-pill-bar">
            <div class="brand-pill">
                <span class="brand-dot"></span>
                <span>{APP_TITLE}</span>
            </div>
            <div class="stage-pills-group">{stage_pills_html}</div>
            <div class="status-chip">Pipeline {pct_done}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    meta = PAGE_META[active_page]
    st.markdown(
        f"""
        <div class="hero-row">
            <div>
                <h1 class="hero-title">{meta['title']}</h1>
                <div class="hero-subtitle">{meta['subtitle']}</div>
            </div>
            <div class="kpi-strip">
                <div class="kpi-item">
                    <div class="kpi-number">{n_sites}</div>
                    <div class="kpi-label">Sentinel Sites</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-number">{n_features}</div>
                    <div class="kpi-label">Active Features</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-number">{n_clusters}</div>
                    <div class="kpi-label">Region Clusters</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data_status = "Loaded" if raw_df is not None else "Pending"
    prep_status = prep.scaler_method.title() if prep is not None else "Pending"
    clust_status = f"{clust.linkage_method.title()} (k={clust.n_clusters})" if clust is not None else "Unfitted"
    coph_status = f"r = {clust.cophenetic_r:.2f}" if clust is not None else "N/A"

    st.markdown(
        f"""
        <div class="pipeline-progress-grid">
            <div>
                <div class="seg-label">Data Ingestion</div>
                <div class="seg-pill seg-dark">{data_status}</div>
            </div>
            <div>
                <div class="seg-label">Preprocessing</div>
                <div class="seg-pill seg-amber">{prep_status}</div>
            </div>
            <div>
                <div class="seg-label">Hierarchical Linkage</div>
                <div class="seg-pill seg-hatched">{clust_status}</div>
            </div>
            <div>
                <div class="seg-label">Cophenetic Fit</div>
                <div class="seg-pill seg-outline">{coph_status}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_checklist() -> None:
    """Render the dark obsidian checklist card inside the sidebar (inspired by Onboarding Task card)."""
    raw_ready = st.session_state.get("raw_df") is not None
    prep_ready = st.session_state.get("prep_result") is not None
    clust_ready = st.session_state.get("clustering_result") is not None
    val_ready = st.session_state.get("validation_df") is not None

    tasks = [
        ("Dataset Loaded", "Surveillance & entomology", raw_ready),
        ("Features Scaled", "Impute & normalize", prep_ready),
        ("Tree & Clusters Cut", "Agglomerative linkage", clust_ready),
        ("Validation Scored", "Silhouette & Cophenetic", val_ready),
    ]
    completed = sum(1 for _, _, ok in tasks if ok)

    rows_html = "".join(
        f"""
        <div class="check-row">
            <div>
                <div class="check-title">{title}</div>
                <div class="check-sub">{sub}</div>
            </div>
            <span class="{'check-badge-done' if ok else 'check-badge-todo'}">{'✓' if ok else '•'}</span>
        </div>
        """
        for title, sub, ok in tasks
    )

    st.markdown(
        f"""
        <div class="bento-card-dark" style="margin-top: 1rem;">
            <div class="bento-card-header" style="margin-bottom: 0.65rem;">
                <span class="bento-card-title" style="color:#FFFFFF;">ML Workflow</span>
                <span style="font-size:1.15rem;font-weight:300;color:#F5CA44;">{completed}/4</span>
            </div>
            {rows_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
