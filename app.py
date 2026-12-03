"""Main Streamlit application entry point with sidebar navigation."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.config import APP_SUBTITLE, APP_TITLE, PAGE_META, PAGES
from src.ui_components import render_sidebar_checklist, render_top_shell
from views import (
    clustering_page,
    data_page,
    eda_page,
    export_page,
    map_page,
    preprocessing_page,
    region_profiles_page,
    validation_page,
)

st.set_page_config(
    page_title=f"{APP_TITLE} — Malaria Transmission Clustering",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    css_path = Path(__file__).parent / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


PAGE_RENDERERS = {
    "Data": data_page.render,
    "Preprocessing": preprocessing_page.render,
    "EDA": eda_page.render,
    "Clustering": clustering_page.render,
    "Validation": validation_page.render,
    "Region Profiles": region_profiles_page.render,
    "Map": map_page.render,
    "Export": export_page.render,
}


def main() -> None:
    _inject_custom_css()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="margin-bottom: 1.1rem;">
                <div class="brand-pill">
                    <span class="brand-dot"></span>
                    <span>{APP_TITLE}</span>
                </div>
                <p style="font-size:0.76rem;color:#6E6D68;margin-top:0.65rem;line-height:1.4;">
                    {APP_SUBTITLE}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            format_func=lambda p: f"{PAGE_META[p]['icon']}  {p}",
            label_visibility="collapsed",
        )

        render_sidebar_checklist()

    render_top_shell(selected_page)
    PAGE_RENDERERS[selected_page]()


if __name__ == "__main__":
    main()
