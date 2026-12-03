"""HTML summary report builder for malaria transmission clustering runs."""

from __future__ import annotations

import base64
from datetime import datetime
import html
import pandas as pd


def _b64_img(png_bytes: bytes | None, alt: str) -> str:
    if not png_bytes:
        return ""
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return (
        f'<div class="chart-box">'
        f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(alt)}" />'
        f"</div>"
    )


def build_html_report(
    raw_df: pd.DataFrame,
    prep_result,
    clust_result,
    mean_profile: pd.DataFrame | None = None,
    validation_df: pd.DataFrame | None = None,
    dendrogram_png: bytes | None = None,
    profile_png: bytes | None = None,
    corr_png: bytes | None = None,
) -> str:
    """Build a self-contained HTML summary report with embedded PNG charts and tables."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    prep_summary = "Not run"
    if prep_result is not None:
        prep_summary = (
            f"Imputation: {prep_result.imputation_method} | "
            f"Scaler: {prep_result.scaler_method} | "
            f"IQR Clipped: {prep_result.clipped_outliers} | "
            f"PCA: {prep_result.pca_applied} | "
            f"Features: {len(prep_result.feature_names)}"
        )

    clust_summary = "Not fitted"
    if clust_result is not None:
        clust_summary = (
            f"Linkage: {clust_result.linkage_method} | "
            f"Metric: {clust_result.metric} | "
            f"Clusters (k): {clust_result.n_clusters} | "
            f"Cophenetic r: {clust_result.cophenetic_r:.4f}"
        )

    profile_table_html = (
        mean_profile.to_html(classes="data-table", border=0)
        if mean_profile is not None
        else "<p>Clustering has not been fitted yet.</p>"
    )
    validation_table_html = (
        validation_df.round(4).to_html(classes="data-table", index=False, border=0)
        if validation_df is not None
        else "<p>Validation sweep has not been run yet.</p>"
    )

    charts_html = "".join(
        [
            _b64_img(dendrogram_png, "Hierarchical Clustering Dendrogram"),
            _b64_img(profile_png, "Cluster Feature Profile Heatmap"),
            _b64_img(corr_png, "Correlation Matrix"),
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MalariaScope — Transmission-Pattern Clustering Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #F7F6F2;
    color: #1E1E20;
    margin: 0;
    padding: 32px;
    line-height: 1.5;
  }}
  .container {{
    max-width: 1080px;
    margin: 0 auto;
    background: #FFFFFF;
    border-radius: 20px;
    padding: 32px 36px;
    box-shadow: 0 12px 32px rgba(30, 30, 32, 0.06);
  }}
  .badge {{
    display: inline-block;
    background: #232325;
    color: #F5CA44;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }}
  h1 {{ margin: 12px 0 4px; font-size: 26px; font-weight: 600; }}
  h2 {{ margin-top: 28px; font-size: 18px; border-bottom: 2px solid #F5CA44; padding-bottom: 6px; }}
  .meta {{ color: #6E6D68; font-size: 13px; margin-bottom: 20px; }}
  .summary-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin: 18px 0;
  }}
  .summary-card {{
    background: #FAF9F5;
    border: 1px solid #EAE7DD;
    border-radius: 14px;
    padding: 14px 16px;
  }}
  .summary-card .label {{ font-size: 12px; color: #6E6D68; }}
  .summary-card .val {{ font-size: 15px; font-weight: 600; margin-top: 4px; }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-top: 10px;
  }}
  .data-table th, .data-table td {{
    border: 1px solid #E8E5DC;
    padding: 7px 10px;
    text-align: left;
  }}
  .data-table th {{ background: #232325; color: #FFFFFF; }}
  .data-table tr:nth-child(even) {{ background: #FAF9F5; }}
  .chart-box {{ margin: 18px 0; text-align: center; }}
  .chart-box img {{ max-width: 100%; border-radius: 12px; border: 1px solid #E8E5DC; }}
</style>
</head>
<body>
  <div class="container">
    <span class="badge">MalariaScope ML Report</span>
    <h1>Hierarchical Clustering of Malaria Surveillance &amp; Entomological Data</h1>
    <div class="meta">Generated on {html.escape(generated_at)} • Districts analyzed: {len(raw_df)}</div>

    <div class="summary-grid">
      <div class="summary-card">
        <div class="label">Dataset Dimensions</div>
        <div class="val">{raw_df.shape[0]} rows × {raw_df.shape[1]} columns</div>
      </div>
      <div class="summary-card">
        <div class="label">Preprocessing Pipeline</div>
        <div class="val">{html.escape(prep_summary)}</div>
      </div>
      <div class="summary-card">
        <div class="label">Hierarchical Clustering</div>
        <div class="val">{html.escape(clust_summary)}</div>
      </div>
    </div>

    <h2>Transmission-Pattern Region Profiles</h2>
    {profile_table_html}

    <h2>Cluster Validation Metrics</h2>
    {validation_table_html}

    <h2>Visual Diagnostics</h2>
    {charts_html}
  </div>
</body>
</html>"""
