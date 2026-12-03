"""Visualization builders (Plotly, Seaborn/Matplotlib, Folium) aligned with the UI theme."""

from __future__ import annotations

import io
import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram
import seaborn as sns
from sklearn.decomposition import PCA

from src.config import CLUSTER_PALETTE


def _apply_plotly_theme(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#1E1E20", family="Plus Jakarta Sans")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.65)",
        font=dict(color="#1E1E20", family="Plus Jakarta Sans"),
        margin=dict(l=24, r=24, t=48, b=24),
    )
    fig.update_xaxes(gridcolor="rgba(30,30,32,0.07)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(30,30,32,0.07)", zeroline=False)
    return fig


def plot_feature_distribution(df: pd.DataFrame, column: str) -> go.Figure:
    """Histogram + marginal box plot for a surveillance or entomological indicator."""
    fig = px.histogram(
        df,
        x=column,
        nbins=26,
        marginal="box",
        color_discrete_sequence=["#232325"],
    )
    fig.update_traces(marker_line_color="#F5CA44", marker_line_width=1.0, selector=dict(type="histogram"))
    return _apply_plotly_theme(fig, f"Distribution of {column}")


def plot_correlation_heatmap_plotly(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    """Interactive Plotly correlation heatmap."""
    corr = df[cols].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        zmin=-1,
        zmax=1,
        color_continuous_scale=["#4B6B94", "#F7F6F2", "#F5CA44", "#232325"],
    )
    return _apply_plotly_theme(fig, "Interactive Correlation Heatmap")


def summarize_top_correlations(df: pd.DataFrame, cols: list[str], top_n: int = 3) -> str:
    """Return a concise written insight highlighting the strongest pairwise correlations."""
    corr = df[cols].corr()
    pairs: list[tuple[str, str, float]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val):
                pairs.append((cols[i], cols[j], float(val)))
    if not pairs:
        return "Not enough numeric pairs to compute correlations."

    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    highlights = [
        f"**{a}** & **{b}** (`r = {r:+.2f}`, {'positive' if r >= 0 else 'negative'})"
        for a, b, r in pairs[:top_n]
    ]
    return "Strongest relationships detected: " + "; ".join(highlights) + "."


def plot_scatter_pair(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    hover_col: str | None = None,
) -> go.Figure:
    """Interactive Plotly scatter plot for any two chosen variables."""
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        hover_name=hover_col if hover_col and hover_col in df.columns else None,
        color_discrete_sequence=["#232325"],
    )
    fig.update_traces(marker=dict(size=9, color="#232325", line=dict(width=1.2, color="#F5CA44")))
    return _apply_plotly_theme(fig, f"{y_col} vs. {x_col}")


def plot_pca_variance_explained(explained_variance_ratio: list[float]) -> go.Figure:
    """Plot individual and cumulative variance explained by PCA components."""
    pcs = [f"PC{i + 1}" for i in range(len(explained_variance_ratio))]
    pct = [v * 100.0 for v in explained_variance_ratio]
    cum_pct = list(np.cumsum(pct))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pcs,
            y=pct,
            name="Individual (%)",
            marker_color="#232325",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pcs,
            y=cum_pct,
            name="Cumulative (%)",
            mode="lines+markers",
            line=dict(color="#F5CA44", width=3),
            marker=dict(size=8, color="#232325", line=dict(width=2, color="#F5CA44")),
        )
    )
    fig.update_yaxes(title="Variance Explained (%)", range=[0, 105])
    return _apply_plotly_theme(fig, "PCA Variance Explained")


def plot_box_plots(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    """Interactive Plotly box plots for selected indicators."""
    melted = df[cols].melt(var_name="Indicator", value_name="Value")
    fig = px.box(
        melted,
        x="Indicator",
        y="Value",
        color="Indicator",
        color_discrete_sequence=CLUSTER_PALETTE,
    )
    fig.update_layout(showlegend=False)
    return _apply_plotly_theme(fig, "Box Plots of Selected Indicators")


def plot_correlation_heatmap(df: pd.DataFrame, cols: list[str]) -> plt.Figure:
    """Seaborn correlation heatmap styled with warm charcoal-cream-amber diverging tones."""
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#FAF8F2")
    ax.set_facecolor("#FAF8F2")
    cmap = sns.diverging_palette(42, 220, s=75, l=45, as_cmap=True)
    sns.heatmap(
        corr,
        cmap=cmap,
        center=0,
        annot=len(cols) <= 12,
        fmt=".2f",
        linewidths=0.6,
        linecolor="#F2EFE6",
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Surveillance & Entomological Correlation Matrix", fontsize=13, pad=12, color="#1E1E20")
    plt.xticks(rotation=40, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_interactive_dendrogram(
    linkage_matrix: np.ndarray,
    truncate_p: int = 24,
    cut_height: float | None = None,
) -> go.Figure:
    """Render an interactive Plotly dendrogram with a slider-controlled cut-off line."""
    dendro_data = dendrogram(
        linkage_matrix,
        truncate_mode="lastp" if truncate_p > 0 else None,
        p=truncate_p if truncate_p > 0 else 30,
        no_plot=True,
    )

    fig = go.Figure()
    for xs, ys in zip(dendro_data["icoord"], dendro_data["dcoord"]):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color="#232325", width=1.8),
                hovertemplate="Merge distance: %{y:.3f}<extra></extra>",
                showlegend=False,
            )
        )

    if cut_height is not None:
        fig.add_hline(
            y=cut_height,
            line_dash="dash",
            line_color="#D96B43",
            line_width=2.2,
            annotation_text=f"Cut-off = {cut_height:.2f}",
            annotation_position="top right",
        )

    tick_vals = [5 + 10 * i for i in range(len(dendro_data["ivl"]))]
    fig.update_xaxes(
        title="Sentinel District / Merged Cluster Leaf",
        tickmode="array",
        tickvals=tick_vals,
        ticktext=dendro_data["ivl"],
        tickangle=45,
    )
    fig.update_yaxes(title="Linkage Distance")
    return _apply_plotly_theme(fig, "Interactive Hierarchical Clustering Dendrogram")


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    truncate_p: int = 24,
    color_threshold: float | None = None,
) -> plt.Figure:
    """Render a clean truncated SciPy dendrogram."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.patch.set_facecolor("#FAF8F2")
    ax.set_facecolor("#FFFFFF")

    dendrogram(
        linkage_matrix,
        truncate_mode="lastp" if truncate_p > 0 else None,
        p=truncate_p if truncate_p > 0 else 30,
        show_leaf_counts=True,
        leaf_rotation=45,
        leaf_font_size=9,
        color_threshold=color_threshold,
        above_threshold_color="#232325",
        ax=ax,
    )
    if color_threshold is not None:
        ax.axhline(y=color_threshold, color="#D96B43", linestyle="--", linewidth=1.4, label="Cut threshold")
        ax.legend(frameon=False, loc="upper right")

    ax.set_title("Hierarchical Clustering Dendrogram", fontsize=13, color="#1E1E20", pad=10)
    ax.set_xlabel("Sentinel Site / Merged Cluster Leaf")
    ax.set_ylabel("Linkage Distance")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig


def plot_pca_clusters(
    features: pd.DataFrame | np.ndarray,
    labels: np.ndarray,
    site_names: pd.Series | None = None,
) -> go.Figure:
    """2D PCA projection colored by assigned transmission cluster."""
    X = np.asarray(features, dtype=float)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    plot_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "Cluster": [f"Region {c}" for c in labels],
            "Site": site_names.values if site_names is not None else [f"Site {i+1}" for i in range(len(X))],
        }
    )
    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_name="Site",
        color_discrete_sequence=CLUSTER_PALETTE,
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=1.2, color="#FFFFFF")))
    var1, var2 = pca.explained_variance_ratio_ * 100
    fig.update_xaxes(title=f"PC1 ({var1:.1f}% variance)")
    fig.update_yaxes(title=f"PC2 ({var2:.1f}% variance)")
    return _apply_plotly_theme(fig, "PCA Projection of Transmission-Pattern Clusters")


def plot_validation_curves(eval_df: pd.DataFrame) -> go.Figure:
    """Plot Silhouette, Davies-Bouldin, and Calinski-Harabasz across k = 2..10."""
    from plotly.subplots import make_subplots

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=eval_df["k"],
            y=eval_df["silhouette"],
            mode="lines+markers",
            name="Silhouette (higher better)",
            line=dict(color="#232325", width=3),
            marker=dict(size=9, color="#F5CA44", line=dict(width=2, color="#232325")),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=eval_df["k"],
            y=eval_df["davies_bouldin"],
            mode="lines+markers",
            name="Davies-Bouldin (lower better)",
            line=dict(color="#D96B43", width=2.5, dash="dot"),
            marker=dict(size=8),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=eval_df["k"],
            y=eval_df["calinski_harabasz"],
            mode="lines+markers",
            name="Calinski-Harabasz (higher better)",
            line=dict(color="#5E8B7E", width=2.5, dash="dash"),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig.update_xaxes(title="Number of Clusters (k)", dtick=1)
    fig.update_yaxes(title_text="Silhouette / Davies-Bouldin", secondary_y=False)
    fig.update_yaxes(title_text="Calinski-Harabasz Index", secondary_y=True)
    return _apply_plotly_theme(fig, "Cluster Validation Metrics Across k = 2 to 10")


def plot_cluster_radar_chart(z_profile: pd.DataFrame) -> go.Figure:
    """Interactive Plotly radar chart comparing standardized cluster profiles."""
    features = list(z_profile.columns)
    fig = go.Figure()
    for idx, (cid, row) in enumerate(z_profile.iterrows()):
        vals = row.tolist()
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=features + [features[0]],
                fill="toself",
                name=f"Region {cid}",
                line=dict(color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)], width=2.2),
                opacity=0.75,
            )
        )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, gridcolor="rgba(30,30,32,0.12)"),
            angularaxis=dict(gridcolor="rgba(30,30,32,0.12)"),
            bgcolor="rgba(255,255,255,0.65)",
        )
    )
    return _apply_plotly_theme(fig, "Cluster Feature Profile Radar Chart (Z-Score)")


def plot_cluster_radar_or_heatmap(z_profile: pd.DataFrame) -> go.Figure:
    """Interactive heatmap of standardized z-score cluster signatures."""
    fig = px.imshow(
        z_profile,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=["#4B6B94", "#F7F6F2", "#F5CA44", "#232325"],
        labels=dict(x="Feature", y="Cluster ID", color="Z-Score"),
    )
    fig.update_yaxes(type="category")
    return _apply_plotly_theme(fig, "Standardized Cluster Signature Heatmap (Z-Score)")


def build_transmission_map(
    df: pd.DataFrame,
    cluster_col: str = "cluster_id",
) -> folium.Map:
    """Create a Folium map of sentinel sites colored by transmission-pattern cluster."""
    center_lat = float(df["latitude"].mean())
    center_lon = float(df["longitude"].mean())
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles="CartoDB positron")

    unique_clusters = sorted(df[cluster_col].unique())
    color_map = {
        c: CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)] for idx, c in enumerate(unique_clusters)
    }

    for _, row in df.iterrows():
        cid = row[cluster_col]
        color = color_map[cid]
        site_name = row.get("district", row.get("district_name", "District"))
        inc_val = row.get("incidence_per_1000", "N/A")
        eir_val = row.get("EIR", "N/A")
        anoph_val = row.get("anopheles_density", "N/A")
        archetype = row.get("transmission_archetype", f"Cluster {cid}")

        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12px;'>"
            f"<b>{site_name}</b><br>"
            f"Cluster: <b>Region {cid}</b> ({archetype})<br>"
            f"Incidence (/1000): {inc_val}<br>"
            f"EIR: {eir_val}<br>"
            f"Anopheles Density: {anoph_val}"
            f"</div>"
        )
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=7,
            color="#FFFFFF",
            weight=1.5,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{site_name} • Region {cid}",
        ).add_to(fmap)

    legend_items = ""
    for cid in unique_clusters:
        label = df.loc[df[cluster_col] == cid, "transmission_archetype"].iloc[0] if "transmission_archetype" in df.columns else f"Region {cid}"
        legend_items += (
            f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:4px;'>"
            f"<span style='width:11px;height:11px;border-radius:50%;background:{color_map[cid]};display:inline-block;'></span>"
            f"<span><b>Region {cid}</b>: {label}</span>"
            f"</div>"
        )
    legend_html = (
        "<div style='position:fixed;bottom:24px;left:24px;z-index:9999;"
        "background:rgba(255,255,255,0.92);padding:10px 14px;border-radius:12px;"
        "border:1px solid rgba(30,30,32,0.12);font-family:sans-serif;font-size:11.5px;"
        "box-shadow:0 4px 14px rgba(0,0,0,0.08);'>"
        "<div style='font-weight:700;margin-bottom:6px;color:#1E1E20;'>Transmission Regions</div>"
        f"{legend_items}</div>"
    )
    fmap.get_root().html.add_child(folium.Element(legend_html))

    return fmap


def figure_to_png_bytes(fig: plt.Figure, dpi: int = 200) -> bytes:
    """Serialize a Matplotlib figure to PNG bytes and close the figure to free memory."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_cluster_profile_png(z_profile: pd.DataFrame) -> plt.Figure:
    """Create a static Matplotlib heatmap of cluster z-score signatures for PNG/HTML export."""
    fig, ax = plt.subplots(figsize=(10.5, max(4.0, len(z_profile) * 0.95)))
    fig.patch.set_facecolor("#FAF8F2")
    ax.set_facecolor("#FAF8F2")
    cmap = sns.diverging_palette(220, 42, s=80, l=50, as_cmap=True)
    sns.heatmap(
        z_profile,
        cmap=cmap,
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        linecolor="#EFECE3",
        ax=ax,
    )
    ax.set_title("Cluster Standardized Signature (Z-Score)", fontsize=13, pad=12, color="#1E1E20")
    ax.set_ylabel("Region Cluster")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.tight_layout()
    return fig

