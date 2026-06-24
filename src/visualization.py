"""
visualization.py
----------------
Builds the executive-facing visuals as standalone, interactive Plotly HTML files
in /visualizations and /reports. Each function is self-contained so the dashboard
can be regenerated piece by piece.

Charts produced:
  * Spend by category and top suppliers
  * Supplier ranking / scorecard bar
  * Risk heat map (suppliers x risk dimensions)
  * Geographic supplier risk map
  * Kraljic-style segmentation scatter
  * A single combined executive dashboard (subplots)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import config

# A restrained, "institutional" palette - readable in a boardroom, not flashy.
SEQ = px.colors.sequential.Blues
SEGMENT_COLORS = {"Strategic": "#1b4965", "Preferred": "#5fa8d3",
                  "Transactional": "#cae9ff", "At-Risk": "#c1121f"}


def _save(fig: go.Figure, name: str, directory=config.VIZ_DIR) -> str:
    path = directory / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return str(path)


def _with_risk(feats: pd.DataFrame, risk_scores: pd.DataFrame) -> pd.DataFrame:
    """Attach risk columns only if they aren't already present (avoids _x/_y)."""
    if "risk_probability" in feats.columns:
        return feats.copy()
    return feats.merge(risk_scores, on="supplier_id", how="left")


def spend_overview(feats: pd.DataFrame) -> list[str]:
    paths = []
    by_cat = (feats.groupby("category")["total_spend"].sum()
              .sort_values(ascending=False).reset_index())
    fig = px.bar(by_cat, x="category", y="total_spend",
                 title="Spend by Category", color="total_spend",
                 color_continuous_scale=SEQ)
    fig.update_layout(yaxis_title="Total Spend ($)", coloraxis_showscale=False)
    paths.append(_save(fig, "spend_by_category"))

    top = feats.nlargest(15, "total_spend")
    fig2 = px.bar(top.sort_values("total_spend"), x="total_spend", y="supplier_name",
                  orientation="h", title="Top 15 Suppliers by Spend",
                  color="total_spend", color_continuous_scale=SEQ)
    fig2.update_layout(xaxis_title="Total Spend ($)", yaxis_title="",
                       coloraxis_showscale=False)
    paths.append(_save(fig2, "spend_by_supplier"))
    return paths


def supplier_ranking(feats: pd.DataFrame, top_n: int = 20) -> str:
    top = feats.nsmallest(top_n, "rank").sort_values("composite_score")
    fig = px.bar(top, x="composite_score", y="supplier_name", orientation="h",
                 title=f"Supplier Scorecard - Top {top_n} by Composite Score",
                 color="composite_score", color_continuous_scale="RdYlGn",
                 range_color=[40, 100])
    fig.update_layout(xaxis_title="Composite Score (0-100)", yaxis_title="",
                      coloraxis_showscale=False)
    return _save(fig, "supplier_ranking")


def risk_heatmap(feats: pd.DataFrame, risk_scores: pd.DataFrame) -> str:
    df = _with_risk(feats, risk_scores)
    df = df.nlargest(20, "total_spend")
    dims = {
        "Geographic": "geographic_risk",
        "Single-Source": "single_source_risk",
        "Financial": "financial_risk",
        "Concentration": "category_spend_share",
        "Predicted Failure": "risk_probability",
    }
    z = df[list(dims.values())].fillna(0).T.to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=df["supplier_name"], y=list(dims.keys()),
        colorscale="Reds", zmin=0, zmax=1,
        colorbar=dict(title="Risk")))
    fig.update_layout(title="Supplier Risk Heat Map (Top 20 by Spend)",
                      xaxis_tickangle=-45)
    return _save(fig, "risk_heatmap")


def geographic_risk_map(feats: pd.DataFrame, risk_scores: pd.DataFrame) -> str:
    df = _with_risk(feats, risk_scores)
    fig = px.scatter_geo(
        df, lat="lat", lon="lon", size="total_spend",
        color="risk_probability", color_continuous_scale="Reds",
        hover_name="supplier_name",
        hover_data={"country": True, "composite_score": ":.0f",
                    "risk_probability": ":.2f", "lat": False, "lon": False},
        projection="natural earth",
        title="Global Supplier Network - Spend (size) & Predicted Risk (color)")
    fig.update_layout(coloraxis_colorbar_title="Risk")
    return _save(fig, "geographic_risk_map")


def segmentation_scatter(seg_df: pd.DataFrame) -> str:
    fig = px.scatter(
        seg_df, x="total_spend", y="composite_score", color="segment",
        size="tco_per_unit", hover_name="supplier_name",
        color_discrete_map=SEGMENT_COLORS, log_x=True,
        title="Supplier Segmentation - Spend vs Performance")
    fig.update_layout(xaxis_title="Total Spend ($, log)",
                      yaxis_title="Composite Score (0-100)")
    return _save(fig, "supplier_segmentation")


def executive_dashboard(feats: pd.DataFrame, seg_df: pd.DataFrame,
                        risk_scores: pd.DataFrame) -> str:
    """One combined HTML page summarizing the whole program."""
    df = _with_risk(feats, risk_scores)
    by_cat = df.groupby("category")["total_spend"].sum().sort_values(ascending=False)
    top = df.nsmallest(10, "rank").sort_values("composite_score")

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Spend by Category", "Top 10 Suppliers (Score)",
                        "Risk Tier Mix", "Spend vs Score (by Segment)"),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "domain"}, {"type": "scatter"}]])

    fig.add_bar(x=by_cat.index, y=by_cat.values, marker_color="#1b4965", row=1, col=1)
    fig.add_bar(x=top["composite_score"], y=top["supplier_name"],
                orientation="h", marker_color="#5fa8d3", row=1, col=2)

    tier = df["risk_tier"].value_counts()
    fig.add_pie(labels=tier.index.astype(str), values=tier.values,
                marker_colors=["#2a9d8f", "#e9c46a", "#c1121f"], row=2, col=1)

    for seg, g in seg_df.groupby("segment"):
        fig.add_scatter(x=g["total_spend"], y=g["composite_score"], mode="markers",
                        name=seg, marker=dict(color=SEGMENT_COLORS.get(seg, "#888"),
                                              size=8), row=2, col=2)
    fig.update_xaxes(type="log", row=2, col=2)
    fig.update_layout(height=820, showlegend=True,
                      title_text="Executive Procurement Dashboard",
                      title_font_size=22)
    return _save(fig, "executive_dashboard", directory=config.REPORTS_DIR)
