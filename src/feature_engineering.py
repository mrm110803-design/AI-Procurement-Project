"""
feature_engineering.py
----------------------
Transforms cleaned transactional data into the analytical features that drive
every model:

  * Supplier-level KPIs        - OTD %, defect %, fill rate, lead-time stats,
                                 cost variance vs category, total spend.
  * Risk features              - geographic risk, single-source / concentration
                                 risk, capacity utilization, financial risk.
  * Total Cost of Ownership    - unit price + landed freight + quality cost +
                                 late-delivery penalty, blended to a $/unit TCO.
  * Supplier-month panel       - a time-indexed table with a *forward-looking*
                                 service-failure label for the risk model
                                 (no target leakage: the label is next month's
                                 outcome, features are trailing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Supplier-level KPI table (one row per supplier)
# --------------------------------------------------------------------------- #
def build_supplier_features(pos: pd.DataFrame,
                            suppliers: pd.DataFrame) -> pd.DataFrame:
    """Aggregate PO history into a supplier feature/KPI table."""
    g = pos.groupby("supplier_id")

    kpi = pd.DataFrame({
        "po_count": g.size(),
        "total_spend": g["line_total"].sum(),
        "total_freight": g["freight_cost"].sum(),
        "avg_unit_price": g["unit_price"].mean(),
        "on_time_delivery_pct": g["on_time"].mean(),
        "defect_rate_pct": g["defect_rate"].mean(),
        "avg_lead_time": g["actual_lead_days"].mean(),
        "lead_time_variability": g["actual_lead_days"].std().fillna(0.0),
        "avg_lead_variance": g["lead_time_variance"].mean(),
        "total_units": g["quantity"].sum(),
    }).reset_index()

    # Fill rate proxy: share of POs delivered on time AND within defect tolerance.
    pos = pos.assign(_clean_fill=((pos["on_time"] == 1) &
                                  (pos["defect_rate"] <= 0.05)).astype(int))
    kpi["fill_rate"] = pos.groupby("supplier_id")["_clean_fill"].mean().values

    # Merge static supplier attributes.
    feats = kpi.merge(suppliers, on="supplier_id", how="left")

    # ----- Cost variance vs category median (negative = cheaper than peers) ---
    cat_median = feats.groupby("category")["avg_unit_price"].transform("median")
    feats["cost_variance_pct"] = (feats["avg_unit_price"] - cat_median) / cat_median

    # ----- Risk features ------------------------------------------------------
    feats["geographic_risk"] = feats["country_risk"]

    # Concentration risk: this supplier's share of total spend within its category.
    cat_spend = feats.groupby("category")["total_spend"].transform("sum")
    feats["category_spend_share"] = feats["total_spend"] / cat_spend
    # Single-source risk: high if few suppliers serve this category.
    n_in_cat = feats.groupby("category")["supplier_id"].transform("count")
    feats["single_source_risk"] = 1.0 / n_in_cat

    feats["financial_risk"] = 1 - feats["financial_health"] / 100.0
    feats["capacity_utilization"] = np.clip(
        feats["total_units"] / feats["annual_capacity_units"]
        * (12 / config.HISTORY_MONTHS), 0, 1.5)

    # ----- Total Cost of Ownership ($/unit) -----------------------------------
    # Base price + freight per unit + cost of poor quality + late-delivery cost.
    freight_per_unit = feats["total_freight"] / feats["total_units"]
    quality_cost = feats["avg_unit_price"] * feats["defect_rate_pct"] * 1.5
    late_penalty = feats["avg_unit_price"] * (1 - feats["on_time_delivery_pct"]) * 0.10
    feats["tco_per_unit"] = (feats["avg_unit_price"] + freight_per_unit
                             + quality_cost + late_penalty)

    return feats


# --------------------------------------------------------------------------- #
# 0-100 normalized scorecard sub-scores + composite (MCDA / weighted scoring)
# --------------------------------------------------------------------------- #
def add_scorecard(feats: pd.DataFrame) -> pd.DataFrame:
    """Add normalized 0-100 sub-scores and a weighted composite performance score.

    Normalization is done *within category* for cost so suppliers compete against
    relevant peers, and globally for delivery/quality/risk. This is the
    deterministic, fully-explainable scorecard a category manager would present;
    the ML models complement (not replace) it.
    """
    df = feats.copy()

    def _minmax(s, invert=False):
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-9:
            base = pd.Series(50.0, index=s.index)
        else:
            base = (s - lo) / (hi - lo) * 100
        return 100 - base if invert else base

    df["score_cost"] = _minmax(df["tco_per_unit"], invert=True)
    df["score_on_time"] = df["on_time_delivery_pct"] * 100
    df["score_quality"] = (1 - df["defect_rate_pct"].clip(0, 0.3) / 0.3) * 100
    # Combine speed and stability of lead time.
    lt = _minmax(df["avg_lead_time"], invert=True)
    ltv = _minmax(df["lead_time_variability"], invert=True)
    df["score_lead_time"] = 0.6 * lt + 0.4 * ltv
    risk_blend = (0.5 * df["geographic_risk"] + 0.3 * df["single_source_risk"]
                  + 0.2 * df["financial_risk"])
    df["score_risk"] = _minmax(risk_blend, invert=True)
    df["score_esg"] = df["esg_score"]
    df["score_financial_health"] = df["financial_health"]

    w = config.SCORECARD_WEIGHTS
    df["composite_score"] = (
        w["cost_competitiveness"] * df["score_cost"]
        + w["on_time_delivery"] * df["score_on_time"]
        + w["quality"] * df["score_quality"]
        + w["lead_time"] * df["score_lead_time"]
        + w["risk"] * df["score_risk"]
        + w["esg"] * df["score_esg"]
        + w["financial_health"] * df["score_financial_health"]
    ).round(2)

    df["rank"] = df["composite_score"].rank(ascending=False, method="min").astype(int)
    return df


# --------------------------------------------------------------------------- #
# Supplier-month panel with forward-looking service-failure label
# --------------------------------------------------------------------------- #
def build_supplier_month_panel(pos: pd.DataFrame,
                               suppliers: pd.DataFrame) -> pd.DataFrame:
    """Time-indexed panel for the forward-looking risk classifier.

    For each (supplier, month) we compute trailing performance and label whether
    the *next* month is a service failure (OTD collapse or defect spike). Because
    the label looks forward and features look backward, a time-based split gives
    an honest estimate of predictive power - no leakage.
    """
    pos = pos.copy()
    grp = pos.groupby(["supplier_id", "order_month"])

    panel = grp.agg(
        otd=("on_time", "mean"),
        defect=("defect_rate", "mean"),
        lead=("actual_lead_days", "mean"),
        lead_var=("actual_lead_days", "std"),
        spend=("line_total", "sum"),
        po_count=("po_id", "count"),
    ).reset_index()
    panel["lead_var"] = panel["lead_var"].fillna(0.0)

    panel = panel.merge(
        suppliers[["supplier_id", "country_risk", "financial_health", "esg_score"]],
        on="supplier_id", how="left")

    panel = panel.sort_values(["supplier_id", "order_month"])

    # Trailing 3-month rolling features (shifted so current month is included
    # but the LABEL is strictly the following month).
    for col in ("otd", "defect", "lead", "lead_var"):
        panel[f"{col}_roll3"] = (
            panel.groupby("supplier_id")[col]
            .transform(lambda s: s.rolling(3, min_periods=1).mean()))

    # Forward label: next month's OTD / defect.
    panel["next_otd"] = panel.groupby("supplier_id")["otd"].shift(-1)
    panel["next_defect"] = panel.groupby("supplier_id")["defect"].shift(-1)
    panel = panel.dropna(subset=["next_otd", "next_defect"])

    panel["service_failure"] = (
        (panel["next_otd"] < config.OTD_FAILURE_THRESHOLD)
        | (panel["next_defect"] > config.DEFECT_SPIKE_THRESHOLD)
    ).astype(int)

    return panel.reset_index(drop=True)
