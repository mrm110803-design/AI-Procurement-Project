"""
main.py
-------
End-to-end orchestration of the AI-Powered Procurement Recommendation System.

Run from the repo root:

    python main.py

Pipeline:
    1. Generate synthetic source data (suppliers + PO history)
    2. Clean & validate
    3. Engineer supplier KPIs, risk features, TCO, and the supplier-month panel
    4. Build the explainable scorecard (Model 1)
    5. Train the forward-looking risk classifier (Model 2)
    6. Train the should-cost / savings regression (Model 4)
    7. Segment suppliers (Model 5)
    8. Run the recommendation engine + sourcing optimization (Model 3) on a demo
       requisition
    9. Generate dashboards and write the executive report

All artifacts land in /data, /models, /visualizations, and /reports.
"""

from __future__ import annotations

import json
import warnings

import pandas as pd

from src import (config, data_collection, preprocessing, feature_engineering,
                 supplier_scoring, risk_analysis, segmentation,
                 recommendation_engine, visualization)
from src.recommendation_engine import PurchaseRequirement

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def run() -> dict:
    print("=" * 70)
    print("AI-POWERED PROCUREMENT RECOMMENDATION SYSTEM")
    print("=" * 70)

    # 1-2. Data + cleaning ----------------------------------------------------
    suppliers_raw, pos_raw = data_collection.build_and_save()
    pos = preprocessing.clean_purchase_orders(pos_raw)
    suppliers = preprocessing.clean_suppliers(suppliers_raw)

    # 3. Feature engineering --------------------------------------------------
    feats = feature_engineering.build_supplier_features(pos, suppliers)
    feats = feature_engineering.add_scorecard(feats)
    panel = feature_engineering.build_supplier_month_panel(pos, suppliers)
    print(f"[features] supplier feature rows: {len(feats)}  "
          f"panel rows: {len(panel)}")

    # 4. Score drivers (Model 1 explainability) -------------------------------
    drivers = supplier_scoring.explain_score_drivers(feats)
    print("[features] top score drivers:",
          ", ".join(drivers.head(3)["feature"].tolist()))

    # 5. Risk model (Model 2) -------------------------------------------------
    risk = risk_analysis.train_risk_model(panel)
    risk_scores = risk_analysis.score_current_risk(risk["model"], panel)
    feats = feats.merge(risk_scores, on="supplier_id", how="left")
    feats["risk_probability"] = feats["risk_probability"].fillna(
        feats["risk_probability"].median())
    feats["risk_tier"] = feats["risk_tier"].astype("object").fillna("Medium")

    # 6. Savings model (Model 4) ----------------------------------------------
    savings = supplier_scoring.train_savings_model(pos, suppliers)

    # 7. Segmentation (Model 5) -----------------------------------------------
    seg = segmentation.segment_suppliers(feats)
    seg_df = seg["data"]

    # 8. Recommendation + optimization (Model 3) ------------------------------
    req = PurchaseRequirement(category="Electronic Components", quantity=8000,
                              max_lead_time=45)
    recs = recommendation_engine.recommend(req, feats, top_n=5)
    alloc = recommendation_engine.optimize_sourcing_allocation(req, feats)
    print("\n[recommendation] Demo requisition:",
          f"{req.quantity:,} units of '{req.category}' (lead <= {req.max_lead_time}d)")
    if not recs.empty:
        print("[recommendation] Top pick:",
              f"{recs.iloc[0]['supplier_name']} "
              f"(match {recs.iloc[0]['match_score']:.1f}) - {recs.iloc[0]['reason']}")
    print(f"[recommendation] Optimized split across {len(alloc)} suppliers "
          f"(status={alloc.attrs.get('status')}, "
          f"total TCO=${alloc.attrs.get('total_cost', 0):,.0f})")

    # 9. Visuals + report -----------------------------------------------------
    viz_paths = []
    viz_paths += visualization.spend_overview(feats)
    viz_paths.append(visualization.supplier_ranking(feats))
    viz_paths.append(visualization.risk_heatmap(feats, risk_scores))
    viz_paths.append(visualization.geographic_risk_map(feats, risk_scores))
    viz_paths.append(visualization.segmentation_scatter(seg_df))
    dashboard = visualization.executive_dashboard(feats, seg_df, risk_scores)
    print(f"[viz] generated {len(viz_paths) + 1} interactive charts")

    # Persist key tables.
    feats.to_csv(config.DATA_DIR / "supplier_features_scored.csv", index=False)
    seg_df[["supplier_id", "supplier_name", "segment", "composite_score",
            "total_spend"]].to_csv(config.DATA_DIR / "supplier_segments.csv",
                                   index=False)
    recs.to_csv(config.REPORTS_DIR / "demo_recommendation.csv", index=False)

    _write_executive_report(feats, risk, savings, seg, drivers, recs, alloc, req)

    metrics = {
        "risk_model": risk["metrics"],
        "savings_model": savings["metrics"],
        "segmentation": {"silhouette": seg["silhouette"],
                         "counts": seg["segment_counts"]},
        "n_suppliers": int(len(feats)),
        "total_spend": float(feats["total_spend"].sum()),
    }
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n[done] artifacts written to /data, /models, /visualizations, /reports")
    print("=" * 70)
    return metrics


def _write_executive_report(feats, risk, savings, seg, drivers, recs, alloc, req):
    """Write a concise markdown executive summary to /reports."""
    m = risk["metrics"]
    sm = savings["metrics"]
    top5 = feats.nsmallest(5, "rank")[["supplier_name", "composite_score",
                                       "on_time_delivery_pct", "defect_rate_pct"]]
    high_risk = feats[feats["risk_tier"] == "High"].nlargest(
        5, "total_spend")[["supplier_name", "total_spend", "risk_probability"]]

    lines = [
        "# Executive Procurement Report",
        "",
        "*Generated by the AI-Powered Procurement Recommendation System "
        "(synthetic-data portfolio build).*",
        "",
        "## Program Snapshot",
        f"- Suppliers analyzed: **{len(feats)}**",
        f"- Total spend under management: **${feats['total_spend'].sum():,.0f}**",
        f"- Average on-time delivery: **{feats['on_time_delivery_pct'].mean()*100:.1f}%**",
        f"- Average defect rate: **{feats['defect_rate_pct'].mean()*100:.2f}%**",
        f"- Estimated addressable savings: "
        f"**${sm['total_addressable_savings']:,.0f}**",
        "",
        "## Model Performance",
        f"- Risk classifier ({m['model']}): ROC-AUC **{m['roc_auc']:.3f}**, "
        f"F1 **{m['f1']:.3f}**, recall **{m['recall']:.3f}** "
        f"(time-based hold-out, base failure rate {m['test_failure_rate']*100:.0f}%)",
        f"- Should-cost regression ({sm['model']}): R^2 **{sm['r2']:.3f}**, "
        f"MAE **${sm['mae']:.3f}/unit**",
        f"- Segmentation silhouette: **{seg['silhouette']:.3f}**",
        "",
        "## Top Suppliers (Composite Scorecard)",
        top5.to_markdown(index=False),
        "",
        "## Highest-Risk Critical Suppliers",
        (high_risk.to_markdown(index=False) if not high_risk.empty
         else "_No suppliers currently in the High risk tier._"),
        "",
        f"## Demo Recommendation - {req.quantity:,} units of {req.category}",
        (recs[["supplier_name", "match_score", "tco_per_unit",
               "on_time_delivery_pct", "reason"]].to_markdown(index=False)
         if not recs.empty else "_No eligible suppliers for this requirement._"),
        "",
        "### Optimized Dual-Sourcing Allocation",
        (alloc[["supplier_name", "allocation_units", "allocation_pct",
                "tco_per_unit"]].to_markdown(index=False)
         if not alloc.empty else "_Optimization returned no allocation._"),
        "",
        "## What Drives the Score",
        "Top factors learned from the scorecard: "
        + ", ".join(f"`{r.feature}`" for r in drivers.head(4).itertuples()) + ".",
    ]
    (config.REPORTS_DIR / "executive_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    run()
