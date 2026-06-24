"""
recommendation_engine.py
------------------------
Model 3 - Supplier Recommendation Engine

Given a purchase requirement (category, quantity, optional max lead time, and a
set of criterion weights), the engine:

  1. Filters to *eligible* suppliers (right category, enough capacity, lead-time
     constraint, and not in a critical risk state).
  2. Scores each eligible supplier with TOPSIS - a transparent Multi-Criteria
     Decision Analysis method that ranks options by closeness to the ideal
     supplier across all criteria simultaneously.
  3. Returns a ranked recommendation with a plain-language rationale.

It also exposes `optimize_sourcing_allocation()`, a PuLP linear program that
splits a large demand across multiple suppliers to minimize cost subject to
capacity and risk-diversification constraints (dual-sourcing).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pulp

from . import config


@dataclass
class PurchaseRequirement:
    category: str
    quantity: int
    max_lead_time: float | None = None          # days; None = no constraint
    max_risk_probability: float = 0.85          # exclude critical-risk suppliers
    weights: dict = field(default_factory=lambda: dict(config.DEFAULT_RECOMMENDATION_WEIGHTS))


# Criterion -> (column, benefit?) where benefit=True means higher is better.
TOPSIS_CRITERIA = {
    "cost_competitiveness": ("tco_per_unit", False),
    "on_time_delivery":     ("on_time_delivery_pct", True),
    "quality":              ("defect_rate_pct", False),
    "lead_time":            ("avg_lead_time", False),
    "risk":                 ("risk_probability", False),
    "esg":                  ("esg_score", True),
    "financial_health":     ("financial_health", True),
}


def _topsis(df: pd.DataFrame, weights: dict) -> pd.Series:
    """Vectorized TOPSIS. Returns a 0-1 closeness score per row (higher better)."""
    cols = [c for c, _ in TOPSIS_CRITERIA.values()]
    M = df[cols].astype(float).to_numpy()

    # Vector normalization (column L2 norm).
    norm = np.sqrt((M ** 2).sum(axis=0))
    norm[norm == 0] = 1.0
    N = M / norm

    w = np.array([weights[k] for k in TOPSIS_CRITERIA])
    w = w / w.sum()
    V = N * w

    # Ideal best / worst per criterion, respecting benefit vs cost direction.
    benefit = np.array([b for _, b in TOPSIS_CRITERIA.values()])
    ideal_best = np.where(benefit, V.max(axis=0), V.min(axis=0))
    ideal_worst = np.where(benefit, V.min(axis=0), V.max(axis=0))

    d_best = np.sqrt(((V - ideal_best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))
    denom = d_best + d_worst
    denom[denom == 0] = 1e-9
    return pd.Series(d_worst / denom, index=df.index)


def recommend(req: PurchaseRequirement,
              suppliers_enriched: pd.DataFrame,
              top_n: int = 5) -> pd.DataFrame:
    """Return the top-N recommended suppliers for a requirement, with rationale.

    `suppliers_enriched` must contain the KPI/feature columns plus
    `risk_probability` (joined from the risk model).
    """
    df = suppliers_enriched.copy()

    # ----- Eligibility filters ------------------------------------------------
    elig = df[df["category"] == req.category].copy()
    monthly_capacity = elig["annual_capacity_units"] / 12.0
    elig = elig[monthly_capacity >= req.quantity]
    if req.max_lead_time is not None:
        elig = elig[elig["avg_lead_time"] <= req.max_lead_time]
    elig = elig[elig["risk_probability"] <= req.max_risk_probability]

    if elig.empty:
        return pd.DataFrame(columns=["supplier_id", "supplier_name", "reason"])

    # ----- TOPSIS scoring -----------------------------------------------------
    elig["match_score"] = (_topsis(elig, req.weights) * 100).round(2)
    elig = elig.sort_values("match_score", ascending=False)

    # ----- Plain-language rationale ------------------------------------------
    def _reason(r):
        bits = []
        if r["on_time_delivery_pct"] >= 0.95:
            bits.append(f"{r['on_time_delivery_pct']*100:.0f}% on-time")
        if r["defect_rate_pct"] <= 0.03:
            bits.append(f"{r['defect_rate_pct']*100:.1f}% defects")
        if r["cost_variance_pct"] <= 0:
            bits.append(f"{abs(r['cost_variance_pct'])*100:.0f}% below category cost")
        if r["risk_probability"] <= 0.33:
            bits.append("low near-term risk")
        return "; ".join(bits) if bits else "balanced overall profile"

    elig["reason"] = elig.apply(_reason, axis=1)

    cols = ["supplier_id", "supplier_name", "country", "match_score",
            "tco_per_unit", "on_time_delivery_pct", "defect_rate_pct",
            "avg_lead_time", "risk_probability", "composite_score", "reason"]
    return elig[cols].head(top_n).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Optimization: multi-supplier sourcing allocation (dual-sourcing LP)
# --------------------------------------------------------------------------- #
def optimize_sourcing_allocation(req: PurchaseRequirement,
                                 suppliers_enriched: pd.DataFrame,
                                 max_suppliers: int = 3,
                                 min_share_each: float = 0.10) -> pd.DataFrame:
    """Minimize total TCO of fulfilling `req.quantity` across eligible suppliers.

    Constraints:
      * total allocation == required quantity
      * each supplier's allocation <= its monthly capacity
      * for risk diversification, no single supplier > 60% of the order, and any
        supplier used must take at least `min_share_each` of demand.
    Solved with PuLP (CBC). Demonstrates OR-driven sourcing optimization.
    """
    elig = suppliers_enriched[
        (suppliers_enriched["category"] == req.category) &
        (suppliers_enriched["risk_probability"] <= req.max_risk_probability)
    ].copy()
    if req.max_lead_time is not None:
        elig = elig[elig["avg_lead_time"] <= req.max_lead_time]
    elig = elig.sort_values("tco_per_unit").head(8)        # candidate pool
    if elig.empty:
        return pd.DataFrame(columns=["supplier_id", "allocation_units", "allocation_pct"])

    prob = pulp.LpProblem("sourcing_allocation", pulp.LpMinimize)
    ids = elig["supplier_id"].tolist()
    tco = dict(zip(ids, elig["tco_per_unit"]))
    cap = dict(zip(ids, (elig["annual_capacity_units"] / 12.0).astype(int)))

    qty = {i: pulp.LpVariable(f"qty_{i}", lowBound=0) for i in ids}
    used = {i: pulp.LpVariable(f"use_{i}", cat="Binary") for i in ids}

    # Objective: minimize total cost of ownership.
    prob += pulp.lpSum(qty[i] * tco[i] for i in ids)

    # Demand must be met exactly.
    prob += pulp.lpSum(qty[i] for i in ids) == req.quantity
    for i in ids:
        prob += qty[i] <= min(cap[i], req.quantity) * used[i]            # capacity + link
        prob += qty[i] <= 0.60 * req.quantity                           # no single source > 60%
        prob += qty[i] >= min_share_each * req.quantity * used[i]        # meaningful share if used
    prob += pulp.lpSum(used[i] for i in ids) <= max_suppliers

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    rows = []
    for i in ids:
        a = qty[i].value() or 0
        if a > 0.5:
            rows.append({"supplier_id": i,
                         "supplier_name": elig.set_index("supplier_id").loc[i, "supplier_name"],
                         "allocation_units": int(round(a)),
                         "allocation_pct": round(a / req.quantity * 100, 1),
                         "tco_per_unit": round(tco[i], 3)})
    out = pd.DataFrame(rows).sort_values("allocation_units", ascending=False)
    out.attrs["status"] = pulp.LpStatus[prob.status]
    out.attrs["total_cost"] = round(pulp.value(prob.objective) or 0, 2)
    return out.reset_index(drop=True)
