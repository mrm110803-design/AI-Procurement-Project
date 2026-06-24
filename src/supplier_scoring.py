"""
supplier_scoring.py
-------------------
Model 1 - Supplier Performance Scoring (explainable, ML-augmented)
Model 4 - Procurement Savings / Should-Cost Regression

The deterministic weighted scorecard lives in feature_engineering.add_scorecard().
Here we add two ML layers on top:

  1. A tree model that *learns which KPIs drive* the composite score, producing
     feature importances you can show an executive ("on-time delivery and TCO
     explain most of our supplier ranking").

  2. A "should-cost" regression that predicts a fair unit price from supplier and
     category features. The gap between what we actually pay and the model's
     should-cost estimate quantifies negotiable savings potential.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from . import config

# XGBoost if available, otherwise a strong sklearn fallback so the repo always runs.
try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:                                   # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingRegressor
    _HAS_XGB = False


SCORE_DRIVERS = [
    "tco_per_unit", "on_time_delivery_pct", "defect_rate_pct", "avg_lead_time",
    "lead_time_variability", "geographic_risk", "single_source_risk",
    "financial_risk", "esg_score",
]


def explain_score_drivers(feats: pd.DataFrame) -> pd.DataFrame:
    """Fit a RandomForest to predict the composite score and return importances."""
    X = feats[SCORE_DRIVERS].fillna(0.0)
    y = feats["composite_score"]
    rf = RandomForestRegressor(n_estimators=300, random_state=config.RANDOM_SEED,
                               n_jobs=-1)
    rf.fit(X, y)
    imp = (pd.DataFrame({"feature": SCORE_DRIVERS,
                         "importance": rf.feature_importances_})
           .sort_values("importance", ascending=False)
           .reset_index(drop=True))
    joblib.dump(rf, config.MODELS_DIR / "score_driver_model.joblib")
    return imp


# --------------------------------------------------------------------------- #
# Should-cost / savings regression (Model 4)
# --------------------------------------------------------------------------- #
SAVINGS_FEATURES = [
    "quantity", "promised_lead_days", "country_risk", "financial_health",
    "esg_score", "category_code",
]


def train_savings_model(pos: pd.DataFrame, suppliers: pd.DataFrame) -> dict:
    """Predict a fair ("should-cost") unit price; derive savings potential.

    Trained at the PO line level. Savings potential for a line = max(0, actual
    price - predicted should-cost). Aggregated to supplier/category, this points
    category managers at the biggest negotiation opportunities.
    """
    df = pos.merge(
        suppliers[["supplier_id", "country_risk", "financial_health", "esg_score"]],
        on="supplier_id", how="left").copy()
    df["category_code"] = df["category"].astype("category").cat.codes

    X = df[SAVINGS_FEATURES]
    y = df["unit_price"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=config.RANDOM_SEED)

    if _HAS_XGB:
        model = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9,
                             random_state=config.RANDOM_SEED, n_jobs=-1)
    else:                                            # pragma: no cover
        model = HistGradientBoostingRegressor(random_state=config.RANDOM_SEED)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    metrics = {
        "model": "XGBoost" if _HAS_XGB else "HistGradientBoosting",
        "mae": float(mean_absolute_error(y_te, pred)),
        "r2": float(r2_score(y_te, pred)),
    }

    # Savings opportunity across the full book of business.
    df["should_cost"] = model.predict(X)
    df["savings_per_unit"] = (df["unit_price"] - df["should_cost"]).clip(lower=0)
    df["savings_dollars"] = df["savings_per_unit"] * df["quantity"]
    savings_by_supplier = (df.groupby("supplier_id")["savings_dollars"]
                           .sum().sort_values(ascending=False))

    joblib.dump(model, config.MODELS_DIR / "savings_model.joblib")
    metrics["total_addressable_savings"] = float(df["savings_dollars"].sum())
    print(f"[supplier_scoring] savings model ({metrics['model']})  "
          f"R2={metrics['r2']:.3f}  MAE=${metrics['mae']:.3f}/unit  "
          f"addressable=${metrics['total_addressable_savings']:,.0f}")
    return {"metrics": metrics, "savings_by_supplier": savings_by_supplier}
