"""
risk_analysis.py
----------------
Model 2 - Supplier Risk Prediction (forward-looking classifier)

Predicts the probability that a supplier will have a *service failure next month*
(on-time delivery collapse or defect spike), using only trailing performance and
static attributes as features. A strict time-based train/test split prevents
target leakage and gives an honest read on predictive power.

Outputs per supplier:
    risk_probability  - calibrated-ish probability of a near-term failure
    risk_tier         - Low / Medium / High banding for the dashboard alerts
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from . import config

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:                                   # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier
    _HAS_XGB = False


RISK_FEATURES = [
    "otd_roll3", "defect_roll3", "lead_roll3", "lead_var_roll3",
    "country_risk", "financial_health", "esg_score", "po_count",
]


def train_risk_model(panel: pd.DataFrame) -> dict:
    """Train and time-split-evaluate the service-failure classifier."""
    panel = panel.sort_values("order_month").reset_index(drop=True)

    # Time-based split: last 25% of months are the hold-out (no shuffling).
    cutoff = panel["order_month"].quantile(0.75)
    train = panel[panel["order_month"] <= cutoff]
    test = panel[panel["order_month"] > cutoff]

    X_tr, y_tr = train[RISK_FEATURES].fillna(0), train["service_failure"]
    X_te, y_te = test[RISK_FEATURES].fillna(0), test["service_failure"]

    if _HAS_XGB:
        # Handle class imbalance via scale_pos_weight.
        pos = max(1, int(y_tr.sum()))
        neg = max(1, int((y_tr == 0).sum()))
        model = XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            scale_pos_weight=neg / pos,
            random_state=config.RANDOM_SEED, n_jobs=-1)
    else:                                            # pragma: no cover
        model = HistGradientBoostingClassifier(random_state=config.RANDOM_SEED)

    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "model": "XGBoost" if _HAS_XGB else "HistGradientBoosting",
        "accuracy": float(accuracy_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_te, proba)) if y_te.nunique() > 1 else float("nan"),
        "test_failure_rate": float(y_te.mean()),
    }

    joblib.dump(model, config.MODELS_DIR / "risk_model.joblib")
    print(f"[risk_analysis] risk model ({metrics['model']})  "
          f"AUC={metrics['roc_auc']:.3f}  F1={metrics['f1']:.3f}  "
          f"recall={metrics['recall']:.3f}")
    return {"model": model, "metrics": metrics}


def score_current_risk(model, panel: pd.DataFrame) -> pd.DataFrame:
    """Score each supplier's *latest* month to get a current risk probability."""
    latest = (panel.sort_values("order_month")
              .groupby("supplier_id").tail(1).copy())
    latest["risk_probability"] = model.predict_proba(
        latest[RISK_FEATURES].fillna(0))[:, 1]
    latest["risk_tier"] = pd.cut(
        latest["risk_probability"], bins=[-0.01, 0.33, 0.66, 1.01],
        labels=["Low", "Medium", "High"])
    return latest[["supplier_id", "risk_probability", "risk_tier"]]
