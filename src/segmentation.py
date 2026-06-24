"""
segmentation.py
---------------
Model 5 - Supplier Segmentation (unsupervised, K-Means)

Clusters suppliers on performance, spend, and risk to support portfolio
strategy. The resulting clusters are mapped to intuitive, Kraljic-flavored
labels (Strategic / Preferred / Transactional / At-Risk) so the output is
actionable rather than just "cluster 0..3".
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

SEGMENT_FEATURES = [
    "composite_score", "total_spend", "tco_per_unit", "geographic_risk",
    "on_time_delivery_pct", "defect_rate_pct", "single_source_risk",
]


def segment_suppliers(feats: pd.DataFrame, n_clusters: int = 4) -> dict:
    """Cluster suppliers and assign business-readable segment labels."""
    X = feats[SEGMENT_FEATURES].fillna(0.0)
    Xs = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=config.RANDOM_SEED)
    labels = km.fit_predict(Xs)
    sil = float(silhouette_score(Xs, labels)) if len(set(labels)) > 1 else float("nan")

    out = feats.copy()
    out["cluster"] = labels

    # Rank clusters by mean composite score, then map to named segments.
    order = (out.groupby("cluster")["composite_score"].mean()
             .sort_values(ascending=False).index.tolist())
    names = ["Strategic", "Preferred", "Transactional", "At-Risk"]
    mapping = {c: names[i] if i < len(names) else f"Segment {i}"
               for i, c in enumerate(order)}
    out["segment"] = out["cluster"].map(mapping)

    joblib.dump(km, config.MODELS_DIR / "segmentation_model.joblib")
    counts = out["segment"].value_counts().to_dict()
    print(f"[segmentation] silhouette={sil:.3f}  segments={counts}")
    return {"data": out, "silhouette": sil, "segment_counts": counts}
