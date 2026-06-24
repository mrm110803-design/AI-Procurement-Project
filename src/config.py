"""
config.py
---------
Central configuration for the AI-Powered Procurement Recommendation System.

Keeping every tunable constant in one place (random seeds, file paths, scoring
weights, risk thresholds) makes the pipeline reproducible and easy to audit -
which is exactly what a procurement organization needs for a decision-support
tool that influences sourcing dollars.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Project paths (resolved relative to the repo root, not the caller's CWD)
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
VIZ_DIR = ROOT_DIR / "visualizations"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, VIZ_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Synthetic-data generation parameters
# --------------------------------------------------------------------------- #
N_SUPPLIERS = 70
N_PURCHASE_ORDERS = 9000
HISTORY_MONTHS = 30          # length of the simulated purchasing history

CATEGORIES = [
    "Electronic Components",
    "Raw Materials",
    "Packaging",
    "Logistics & Freight",
    "MRO Supplies",
    "Industrial Chemicals",
]

# Each country carries a baseline geopolitical / logistics risk index (0-1).
# These are illustrative values for a portfolio project, not an official index.
COUNTRY_RISK = {
    "United States": 0.12, "Germany": 0.15, "Japan": 0.14, "Canada": 0.13,
    "Mexico": 0.34, "China": 0.42, "India": 0.40, "Vietnam": 0.38,
    "Brazil": 0.45, "Poland": 0.22, "Taiwan": 0.36, "South Korea": 0.20,
}

# Approximate (lat, lon) per country for the geographic risk map.
COUNTRY_COORDS = {
    "United States": (39.8, -98.6), "Germany": (51.2, 10.4),
    "Japan": (36.2, 138.3), "Canada": (56.1, -106.3),
    "Mexico": (23.6, -102.5), "China": (35.9, 104.2),
    "India": (20.6, 78.9), "Vietnam": (14.1, 108.3),
    "Brazil": (-14.2, -51.9), "Poland": (51.9, 19.1),
    "Taiwan": (23.7, 121.0), "South Korea": (35.9, 127.8),
}

# --------------------------------------------------------------------------- #
# Supplier Scorecard weights (Multi-Criteria Decision Analysis)
# Must sum to 1.0. Higher weight = more influence on the composite 0-100 score.
# These mirror the criteria a category manager would defend in a sourcing review.
# --------------------------------------------------------------------------- #
SCORECARD_WEIGHTS = {
    "cost_competitiveness": 0.22,   # lower TCO is better
    "on_time_delivery":     0.18,
    "quality":              0.18,   # low defect rate is better
    "lead_time":            0.12,   # shorter & more stable is better
    "risk":                 0.15,   # lower risk is better
    "esg":                  0.08,
    "financial_health":     0.07,
}

# Default criterion weights used by the recommendation engine. A buyer can
# override these per requisition (e.g. weight lead time heavily for a rush job).
DEFAULT_RECOMMENDATION_WEIGHTS = dict(SCORECARD_WEIGHTS)

# Service-failure label threshold for the forward-looking risk model:
# a supplier-month is flagged "1" if next month's on-time % drops below this
# OR the defect rate spikes above the second threshold.
OTD_FAILURE_THRESHOLD = 0.85
DEFECT_SPIKE_THRESHOLD = 0.06
