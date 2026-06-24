# AI-Powered Procurement Recommendation System

A machine-learning decision-support system that scores suppliers, predicts
near-term supplier risk, quantifies negotiable savings, segments the supply
base, and recommends the optimal supplier (or supplier mix) for a given
purchase requirement.

It runs **end-to-end with zero credentials** on realistic synthetic data, so you
can clone it and `python main.py` to see the whole pipeline work. The data-layer
modules are structured to mirror what you would pull from real systems (SAP /
Oracle ERP, PO tables, quality records, freight feeds, external risk databases),
so swapping in live connectors later is a localized change.

> **Honest framing for interviews:** the value here is a clean, defensible,
> working analytics pipeline that demonstrates the right methods — not a claim of
> production deployment at a specific company. The synthetic generator is
> intentionally noisy so the models solve a genuine, non-trivial problem.

---

## 1. Business problem

Supplier selection is hard because the "best" supplier depends on many
competing, hard-to-compare criteria — unit cost vs. total cost of ownership,
delivery reliability, quality, lead-time stability, geographic and financial
risk, capacity, ESG. Buyers often default to lowest unit price or incumbent
habit, leaving savings and service improvements on the table and concentrating
risk in single sources.

This system turns that into a structured, explainable, data-driven decision:

- **Standardize** supplier performance into a transparent 0–100 scorecard.
- **Look forward** by predicting which suppliers are likely to fail on service
  next period, so issues are caught before they hit the line.
- **Quantify** how much cost is negotiable (actual price vs. a learned
  should-cost).
- **Recommend** the best-fit supplier per requisition and optimally split large
  orders across suppliers to balance cost and risk.

---

## 2. Real-world context

Large procurement organizations and consulting practices run the same building
blocks under names like supplier scorecards, supplier rationalization, sourcing
optimization, should-cost modeling, and risk control towers. Typical uses:

- **Supplier rationalization** — segment and rank the base, consolidate spend on
  strong performers, and exit chronic underperformers.
- **Sourcing optimization** — allocate demand across qualified suppliers to
  minimize landed/total cost subject to capacity and dual-sourcing constraints.
- **Risk monitoring** — flag suppliers trending toward delivery or quality
  failure and quantify single-source / geographic exposure.

This project implements small, working versions of each.

---

## 3. System architecture

```
 Source Systems (simulated)        Data Layer            Analytics Layer            Decision & Dashboard
 --------------------------        ----------            ---------------            --------------------
 ERP / Purchase Orders     -->  data_collection  -->  feature_engineering  -->  recommendation_engine
 Supplier Master Data            preprocessing         supplier_scoring  ──┐      (TOPSIS MCDA + PuLP LP)
 Quality / Inspection            (clean+validate)      risk_analysis      ├──>  risk alerts / tiers
 Transportation / Freight                              segmentation       │      executive_report.md
 External Risk (country)                               (KPIs, TCO,        ┘      visualization (Plotly)
                                                        forward labels)           executive_dashboard.html
```

---

## 4. Data & features

**Generated source tables** (`data/`):
- `suppliers.csv` — master data: category, country, geo coordinates, country
  risk, ESG, financial health, annual capacity.
- `purchase_orders.csv` — ~9,000 PO lines over 30 months with promised/actual
  delivery dates, quantity, unit price, freight, and quality inspection results.

**Engineered features** (`feature_engineering.py`):
- *KPIs:* on-time delivery %, defect rate %, fill rate, avg & variability of lead
  time, cost variance vs. category, total spend.
- *Risk:* geographic risk, single-source risk, concentration (spend share),
  financial risk, capacity utilization.
- *Financial:* blended **Total Cost of Ownership ($/unit)** = price + freight/unit
  + cost of poor quality + late-delivery penalty.
- *Panel:* supplier-month table with **forward-looking** service-failure labels
  (next-month OTD collapse or defect spike) for honest, leakage-free training.

---

## 5. Models

| # | Model | Method | Output |
|---|-------|--------|--------|
| 1 | Supplier Performance Scoring | Weighted MCDA scorecard + RandomForest driver analysis | 0–100 composite score, ranking, importances |
| 2 | Supplier Risk Prediction | XGBoost classifier, **time-based** split | Probability + Low/Med/High tier of near-term service failure |
| 3 | Supplier Recommendation | **TOPSIS** multi-criteria ranking + **PuLP** sourcing LP | Ranked best-fit suppliers + optimal multi-supplier allocation |
| 4 | Procurement Savings | XGBoost should-cost regression | $/unit and total addressable savings by supplier |
| 5 | Supplier Segmentation | K-Means + business labels | Strategic / Preferred / Transactional / At-Risk |

*(XGBoost auto-falls back to scikit-learn `HistGradientBoosting` if XGBoost
isn't installed, so the repo always runs.)*

---

## 6. Results from the default run

These come straight from `reports/metrics.json` (deterministic, seed = 42):

- Suppliers analyzed: **67** · Spend under management: **~$366M**
- Avg on-time delivery **~92%** · Avg defect rate **~2.4%**
- Risk classifier: **ROC-AUC ~0.67–0.74** on a time-based hold-out (≈23% base
  failure rate). The label is forward-looking and deliberately noisy — this is a
  realistic, non-trivial result, not an inflated one.
- Should-cost regression: **R² ~0.98**, MAE **~$0.28/unit** → **~$6.5M**
  addressable savings flagged across the book.
- Segmentation silhouette **~0.23** across four interpretable segments.
- Demo requisition (8,000 units, Electronic Components, lead ≤ 45d): engine ranks
  best-fit suppliers via TOPSIS and the LP returns an **optimal dual-source
  split** that minimizes total TCO under a 60%-max-single-source constraint.

---

## 7. Project structure

```
procurement_ai_system/
├── data/                      # generated CSVs (source + scored outputs)
├── models/                    # persisted .joblib model artifacts
├── visualizations/            # interactive Plotly HTML charts
├── reports/                   # executive_dashboard.html, executive_report.md, metrics.json
├── notebooks/
│   └── procurement_walkthrough.ipynb   # Colab-ready narrative notebook
├── src/
│   ├── config.py              # paths, seeds, scorecard weights, thresholds
│   ├── data_collection.py     # synthetic ERP/PO/quality/risk data
│   ├── preprocessing.py       # cleaning & validation
│   ├── feature_engineering.py # KPIs, risk features, TCO, forward-label panel
│   ├── supplier_scoring.py    # Model 1 drivers + Model 4 savings
│   ├── risk_analysis.py       # Model 2 forward-looking risk classifier
│   ├── segmentation.py        # Model 5 K-Means segments
│   ├── recommendation_engine.py # Model 3 TOPSIS + PuLP allocation
│   └── visualization.py       # Plotly executive dashboards
├── requirements.txt
├── README.md
└── main.py                    # runs the full pipeline
```

---

## 8. Quickstart

```bash
git clone <your-repo-url>
cd procurement_ai_system
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python main.py
```

Then open `reports/executive_dashboard.html` and the charts in
`visualizations/`. To get a recommendation for your own requirement:

```python
from src import data_collection, preprocessing, feature_engineering as fe
from src import risk_analysis, recommendation_engine as re
from src.recommendation_engine import PurchaseRequirement
# ... build `feats` with risk_probability as main.py does ...
req = PurchaseRequirement(category="Packaging", quantity=15000, max_lead_time=30)
print(re.recommend(req, feats, top_n=5))
print(re.optimize_sourcing_allocation(req, feats))
```

---

## 9. Resume & interview material

**1-line résumé bullet**
> Built an end-to-end Python procurement analytics platform (XGBoost risk
> prediction, TOPSIS multi-criteria supplier recommendation, and PuLP sourcing
> optimization) that scores 70 suppliers, flags near-term service-failure risk,
> and quantifies ~$6.5M in addressable savings.

**3-line résumé bullet**
> - Designed a modular supplier decision-support system spanning data ingestion,
>   cleaning, feature engineering, and five models (scorecard, risk, savings,
>   recommendation, segmentation).
> - Engineered a Total-Cost-of-Ownership metric and a forward-looking,
>   leakage-free risk classifier (time-based validation, ROC-AUC ~0.7) on a
>   30-month, 9,000-line PO history.
> - Delivered a TOPSIS recommendation engine plus a PuLP linear program that
>   produces optimal, risk-diversified dual-sourcing allocations, with executive
>   Plotly dashboards and an auto-generated report.

**LinkedIn project description**
> An institutional-style procurement recommendation system. It ingests purchase
> orders, supplier master data, quality records, and risk indicators; engineers
> supplier KPIs and a blended Total Cost of Ownership; and runs five models —
> an explainable weighted scorecard, an XGBoost forward-looking risk classifier,
> a should-cost savings model, K-Means supplier segmentation, and a TOPSIS +
> linear-programming recommendation/optimization engine. Outputs include
> supplier rankings, risk tiers, geographic risk maps, a Kraljic-style
> segmentation, and an executive dashboard. Built in Python (pandas, scikit-learn,
> XGBoost, PuLP, Plotly).

**Interview explanation (30 seconds)**
> "I built a procurement decision-support system. The hard part of supplier
> selection is that 'best' depends on cost, delivery, quality, and risk all at
> once, so I combined a transparent weighted scorecard for explainability with
> ML where it adds value — an XGBoost model that predicts which suppliers will
> fail on service next month using only trailing data and a time-based split to
> avoid leakage, and a should-cost regression that flags negotiable spend. For
> the actual recommendation I used TOPSIS so buyers can re-weight criteria per
> order, and a PuLP linear program to split large orders across suppliers
> optimally while capping single-source exposure."

**STAR story**
> - **Situation:** Buyers pick suppliers on unit price and habit, missing savings
>   and concentrating risk.
> - **Task:** Build a system that recommends suppliers on total value, not just
>   price, and surfaces risk early.
> - **Action:** Engineered TCO and supplier KPIs, trained a leakage-free
>   forward-looking risk model, built a TOPSIS recommender with adjustable
>   weights, and added a PuLP optimizer for dual-sourcing; wrapped it in an
>   executive dashboard and auto-report.
> - **Result:** A reproducible pipeline that scores 70 suppliers, predicts risk
>   at ROC-AUC ~0.7, flags ~$6.5M addressable savings, and returns optimal,
>   risk-diversified sourcing allocations on demand.

---

## 10. Potential upgrades

- **Real connectors:** swap the synthetic generator for SAP/Oracle, Kaggle
  procurement datasets, World Bank/FRED risk feeds, and a maps API for true geo
  distances.
- **Deep learning / RL:** sequence models for demand and lead-time forecasting; a
  reinforcement-learning sourcing agent that learns allocation policies.
- **Enterprise:** a real-time procurement control tower, a Dash/Streamlit front
  end, and an LLM "procurement copilot" that explains recommendations and drafts
  sourcing events in natural language.
- **Modeling rigor:** probability calibration on the risk model, SHAP
  explanations, and a champion/challenger framework for ongoing evaluation.

---

*Deterministic with `RANDOM_SEED = 42`. Reference run used pandas 3.0, numpy 2.4,
scikit-learn 1.8, XGBoost 3.3, PuLP 3.3, Plotly 6.8.*
