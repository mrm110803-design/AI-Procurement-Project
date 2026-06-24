"""
data_collection.py
------------------
Synthetic data generation that stands in for the live source systems a real
deployment would ingest (SAP/Oracle ERP, purchase-order tables, supplier master
data, quality inspection records, transportation/freight feeds, and external
risk databases such as the World Bank or FRED).

Why synthetic? A portfolio project cannot ship a customer's procurement data.
Generating realistic, internally-consistent data lets the entire pipeline run
end-to-end with zero credentials while still exercising every downstream model.
The structure of the output frames intentionally mirrors what you would pull
from real systems, so swapping in `data_collection_real.py` later is a drop-in.

Outputs:
    data/suppliers.csv        - supplier master data
    data/purchase_orders.csv  - transactional PO + quality + delivery history
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Supplier master data
# --------------------------------------------------------------------------- #
def generate_suppliers(rng: np.random.Generator) -> pd.DataFrame:
    """Create the supplier master table.

    Each supplier gets a *latent* quality/reliability profile that the PO
    generator later samples from. Downstream models never see these latent
    parameters directly - they must infer performance from observed history,
    exactly as a real analytics model would.
    """
    countries = list(config.COUNTRY_RISK.keys())
    rows = []
    for i in range(config.N_SUPPLIERS):
        country = rng.choice(countries)
        lat, lon = config.COUNTRY_COORDS[country]
        category = rng.choice(config.CATEGORIES)

        # Latent profile (hidden "true" capability of the supplier).
        reliability = float(np.clip(rng.beta(7, 1.8), 0.45, 0.99))   # drives OTD
        quality_skill = float(np.clip(rng.beta(7, 2), 0.4, 0.99)) # drives low defects
        price_index = float(np.clip(rng.normal(1.0, 0.12), 0.75, 1.4))  # vs market

        rows.append({
            "supplier_id": f"SUP-{i+1:03d}",
            "supplier_name": f"{_fake_company(rng)} {rng.choice(['Inc','GmbH','Co','Ltd','SA'])}",
            "category": category,
            "country": country,
            "lat": lat + float(rng.normal(0, 1.2)),   # jitter so markers don't stack
            "lon": lon + float(rng.normal(0, 1.2)),
            "country_risk": config.COUNTRY_RISK[country],
            "esg_score": round(float(np.clip(rng.normal(62, 16), 10, 98)), 1),
            "financial_health": round(float(np.clip(rng.normal(70, 14), 25, 99)), 1),
            "annual_capacity_units": int(rng.integers(50_000, 1_200_000)),
            # latent (kept for data generation only; dropped before modeling)
            "_reliability": reliability,
            "_quality_skill": quality_skill,
            "_price_index": price_index,
        })
    return pd.DataFrame(rows)


def _fake_company(rng: np.random.Generator) -> str:
    a = ["Apex", "Vertex", "Meridian", "Summit", "Pioneer", "Atlas", "Crest",
         "Nova", "Forge", "Pinnacle", "Cardinal", "Keystone", "Delta", "Quantum",
         "Sierra", "Granite", "Beacon", "Vanguard", "Helix", "Titan"]
    b = ["Industries", "Manufacturing", "Components", "Materials", "Logistics",
         "Supply", "Fabrication", "Chemical", "Packaging", "Systems"]
    return f"{rng.choice(a)} {rng.choice(b)}"


# --------------------------------------------------------------------------- #
# Purchase-order transactional history
# --------------------------------------------------------------------------- #
def generate_purchase_orders(suppliers: pd.DataFrame,
                             rng: np.random.Generator) -> pd.DataFrame:
    """Simulate a multi-year PO history with delivery + quality outcomes.

    A small monotonic time-trend is baked into each supplier so that the
    forward-looking risk model has genuine signal to learn (some suppliers
    quietly degrade over time, some improve).
    """
    start = pd.Timestamp("2023-01-01")
    end = start + pd.DateOffset(months=config.HISTORY_MONTHS)
    span_days = (end - start).days

    sup = suppliers.set_index("supplier_id")
    sup_ids = suppliers["supplier_id"].to_numpy()
    # Spend is concentrated (Pareto): a few suppliers win most POs.
    weights = rng.dirichlet(np.ones(len(sup_ids)) * 0.5)

    # Per-supplier drift in reliability over the horizon (-/+).
    drift = {sid: float(rng.normal(0, 0.06)) for sid in sup_ids}

    records = []
    for k in range(config.N_PURCHASE_ORDERS):
        sid = rng.choice(sup_ids, p=weights)
        s = sup.loc[sid]
        order_date = start + pd.Timedelta(days=int(rng.integers(0, span_days)))
        t_frac = (order_date - start).days / span_days     # 0..1 progress

        reliability = float(np.clip(s["_reliability"] + drift[sid] * t_frac, 0.2, 0.999))
        quality_skill = float(s["_quality_skill"])

        # Lead time depends on geography + category + noise.
        base_lead = 7 + s["country_risk"] * 40
        promised_lead = int(np.clip(rng.normal(base_lead, 5), 3, 90))
        actual_lead = int(np.clip(
            promised_lead + rng.normal((1 - reliability) * 9 - 3.5, 3.2), 2, 130))
        promised_date = order_date + pd.Timedelta(days=promised_lead)
        delivery_date = order_date + pd.Timedelta(days=actual_lead)
        on_time = int(delivery_date <= promised_date + pd.Timedelta(days=2))

        quantity = int(rng.integers(200, 12_000))
        # Unit price = category base * supplier price index * mild market noise.
        cat_base = {
            "Electronic Components": 12.0, "Raw Materials": 3.5,
            "Packaging": 1.2, "Logistics & Freight": 8.0,
            "MRO Supplies": 5.5, "Industrial Chemicals": 6.5,
        }[s["category"]]
        unit_price = round(cat_base * s["_price_index"] * float(rng.normal(1.0, 0.05)), 3)

        inspected = max(1, int(quantity * rng.uniform(0.05, 0.2)))
        defect_rate_true = np.clip((1 - quality_skill) * 0.12 + rng.normal(0, 0.01), 0, 0.5)
        defect_units = int(rng.binomial(inspected, defect_rate_true))

        freight_cost = round(quantity * unit_price * (0.03 + s["country_risk"] * 0.06), 2)

        records.append({
            "po_id": f"PO-{k+1:06d}",
            "supplier_id": sid,
            "category": s["category"],
            "order_date": order_date,
            "promised_date": promised_date,
            "delivery_date": delivery_date,
            "promised_lead_days": promised_lead,
            "actual_lead_days": actual_lead,
            "on_time": on_time,
            "quantity": quantity,
            "unit_price": unit_price,
            "line_total": round(quantity * unit_price, 2),
            "freight_cost": freight_cost,
            "units_inspected": inspected,
            "defect_units": defect_units,
        })

    return pd.DataFrame.from_records(records).sort_values("order_date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_and_save() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate both tables, persist to /data, and return them."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    suppliers = generate_suppliers(rng)
    pos = generate_purchase_orders(suppliers, rng)

    # Drop latent generation-only columns before anything else can peek at them.
    public_suppliers = suppliers.drop(columns=[c for c in suppliers.columns
                                               if c.startswith("_")])

    public_suppliers.to_csv(config.DATA_DIR / "suppliers.csv", index=False)
    pos.to_csv(config.DATA_DIR / "purchase_orders.csv", index=False)

    print(f"[data_collection] suppliers: {len(public_suppliers):>5}  "
          f"purchase_orders: {len(pos):>6}")
    return public_suppliers, pos


if __name__ == "__main__":
    build_and_save()
