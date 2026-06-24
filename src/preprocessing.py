"""
preprocessing.py
----------------
Cleaning and validation layer. In a real deployment this is where you reconcile
messy ERP extracts: dedupe purchase orders, coerce dates, repair impossible
values (negative quantities, deliveries before order dates), and flag records
that fail validation rather than silently dropping spend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_purchase_orders(pos: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the PO history.

    Returns a cleaned copy. Rows that cannot be repaired are removed and the
    count is reported so nothing disappears silently.
    """
    df = pos.copy()
    n0 = len(df)

    # Ensure datetime types.
    for col in ("order_date", "promised_date", "delivery_date"):
        df[col] = pd.to_datetime(df[col])

    # Drop exact duplicate PO ids (keep first).
    df = df.drop_duplicates(subset="po_id", keep="first")

    # Repair / drop logically impossible records.
    df = df[df["quantity"] > 0]
    df = df[df["unit_price"] > 0]
    df = df[df["delivery_date"] >= df["order_date"]]

    # Clip defect units to the number actually inspected.
    df["defect_units"] = np.minimum(df["defect_units"], df["units_inspected"])

    # Derived clean fields used everywhere downstream.
    df["defect_rate"] = df["defect_units"] / df["units_inspected"]
    df["lead_time_variance"] = df["actual_lead_days"] - df["promised_lead_days"]
    df["order_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

    n1 = len(df)
    print(f"[preprocessing] cleaned purchase_orders: kept {n1}/{n0} "
          f"({n0 - n1} dropped/repaired)")
    return df.reset_index(drop=True)


def clean_suppliers(suppliers: pd.DataFrame) -> pd.DataFrame:
    """Light validation of the supplier master table."""
    df = suppliers.copy()
    df = df.drop_duplicates(subset="supplier_id", keep="first")
    df["esg_score"] = df["esg_score"].clip(0, 100)
    df["financial_health"] = df["financial_health"].clip(0, 100)
    df["country_risk"] = df["country_risk"].clip(0, 1)
    print(f"[preprocessing] cleaned suppliers: {len(df)} rows")
    return df.reset_index(drop=True)
