"""
utils.py
--------
Reusable, unit-tested data-analysis helpers for the E-commerce Sales &
Customer Analytics project. Kept separate from the notebook so the
core logic is importable, testable, and reviewable as plain Python.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "transactions.csv"


def load_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Loads the transactions CSV and applies basic cleaning /
    type coercion:

    - parses order_date as datetime
    - derives `revenue` = quantity * unit_price * (1 - discount_pct / 100)
    - drops exact duplicate rows
    - drops rows with nulls in required columns

    Parameters
    ----------
    path : Optional[Path]
        Path to the transactions CSV. Defaults to data/transactions.csv
        relative to the project root.

    Returns
    -------
    pd.DataFrame
    """
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    df = pd.read_csv(csv_path, parse_dates=["order_date"])

    required_cols = [
        "order_id",
        "customer_id",
        "order_date",
        "product_category",
        "quantity",
        "unit_price",
        "discount_pct",
    ]
    df = df.dropna(subset=required_cols)
    df = df.drop_duplicates()

    df = add_revenue_column(df)
    return df


def add_revenue_column(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a `revenue` column computed as quantity * unit_price *
    (1 - discount_pct / 100). Returns a new DataFrame (does not
    mutate the input in place).
    """
    out = df.copy()
    out["revenue"] = (
        out["quantity"] * out["unit_price"] * (1 - out["discount_pct"] / 100.0)
    )
    return out


def compute_monthly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates total revenue, order count, and average order value
    by calendar month.

    Returns a DataFrame indexed by month (Period[M]) with columns:
    ['revenue', 'orders', 'avg_order_value'], sorted chronologically.
    """
    if "revenue" not in df.columns:
        df = add_revenue_column(df)

    working = df.copy()
    working["month"] = working["order_date"].dt.to_period("M")

    monthly = working.groupby("month").agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique"),
    )
    monthly["avg_order_value"] = monthly["revenue"] / monthly["orders"]
    monthly = monthly.sort_index()
    return monthly


def compute_rfm(df: pd.DataFrame, snapshot_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Computes Recency, Frequency, and Monetary (RFM) metrics per
    customer, plus 1-5 quintile scores and a simple rule-based
    segment label.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain customer_id, order_date, order_id, and either
        a `revenue` column or the raw quantity/unit_price/discount_pct
        columns needed to derive it.
    snapshot_date : Optional[pd.Timestamp]
        The reference "today" used to compute recency. Defaults to
        one day after the max order_date in the data.

    Returns
    -------
    pd.DataFrame indexed by customer_id with columns:
        recency_days, frequency, monetary,
        r_score, f_score, m_score, rfm_segment
    """
    if "revenue" not in df.columns:
        df = add_revenue_column(df)

    if snapshot_date is None:
        snapshot_date = df["order_date"].max() + pd.Timedelta(days=1)

    grouped = df.groupby("customer_id").agg(
        last_order_date=("order_date", "max"),
        frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"),
    )
    grouped["recency_days"] = (snapshot_date - grouped["last_order_date"]).dt.days
    grouped = grouped.drop(columns=["last_order_date"])

    # Quintile scores. Recency: lower is better -> reverse labels.
    # Use rank-based qcut to gracefully handle duplicate edges / small samples.
    def safe_qcut_score(series: pd.Series, ascending_is_better: bool) -> pd.Series:
        n_unique = series.nunique()
        bins = min(5, n_unique) if n_unique > 0 else 1
        if bins < 2:
            return pd.Series(3, index=series.index)
        ranked = series.rank(method="first")
        scores = pd.qcut(ranked, q=bins, labels=False) + 1
        if not ascending_is_better:
            scores = (bins + 1) - scores
        # rescale to a 1-5 range regardless of `bins`
        scores = np.ceil(scores * (5.0 / bins)).astype(int)
        scores = scores.clip(lower=1, upper=5)
        return scores

    grouped["r_score"] = safe_qcut_score(grouped["recency_days"], ascending_is_better=False)
    grouped["f_score"] = safe_qcut_score(grouped["frequency"], ascending_is_better=True)
    grouped["m_score"] = safe_qcut_score(grouped["monetary"], ascending_is_better=True)

    grouped["rfm_segment"] = grouped.apply(_segment_customer, axis=1)

    return grouped[
        ["recency_days", "frequency", "monetary", "r_score", "f_score", "m_score", "rfm_segment"]
    ]


def _segment_customer(row: pd.Series) -> str:
    """Simple, explainable rule-based RFM segmentation used for the
    quadrant visualization in the notebook.
    """
    r, f, m = row["r_score"], row["f_score"], row["m_score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal Customers"
    if r >= 4 and f <= 2:
        return "New Customers"
    if r <= 2 and f >= 4:
        return "At Risk"
    if r <= 2 and f <= 2 and m <= 2:
        return "Lost"
    return "Needs Attention"


def compute_cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Builds a monthly acquisition-cohort retention table.

    Each customer is assigned to a cohort = the calendar month of
    their first order. For every cohort, we compute the share of
    that cohort's customers who placed at least one order in each
    subsequent "cohort index" month (0 = acquisition month, 1 = one
    month later, etc.).

    Returns
    -------
    pd.DataFrame
        Rows = cohort month (as string, e.g. '2024-01'), columns =
        cohort index (0, 1, 2, ...), values = retention rate in
        [0, 1]. Cell (cohort, 0) is always 1.0 by definition.
    """
    working = df.copy()
    working["order_month"] = working["order_date"].dt.to_period("M")

    first_purchase = working.groupby("customer_id")["order_month"].min().rename("cohort_month")
    working = working.join(first_purchase, on="customer_id")

    working["cohort_index"] = (
        (working["order_month"].dt.year - working["cohort_month"].dt.year) * 12
        + (working["order_month"].dt.month - working["cohort_month"].dt.month)
    )

    cohort_data = (
        working.groupby(["cohort_month", "cohort_index"])["customer_id"]
        .nunique()
        .reset_index()
    )

    cohort_pivot = cohort_data.pivot(
        index="cohort_month", columns="cohort_index", values="customer_id"
    )

    cohort_sizes = cohort_pivot.iloc[:, 0]
    retention = cohort_pivot.divide(cohort_sizes, axis=0)
    retention.index = retention.index.astype(str)

    return retention


def compute_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, order count, and average order value by product
    category, sorted by revenue descending.
    """
    if "revenue" not in df.columns:
        df = add_revenue_column(df)

    summary = df.groupby("product_category").agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique"),
    )
    summary["avg_order_value"] = summary["revenue"] / summary["orders"]
    return summary.sort_values("revenue", ascending=False)


def compute_region_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, order count, and average order value by region,
    sorted by revenue descending.
    """
    if "revenue" not in df.columns:
        df = add_revenue_column(df)

    summary = df.groupby("region").agg(
        revenue=("revenue", "sum"),
        orders=("order_id", "nunique"),
    )
    summary["avg_order_value"] = summary["revenue"] / summary["orders"]
    return summary.sort_values("revenue", ascending=False)
