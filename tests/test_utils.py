"""
Unit tests for src/utils.py using small, hand-crafted DataFrames with
known-by-construction expected results (not just smoke tests).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from utils import (  # noqa: E402
    add_revenue_column,
    compute_category_summary,
    compute_cohort_retention,
    compute_monthly_revenue,
    compute_region_summary,
    compute_rfm,
)


@pytest.fixture
def small_df() -> pd.DataFrame:
    """A tiny, fully controlled transaction set:

    - CUST-A: 3 orders (Jan, Feb, Mar 2024) -> frequent, recent-ish
    - CUST-B: 1 order (Jan 2024) -> infrequent, old -> should look "at risk"/"lost"
    - CUST-C: 2 orders (Mar 2024, Mar 2024) -> moderate frequency, most recent

    Revenue is deliberately simple to hand-verify:
        revenue = quantity * unit_price * (1 - discount_pct / 100)
    """
    data = [
        # order_id, customer_id, order_date, category, qty, price, discount, region, payment
        ("ORD-1", "CUST-A", "2024-01-05", "Electronics", 1, 100.0, 0, "North", "Credit Card"),
        ("ORD-2", "CUST-A", "2024-02-10", "Electronics", 2, 50.0, 10, "North", "Credit Card"),
        ("ORD-3", "CUST-A", "2024-03-15", "Books", 1, 20.0, 0, "North", "PayPal"),
        ("ORD-4", "CUST-B", "2024-01-20", "Clothing", 1, 40.0, 25, "South", "Debit Card"),
        ("ORD-5", "CUST-C", "2024-03-01", "Beauty", 3, 10.0, 0, "East", "Gift Card"),
        ("ORD-6", "CUST-C", "2024-03-20", "Beauty", 1, 30.0, 0, "East", "Gift Card"),
    ]
    df = pd.DataFrame(
        data,
        columns=[
            "order_id",
            "customer_id",
            "order_date",
            "product_category",
            "quantity",
            "unit_price",
            "discount_pct",
            "region",
            "payment_method",
        ],
    )
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


def test_add_revenue_column_basic_formula(small_df):
    result = add_revenue_column(small_df)
    assert "revenue" in result.columns

    # ORD-2: 2 * 50.0 * (1 - 0.10) = 90.0
    ord2_revenue = result.loc[result["order_id"] == "ORD-2", "revenue"].iloc[0]
    assert ord2_revenue == pytest.approx(90.0)

    # ORD-4: 1 * 40.0 * (1 - 0.25) = 30.0
    ord4_revenue = result.loc[result["order_id"] == "ORD-4", "revenue"].iloc[0]
    assert ord4_revenue == pytest.approx(30.0)

    # ORD-1: no discount -> revenue == quantity * unit_price
    ord1_revenue = result.loc[result["order_id"] == "ORD-1", "revenue"].iloc[0]
    assert ord1_revenue == pytest.approx(100.0)


def test_add_revenue_column_does_not_mutate_input(small_df):
    original_columns = list(small_df.columns)
    _ = add_revenue_column(small_df)
    assert "revenue" not in small_df.columns
    assert list(small_df.columns) == original_columns


def test_compute_monthly_revenue_aggregation(small_df):
    monthly = compute_monthly_revenue(small_df)

    # Expected revenues per month, hand-computed:
    # Jan: ORD-1 (100.0) + ORD-4 (30.0) = 130.0
    # Feb: ORD-2 (90.0) = 90.0
    # Mar: ORD-3 (20.0) + ORD-5 (30.0) + ORD-6 (30.0) = 80.0
    jan = pd.Period("2024-01", freq="M")
    feb = pd.Period("2024-02", freq="M")
    mar = pd.Period("2024-03", freq="M")

    assert monthly.loc[jan, "revenue"] == pytest.approx(130.0)
    assert monthly.loc[feb, "revenue"] == pytest.approx(90.0)
    assert monthly.loc[mar, "revenue"] == pytest.approx(80.0)

    assert monthly.loc[jan, "orders"] == 2
    assert monthly.loc[feb, "orders"] == 1
    assert monthly.loc[mar, "orders"] == 3

    # avg_order_value = revenue / orders
    assert monthly.loc[jan, "avg_order_value"] == pytest.approx(130.0 / 2)

    # chronologically sorted
    assert list(monthly.index) == sorted(monthly.index)


def test_compute_rfm_recency_frequency_monetary(small_df):
    snapshot = pd.Timestamp("2024-04-01")
    rfm = compute_rfm(small_df, snapshot_date=snapshot)

    # Frequency: number of distinct orders per customer
    assert rfm.loc["CUST-A", "frequency"] == 3
    assert rfm.loc["CUST-B", "frequency"] == 1
    assert rfm.loc["CUST-C", "frequency"] == 2

    # Monetary: sum of revenue per customer
    # CUST-A: 100.0 + 90.0 + 20.0 = 210.0
    assert rfm.loc["CUST-A", "monetary"] == pytest.approx(210.0)
    # CUST-B: 30.0
    assert rfm.loc["CUST-B", "monetary"] == pytest.approx(30.0)
    # CUST-C: 30.0 + 30.0 = 60.0
    assert rfm.loc["CUST-C", "monetary"] == pytest.approx(60.0)

    # Recency: days between snapshot and each customer's LAST order
    # CUST-A last order 2024-03-15 -> 17 days before snapshot
    assert rfm.loc["CUST-A", "recency_days"] == (snapshot - pd.Timestamp("2024-03-15")).days
    # CUST-B last (only) order 2024-01-20
    assert rfm.loc["CUST-B", "recency_days"] == (snapshot - pd.Timestamp("2024-01-20")).days
    # CUST-C last order 2024-03-20
    assert rfm.loc["CUST-C", "recency_days"] == (snapshot - pd.Timestamp("2024-03-20")).days

    # CUST-B has the fewest orders and oldest last purchase -> should not
    # be classified as a top-tier segment
    assert rfm.loc["CUST-B", "rfm_segment"] != "Champions"

    # All rows must get a non-null segment label
    assert rfm["rfm_segment"].notna().all()


def test_compute_rfm_default_snapshot_is_day_after_max_order(small_df):
    rfm = compute_rfm(small_df)
    expected_snapshot = small_df["order_date"].max() + pd.Timedelta(days=1)
    expected_recency_c = (expected_snapshot - pd.Timestamp("2024-03-20")).days
    assert rfm.loc["CUST-C", "recency_days"] == expected_recency_c


def test_compute_cohort_retention_shape_and_values(small_df):
    retention = compute_cohort_retention(small_df)

    # CUST-A and CUST-B were both first acquired in Jan 2024 -> cohort '2024-01'
    # CUST-C was first acquired in Mar 2024 -> cohort '2024-03'
    assert "2024-01" in retention.index
    assert "2024-03" in retention.index

    # cohort index 0 (acquisition month) is always 100% retention by definition
    assert retention.loc["2024-01", 0] == pytest.approx(1.0)
    assert retention.loc["2024-03", 0] == pytest.approx(1.0)

    # Jan 2024 cohort = {CUST-A, CUST-B}. Only CUST-A orders again in Feb
    # (cohort_index 1) and Mar (cohort_index 2) -> retention = 1/2 = 0.5
    assert retention.loc["2024-01", 1] == pytest.approx(0.5)
    assert retention.loc["2024-01", 2] == pytest.approx(0.5)


def test_compute_category_summary_sorted_by_revenue(small_df):
    summary = compute_category_summary(small_df)
    # Electronics: 100.0 + 90.0 = 190.0 (highest)
    assert summary.index[0] == "Electronics"
    assert summary.loc["Electronics", "revenue"] == pytest.approx(190.0)
    # sorted descending
    assert list(summary["revenue"]) == sorted(summary["revenue"], reverse=True)


def test_compute_region_summary_sorted_by_revenue(small_df):
    summary = compute_region_summary(small_df)
    # North: CUST-A's 3 orders -> 100 + 90 + 20 = 210.0 (highest)
    assert summary.index[0] == "North"
    assert summary.loc["North", "revenue"] == pytest.approx(210.0)
    assert list(summary["revenue"]) == sorted(summary["revenue"], reverse=True)
