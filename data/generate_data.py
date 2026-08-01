"""
generate_data.py
----------------
Generates a synthetic e-commerce transactions dataset for the
E-commerce Sales & Customer Analytics portfolio project.

The dataset is entirely synthetic (no real customers, no external
download) but is constructed with realistic structure so that the
downstream analysis notebook produces genuine, meaningful insights:

- ~5,000 orders spanning two full calendar years (2024-01-01 .. 2025-12-31)
- Seasonality: a November/December holiday spike (Black Friday /
  Cyber Monday week + general holiday shopping), plus a mild
  weekend uplift in order volume
- A pool of ~1,800 customers with a skewed (long-tail) order-count
  distribution so that a meaningful share of customers are repeat
  buyers -- this makes RFM segmentation and cohort/retention
  analysis in the notebook actually meaningful rather than trivial
- Category-appropriate price ranges, discounting that is more
  aggressive during the holiday season, and region / payment-method
  mixes with some realistic skew

Run:
    python data/generate_data.py

Output:
    data/transactions.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 5000
START_DATE = pd.Timestamp("2024-01-01")
END_DATE = pd.Timestamp("2025-12-31")
N_CUSTOMERS = 1800

OUTPUT_PATH = Path(__file__).resolve().parent / "transactions.csv"

CATEGORIES = {
    # category: (min_price, max_price)
    "Electronics": (50, 800),
    "Clothing": (15, 120),
    "Home & Kitchen": (20, 250),
    "Books": (8, 45),
    "Beauty": (10, 80),
    "Sports": (20, 200),
}
CATEGORY_WEIGHTS = [0.22, 0.24, 0.18, 0.12, 0.14, 0.10]

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.28, 0.24, 0.26, 0.22]

PAYMENT_METHODS = ["Credit Card", "Debit Card", "PayPal", "Gift Card", "Cash on Delivery"]
PAYMENT_WEIGHTS = [0.42, 0.24, 0.20, 0.08, 0.06]

DISCOUNT_LEVELS = [0, 5, 10, 15, 20, 25]
DISCOUNT_WEIGHTS_NORMAL = [0.45, 0.20, 0.15, 0.10, 0.07, 0.03]
DISCOUNT_WEIGHTS_HOLIDAY = [0.15, 0.15, 0.20, 0.20, 0.20, 0.10]


def build_daily_weights(rng: np.random.Generator) -> pd.DataFrame:
    """Builds a per-day sampling-weight series encoding seasonality:
    a weekend uplift and a November/December holiday spike (with an
    extra Black-Friday-week bump in late November).
    """
    all_days = pd.date_range(START_DATE, END_DATE, freq="D")
    weights = np.ones(len(all_days))

    for i, day in enumerate(all_days):
        w = 1.0
        # Weekend uplift: Sat/Sun see ~30% more browsing/buying
        if day.dayofweek in (5, 6):
            w *= 1.3
        # General holiday-season uplift across Nov & Dec
        if day.month == 11:
            w *= 1.5
        if day.month == 12:
            w *= 1.8
        # Black Friday / Cyber Monday week spike (~4th Thursday of Nov + 4 days)
        if day.month == 11 and 22 <= day.day <= 30:
            w *= 1.9
        # Christmas week last-minute shopping
        if day.month == 12 and 15 <= day.day <= 23:
            w *= 1.4
        # Slow post-holiday lull in early January
        if day.month == 1 and day.day <= 10:
            w *= 0.6
        weights[i] = w

    # small random noise per day so the pattern isn't perfectly mechanical
    noise = rng.normal(loc=1.0, scale=0.05, size=len(all_days))
    weights = weights * np.clip(noise, 0.8, 1.2)

    return pd.DataFrame({"date": all_days, "weight": weights})


def build_customer_pool(rng: np.random.Generator) -> np.ndarray:
    """Builds a skewed order-count distribution across the customer
    pool: most customers order once or twice, a smaller "loyal" tail
    orders many times. Returns an array of customer ids, one entry
    per order slot (length N_ORDERS), so that np.random.choice can
    assign a customer to each order in proportion to their "buying
    weight".
    """
    customer_ids = np.array([f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)])

    # Zipf-like long tail: a minority of customers are much more frequent.
    # The raw Pareto draw is capped at its 97th percentile before
    # normalizing so a single customer can't implausibly dominate the
    # whole two-year order history.
    raw_weights = rng.pareto(a=3.5, size=N_CUSTOMERS) + 0.2
    cap = np.percentile(raw_weights, 97)
    raw_weights = np.clip(raw_weights, None, cap)
    probs = raw_weights / raw_weights.sum()

    chosen_customers = rng.choice(customer_ids, size=N_ORDERS, p=probs)
    return chosen_customers


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    # 1. Sample order dates according to seasonal daily weights
    daily = build_daily_weights(rng)
    probs = daily["weight"].to_numpy()
    probs = probs / probs.sum()
    sampled_dates = rng.choice(daily["date"].to_numpy(), size=N_ORDERS, p=probs)

    # add random time-of-day component for realism
    sampled_datetimes = pd.to_datetime(sampled_dates) + pd.to_timedelta(
        rng.integers(0, 24 * 60, size=N_ORDERS), unit="m"
    )

    # 2. Assign customers (skewed -> repeat customers)
    customers = build_customer_pool(rng)

    # 3. Category
    categories = rng.choice(list(CATEGORIES.keys()), size=N_ORDERS, p=CATEGORY_WEIGHTS)

    # 4. Quantity: mostly 1-2 items, occasionally more
    quantity = rng.choice([1, 2, 3, 4, 5], size=N_ORDERS, p=[0.45, 0.28, 0.15, 0.08, 0.04])

    # 5. Unit price per category
    unit_price = np.empty(N_ORDERS)
    for cat, (lo, hi) in CATEGORIES.items():
        mask = categories == cat
        n = mask.sum()
        # lognormal-ish skew within range, then clipped to [lo, hi]
        draws = rng.uniform(lo, hi, size=n) ** 1.0
        unit_price[mask] = np.round(draws, 2)

    # 6. Discounts -- more generous during holiday months (Nov/Dec)
    months = pd.to_datetime(sampled_dates).month
    is_holiday_month = np.isin(months, [11, 12])
    discount_pct = np.empty(N_ORDERS, dtype=int)
    holiday_idx = np.where(is_holiday_month)[0]
    normal_idx = np.where(~is_holiday_month)[0]
    discount_pct[holiday_idx] = rng.choice(
        DISCOUNT_LEVELS, size=len(holiday_idx), p=DISCOUNT_WEIGHTS_HOLIDAY
    )
    discount_pct[normal_idx] = rng.choice(
        DISCOUNT_LEVELS, size=len(normal_idx), p=DISCOUNT_WEIGHTS_NORMAL
    )

    # 7. Region & payment method
    region = rng.choice(REGIONS, size=N_ORDERS, p=REGION_WEIGHTS)
    payment_method = rng.choice(PAYMENT_METHODS, size=N_ORDERS, p=PAYMENT_WEIGHTS)

    order_id = [f"ORD-{i:06d}" for i in range(1, N_ORDERS + 1)]

    df = pd.DataFrame(
        {
            "order_id": order_id,
            "customer_id": customers,
            "order_date": sampled_datetimes,
            "product_category": categories,
            "quantity": quantity,
            "unit_price": unit_price,
            "discount_pct": discount_pct,
            "region": region,
            "payment_method": payment_method,
        }
    )

    # sort chronologically like a real order export would be
    df = df.sort_values("order_date").reset_index(drop=True)

    return df


def main() -> None:
    df = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {OUTPUT_PATH}")
    print(f"Date range: {df['order_date'].min()} -> {df['order_date'].max()}")
    print(f"Unique customers: {df['customer_id'].nunique():,}")


if __name__ == "__main__":
    main()
