# E-commerce Sales & Customer Analytics

Exploratory analysis of two years of e-commerce transactions — revenue trends, category/regional performance, RFM customer segmentation, and cohort retention — built with pandas, seaborn, and matplotlib.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## About this project

This is an **exploratory data analysis (EDA) and business-insight** project — not a predictive-modeling project. It focuses on the skills a data/business analyst uses day to day: cleaning transactional data, aggregating and visualizing trends, segmenting customers (RFM), and measuring retention with cohort analysis. (A companion churn-prediction ML project lives in a separate repository.)

## Dataset

**The dataset is synthetically generated** by [`data/generate_data.py`](data/generate_data.py) — there is no external download dependency, and no real customer or transaction data is used anywhere in this project.

It is built to be realistic, not random: ~5,000 orders across a 2-year span (2024-01-01 to 2025-12-31) with

- a **November/December holiday demand spike** (plus an extra Black Friday / Cyber Monday week bump),
- a **weekend uplift** in order volume,
- a **long-tail customer base** — most customers order once or twice, but a meaningful "repeat customer" segment exists so RFM segmentation and cohort retention analysis are actually meaningful, and
- category-appropriate price ranges, holiday-season discounting, and region / payment-method mixes.

Columns: `order_id, customer_id, order_date, product_category, quantity, unit_price, discount_pct, region, payment_method`.

## Key findings

Pulled directly from the executed notebook (`notebooks/sales_analysis.ipynb`), on the committed dataset (seed = 42):

- **$1,427,822.56** in total revenue across 5,000 orders and 1,516 unique customers (avg. order value **$285.56**).
- **Holiday seasonality drives outsized revenue.** Q4 (Oct-Dec) accounts for **32.4%** of annual revenue, and November + December alone account for **25.6%** — well above their ~17-25% share of the calendar.
- **Weekend demand is meaningfully elevated.** Saturday + Sunday make up **35.7%** of weekly revenue, versus the 28.6% you'd expect under flat daily demand.
- **Electronics is a small-order-count, outsized-revenue category.** It drives **61.1%** of total revenue with an average order value (**$787.94**) roughly 3-6x every other category, despite Clothing logging more individual orders.
- **Revenue is concentrated in a small "Champions" segment.** RFM segmentation shows Champions are just **18.8%** of customers but generate **43.3%** of total revenue — a textbook Pareto pattern worth protecting with a loyalty/VIP program.
- **Regional performance is fairly balanced.** North leads ($417K) but no region is dramatically over- or under-performing relative to the others (East $359K, South $332K, West $320K).
- **Early-lifecycle retention is a weak point.** Average Month-1 retention across acquisition cohorts is only **~11.4%**, i.e. the large majority of newly acquired customers do not return the following month — a clear onboarding/re-engagement opportunity a cohort heatmap surfaces at a glance.

(Full charts, the RFM quadrant scatter, and the cohort retention heatmap are in the notebook.)

## Project structure

```
ecommerce-sales-analytics/
├── data/
│   ├── generate_data.py      # synthetic data generator (reproducible, seed=42)
│   └── transactions.csv      # generated dataset (tracked so the notebook runs out of the box)
├── src/
│   └── utils.py              # load_data, compute_rfm, compute_monthly_revenue,
│                              # compute_cohort_retention, category/region summaries
├── notebooks/
│   └── sales_analysis.ipynb  # main analysis notebook (executed, outputs saved)
├── tests/
│   └── test_utils.py         # pytest unit tests for src/utils.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

### 1. Set up the environment

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Regenerate the dataset

`data/transactions.csv` is already committed so the notebook runs out of the box, but it can be regenerated at any time (deterministic given the fixed seed):

```bash
python data/generate_data.py
```

### 3. Run the notebook

```bash
jupyter notebook notebooks/sales_analysis.ipynb
```

Or execute it end-to-end from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/sales_analysis.ipynb
```

### 4. Run the tests

```bash
pytest tests/ -v
```

## Tech stack

- **Python 3.12**
- **pandas / numpy** — data generation, cleaning, aggregation
- **matplotlib / seaborn** — visualization
- **Jupyter** — analysis notebook
- **pytest** — unit tests for the reusable analysis functions in `src/utils.py`

## Future improvements

- Validate the analysis pipeline against a real, anonymized e-commerce transaction dataset (e.g. a public Kaggle dataset) to compare against the synthetic-data findings.
- Build an interactive dashboard (Plotly Dash or Streamlit) on top of `src/utils.py` so filters (date range, category, region) update all charts live.
- Add a lightweight revenue-forecasting component (e.g. seasonal ARIMA / Prophet) as an optional companion to the descriptive analysis here.
- Expand RFM segmentation into a scheduled/repeatable "customer health" report with month-over-month segment migration tracking.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Anukrati Srivastava.
