# Intelligent Sales Forecasting System

An end-to-end time-series analytics project on the Superstore retail dataset (2015-2018, 9,800 orders) — covering exploratory analysis, forecasting model comparison, segment-level forecasting, anomaly detection, and product clustering, all wrapped in an interactive Streamlit dashboard.

## Live Dashboard / Notebook

- **Dashboard:** `streamlit run app.py`
- **Full analysis:** `analysis.ipynb`
- **Non-technical summary:** `summary.docx`

## Dataset

- Superstore sales data: 9,800 orders, 18 columns, Jan 2015 – Dec 2018
- Fields: order/ship dates, region, category, sub-category, customer segment, sales value

## Key Findings (EDA)

- **Highest-revenue category:** Technology (approx. $827K), narrowly ahead of Furniture (approx. $729K) and Office Supplies (approx. $705K)
- **Most consistent regional growth:** East (YoY growth std dev approx. 0.018) — Central, West, and South swing far more year to year (std dev 0.25–0.37)
- **Shipping time:** Approx. 3.96 days company-wide on average; region isn't a meaningful differentiator (East fastest at 3.91 days, Central slowest at 4.07 days)
- **Seasonality:** Strong and repeatable — November (approx. $87.5K avg) and December (approx. $80.4K avg) spike every year, February is the low (approx. $14.8K avg), September is a consistent secondary spike (approx. $75K avg)

## Time Series Decomposition & Stationarity

- Seasonal decomposition (additive, period=12) confirms an upward trend accelerating from 2017, with dominant, repeating Nov/Dec seasonality
- ADF test on the raw monthly series was already stationary (p = 0.0003); still validated after first-differencing (p ≈ 0.0000) to confirm robustness before modeling

## Forecasting: SARIMA vs Prophet vs XGBoost

All three models were evaluated on an identical 3-month holdout (Oct–Dec 2018) for a fair comparison:

| Model   | MAE      | RMSE     | MAPE   |
|---------|----------|----------|--------|
| XGBoost | 18,909.9 | 21,009.3 | 19.4%  |
| SARIMA  | 19,244.5 | 19,950.1 | 20.5%  |
| Prophet | 20,296.0 | 22,487.5 | 21.9%  |

**XGBoost** (lag features + rolling mean + calendar features) came out on top on MAE and MAPE, with SARIMA close behind on RMSE. Given how tight the margin is on only 45 months of training data, the read is "XGBoost edges ahead here" rather than "XGBoost is definitively better" — worth re-validating as more data comes in.

## Segment-Level Forecasting

3-month-ahead SARIMA forecasts were generated per category/region to compare relative trajectories:

| Segment          | Forecast Growth |
|------------------|-----------------|
| Technology       | +7.3%           |
| East             | -21.9%          |
| West             | -35.6%          |
| Office Supplies  | -36.1%          |
| Furniture        | -60.7%          |

Technology is the only segment trending positive. The magnitude of the other declines is treated with caution — most of these series only have ~48 monthly points, which is thin for a seasonal model with a 12-month lag term.

## Anomaly Detection

Two independent methods were run on weekly sales and cross-checked against each other:

- **Isolation Forest** flagged 11 anomalous weeks (5% contamination)
- **Z-score** (4-week rolling window, threshold ±2σ) initially flagged zero anomalies due to a self-referential baseline bug — fixed by excluding the current week from its own rolling window
- After the fix, both methods agree on 6 weeks; Z-score flags 34 additional weeks that Isolation Forest doesn't, consistent with Z-score's shorter window being more sensitive to normal week-to-week noise

Notable flagged spikes line up with known retail patterns: Black Friday/Cyber Monday (mid-to-late Nov 2018), early holiday season (early Dec 2018), and Q1 budget close-out bulk orders (late March 2015).

## Product Demand Segmentation (Clustering)

Sub-categories were clustered (KMeans, k=4 via elbow method) on total sales, growth rate, volatility, and average order value:

- **High Volume, Growing Demand** — Chairs, Phones, Binders, Storage, Tables, Accessories → maintain strong safety stock
- **Explosive Niche Growth** — Copiers only (+480% growth, highest avg order value ~$2,216) → tighten reorder cycle, watch for stock-outs
- **Low Volume, Steady Demand** — Art, Envelopes, Bookcases, Fasteners, Furnishings, Paper, Labels, Supplies, Appliances → lean stock, no urgency
- **Declining, High-Value** — Machines only (-29.8% growth) → wind down standing stock, consider clearance promos

## Dashboard (`app.py`)

A multi-page Streamlit app built on top of the same analysis:

1. **Sales Overview** — yearly/monthly trends, region × category breakdown with filters
2. **Forecast Explorer** — SARIMA-based forecasting on demand
3. **Anomaly Report** — Isolation Forest + Z-score anomaly visualization
4. **Product Demand Segments** — cluster-based product segmentation view

## Tech Stack

`pandas` · `numpy` · `matplotlib` / `seaborn` · `plotly` · `statsmodels` (SARIMA) · `prophet` · `xgboost` · `scikit-learn` (Isolation Forest, KMeans, PCA) · `streamlit`

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires `superstore.csv` in the project root (included).

## Project Structure

```
├── app.py                  # Streamlit dashboard
├── analysis.ipynb          # Full EDA + modeling notebook
├── summary.docx            # Non-technical write-up
├── superstore.csv          # Dataset
├── requirements.txt
└── *.png                   # Exported charts from the analysis
```
