"""
Sales Forecasting Dashboard — Streamlit app
Run with: streamlit run app.py
Expects train.csv (Superstore dataset) in the same folder.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("superstore.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")
    if df["Order Date"].isna().mean() > 0.3:
        df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
        df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    return df


df = load_data()

st.sidebar.title("📦 Sales Forecasting")
page = st.sidebar.radio(
    "Navigate",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)


def monthly_series(sub_df):
    return sub_df.set_index("Order Date").resample("MS")["Sales"].sum()


def sarima_forecast(series, steps=3):
    model = SARIMAX(
        series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    fc = model.get_forecast(steps=steps)
    return fc.predicted_mean, fc.conf_int(), model


# ---------------------------------------------------------------------------
# Page 1 — Sales Overview
# ---------------------------------------------------------------------------
if page == "Sales Overview":
    st.title("Sales Overview Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        yearly = df.groupby("Year")["Sales"].sum().reset_index()
        fig = px.bar(yearly, x="Year", y="Sales", title="Total Sales by Year")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        monthly = monthly_series(df).reset_index()
        monthly.columns = ["Month", "Sales"]
        fig = px.line(monthly, x="Month", y="Sales", title="Monthly Sales Trend")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sales by Region & Category")
    c1, c2 = st.columns(2)
    with c1:
        region_filter = st.multiselect(
            "Filter Region", options=df["Region"].unique(), default=list(df["Region"].unique())
        )
    with c2:
        category_filter = st.multiselect(
            "Filter Category", options=df["Category"].unique(), default=list(df["Category"].unique())
        )

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]
    grouped = filtered.groupby(["Region", "Category"])["Sales"].sum().reset_index()
    fig = px.bar(grouped, x="Region", y="Sales", color="Category", barmode="group",
                 title="Sales by Region and Category")
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2 — Forecast Explorer
# ---------------------------------------------------------------------------
elif page == "Forecast Explorer":
    st.title("Forecast Explorer")

    dim_type = st.selectbox("Select dimension type", ["Category", "Region"])
    dim_value = st.selectbox(f"Select {dim_type}", sorted(df[dim_type].unique()))
    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    sub_df = df[df[dim_type] == dim_value]
    series = monthly_series(sub_df)

    if len(series) < 12:
        st.warning("Not enough history for this segment to fit a seasonal model.")
    else:
        train_series = series.iloc[:-3] if len(series) > 15 else series
        pred, ci, model = sarima_forecast(train_series, steps=horizon)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name="Actual", mode="lines"))
        fig.add_trace(go.Scatter(x=pred.index, y=pred.values, name="Forecast", mode="lines+markers"))
        fig.add_trace(go.Scatter(
            x=list(pred.index) + list(pred.index[::-1]),
            y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
            fill="toself", fillcolor="rgba(0,100,255,0.15)", line=dict(width=0),
            name="Confidence Interval",
        ))
        fig.update_layout(title=f"{horizon}-Month Forecast — {dim_value}")
        st.plotly_chart(fig, use_container_width=True)

        if len(series) > 15:
            test_actual = series.iloc[-3:][:horizon]
            test_pred = pred.values[: len(test_actual)]
            mae = mean_absolute_error(test_actual, test_pred)
            rmse = np.sqrt(mean_squared_error(test_actual, test_pred))
            c1, c2 = st.columns(2)
            c1.metric("MAE", f"{mae:,.0f}")
            c2.metric("RMSE", f"{rmse:,.0f}")
        else:
            st.info("Segment history too short to hold out a test set for MAE/RMSE.")


# ---------------------------------------------------------------------------
# Page 3 — Anomaly Report
# ---------------------------------------------------------------------------
elif page == "Anomaly Report":
    st.title("Anomaly Report")

    weekly = df.set_index("Order Date").resample("W")["Sales"].sum().reset_index()
    weekly.columns = ["Week", "Sales"]
    weekly = weekly.set_index("Week")

    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly["iso_anomaly"] = iso.fit_predict(weekly[["Sales"]])
    weekly["iso_anomaly"] = weekly["iso_anomaly"].map({1: 0, -1: 1})

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly["Sales"], name="Weekly Sales", mode="lines"))
    anomalies = weekly[weekly["iso_anomaly"] == 1]
    fig.add_trace(go.Scatter(
        x=anomalies.index, y=anomalies["Sales"], mode="markers",
        marker=dict(color="red", size=10), name="Anomaly",
    ))
    fig.update_layout(title="Weekly Sales with Detected Anomalies (Isolation Forest)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detected Anomaly Weeks")
    st.dataframe(anomalies[["Sales"]].reset_index().rename(columns={"index": "Week"}))


# ---------------------------------------------------------------------------
# Page 4 — Product Demand Segments
# ---------------------------------------------------------------------------
elif page == "Product Demand Segments":
    st.title("Product Demand Segments")

    sub_agg = df.groupby("Sub-Category").agg(
        total_sales=("Sales", "sum"), avg_order_value=("Sales", "mean")
    ).reset_index()

    yoy = df.groupby(["Sub-Category", "Year"])["Sales"].sum().reset_index()
    yoy_pivot = yoy.pivot(index="Sub-Category", columns="Year", values="Sales")
    growth_rate = (yoy_pivot.iloc[:, -1] - yoy_pivot.iloc[:, 0]) / yoy_pivot.iloc[:, 0] * 100

    monthly_sub = df.set_index("Order Date").groupby("Sub-Category").resample("MS")["Sales"].sum().reset_index()
    volatility = monthly_sub.groupby("Sub-Category")["Sales"].std()

    sub_agg["growth_rate"] = sub_agg["Sub-Category"].map(growth_rate)
    sub_agg["volatility"] = sub_agg["Sub-Category"].map(volatility)
    sub_agg = sub_agg.dropna().reset_index(drop=True)

    features = ["total_sales", "growth_rate", "volatility", "avg_order_value"]
    X = StandardScaler().fit_transform(sub_agg[features])

    k = st.slider("Number of clusters (k)", 2, 6, 4)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    sub_agg["cluster"] = kmeans.fit_predict(X)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    sub_agg["pca1"], sub_agg["pca2"] = coords[:, 0], coords[:, 1]

    fig = px.scatter(
        sub_agg, x="pca1", y="pca2", color=sub_agg["cluster"].astype(str),
        text="Sub-Category", title="Product Sub-Category Clusters (PCA projection)",
    )
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sub-Category → Cluster Mapping")
    st.dataframe(sub_agg[["Sub-Category", "cluster"] + features].sort_values("cluster"))
