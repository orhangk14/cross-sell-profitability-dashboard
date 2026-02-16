"""Customer Profitability Dashboard."""

import streamlit as st
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.utils.data_loader import DataLoader
from src.utils.metrics import MetricsCalculator
from dashboard.components.charts import ChartFactory
from dashboard.components.filters import FilterPanel
from dashboard.components.kpi_cards import KPICards

st.set_page_config(page_title="Profitability Dashboard", page_icon="💰", layout="wide")
st.title("💰 Customer Profitability Dashboard")

# Load data
try:
    features = DataLoader.load_features()
    prof_df = features["profitability"]
    predictions = DataLoader.load_predictions()
    segments = predictions.get("segments")
except Exception as e:
    st.error(f"Data not found. Run pipeline first.\n\nError: {e}")
    st.stop()

# Merge segments
if segments is not None:
    display_df = prof_df.merge(segments, on="customer_id", how="left")
else:
    display_df = prof_df.copy()

# Filters
filtered = FilterPanel.customer_filters(display_df, key_prefix="prof")

# KPIs
st.markdown("### Key Metrics")
kpis = MetricsCalculator.profitability_kpis(filtered)
KPICards.render_row(kpis)

st.markdown("---")

# Profit distribution
col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(
        ChartFactory.histogram(filtered, "customer_profit", "Customer Profit Distribution", color="#2ca02c"),
        use_container_width=True
    )

with col2:
    if "profitability_segment" in filtered.columns:
        seg_counts = filtered["profitability_segment"].value_counts().reset_index()
        seg_counts.columns = ["segment", "count"]
        st.plotly_chart(
            ChartFactory.pie(seg_counts, "segment", "count", "Profitability Segments"),
            use_container_width=True
        )

# Revenue vs Cost waterfall
st.markdown("### Revenue vs Cost Breakdown")
rev_components = {
    "Interest Income": filtered["interest_income"].mean(),
    "Fee Income": filtered["fee_income"].mean(),
    "Interchange": filtered["interchange_income"].mean(),
}
cost_components = {
    "Servicing": filtered["servicing_cost"].mean(),
    "Risk Cost": filtered["risk_cost"].mean(),
    "Funding": filtered["funding_cost"].mean(),
}
st.plotly_chart(
    ChartFactory.revenue_cost_waterfall(rev_components, cost_components),
    use_container_width=True
)

# Profit vs Risk
st.markdown("### Profit vs Risk")
if "risk_cost" in filtered.columns:
    st.plotly_chart(
        ChartFactory.scatter(
            filtered, "risk_cost", "customer_profit",
            color="profitability_segment" if "profitability_segment" in filtered.columns else None,
            title="Customer Profit vs Risk Cost",
            hover_data=["customer_id"]
        ),
        use_container_width=True
    )

# Segment profitability
if "segment_name" in filtered.columns:
    st.markdown("### Segment Profitability")
    seg_prof = filtered.groupby("segment_name").agg(
        avg_profit=("customer_profit", "mean"),
        avg_revenue=("total_revenue", "mean"),
        avg_cost=("total_cost", "mean"),
        count=("customer_id", "count"),
    ).reset_index().sort_values("avg_profit", ascending=False)

    st.plotly_chart(
        ChartFactory.bar(seg_prof, "segment_name", "avg_profit", "Average Profit by Segment"),
        use_container_width=True
    )
    st.dataframe(seg_prof, use_container_width=True)

# Cohort analysis
if "acquisition_cohort" in filtered.columns:
    st.markdown("### Cohort Profitability")
    cohort = filtered.groupby("acquisition_cohort").agg(
        avg_profit=("customer_profit", "mean"),
        count=("customer_id", "count"),
    ).reset_index().sort_values("acquisition_cohort")
    cohort = cohort[cohort["count"] >= 10]

    st.plotly_chart(
        ChartFactory.bar(cohort, "acquisition_cohort", "avg_profit", "Avg Profit by Acquisition Cohort"),
        use_container_width=True
    )

# Customer detail
st.markdown("### 🔎 Customer Detail")
search = st.text_input("Search Customer ID", placeholder="e.g. C000001")
if search:
    match = filtered[filtered["customer_id"].str.contains(search, case=False)]
    if not match.empty:
        st.dataframe(match.head(5), use_container_width=True)
    else:
        st.info("No matching customers found.")

# Top/Bottom customers
col1, col2 = st.columns(2)
with col1:
    st.markdown("#### Top 10 Most Profitable")
    show_cols = ["customer_id", "customer_profit", "total_revenue", "total_cost", "income_band"]
    st.dataframe(filtered.nlargest(10, "customer_profit")[show_cols], use_container_width=True)

with col2:
    st.markdown("#### Top 10 Loss-Making")
    st.dataframe(filtered.nsmallest(10, "customer_profit")[show_cols], use_container_width=True)