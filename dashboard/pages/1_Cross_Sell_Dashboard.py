"""Cross-Sell Opportunity Dashboard."""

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

st.set_page_config(page_title="Cross-Sell Dashboard", page_icon="📈", layout="wide")
st.title("📈 Cross-Sell Opportunity Dashboard")

# Load data
try:
    features = DataLoader.load_features()
    cs_df = features["cross_sell"]
    predictions = DataLoader.load_predictions()
    pred_df = predictions.get("cross_sell_predictions")
except Exception as e:
    st.error(f"Data not found. Run pipeline first: `python -m src.pipeline.orchestrator`\n\nError: {e}")
    st.stop()

# Merge predictions with features
if pred_df is not None:
    display_df = cs_df.merge(pred_df, on="customer_id", how="left")
else:
    display_df = cs_df.copy()

# Filters
filtered = FilterPanel.customer_filters(display_df, key_prefix="cs")

# KPIs
st.markdown("### Key Metrics")
kpis = MetricsCalculator.cross_sell_kpis(filtered, pred_df)
KPICards.render_row(kpis)

st.markdown("---")

# Charts
col1, col2 = st.columns(2)

with col1:
    st.plotly_chart(
        ChartFactory.histogram(filtered, "num_products", "Product Holding Distribution", nbins=10),
        use_container_width=True
    )

with col2:
    st.plotly_chart(
        ChartFactory.histogram(filtered, "product_penetration_ratio", "Penetration Ratio Distribution"),
        use_container_width=True
    )

# Propensity distribution
if "max_propensity" in filtered.columns:
    st.markdown("### Propensity Score Distribution")
    st.plotly_chart(
        ChartFactory.histogram(filtered, "max_propensity", "Cross-Sell Propensity Scores", color="#ff7f0e"),
        use_container_width=True
    )

# Segment heatmap
if "income_band" in filtered.columns and "num_products" in filtered.columns:
    st.markdown("### Segment Opportunity Heatmap")
    if "credit_band" in filtered.columns:
        st.plotly_chart(
            ChartFactory.heatmap(filtered, "income_band", "credit_band", "num_products",
                                 "Avg Products by Income & Credit Band"),
            use_container_width=True
        )

# Product recommendations
if "next_best_product" in filtered.columns:
    st.markdown("### Next Best Product Distribution")
    nbp_counts = filtered["next_best_product"].value_counts().reset_index()
    nbp_counts.columns = ["product", "count"]
    st.plotly_chart(
        ChartFactory.bar(nbp_counts, "product", "count", "Next Best Product Recommendations"),
        use_container_width=True
    )

# Customer drill-down
st.markdown("### 🔎 Customer Drill-Down")
search = st.text_input("Search Customer ID", placeholder="e.g. C000001")
if search:
    match = filtered[filtered["customer_id"].str.contains(search, case=False)]
    if not match.empty:
        st.dataframe(match.head(5), use_container_width=True)
    else:
        st.info("No matching customers found.")

# Top opportunities table
st.markdown("### Top Cross-Sell Opportunities")
if "max_propensity" in filtered.columns:
    top = filtered.nlargest(20, "max_propensity")[
        ["customer_id", "num_products", "product_penetration_ratio",
         "max_propensity", "next_best_product", "income_band", "credit_band"]
    ]
    st.dataframe(top, use_container_width=True)