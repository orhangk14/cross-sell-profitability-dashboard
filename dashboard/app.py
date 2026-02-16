"""Main Streamlit application entry point."""

import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(
    page_title="Cross-Sell & Profitability Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Cross-Sell & Profitability Dashboard")
st.markdown("---")

st.markdown("""
## Welcome

This dashboard provides two key analytics views:

### 📈 Cross-Sell Opportunity Dashboard
Identify which customers are most likely to adopt additional products,
which product combinations drive the highest revenue, and which segments are under-penetrated.

### 💰 Customer Profitability Dashboard
Analyze which customers are profitable vs loss-making, understand revenue and cost drivers,
and track profitability trends across segments and cohorts.

---

**👈 Select a dashboard from the sidebar to get started.**

---

### Pipeline Status
""")

# Check if data exists
from config.settings import FEATURE_DIR

cs_exists = (FEATURE_DIR / "cross_sell_features.parquet").exists()
prof_exists = (FEATURE_DIR / "profitability_features.parquet").exists()
pred_exists = (FEATURE_DIR / "cross_sell_predictions.parquet").exists()

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Cross-Sell Features", "✅ Ready" if cs_exists else "❌ Not Found")
with col2:
    st.metric("Profitability Features", "✅ Ready" if prof_exists else "❌ Not Found")
with col3:
    st.metric("Model Predictions", "✅ Ready" if pred_exists else "❌ Not Found")

if not (cs_exists and prof_exists):
    st.warning("⚠️ Data not found. Run the pipeline first:")
    st.code("python -m src.pipeline.orchestrator", language="bash")