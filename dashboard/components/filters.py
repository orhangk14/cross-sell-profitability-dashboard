"""Sidebar filter components."""

import streamlit as st
import pandas as pd


class FilterPanel:
    @staticmethod
    def customer_filters(df, key_prefix=""):
        st.sidebar.header("🔍 Filters")
        filtered = df.copy()

        if "income_band" in df.columns:
            bands = st.sidebar.multiselect(
                "Income Band", df["income_band"].unique().tolist(),
                default=df["income_band"].unique().tolist(),
                key=f"{key_prefix}_income"
            )
            filtered = filtered[filtered["income_band"].isin(bands)]

        if "region" in df.columns:
            regions = st.sidebar.multiselect(
                "Region", df["region"].unique().tolist(),
                default=df["region"].unique().tolist(),
                key=f"{key_prefix}_region"
            )
            filtered = filtered[filtered["region"].isin(regions)]

        if "credit_band" in df.columns:
            credit = st.sidebar.multiselect(
                "Credit Band", df["credit_band"].dropna().unique().tolist(),
                default=df["credit_band"].dropna().unique().tolist(),
                key=f"{key_prefix}_credit"
            )
            filtered = filtered[filtered["credit_band"].isin(credit)]

        if "age" in df.columns:
            age_range = st.sidebar.slider(
                "Age Range",
                int(df["age"].min()), int(df["age"].max()),
                (int(df["age"].min()), int(df["age"].max())),
                key=f"{key_prefix}_age"
            )
            filtered = filtered[filtered["age"].between(*age_range)]

        st.sidebar.markdown(f"**Showing {len(filtered):,} of {len(df):,} customers**")
        return filtered