"""KPI calculation utilities."""

import pandas as pd
import numpy as np


class MetricsCalculator:
    """Calculates dashboard KPIs from feature tables."""

    @staticmethod
    def cross_sell_kpis(features_df, predictions_df=None):
        kpis = {}
        kpis["total_customers"] = len(features_df)
        kpis["avg_products_per_customer"] = round(features_df["num_products"].mean(), 2)
        kpis["avg_penetration_ratio"] = round(features_df["product_penetration_ratio"].mean() * 100, 1)

        if predictions_df is not None and "max_propensity" in predictions_df.columns:
            kpis["avg_propensity"] = round(predictions_df["max_propensity"].mean(), 3)
            kpis["high_propensity_customers"] = int((predictions_df["max_propensity"] > 0.7).sum())

        return kpis

    @staticmethod
    def profitability_kpis(prof_df):
        kpis = {}
        kpis["total_customers"] = len(prof_df)
        kpis["avg_profit"] = round(prof_df["customer_profit"].mean(), 2)
        kpis["median_profit"] = round(prof_df["customer_profit"].median(), 2)
        kpis["total_profit"] = round(prof_df["customer_profit"].sum(), 2)
        kpis["pct_profitable"] = round((prof_df["customer_profit"] > 0).mean() * 100, 1)
        kpis["pct_loss_making"] = round((prof_df["customer_profit"] < 0).mean() * 100, 1)
        kpis["avg_revenue"] = round(prof_df["total_revenue"].mean(), 2)
        kpis["avg_cost"] = round(prof_df["total_cost"].mean(), 2)
        kpis["avg_clv"] = round(prof_df["clv_proxy"].mean(), 2)
        return kpis