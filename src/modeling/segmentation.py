"""Customer segmentation using clustering."""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from config.settings import model_config, MODEL_DIR

logger = logging.getLogger(__name__)


class CustomerSegmentation:
    def __init__(self, n_clusters=None):
        self.n_clusters = n_clusters or model_config.n_clusters
        self.model = None
        self.scaler = None
        self.feature_cols = []

    def fit_predict(self, profitability_df):
        logger.info(f"Running customer segmentation (k={self.n_clusters})...")

        self.feature_cols = [
            "total_revenue", "total_cost", "customer_profit",
            "interest_income", "fee_income", "servicing_cost", "risk_cost"
        ]
        available = [c for c in self.feature_cols if c in profitability_df.columns]
        self.feature_cols = available

        X = profitability_df[self.feature_cols].fillna(0).values

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model = KMeans(
            n_clusters=self.n_clusters, random_state=model_config.random_seed, n_init=10
        )
        labels = self.model.fit_predict(X_scaled)

        result = profitability_df[["customer_id"]].copy()
        result["segment"] = labels

        # Name segments by avg profit
        segment_profit = profitability_df.copy()
        segment_profit["segment"] = labels
        avg_profit = segment_profit.groupby("segment")["customer_profit"].mean().sort_values()

        name_map = {}
        names = ["Budget Conscious", "Cost Sensitive", "Stable Core", "Growing Value", "Premium"]
        for i, (seg_id, _) in enumerate(avg_profit.items()):
            name_map[seg_id] = names[min(i, len(names) - 1)]

        result["segment_name"] = result["segment"].map(name_map)

        logger.info(f"Segmentation complete. Distribution:\n{result['segment_name'].value_counts()}")
        return result

    def save(self, path=None):
        path = path or str(MODEL_DIR / "segmentation.joblib")
        joblib.dump({
            "model": self.model, "scaler": self.scaler, "feature_cols": self.feature_cols
        }, path)

    def load(self, path=None):
        path = path or str(MODEL_DIR / "segmentation.joblib")
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.feature_cols = data["feature_cols"]