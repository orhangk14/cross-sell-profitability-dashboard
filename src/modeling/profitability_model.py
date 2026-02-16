"""Profitability prediction model."""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
import logging
from config.settings import model_config, MODEL_DIR

logger = logging.getLogger(__name__)


class ProfitabilityModel:
    def __init__(self):
        self.model = None
        self.feature_cols = []
        self.encoders = {}

    def train(self, profitability_df):
        logger.info("Training profitability model...")

        exclude = {
            "customer_id", "customer_profit", "risk_adjusted_profit", "profit_margin",
            "clv_proxy", "profitability_segment", "total_revenue", "total_cost",
            "acquisition_cohort", "credit_band"
        }
        categorical_cols = ["income_band", "region"]

        df = profitability_df.copy()
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le

        self.feature_cols = [
            c for c in df.columns
            if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]
        ]

        X = df[self.feature_cols].values
        y = df["customer_profit"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=model_config.test_size, random_state=model_config.random_seed
        )

        self.model = GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=model_config.random_seed
        )
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        logger.info(f"Profitability model: MAE={mae:.2f}, R2={r2:.4f}")
        return {"mae": mae, "r2": r2}

    def predict(self, df):
        data = df.copy()
        for col, le in self.encoders.items():
            if col in data.columns:
                data[col] = le.transform(data[col].astype(str))
        return self.model.predict(data[self.feature_cols].values)

    def save(self, path=None):
        path = path or str(MODEL_DIR / "profitability_model.joblib")
        joblib.dump({
            "model": self.model, "feature_cols": self.feature_cols, "encoders": self.encoders
        }, path)

    def load(self, path=None):
        path = path or str(MODEL_DIR / "profitability_model.joblib")
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.encoders = data["encoders"]