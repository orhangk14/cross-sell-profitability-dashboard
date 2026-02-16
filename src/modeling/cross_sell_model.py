"""Cross-sell propensity modeling."""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import joblib
import logging
from config.settings import model_config, MODEL_DIR

logger = logging.getLogger(__name__)


class CrossSellModel:
    def __init__(self):
        self.models = {}
        self.feature_importance = {}
        self.encoders = {}
        self.feature_cols = []

    def train(self, features_df):
        logger.info("Training cross-sell models...")
        target_cols = [c for c in features_df.columns if c.startswith("target_")]

        exclude = set(target_cols + [
            "customer_id", "profitability_segment", "acquisition_cohort", "credit_band"
        ])
        categorical_cols = ["income_band", "region", "channel_preference"]

        df = features_df.copy()
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le

        self.feature_cols = [
            c for c in df.columns
            if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32, bool]
        ]

        results = {}
        for target_col in target_cols:
            product_id = target_col.replace("target_", "")
            X = df[self.feature_cols].values
            y = df[target_col].values

            if y.sum() < 50 or (len(y) - y.sum()) < 50:
                logger.warning(f"Skipping {product_id}: insufficient class balance")
                continue

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=model_config.test_size,
                random_state=model_config.random_seed, stratify=y
            )

            model = GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.1,
                random_state=model_config.random_seed, min_samples_leaf=20
            )
            model.fit(X_train, y_train)

            y_proba = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_proba)

            self.models[product_id] = model
            self.feature_importance[product_id] = dict(
                zip(self.feature_cols, model.feature_importances_)
            )
            results[product_id] = {"auc": round(auc, 4), "train_size": len(X_train), "test_size": len(X_test)}
            logger.info(f"  {product_id}: AUC = {auc:.4f}")

        return pd.DataFrame(results).T

    def predict(self, features_df):
        df = features_df.copy()
        for col, le in self.encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))

        X = df[self.feature_cols].values
        predictions = pd.DataFrame({"customer_id": features_df["customer_id"]})

        for product_id, model in self.models.items():
            predictions[f"propensity_{product_id}"] = model.predict_proba(X)[:, 1]

        propensity_cols = [c for c in predictions.columns if c.startswith("propensity_")]
        if propensity_cols:
            predictions["next_best_product"] = (
                predictions[propensity_cols].idxmax(axis=1).str.replace("propensity_", "")
            )
            predictions["max_propensity"] = predictions[propensity_cols].max(axis=1)

        return predictions

    def save(self, path=None):
        path = path or str(MODEL_DIR / "cross_sell_models.joblib")
        joblib.dump({
            "models": self.models, "feature_cols": self.feature_cols,
            "encoders": self.encoders, "importance": self.feature_importance
        }, path)
        logger.info(f"Models saved to {path}")

    def load(self, path=None):
        path = path or str(MODEL_DIR / "cross_sell_models.joblib")
        data = joblib.load(path)
        self.models = data["models"]
        self.feature_cols = data["feature_cols"]
        self.encoders = data["encoders"]
        self.feature_importance = data["importance"]
        logger.info(f"Models loaded from {path}")