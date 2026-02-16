"""Unified data loading and saving utilities."""

import pandas as pd
import logging
from pathlib import Path
from config.settings import RAW_DATA_DIR, CLEAN_DATA_DIR, FEATURE_DIR, MODEL_DIR

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles all data I/O operations."""

    @staticmethod
    def load_raw():
        """Load all raw datasets."""
        logger.info("Loading raw data...")
        return {
            "customers": pd.read_parquet(RAW_DATA_DIR / "customers.parquet"),
            "transactions": pd.read_parquet(RAW_DATA_DIR / "transactions.parquet"),
            "products": pd.read_parquet(RAW_DATA_DIR / "products.parquet"),
            "product_holdings": pd.read_parquet(RAW_DATA_DIR / "product_holdings.parquet"),
        }

    @staticmethod
    def load_clean():
        """Load all cleaned datasets."""
        logger.info("Loading cleaned data...")
        return {
            "customers": pd.read_parquet(CLEAN_DATA_DIR / "customers.parquet"),
            "transactions": pd.read_parquet(CLEAN_DATA_DIR / "transactions.parquet"),
            "products": pd.read_parquet(CLEAN_DATA_DIR / "products.parquet"),
            "product_holdings": pd.read_parquet(CLEAN_DATA_DIR / "product_holdings.parquet"),
        }

    @staticmethod
    def load_features():
        """Load feature tables."""
        logger.info("Loading features...")
        return {
            "cross_sell": pd.read_parquet(FEATURE_DIR / "cross_sell_features.parquet"),
            "profitability": pd.read_parquet(FEATURE_DIR / "profitability_features.parquet"),
        }

    @staticmethod
    def load_predictions():
        """Load model predictions."""
        logger.info("Loading predictions...")
        result = {}
        pred_path = FEATURE_DIR / "cross_sell_predictions.parquet"
        if pred_path.exists():
            result["cross_sell_predictions"] = pd.read_parquet(pred_path)
        seg_path = FEATURE_DIR / "customer_segments.parquet"
        if seg_path.exists():
            result["segments"] = pd.read_parquet(seg_path)
        return result

    @staticmethod
    def save_clean(customers, transactions, products, holdings):
        """Save cleaned datasets."""
        for name, df in [("customers", customers), ("transactions", transactions),
                         ("products", products), ("product_holdings", holdings)]:
            path = CLEAN_DATA_DIR / f"{name}.parquet"
            df.to_parquet(path, index=False)
            logger.info(f"Saved cleaned {name}: {len(df)} rows -> {path}")

    @staticmethod
    def save_features(cross_sell_df, profitability_df):
        """Save feature tables."""
        cross_sell_df.to_parquet(FEATURE_DIR / "cross_sell_features.parquet", index=False)
        profitability_df.to_parquet(FEATURE_DIR / "profitability_features.parquet", index=False)
        logger.info("Feature tables saved.")

    @staticmethod
    def save_predictions(predictions_df, segments_df=None):
        """Save model outputs."""
        predictions_df.to_parquet(FEATURE_DIR / "cross_sell_predictions.parquet", index=False)
        if segments_df is not None:
            segments_df.to_parquet(FEATURE_DIR / "customer_segments.parquet", index=False)
        logger.info("Predictions saved.")