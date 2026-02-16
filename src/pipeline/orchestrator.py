"""End-to-end pipeline orchestrator."""

import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from config.settings import RAW_DATA_DIR, CLEAN_DATA_DIR, FEATURE_DIR
from src.data_generation.synthetic_data import generate_and_save
from src.data_cleaning.cleaner import DataCleaner
from src.feature_engineering.cross_sell_features import CrossSellFeatureEngineer
from src.feature_engineering.profitability_features import ProfitabilityFeatureEngineer
from src.modeling.cross_sell_model import CrossSellModel
from src.modeling.profitability_model import ProfitabilityModel
from src.modeling.segmentation import CustomerSegmentation
from src.utils.data_loader import DataLoader
from src.utils.validators import DataValidator

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the full data pipeline."""

    def __init__(self):
        self.data = {}
        self.clean_data = {}
        self.features = {}
        self.predictions = {}

    def run_all(self):
        """Run complete pipeline end to end."""
        logger.info("=" * 60)
        logger.info("STARTING FULL PIPELINE")
        logger.info("=" * 60)

        self.run_generation()
        self.run_cleaning()
        self.run_features()
        self.run_models()

        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)

    def run_generation(self):
        """Step 1: Generate synthetic data."""
        logger.info("\n--- Step 1: Data Generation ---")
        generate_and_save()

    def run_cleaning(self):
        """Step 2: Clean and standardize data."""
        logger.info("\n--- Step 2: Data Cleaning ---")
        raw = DataLoader.load_raw()

        cleaner = DataCleaner()
        customers, transactions, products, holdings = cleaner.clean_all(
            raw["customers"], raw["transactions"], raw["products"], raw["product_holdings"]
        )

        # Validate
        DataValidator.validate_customers(customers)
        DataValidator.validate_transactions(transactions)

        # Save
        DataLoader.save_clean(customers, transactions, products, holdings)

        quality = cleaner.get_quality_summary()
        logger.info(f"\nQuality Summary:\n{quality.to_string()}")

    def run_features(self):
        """Step 3: Engineer features."""
        logger.info("\n--- Step 3: Feature Engineering ---")
        clean = DataLoader.load_clean()

        # Cross-sell features
        cs_engineer = CrossSellFeatureEngineer()
        cs_features = cs_engineer.generate_features(
            clean["customers"], clean["transactions"],
            clean["product_holdings"], clean["products"]
        )

        # Profitability features
        prof_engineer = ProfitabilityFeatureEngineer()
        prof_features = prof_engineer.generate_features(
            clean["customers"], clean["transactions"],
            clean["product_holdings"], clean["products"]
        )

        # Validate profitability
        DataValidator.validate_profitability(prof_features)

        # Save
        DataLoader.save_features(cs_features, prof_features)

    def run_models(self):
        """Step 4: Train models and generate predictions."""
        logger.info("\n--- Step 4: Modeling ---")
        features = DataLoader.load_features()

        # Cross-sell model
        cs_model = CrossSellModel()
        cs_results = cs_model.train(features["cross_sell"])
        logger.info(f"\nCross-sell results:\n{cs_results}")

        cs_predictions = cs_model.predict(features["cross_sell"])
        cs_model.save()

        # Profitability model
        prof_model = ProfitabilityModel()
        prof_results = prof_model.train(features["profitability"])
        logger.info(f"\nProfitability results: {prof_results}")
        prof_model.save()

        # Segmentation
        seg_model = CustomerSegmentation()
        segments = seg_model.fit_predict(features["profitability"])
        seg_model.save()

        # Save predictions
        DataLoader.save_predictions(cs_predictions, segments)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    pipeline = Pipeline()
    pipeline.run_all()