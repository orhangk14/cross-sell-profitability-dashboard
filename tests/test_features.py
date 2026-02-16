"""Tests for feature engineering."""

import pytest
import pandas as pd
from tests.test_profitability import (
    sample_customers, sample_transactions,
    sample_holdings, sample_products
)
from src.feature_engineering.cross_sell_features import CrossSellFeatureEngineer


class TestCrossSellFeatures:
    def test_rfm_scores_in_range(self, sample_customers, sample_transactions,
                                  sample_holdings, sample_products):
        engineer = CrossSellFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )
        for col in ["rfm_recency_score", "rfm_frequency_score", "rfm_monetary_score"]:
            if col in result.columns:
                assert result[col].between(0, 6).all()

    def test_penetration_ratio_bounded(self, sample_customers, sample_transactions,
                                        sample_holdings, sample_products):
        engineer = CrossSellFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )
        assert result["product_penetration_ratio"].between(0, 1).all()

    def test_all_customers_have_features(self, sample_customers, sample_transactions,
                                          sample_holdings, sample_products):
        engineer = CrossSellFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )
        assert len(result) == len(sample_customers)