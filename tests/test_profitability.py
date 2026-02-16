"""Tests for profitability calculations."""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering.profitability_features import ProfitabilityFeatureEngineer
from config.settings import ProfitabilityConfig


@pytest.fixture
def config():
    return ProfitabilityConfig()


@pytest.fixture
def sample_customers():
    return pd.DataFrame({
        "customer_id": ["C1", "C2"],
        "age": [35, 55],
        "annual_income": [80000, 120000],
        "credit_score": [720, 650],
        "tenure_months": [36, 60],
        "income_band": ["High", "High"],
        "region": ["Northeast", "West"],
        "credit_band": ["Good", "Fair"],
        "num_support_contacts": [3, 8],
        "num_branch_visits": [1, 5],
        "acquisition_cohort": ["2022-01", "2021-01"],
    })


@pytest.fixture
def sample_transactions():
    return pd.DataFrame({
        "transaction_id": [f"T{i}" for i in range(10)],
        "customer_id": ["C1"] * 5 + ["C2"] * 5,
        "transaction_date": pd.date_range("2023-01-01", periods=5).tolist() * 2,
        "amount": [100, 50, 200, 30, 150, 500, 80, 300, 60, 200],
        "transaction_type": ["Debit", "Credit", "Debit", "Fee", "Debit"] * 2,
        "category": ["Groceries", "Salary", "Shopping", "Bank Fee", "Dining"] * 2,
        "channel": ["Mobile", "System", "POS", "System", "Online"] * 2,
        "product_id": ["P002"] * 10,
        "transaction_month": ["2023-01"] * 10,
        "transaction_quarter": ["2023Q1"] * 10,
    })


@pytest.fixture
def sample_holdings():
    return pd.DataFrame({
        "customer_id": ["C1", "C1", "C2", "C2", "C2"],
        "product_id": ["P001", "P005", "P002", "P003", "P005"],
        "open_date": pd.Timestamp("2022-01-01"),
        "balance": [10000, 2000, 5000, 50000, 3000],
        "status": ["Active"] * 5,
    })


@pytest.fixture
def sample_products():
    return pd.DataFrame({
        "product_id": ["P001", "P002", "P003", "P005"],
        "product_name": ["Savings Account", "Checking Account", "Personal Loan", "Credit Card"],
        "product_category": ["Deposits", "Deposits", "Loans", "Cards"],
        "monthly_fee": [0, 12, 0, 0],
        "annual_rate": [0.025, 0.001, 0.085, 0.199],
    })


class TestProfitability:
    def test_profit_is_revenue_minus_cost(self, sample_customers, sample_transactions,
                                          sample_holdings, sample_products):
        engineer = ProfitabilityFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )

        for _, row in result.iterrows():
            expected = row["total_revenue"] - row["total_cost"]
            assert abs(row["customer_profit"] - expected) < 0.01

    def test_revenue_non_negative(self, sample_customers, sample_transactions,
                                   sample_holdings, sample_products):
        engineer = ProfitabilityFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )
        assert (result["total_revenue"] >= 0).all()

    def test_all_customers_present(self, sample_customers, sample_transactions,
                                    sample_holdings, sample_products):
        engineer = ProfitabilityFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )
        assert set(result["customer_id"]) == set(sample_customers["customer_id"])

    def test_servicing_cost_positive(self, sample_customers, sample_transactions,
                                      sample_holdings, sample_products):
        engineer = ProfitabilityFeatureEngineer()
        result = engineer.generate_features(
            sample_customers, sample_transactions, sample_holdings, sample_products
        )
        assert (result["servicing_cost"] > 0).all()