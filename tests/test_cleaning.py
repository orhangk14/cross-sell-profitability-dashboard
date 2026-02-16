"""Tests for data cleaning."""

import pytest
import pandas as pd
from src.data_cleaning.cleaner import DataCleaner


@pytest.fixture
def sample_raw_customers():
    return pd.DataFrame({
        "customer_id": ["C1", "C1", "C2"],
        "age": [25, 25, 150],
        "gender": ["M", "M", "female"],
        "income_band": ["Low", "Low", "High"],
        "annual_income": [30000, 30000, 100000],
        "credit_score": [700, 700, 900],
        "tenure_months": [12, 12, 24],
        "region": ["Northeast", "Northeast", "West"],
        "channel_preference": ["Mobile", "Mobile", "branch"],
        "acquisition_cohort": ["2022-01", "2022-01", "2021-06"],
        "is_active": [True, True, False],
        "num_support_contacts": [2, 2, 5],
        "num_branch_visits": [1, 1, 3],
    })


@pytest.fixture
def sample_raw_products():
    return pd.DataFrame({
        "product_id": ["P001", "P002"],
        "product_name": ["Savings", "Checking"],
        "product_category": ["Deposits", "Deposits"],
        "monthly_fee": [0, 12],
        "annual_rate": [0.025, 0.001],
    })


class TestCleaning:
    def test_removes_duplicates(self, sample_raw_customers, sample_raw_products):
        cleaner = DataCleaner()
        result = cleaner.clean_customers(sample_raw_customers)
        assert result["customer_id"].duplicated().sum() == 0

    def test_caps_age(self, sample_raw_customers, sample_raw_products):
        cleaner = DataCleaner()
        result = cleaner.clean_customers(sample_raw_customers)
        assert result["age"].max() <= 100

    def test_caps_credit_score(self, sample_raw_customers, sample_raw_products):
        cleaner = DataCleaner()
        result = cleaner.clean_customers(sample_raw_customers)
        assert result["credit_score"].max() <= 850

    def test_standardizes_gender(self, sample_raw_customers, sample_raw_products):
        cleaner = DataCleaner()
        result = cleaner.clean_customers(sample_raw_customers)
        assert set(result["gender"].unique()).issubset({"M", "F", "Other"})