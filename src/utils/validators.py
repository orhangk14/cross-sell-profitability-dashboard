"""Data validation helpers."""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates data quality at each pipeline stage."""

    @staticmethod
    def validate_customers(df):
        errors = []
        if df["customer_id"].duplicated().any():
            errors.append("Duplicate customer_ids found")
        if df["age"].between(18, 100).all() is False:
            errors.append("Age values outside 18-100 range")
        if df["credit_score"].between(300, 850).all() is False:
            errors.append("Credit scores outside 300-850 range")
        if df["annual_income"].lt(0).any():
            errors.append("Negative income values found")
        if errors:
            for e in errors:
                logger.error(f"VALIDATION FAIL - customers: {e}")
            return False
        logger.info("VALIDATION PASS - customers")
        return True

    @staticmethod
    def validate_transactions(df):
        errors = []
        if df["transaction_id"].duplicated().any():
            errors.append("Duplicate transaction_ids")
        if df["amount"].lt(0).any():
            errors.append("Negative amounts found")
        if df["transaction_date"].isnull().any():
            errors.append("Null transaction dates")
        if errors:
            for e in errors:
                logger.error(f"VALIDATION FAIL - transactions: {e}")
            return False
        logger.info("VALIDATION PASS - transactions")
        return True

    @staticmethod
    def validate_profitability(df):
        errors = []
        required = ["customer_id", "total_revenue", "total_cost", "customer_profit"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            errors.append(f"Missing columns: {missing}")
        if "total_revenue" in df.columns and df["total_revenue"].lt(0).any():
            errors.append("Negative revenue values")
        if errors:
            for e in errors:
                logger.error(f"VALIDATION FAIL - profitability: {e}")
            return False
        logger.info("VALIDATION PASS - profitability")
        return True