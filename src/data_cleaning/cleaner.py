"""
Data cleaning and standardization module.
Produces analysis-ready datasets with full quality reporting.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class DataQualityReport:
    """Container for data quality metrics."""
    table_name: str
    original_rows: int = 0
    cleaned_rows: int = 0
    duplicates_removed: int = 0
    nulls_found: Dict[str, int] = field(default_factory=dict)
    nulls_imputed: Dict[str, int] = field(default_factory=dict)
    outliers_capped: Dict[str, int] = field(default_factory=dict)
    invalid_values_fixed: Dict[str, int] = field(default_factory=dict)
    type_conversions: Dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"Data Quality Report: {self.table_name}",
            f"{'='*60}",
            f"Original rows: {self.original_rows:,}",
            f"Cleaned rows:  {self.cleaned_rows:,}",
            f"Duplicates removed: {self.duplicates_removed:,}",
        ]
        if self.nulls_found:
            lines.append(f"Nulls found: {self.nulls_found}")
        if self.nulls_imputed:
            lines.append(f"Nulls imputed: {self.nulls_imputed}")
        if self.outliers_capped:
            lines.append(f"Outliers capped: {self.outliers_capped}")
        if self.invalid_values_fixed:
            lines.append(f"Invalid values fixed: {self.invalid_values_fixed}")
        lines.append(f"{'='*60}")
        return "\n".join(lines)


class DataCleaner:
    """
    Cleans and standardizes raw banking data.
    """

    def __init__(self):
        self.quality_reports: Dict[str, DataQualityReport] = {}

    def clean_all(
        self,
        customers: pd.DataFrame,
        transactions: pd.DataFrame,
        products: pd.DataFrame,
        holdings: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Clean all datasets and return standardized versions.
        """
        clean_products = self.clean_products(products)
        clean_customers = self.clean_customers(customers)
        clean_holdings = self.clean_holdings(holdings, clean_customers, clean_products)
        clean_transactions = self.clean_transactions(
            transactions, clean_customers, clean_products
        )

        # Log quality reports
        for name, report in self.quality_reports.items():
            logger.info(report.summary())

        return clean_customers, clean_transactions, clean_products, clean_holdings

    def clean_customers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean customer table."""
        report = DataQualityReport(table_name="customers", original_rows=len(df))
        df = df.copy()

        # Remove exact duplicates
        before = len(df)
        df = df.drop_duplicates(subset=["customer_id"], keep="first")
        report.duplicates_removed = before - len(df)

        # Track nulls
        null_counts = df.isnull().sum()
        report.nulls_found = null_counts[null_counts > 0].to_dict()

        # Impute missing values
        if df["age"].isnull().any():
            median_age = df["age"].median()
            count = df["age"].isnull().sum()
            df["age"].fillna(median_age, inplace=True)
            report.nulls_imputed["age"] = count

        if df["annual_income"].isnull().any():
            # Impute by income band median
            count = df["annual_income"].isnull().sum()
            df["annual_income"] = df.groupby("income_band")["annual_income"].transform(
                lambda x: x.fillna(x.median())
            )
            # Fallback for any remaining
            df["annual_income"].fillna(df["annual_income"].median(), inplace=True)
            report.nulls_imputed["annual_income"] = count

        if df["credit_score"].isnull().any():
            count = df["credit_score"].isnull().sum()
            df["credit_score"].fillna(df["credit_score"].median(), inplace=True)
            report.nulls_imputed["credit_score"] = count

        # Fill categorical nulls
        for col in ["gender", "income_band", "region", "channel_preference"]:
            if df[col].isnull().any():
                count = df[col].isnull().sum()
                df[col].fillna(df[col].mode()[0], inplace=True)
                report.nulls_imputed[col] = count

        # Validate and cap numeric ranges
        outlier_count = 0
        mask = (df["age"] < 18) | (df["age"] > 100)
        outlier_count = mask.sum()
        df.loc[df["age"] < 18, "age"] = 18
        df.loc[df["age"] > 100, "age"] = 100
        if outlier_count:
            report.outliers_capped["age"] = outlier_count

        mask = (df["credit_score"] < 300) | (df["credit_score"] > 850)
        outlier_count = mask.sum()
        df["credit_score"] = df["credit_score"].clip(300, 850)
        if outlier_count:
            report.outliers_capped["credit_score"] = outlier_count

        df["annual_income"] = df["annual_income"].clip(lower=0)
        df["tenure_months"] = df["tenure_months"].clip(lower=0)

        # Standardize categorical fields
        df["gender"] = df["gender"].str.strip().str.upper().map(
            {"M": "M", "F": "F", "MALE": "M", "FEMALE": "F", "OTHER": "Other"}
        ).fillna("Other")

        df["income_band"] = df["income_band"].str.strip().str.title()
        df["region"] = df["region"].str.strip().str.title()
        df["channel_preference"] = df["channel_preference"].str.strip().str.title()

        # Type conversions
        df["customer_id"] = df["customer_id"].astype(str)
        df["age"] = df["age"].astype(int)
        df["credit_score"] = df["credit_score"].astype(int)
        df["tenure_months"] = df["tenure_months"].astype(int)
        df["is_active"] = df["is_active"].astype(bool)

        # Add credit band
        df["credit_band"] = pd.cut(
            df["credit_score"],
            bins=[0, 550, 650, 700, 750, 850],
            labels=["Very Poor", "Poor", "Fair", "Good", "Excellent"]
        )

        report.cleaned_rows = len(df)
        self.quality_reports["customers"] = report

        return df

    def clean_transactions(
        self,
        df: pd.DataFrame,
        clean_customers: pd.DataFrame,
        clean_products: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean transaction table."""
        report = DataQualityReport(table_name="transactions", original_rows=len(df))
        df = df.copy()

        # Remove duplicates
        before = len(df)
        df = df.drop_duplicates(subset=["transaction_id"], keep="first")
        report.duplicates_removed = before - len(df)

        # Nulls
        null_counts = df.isnull().sum()
        report.nulls_found = null_counts[null_counts > 0].to_dict()

        # Drop rows with null transaction_id or customer_id
        critical_nulls = df[["transaction_id", "customer_id", "amount"]].isnull().any(axis=1)
        df = df[~critical_nulls]
        if critical_nulls.sum():
            report.invalid_values_fixed["critical_nulls_dropped"] = int(critical_nulls.sum())

        # Standardize date
        df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
        invalid_dates = df["transaction_date"].isnull().sum()
        if invalid_dates:
            report.invalid_values_fixed["invalid_dates_dropped"] = int(invalid_dates)
            df = df.dropna(subset=["transaction_date"])

        # Validate referential integrity
        valid_customers = set(clean_customers["customer_id"])
        valid_products = set(clean_products["product_id"])

        invalid_cust = ~df["customer_id"].isin(valid_customers)
        if invalid_cust.sum():
            report.invalid_values_fixed["orphan_customer_refs"] = int(invalid_cust.sum())
            df = df[~invalid_cust]

        invalid_prod = ~df["product_id"].isin(valid_products)
        if invalid_prod.sum():
            report.invalid_values_fixed["orphan_product_refs"] = int(invalid_prod.sum())
            df = df[~invalid_prod]

        # Amount validation
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df["amount"] = df["amount"].clip(lower=0)

        # Standardize categoricals
        df["transaction_type"] = df["transaction_type"].str.strip().str.title()
        df["category"] = df["category"].str.strip().str.title()
        df["channel"] = df["channel"].str.strip().str.title()

        # Add derived date columns
        df["transaction_year"] = df["transaction_date"].dt.year
        df["transaction_month"] = df["transaction_date"].dt.to_period("M").astype(str)
        df["transaction_quarter"] = df["transaction_date"].dt.to_period("Q").astype(str)

        # Sort
        df = df.sort_values(["customer_id", "transaction_date"]).reset_index(drop=True)

        report.cleaned_rows = len(df)
        self.quality_reports["transactions"] = report

        return df

    def clean_products(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean product table."""
        report = DataQualityReport(table_name="products", original_rows=len(df))
        df = df.copy()

        before = len(df)
        df = df.drop_duplicates(subset=["product_id"], keep="first")
        report.duplicates_removed = before - len(df)

        df["product_id"] = df["product_id"].astype(str)
        df["product_name"] = df["product_name"].str.strip()
        df["product_category"] = df["product_category"].str.strip().str.title()
        df["monthly_fee"] = pd.to_numeric(df["monthly_fee"], errors="coerce").fillna(0)
        df["annual_rate"] = pd.to_numeric(df["annual_rate"], errors="coerce").fillna(0)

        report.cleaned_rows = len(df)
        self.quality_reports["products"] = report
        return df

    def clean_holdings(
        self,
        df: pd.DataFrame,
        clean_customers: pd.DataFrame,
        clean_products: pd.DataFrame,
    ) -> pd.DataFrame:
        """Clean product holdings table."""
        report = DataQualityReport(table_name="product_holdings", original_rows=len(df))
        df = df.copy()

        # Remove duplicates (customer + product combos)
        before = len(df)
        df = df.drop_duplicates(subset=["customer_id", "product_id"], keep="first")
        report.duplicates_removed = before - len(df)

        # Date conversion
        df["open_date"] = pd.to_datetime(df["open_date"], errors="coerce")

        # Balance validation
        df["balance"] = pd.to_numeric(df["balance"], errors="coerce").fillna(0)
        df["balance"] = df["balance"].clip(lower=0)

        # Status standardization
        df["status"] = df["status"].str.strip().str.title()
        valid_statuses = {"Active", "Closed", "Dormant"}
        invalid_status = ~df["status"].isin(valid_statuses)
        if invalid_status.sum():
            df.loc[invalid_status, "status"] = "Active"
            report.invalid_values_fixed["invalid_status"] = int(invalid_status.sum())

        # Referential integrity
        valid_customers = set(clean_customers["customer_id"])
        valid_products = set(clean_products["product_id"])

        df = df[df["customer_id"].isin(valid_customers) & df["product_id"].isin(valid_products)]

        report.cleaned_rows = len(df)
        self.quality_reports["product_holdings"] = report
        return df

    def get_quality_summary(self) -> pd.DataFrame:
        """Return summary quality report as DataFrame."""
        records = []
        for name, report in self.quality_reports.items():
            records.append({
                "table": name,
                "original_rows": report.original_rows,
                "cleaned_rows": report.cleaned_rows,
                "duplicates_removed": report.duplicates_removed,
                "rows_removed": report.original_rows - report.cleaned_rows,
                "removal_pct": round(
                    (report.original_rows - report.cleaned_rows) / max(report.original_rows, 1) * 100, 2
                ),
            })
        return pd.DataFrame(records)