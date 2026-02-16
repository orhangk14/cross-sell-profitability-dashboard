"""
Cross-sell feature engineering module.
Generates customer-level features for product cross-sell opportunity identification.
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import logging

from config.settings import data_gen_config

logger = logging.getLogger(__name__)


class CrossSellFeatureEngineer:
    """Engineers cross-sell features at the customer level."""

    def __init__(self, products_config: Optional[dict] = None):
        self.products_config = products_config or data_gen_config.products
        self.all_product_ids = list(self.products_config.keys())
        self.total_products = len(self.all_product_ids)

    def generate_features(
        self,
        customers: pd.DataFrame,
        transactions: pd.DataFrame,
        holdings: pd.DataFrame,
        products: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate all cross-sell features for each customer.
        
        Returns:
            DataFrame with customer_id as index and feature columns.
        """
        logger.info("Generating cross-sell features...")

        # Build individual feature sets
        rfm = self._rfm_features(transactions)
        product_features = self._product_features(holdings, products)
        channel_features = self._channel_features(transactions)
        balance_features = self._balance_features(holdings)
        txn_diversity = self._transaction_diversity(transactions)
        activity_features = self._activity_features(transactions)

        # Merge all features
        feature_dfs = [rfm, product_features, channel_features, balance_features, txn_diversity, activity_features]

        features = customers[["customer_id"]].copy()
        for fdf in feature_dfs:
            features = features.merge(fdf, on="customer_id", how="left")

        # Add demographic features relevant to cross-sell
        demo_cols = [
            "customer_id", "age", "annual_income", "credit_score",
            "tenure_months", "income_band", "region", "channel_preference",
            "is_active", "credit_band"
        ]
        available_cols = [c for c in demo_cols if c in customers.columns]
        features = features.merge(customers[available_cols], on="customer_id", how="left")

        # Generate product-specific cross-sell targets
        product_targets = self._generate_cross_sell_targets(holdings)
        features = features.merge(product_targets, on="customer_id", how="left")

        # Fill NaN features
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        features[numeric_cols] = features[numeric_cols].fillna(0)

        logger.info(f"Cross-sell features generated: {features.shape[1]} features for {features.shape[0]} customers")
        return features

    def _rfm_features(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Compute Recency, Frequency, Monetary features."""
        if transactions.empty:
            return pd.DataFrame(columns=["customer_id", "recency_days", "frequency", "monetary",
                                         "rfm_recency_score", "rfm_frequency_score", "rfm_monetary_score",
                                         "rfm_total_score"])

        ref_date = transactions["transaction_date"].max()

        rfm = transactions.groupby("customer_id").agg(
            last_txn_date=("transaction_date", "max"),
            frequency=("transaction_id", "nunique"),
            monetary=("amount", "sum"),
        ).reset_index()

        rfm["recency_days"] = (ref_date - rfm["last_txn_date"]).dt.days
        rfm.drop(columns=["last_txn_date"], inplace=True)

        # Score 1-5 (quintiles)
        for col, ascending in [("recency_days", True), ("frequency", False), ("monetary", False)]:
            score_col = f"rfm_{col.split('_')[0] if '_' in col else col}_score"
            try:
                rfm[score_col] = pd.qcut(rfm[col], q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
            except ValueError:
                rfm[score_col] = 3  # Default if insufficient variation

        # Recency scoring is inverted (lower recency = higher score)
        rfm["rfm_recency_score"] = 6 - rfm["rfm_recency_score"]

        rfm["rfm_total_score"] = (
            rfm["rfm_recency_score"] + rfm["rfm_frequency_score"] + rfm["rfm_monetary_score"]
        )

        return rfm

    def _product_features(self, holdings: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
        """Compute product penetration and holding features."""
        active_holdings = holdings[holdings["status"] == "Active"]

        # Merge with product info
        merged = active_holdings.merge(products, on="product_id", how="left")

        features = merged.groupby("customer_id").agg(
            num_products=("product_id", "nunique"),
            num_deposit_products=("product_category", lambda x: (x == "Deposits").sum()),
            num_loan_products=("product_category", lambda x: (x == "Loans").sum()),
            num_card_products=("product_category", lambda x: (x == "Cards").sum()),
            num_insurance_products=("product_category", lambda x: (x == "Insurance").sum()),
            num_investment_products=("product_category", lambda x: (x == "Investment").sum()),
            total_balance=("balance", "sum"),
            max_balance=("balance", "max"),
            avg_balance=("balance", "mean"),
        ).reset_index()

        features["product_penetration_ratio"] = features["num_products"] / self.total_products
        features["has_deposits"] = (features["num_deposit_products"] > 0).astype(int)
        features["has_loans"] = (features["num_loan_products"] > 0).astype(int)
        features["has_cards"] = (features["num_card_products"] > 0).astype(int)
        features["has_insurance"] = (features["num_insurance_products"] > 0).astype(int)
        features["has_investments"] = (features["num_investment_products"] > 0).astype(int)

        # Product category diversity (number of distinct categories)
        category_diversity = merged.groupby("customer_id")["product_category"].nunique().reset_index()
        category_diversity.columns = ["customer_id", "product_category_diversity"]
        features = features.merge(category_diversity, on="customer_id", how="left")

        return features

    def _channel_features(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Compute channel usage metrics."""
        # Exclude system-generated transactions
        user_txns = transactions[transactions["channel"] != "System"]

        if user_txns.empty:
            return pd.DataFrame(columns=["customer_id"])

        channel_counts = user_txns.groupby(["customer_id", "channel"]).size().unstack(fill_value=0)
        channel_counts.columns = [f"channel_{c.lower()}_count" for c in channel_counts.columns]

        total_txns = channel_counts.sum(axis=1)
        channel_pcts = channel_counts.div(total_txns, axis=0)
        channel_pcts.columns = [c.replace("_count", "_pct") for c in channel_pcts.columns]

        features = pd.concat([channel_counts, channel_pcts], axis=1).reset_index()

        # Digital ratio
        digital_cols = [c for c in channel_counts.columns if any(d in c for d in ["mobile", "online"])]
        features["digital_channel_ratio"] = channel_counts[digital_cols].sum(axis=1) / total_txns
        features["digital_channel_ratio"] = features["digital_channel_ratio"].fillna(0)

        # Channel diversity (Shannon entropy)
        probs = channel_counts.div(total_txns, axis=0).values
        probs = np.where(probs > 0, probs, 1)  # Avoid log(0)
        features["channel_entropy"] = -np.sum(probs * np.log2(probs), axis=1)

        return features

    def _balance_features(self, holdings: pd.DataFrame) -> pd.DataFrame:
        """Compute balance-related features."""
        active = holdings[holdings["status"] == "Active"]

        features = active.groupby("customer_id").agg(
            balance_sum=("balance", "sum"),
            balance_mean=("balance", "mean"),
            balance_std=("balance", "std"),
            balance_max=("balance", "max"),
            balance_min=("balance", "min"),
        ).reset_index()

        features["balance_std"] = features["balance_std"].fillna(0)
        features["balance_concentration"] = features["balance_max"] / features["balance_sum"].clip(lower=1)

        return features

    def _transaction_diversity(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Compute transaction category diversity."""
        features = transactions.groupby("customer_id").agg(
            txn_category_diversity=("category", "nunique"),
            txn_type_diversity=("transaction_type", "nunique"),
            avg_txn_amount=("amount", "mean"),
            median_txn_amount=("amount", "median"),
            total_txn_amount=("amount", "sum"),
            txn_amount_std=("amount", "std"),
        ).reset_index()

        features["txn_amount_std"] = features["txn_amount_std"].fillna(0)
        features["txn_amount_cv"] = features["txn_amount_std"] / features["avg_txn_amount"].clip(lower=0.01)

        return features

    def _activity_features(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Compute time-based activity features."""
        ref_date = transactions["transaction_date"].max()

        features = transactions.groupby("customer_id").agg(
            first_txn_date=("transaction_date", "min"),
            last_txn_date=("transaction_date", "max"),
            active_months=("transaction_month", "nunique"),
            active_quarters=("transaction_quarter", "nunique"),
        ).reset_index()

        features["customer_txn_span_days"] = (features["last_txn_date"] - features["first_txn_date"]).dt.days
        features["days_since_last_txn"] = (ref_date - features["last_txn_date"]).dt.days

        # Monthly activity rate
        total_possible_months = max(
            transactions["transaction_month"].nunique(), 1
        )
        features["monthly_activity_rate"] = features["active_months"] / total_possible_months

        features.drop(columns=["first_txn_date", "last_txn_date"], inplace=True)

        return features

    def _generate_cross_sell_targets(self, holdings: pd.DataFrame) -> pd.DataFrame:
        """
        Generate binary target variables for each product.
        1 = customer does NOT hold this product (opportunity)
        """
        active = holdings[holdings["status"] == "Active"]

        # Create pivot: customer x product
        pivot = active.pivot_table(
            index="customer_id",
            columns="product_id",
            values="balance",
            aggfunc="count",
            fill_value=0,
        )

        targets = pd.DataFrame(index=pivot.index)
        for pid in self.all_product_ids:
            col_name = f"target_{pid}"
            if pid in pivot.columns:
                targets[col_name] = (pivot[pid] == 0).astype(int)
            else:
                targets[col_name] = 1  # No one has it → everyone is a target

        return targets.reset_index()