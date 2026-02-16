"""Profitability feature engineering module."""

import pandas as pd
import numpy as np
import logging
from config.settings import profitability_config, ProfitabilityConfig

logger = logging.getLogger(__name__)


class ProfitabilityFeatureEngineer:
    def __init__(self, config=None):
        self.config = config or profitability_config

    def generate_features(self, customers, transactions, holdings, products):
        logger.info("Generating profitability features...")

        interest = self._interest_income(holdings, products)
        fees = self._fee_income(transactions, customers, holdings)
        interchange = self._interchange_income(transactions, holdings, products)
        servicing = self._servicing_cost(customers)
        risk = self._risk_cost(customers, holdings, products)
        funding = self._funding_cost(holdings)

        features = customers[["customer_id"]].copy()
        for fdf in [interest, fees, interchange, servicing, risk, funding]:
            features = features.merge(fdf, on="customer_id", how="left")

        numeric_cols = features.select_dtypes(include=[np.number]).columns
        features[numeric_cols] = features[numeric_cols].fillna(0)

        features["total_revenue"] = (
            features["interest_income"] + features["fee_income"] + features["interchange_income"]
        )
        features["total_cost"] = (
            features["servicing_cost"] + features["risk_cost"] + features["funding_cost"]
        )
        features["customer_profit"] = features["total_revenue"] - features["total_cost"]
        features["risk_adjusted_profit"] = features["customer_profit"] - features["risk_cost"] * 0.5
        features["profit_margin"] = (
            features["customer_profit"] / features["total_revenue"].clip(lower=1) * 100
        )

        discount_factor = 1 / (1 + self.config.discount_rate) ** (self.config.clv_horizon_years / 2)
        features["clv_proxy"] = features["customer_profit"] * self.config.clv_horizon_years * discount_factor

        features["profitability_segment"] = pd.cut(
            features["customer_profit"],
            bins=[-np.inf, -500, 0, 500, 2000, np.inf],
            labels=["Deep Loss", "Marginal Loss", "Low Profit", "Mid Profit", "High Profit"]
        )

        demo_cols = ["customer_id", "age", "annual_income", "credit_score", "tenure_months",
                     "income_band", "region", "credit_band", "acquisition_cohort"]
        features = features.merge(
            customers[[c for c in demo_cols if c in customers.columns]],
            on="customer_id", how="left"
        )

        logger.info(f"Profitability features: {features.shape}")
        return features

    def _interest_income(self, holdings, products):
        active = holdings[holdings["status"] == "Active"].merge(products, on="product_id", how="left")
        active["interest_income"] = np.where(
            active["product_category"] == "Loans",
            active["balance"] * self.config.loan_nim,
            np.where(
                active["product_category"] == "Deposits",
                active["balance"] * self.config.deposit_nim, 0
            )
        )
        return active.groupby("customer_id")["interest_income"].sum().reset_index()

    def _fee_income(self, transactions, customers, holdings):
        debit_txns = transactions[transactions["transaction_type"] == "Debit"]
        monthly_counts = debit_txns.groupby(
            ["customer_id", "transaction_month"]
        ).size().reset_index(name="count")
        monthly_counts["excess"] = (monthly_counts["count"] - self.config.txn_fee_threshold).clip(lower=0)
        excess_fees = monthly_counts.groupby("customer_id")["excess"].sum().reset_index()
        excess_fees["txn_fees"] = excess_fees["excess"] * self.config.txn_fee_per_excess

        active_months = transactions.groupby("customer_id")["transaction_month"].nunique().reset_index()
        active_months.columns = ["customer_id", "months"]

        avg_bal = holdings[holdings["status"] == "Active"].groupby(
            "customer_id"
        )["balance"].mean().reset_index()
        avg_bal.columns = ["customer_id", "avg_balance"]

        maint = active_months.merge(avg_bal, on="customer_id", how="left")
        maint["avg_balance"] = maint["avg_balance"].fillna(0)
        maint["maintenance_fees"] = np.where(
            maint["avg_balance"] < self.config.maintenance_fee_waiver_balance,
            maint["months"] * self.config.maintenance_fee_monthly, 0
        )

        fee_txns = transactions[transactions["transaction_type"] == "Fee"]
        fee_sum = fee_txns.groupby("customer_id")["amount"].sum().reset_index()
        fee_sum.columns = ["customer_id", "recorded_fees"]

        result = customers[["customer_id"]].merge(
            excess_fees[["customer_id", "txn_fees"]], on="customer_id", how="left"
        )
        result = result.merge(
            maint[["customer_id", "maintenance_fees"]], on="customer_id", how="left"
        )
        result = result.merge(fee_sum, on="customer_id", how="left")
        result = result.fillna(0)
        result["fee_income"] = result["txn_fees"] + result["maintenance_fees"] + result["recorded_fees"]
        return result[["customer_id", "fee_income", "txn_fees", "maintenance_fees"]]

    def _interchange_income(self, transactions, holdings, products):
        card_holdings = holdings[holdings["status"] == "Active"].merge(products, on="product_id", how="left")
        card_holdings = card_holdings[card_holdings["product_category"] == "Cards"]
        card_customers = set(card_holdings["customer_id"])
        credit_custs = set(
            card_holdings[card_holdings["product_name"] == "Credit Card"]["customer_id"]
        )

        card_txns = transactions[
            (transactions["customer_id"].isin(card_customers)) &
            (transactions["transaction_type"] == "Debit")
        ]

        if card_txns.empty:
            return pd.DataFrame({"customer_id": list(card_customers), "interchange_income": 0.0})

        spend = card_txns.groupby("customer_id")["amount"].sum().reset_index()
        spend.columns = ["customer_id", "card_spend"]
        spend["interchange_income"] = np.where(
            spend["customer_id"].isin(credit_custs),
            spend["card_spend"] * self.config.credit_interchange_rate,
            spend["card_spend"] * self.config.debit_interchange_rate
        )
        return spend[["customer_id", "interchange_income"]]

    def _servicing_cost(self, customers):
        result = customers[["customer_id", "num_support_contacts", "num_branch_visits"]].copy()
        result["call_contacts"] = (result["num_support_contacts"] * 0.6).astype(int)
        result["digital_contacts"] = result["num_support_contacts"] - result["call_contacts"]
        result["servicing_cost"] = (
            self.config.base_servicing_monthly * 12
            + result["call_contacts"] * self.config.cost_per_call
            + result["digital_contacts"] * self.config.cost_per_digital_contact
            + result["num_branch_visits"] * self.config.cost_per_branch_visit
        )
        return result[["customer_id", "servicing_cost"]]

    def _risk_cost(self, customers, holdings, products):
        loan_holdings = holdings[holdings["status"] == "Active"].merge(products, on="product_id", how="left")
        loan_holdings = loan_holdings[loan_holdings["product_category"] == "Loans"]
        loan_balance = loan_holdings.groupby("customer_id")["balance"].sum().reset_index()
        loan_balance.columns = ["customer_id", "loan_balance"]

        result = customers[["customer_id", "credit_band"]].merge(
            loan_balance, on="customer_id", how="left"
        )
        result["loan_balance"] = result["loan_balance"].fillna(0)
        result["pd"] = result["credit_band"].astype(str).map(self.config.pd_by_credit_band).fillna(0.04)
        result["risk_cost"] = result["loan_balance"] * result["pd"] * self.config.loss_given_default
        return result[["customer_id", "risk_cost"]]

    def _funding_cost(self, holdings):
        active = holdings[holdings["status"] == "Active"]
        total_bal = active.groupby("customer_id")["balance"].sum().reset_index()
        total_bal.columns = ["customer_id", "total_balance"]
        total_bal["funding_cost"] = total_bal["total_balance"] * self.config.funding_rate
        return total_bal[["customer_id", "funding_cost"]]