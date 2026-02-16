"""
Synthetic data generator for banking customer, transaction, and product data.
Generates realistic correlated data suitable for cross-sell and profitability analysis.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Optional
import logging

from config.settings import data_gen_config, DataGenConfig

logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """Generates synthetic banking data with realistic correlations."""

    def __init__(self, config: Optional[DataGenConfig] = None):
        self.config = config or data_gen_config
        self.rng = np.random.default_rng(self.config.random_seed)
        self._products_df = None

    @property
    def products_df(self) -> pd.DataFrame:
        if self._products_df is None:
            self._products_df = self._generate_products()
        return self._products_df

    def generate_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Generate all datasets.
        
        Returns:
            Tuple of (customers, transactions, products, product_holdings)
        """
        logger.info("Starting synthetic data generation...")

        products = self.products_df
        logger.info(f"Generated {len(products)} products")

        customers = self._generate_customers()
        logger.info(f"Generated {len(customers)} customers")

        holdings = self._generate_product_holdings(customers)
        logger.info(f"Generated {len(holdings)} product holdings")

        transactions = self._generate_transactions(customers, holdings)
        logger.info(f"Generated {len(transactions)} transactions")

        return customers, transactions, products, holdings

    def _generate_products(self) -> pd.DataFrame:
        """Generate product catalog."""
        records = []
        for pid, info in self.config.products.items():
            records.append({
                "product_id": pid,
                "product_name": info["name"],
                "product_category": info["category"],
                "monthly_fee": info["monthly_fee"],
                "annual_rate": info["annual_rate"],
            })
        return pd.DataFrame(records)

    def _generate_customers(self) -> pd.DataFrame:
        """Generate customer demographics with realistic correlations."""
        n = self.config.n_customers
        rng = self.rng

        # Age: skewed distribution (more 25-55)
        age = rng.choice(
            range(18, 80),
            size=n,
            p=self._age_distribution()
        )

        # Gender
        gender = rng.choice(["M", "F", "Other"], size=n, p=[0.48, 0.48, 0.04])

        # Income band (correlated with age)
        income_band = self._assign_income_bands(age)

        # Annual income (within band)
        annual_income = np.array([
            rng.uniform(*self.config.income_bands[band])
            for band in income_band
        ])

        # Credit score (correlated with income and age)
        base_credit = 550 + (annual_income / 500_000) * 200 + (age - 18) / 62 * 50
        credit_score = np.clip(
            base_credit + rng.normal(0, 40, size=n),
            300, 850
        ).astype(int)

        # Tenure (correlated with age)
        max_tenure = np.minimum((age - 17) * 12, 360)
        tenure_months = (rng.beta(2, 5, size=n) * max_tenure).astype(int)
        tenure_months = np.maximum(tenure_months, 1)

        # Region
        region = rng.choice(self.config.regions, size=n)

        # Channel preference (correlated with age)
        channel_preference = self._assign_channels(age)

        # Acquisition cohort
        obs_start = pd.Timestamp(self.config.observation_start)
        acq_dates = obs_start - pd.to_timedelta(tenure_months * 30, unit="D")
        acquisition_cohort = [d.strftime("%Y-%m") for d in acq_dates]

        # Activity (correlated with tenure and credit score)
        activity_prob = 0.7 + (credit_score - 300) / 550 * 0.2 + rng.normal(0, 0.05, size=n)
        is_active = rng.random(size=n) < np.clip(activity_prob, 0.5, 0.98)

        # Number of support contacts (inverse correlation with digital preference)
        num_support_contacts = rng.poisson(
            np.where(np.isin(channel_preference, ["Online", "Mobile"]), 1.5, 4.0),
            size=n
        )

        num_branch_visits = rng.poisson(
            np.where(np.isin(channel_preference, ["Branch", "Mixed"]), 3.0, 0.5),
            size=n
        )

        customers = pd.DataFrame({
            "customer_id": [f"C{str(i).zfill(6)}" for i in range(1, n + 1)],
            "age": age,
            "gender": gender,
            "income_band": income_band,
            "annual_income": np.round(annual_income, 2),
            "credit_score": credit_score,
            "tenure_months": tenure_months,
            "region": region,
            "channel_preference": channel_preference,
            "acquisition_cohort": acquisition_cohort,
            "is_active": is_active,
            "num_support_contacts": num_support_contacts,
            "num_branch_visits": num_branch_visits,
        })

        return customers

    def _generate_product_holdings(self, customers: pd.DataFrame) -> pd.DataFrame:
        """
        Generate product holdings with realistic product adoption patterns.
        Higher income / credit score → more products.
        """
        rng = self.rng
        product_ids = list(self.config.products.keys())
        records = []

        for _, cust in customers.iterrows():
            # Base number of products (1-6, correlated with income and tenure)
            income_factor = cust["annual_income"] / 500_000
            tenure_factor = cust["tenure_months"] / 360
            credit_factor = (cust["credit_score"] - 300) / 550

            expected_products = 1.5 + income_factor * 2 + tenure_factor * 2 + credit_factor * 1
            n_products = int(np.clip(
                rng.poisson(expected_products), 1, len(product_ids)
            ))

            # Product selection probabilities (some products are more common)
            product_probs = self._product_adoption_probabilities(cust)
            product_probs = product_probs / product_probs.sum()

            selected = rng.choice(
                product_ids,
                size=min(n_products, len(product_ids)),
                replace=False,
                p=product_probs
            )

            # Everyone has at least a checking or savings
            if "P001" not in selected and "P002" not in selected:
                selected = np.append(selected, rng.choice(["P001", "P002"]))
                selected = np.unique(selected)

            obs_start = pd.Timestamp(self.config.observation_start)

            for pid in selected:
                # Open date
                tenure_days = cust["tenure_months"] * 30
                days_offset = rng.integers(0, max(tenure_days, 1))
                open_date = obs_start - timedelta(days=int(days_offset))

                # Balance (depends on product type and income)
                product_info = self.config.products[pid]
                balance = self._generate_balance(cust, product_info, rng)

                status = "Active" if cust["is_active"] or rng.random() < 0.7 else rng.choice(["Closed", "Dormant"])

                records.append({
                    "customer_id": cust["customer_id"],
                    "product_id": pid,
                    "open_date": open_date.strftime("%Y-%m-%d"),
                    "balance": round(balance, 2),
                    "status": status,
                })

        return pd.DataFrame(records)

    def _generate_transactions(
        self, customers: pd.DataFrame, holdings: pd.DataFrame
    ) -> pd.DataFrame:
        """Generate realistic transaction data."""
        rng = self.rng
        obs_start = pd.Timestamp(self.config.observation_start)
        obs_end = pd.Timestamp(self.config.observation_end)
        total_days = (obs_end - obs_start).days

        records = []
        txn_counter = 0

        # Merge customer info with holdings for context
        cust_products = holdings[holdings["status"] == "Active"].merge(
            customers[["customer_id", "annual_income", "channel_preference", "is_active"]],
            on="customer_id"
        )

        categories = [
            "Groceries", "Dining", "Entertainment", "Utilities",
            "Healthcare", "Transportation", "Shopping", "Travel",
            "Subscription", "Transfer", "ATM Withdrawal", "Salary",
            "Rent/Mortgage", "Insurance Premium"
        ]

        channels = ["Branch", "ATM", "Online", "Mobile", "POS"]

        for customer_id, group in cust_products.groupby("customer_id"):
            income = group["annual_income"].iloc[0]
            channel_pref = group["channel_preference"].iloc[0]
            is_active = group["is_active"].iloc[0]

            # Number of transactions
            base_txns = rng.integers(*self.config.n_transactions_per_customer_range)
            if not is_active:
                base_txns = max(base_txns // 4, 5)

            # Scale by income
            income_scale = 0.5 + (income / 200_000)
            n_txns = int(base_txns * income_scale)
            n_txns = min(n_txns, 800)

            product_ids_active = group["product_id"].values

            for _ in range(n_txns):
                txn_counter += 1

                # Random date
                days_offset = rng.integers(0, total_days)
                txn_date = obs_start + timedelta(days=int(days_offset))

                # Transaction type
                txn_type = rng.choice(
                    ["Debit", "Credit", "Transfer", "Fee", "Interest"],
                    p=[0.45, 0.30, 0.15, 0.05, 0.05]
                )

                # Amount (log-normal, scaled by income)
                if txn_type == "Fee":
                    amount = rng.choice([12.0, 35.0, 0.25, 5.0, 3.0])
                elif txn_type == "Interest":
                    amount = round(rng.uniform(0.01, income * 0.001), 2)
                elif txn_type in ["Debit", "Transfer"]:
                    amount = round(np.exp(rng.normal(3.5 + np.log(income / 50000), 1.2)), 2)
                    amount = min(amount, income * 0.1)
                else:  # Credit (salary, refunds, etc.)
                    amount = round(np.exp(rng.normal(4.0 + np.log(income / 50000), 1.0)), 2)
                    amount = min(amount, income / 6)

                amount = max(amount, 0.01)

                # Category
                if txn_type == "Credit":
                    category = rng.choice(["Salary", "Transfer", "Refund", "Interest"], p=[0.5, 0.25, 0.15, 0.1])
                elif txn_type == "Fee":
                    category = "Bank Fee"
                elif txn_type == "Interest":
                    category = "Interest"
                else:
                    category = rng.choice(categories)

                # Channel (biased by preference)
                channel = self._select_channel(channel_pref, txn_type, rng)

                # Product
                product_id = rng.choice(product_ids_active)

                records.append({
                    "transaction_id": f"T{str(txn_counter).zfill(10)}",
                    "customer_id": customer_id,
                    "transaction_date": txn_date.strftime("%Y-%m-%d"),
                    "amount": amount,
                    "transaction_type": txn_type,
                    "category": category,
                    "channel": channel,
                    "product_id": product_id,
                })

        logger.info(f"Generated {len(records)} transactions for {customers.shape[0]} customers")
        return pd.DataFrame(records)

    # ─── Helper Methods ───────────────────────────────────────────────────

    def _age_distribution(self):
        """Create a realistic age distribution (18-79)."""
        ages = np.arange(18, 80)
        # Peak around 35-45
        probs = np.exp(-0.5 * ((ages - 40) / 12) ** 2)
        probs[ages < 22] *= 0.5  # Fewer very young customers
        probs[ages > 70] *= 0.4  # Fewer very old
        return probs / probs.sum()

    def _assign_income_bands(self, ages: np.ndarray) -> np.ndarray:
        """Assign income bands correlated with age."""
        bands = []
        band_names = list(self.config.income_bands.keys())
        base_weights = np.array(self.config.income_band_weights)

        for age in ages:
            weights = base_weights.copy()
            if age < 25:
                weights[0] *= 2.0
                weights[3] *= 0.1
            elif age > 45:
                weights[2] *= 1.5
                weights[3] *= 1.5
                weights[0] *= 0.5
            weights /= weights.sum()
            bands.append(self.rng.choice(band_names, p=weights))

        return np.array(bands)

    def _assign_channels(self, ages: np.ndarray) -> np.ndarray:
        """Assign channel preference based on age."""
        channels = []
        for age in ages:
            if age < 30:
                ch = self.rng.choice(
                    ["Mobile", "Online", "Mixed", "Branch"],
                    p=[0.50, 0.30, 0.15, 0.05]
                )
            elif age < 50:
                ch = self.rng.choice(
                    ["Mobile", "Online", "Mixed", "Branch"],
                    p=[0.30, 0.30, 0.25, 0.15]
                )
            else:
                ch = self.rng.choice(
                    ["Mobile", "Online", "Mixed", "Branch"],
                    p=[0.10, 0.20, 0.30, 0.40]
                )
            channels.append(ch)
        return np.array(channels)

    def _product_adoption_probabilities(self, customer: pd.Series) -> np.ndarray:
        """Calculate product adoption probabilities for a customer."""
        probs = np.ones(len(self.config.products))
        product_list = list(self.config.products.values())

        income = customer["annual_income"]
        credit = customer["credit_score"]
        age = customer["age"]

        for i, prod in enumerate(product_list):
            cat = prod["category"]

            # Base adjustments
            if cat == "Deposits":
                probs[i] *= 2.0
            elif cat == "Loans":
                probs[i] *= (1.0 if credit > 600 else 0.3)
                if prod["name"] == "Mortgage":
                    probs[i] *= (2.0 if income > 60000 and age > 25 else 0.2)
            elif cat == "Cards":
                probs[i] *= 1.5
                if prod["name"] == "Credit Card":
                    probs[i] *= (1.5 if credit > 650 else 0.3)
            elif cat == "Insurance":
                probs[i] *= (1.5 if age > 30 else 0.5)
            elif cat == "Investment":
                probs[i] *= (2.0 if income > 80000 else 0.3)

        return probs

    def _generate_balance(self, customer: pd.Series, product_info: dict, rng) -> float:
        """Generate a realistic balance for a product."""
        income = customer["annual_income"]
        category = product_info["category"]

        if category == "Deposits":
            if product_info["name"] == "Term Deposit":
                return max(rng.lognormal(np.log(income * 0.3), 0.8), 500)
            elif product_info["name"] == "Savings Account":
                return max(rng.lognormal(np.log(income * 0.15), 1.0), 100)
            else:  # Checking
                return max(rng.lognormal(np.log(income * 0.05), 0.8), 50)
        elif category == "Loans":
            if product_info["name"] == "Mortgage":
                return max(rng.lognormal(np.log(income * 3), 0.5), 50000)
            else:  # Personal Loan
                return max(rng.lognormal(np.log(income * 0.2), 0.7), 1000)
        elif category == "Cards":
            if product_info["name"] == "Credit Card":
                return max(rng.lognormal(np.log(income * 0.03), 0.8), 0)
            else:
                return 0.0  # Debit cards don't carry balances
        elif category == "Insurance":
            return 0.0  # Premium product, no balance
        elif category == "Investment":
            return max(rng.lognormal(np.log(income * 0.5), 1.0), 1000)
        return 0.0

    @staticmethod
    def _select_channel(preference: str, txn_type: str, rng) -> str:
        """Select transaction channel based on preference and type."""
        if txn_type in ["Fee", "Interest"]:
            return "System"

        channel_map = {
            "Mobile": {"Mobile": 0.55, "Online": 0.25, "POS": 0.10, "ATM": 0.07, "Branch": 0.03},
            "Online": {"Online": 0.50, "Mobile": 0.20, "POS": 0.15, "ATM": 0.10, "Branch": 0.05},
            "Branch": {"Branch": 0.35, "ATM": 0.25, "POS": 0.20, "Online": 0.10, "Mobile": 0.10},
            "Mixed": {"Online": 0.25, "Mobile": 0.25, "POS": 0.20, "ATM": 0.15, "Branch": 0.15},
        }

        probs = channel_map.get(preference, channel_map["Mixed"])
        return rng.choice(list(probs.keys()), p=list(probs.values()))


def generate_and_save(output_dir: str = None):
    """Generate synthetic data and save to disk."""
    from config.settings import RAW_DATA_DIR

    output_dir = output_dir or str(RAW_DATA_DIR)

    generator = SyntheticDataGenerator()
    customers, transactions, products, holdings = generator.generate_all()

    # Save as CSV and Parquet
    for name, df in [
        ("customers", customers),
        ("transactions", transactions),
        ("products", products),
        ("product_holdings", holdings),
    ]:
        csv_path = f"{output_dir}/{name}.csv"
        parquet_path = f"{output_dir}/{name}.parquet"
        df.to_csv(csv_path, index=False)
        df.to_parquet(parquet_path, index=False)
        logger.info(f"Saved {name}: {len(df)} rows → {csv_path}")

    return customers, transactions, products, holdings


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_and_save()