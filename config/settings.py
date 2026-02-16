"""
Configuration settings for the Cross-Sell & Profitability Dashboard.
All assumptions, parameters, and file paths are centralized here.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEAN_DATA_DIR = DATA_DIR / "cleaned"
FEATURE_DIR = DATA_DIR / "features"
MODEL_DIR = DATA_DIR / "models"

# Create directories if they don't exist
for d in [RAW_DATA_DIR, CLEAN_DATA_DIR, FEATURE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─── Data Generation Parameters ──────────────────────────────────────────────

@dataclass
class DataGenConfig:
    n_customers: int = 10_000
    n_transactions_per_customer_range: tuple = (10, 500)
    observation_start: str = "2022-01-01"
    observation_end: str = "2024-12-31"
    random_seed: int = 42

    # Product catalog
    products: Dict[str, Dict] = field(default_factory=lambda: {
        "P001": {"name": "Savings Account", "category": "Deposits", "monthly_fee": 0.0, "annual_rate": 0.025},
        "P002": {"name": "Checking Account", "category": "Deposits", "monthly_fee": 12.0, "annual_rate": 0.001},
        "P003": {"name": "Personal Loan", "category": "Loans", "monthly_fee": 0.0, "annual_rate": 0.085},
        "P004": {"name": "Mortgage", "category": "Loans", "monthly_fee": 0.0, "annual_rate": 0.065},
        "P005": {"name": "Credit Card", "category": "Cards", "monthly_fee": 0.0, "annual_rate": 0.199},
        "P006": {"name": "Debit Card", "category": "Cards", "monthly_fee": 0.0, "annual_rate": 0.0},
        "P007": {"name": "Term Deposit", "category": "Deposits", "monthly_fee": 0.0, "annual_rate": 0.04},
        "P008": {"name": "Life Insurance", "category": "Insurance", "monthly_fee": 45.0, "annual_rate": 0.0},
        "P009": {"name": "Investment Fund", "category": "Investment", "monthly_fee": 15.0, "annual_rate": 0.0},
        "P010": {"name": "Home Insurance", "category": "Insurance", "monthly_fee": 30.0, "annual_rate": 0.0},
    })

    regions: List[str] = field(default_factory=lambda: [
        "Northeast", "Southeast", "Midwest", "Southwest", "West"
    ])

    income_bands: Dict[str, tuple] = field(default_factory=lambda: {
        "Low": (15_000, 40_000),
        "Medium": (40_000, 80_000),
        "High": (80_000, 150_000),
        "Very High": (150_000, 500_000),
    })

    income_band_weights: List[float] = field(default_factory=lambda: [0.25, 0.40, 0.25, 0.10])


# ─── Profitability Assumptions ────────────────────────────────────────────────

@dataclass
class ProfitabilityConfig:
    # Interest margins
    deposit_nim: float = 0.035          # Net interest margin on deposits
    loan_nim: float = 0.085             # Net interest margin on loans
    funding_rate: float = 0.020         # Cost of funds

    # Fee assumptions
    txn_fee_threshold: int = 20         # Free debit transactions per month
    txn_fee_per_excess: float = 0.25    # Fee per excess transaction
    maintenance_fee_monthly: float = 12.0
    maintenance_fee_waiver_balance: float = 5_000.0
    overdraft_fee: float = 35.0

    # Interchange
    credit_interchange_rate: float = 0.018
    debit_interchange_rate: float = 0.005

    # Servicing costs
    base_servicing_monthly: float = 5.0
    cost_per_call: float = 8.0
    cost_per_digital_contact: float = 2.0
    cost_per_branch_visit: float = 15.0

    # Risk
    loss_given_default: float = 0.40
    pd_by_credit_band: Dict[str, float] = field(default_factory=lambda: {
        "Excellent": 0.005,    # 750+
        "Good": 0.015,        # 700-749
        "Fair": 0.04,         # 650-699
        "Poor": 0.10,         # 550-649
        "Very Poor": 0.20,    # <550
    })

    # CLV
    discount_rate: float = 0.08
    clv_horizon_years: float = 3.0
    max_growth_rate: float = 0.15


# ─── Model Parameters ────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    test_size: float = 0.2
    random_seed: int = 42
    n_clusters: int = 5
    cross_sell_threshold: float = 0.5


# ─── Dashboard Config ────────────────────────────────────────────────────────

@dataclass
class DashboardConfig:
    page_title: str = "Cross-Sell & Profitability Dashboard"
    page_icon: str = "📊"
    layout: str = "wide"
    theme_primary_color: str = "#1f77b4"
    theme_secondary_color: str = "#ff7f0e"
    profit_color: str = "#2ca02c"
    loss_color: str = "#d62728"


# ─── Instantiate configs ─────────────────────────────────────────────────────

data_gen_config = DataGenConfig()
profitability_config = ProfitabilityConfig()
model_config = ModelConfig()
dashboard_config = DashboardConfig()