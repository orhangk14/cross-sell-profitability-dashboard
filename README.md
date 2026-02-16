# 📊 Cross-Sell Opportunity & Customer Profitability Dashboard

An end-to-end analytics product that ingests synthetic banking customer data, engineers financial and behavioral features, trains ML models, and delivers two interactive Streamlit dashboards for **cross-sell opportunity identification** and **customer profitability analysis**.

---

## 🏗️ Architecture

    ┌─────────────────────────────────────────────────────────────────┐
    │                        DATA PIPELINE                            │
    │                                                                 │
    │  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────────┐  │
    │  │ Synthetic │──▶│  Data    │──▶│ Feature  │──▶│   ML       │  │
    │  │ Data Gen  │   │ Cleaning │   │ Engineer │   │  Models    │  │
    │  └──────────┘   └──────────┘   └──────────┘   └────────────┘  │
    │       │              │              │               │           │
    │       ▼              ▼              ▼               ▼           │
    │   data/raw/     data/cleaned/  data/features/  data/models/    │
    │                                                                 │
    └─────────────────────────┬───────────────────────────────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │   Streamlit Dashboard │
                  │  ┌─────────────────┐  │
                  │  │  Cross-Sell     │  │
                  │  │  Dashboard      │  │
                  │  ├─────────────────┤  │
                  │  │  Profitability  │  │
                  │  │  Dashboard      │  │
                  │  └─────────────────┘  │
                  └───────────────────────┘

---

## 📁 Project Structure

    cross-sell-profitability-dashboard/
    │
    ├── config/
    │   ├── __init__.py
    │   └── settings.py
    │
    ├── data/
    │   ├── raw/
    │   ├── cleaned/
    │   ├── features/
    │   └── models/
    │
    ├── src/
    │   ├── data_generation/
    │   │   └── synthetic_data.py
    │   ├── data_cleaning/
    │   │   └── cleaner.py
    │   ├── feature_engineering/
    │   │   ├── cross_sell_features.py
    │   │   └── profitability_features.py
    │   ├── modeling/
    │   │   ├── cross_sell_model.py
    │   │   ├── profitability_model.py
    │   │   └── segmentation.py
    │   ├── utils/
    │   │   ├── data_loader.py
    │   │   ├── validators.py
    │   │   └── metrics.py
    │   └── pipeline/
    │       └── orchestrator.py
    │
    ├── dashboard/
    │   ├── app.py
    │   ├── pages/
    │   │   ├── 1_Cross_Sell_Dashboard.py
    │   │   └── 2_Profitability_Dashboard.py
    │   └── components/
    │       ├── charts.py
    │       ├── filters.py
    │       └── kpi_cards.py
    │
    ├── tests/
    │   ├── test_cleaning.py
    │   ├── test_features.py
    │   ├── test_profitability.py
    │   └── test_models.py
    │
    ├── docs/
    │   ├── architecture.md
    │   ├── data_dictionary.md
    │   ├── metric_definitions.md
    │   └── kpi_list.md
    │
    ├── requirements.txt
    ├── setup.py
    ├── Makefile
    ├── Dockerfile
    ├── docker-compose.yml
    ├── .gitignore
    └── README.md

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### Setup

Clone the repository and install dependencies:

    git clone <repo-url>
    cd cross-sell-profitability-dashboard
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

### Run the Full Pipeline

Using Make:

    make all
    make dashboard

Or manually:

    python -m src.data_generation.synthetic_data
    python -m src.pipeline.orchestrator
    streamlit run dashboard/app.py

---

## 📊 Dashboards

### Cross-Sell Opportunity Dashboard

| Component | Description |
|-----------|-------------|
| Opportunity Distribution | Histogram of propensity scores across customers |
| Product Recommendation | Next-best-product view per customer |
| Segment Heatmap | Cross-sell opportunity density by segment |
| Customer Drill-Down | Individual customer detail with product gaps |

### Customer Profitability Dashboard

| Component | Description |
|-----------|-------------|
| Profit Distribution | Histogram showing profit/loss spread |
| Profit vs Risk | Scatter plot of profit against risk metrics |
| Revenue vs Cost Breakdown | Stacked bar by revenue/cost component |
| Cohort Trends | Profitability trends by acquisition cohort |

---

## 📐 Key Metrics

### Revenue Components

- **Interest Income** = balance x NIM rate (3.5% deposits, 8.5% loans)
- **Fee Income** = transaction fees + maintenance fees + overdraft fees
- **Interchange Income** = card spend x interchange rate (1.8% credit, 0.5% debit)

### Cost Components

- **Servicing Cost** = base (\$5/mo) + call center (\$8/contact) + branch (\$15/visit)
- **Risk Cost** = loan balance x PD x LGD (LGD = 40%)
- **Funding Cost** = total balance x funding rate (2.0%)

### Derived Metrics

- **Customer Profit** = Total Revenue - Total Cost
- **Risk-Adjusted Profit** = Profit - additional risk reserve
- **CLV Proxy** = Profit x horizon x discount factor (3yr, 8% rate)

---

## 🧪 Testing

Run all tests:

    pytest tests/ -v

With coverage:

    pytest tests/ -v --cov=src --cov-report=term-missing

---

## 🐳 Docker

Build and run:

    docker-compose up --build

Access dashboard at http://localhost:8501

---

## 📋 Data Assumptions

| Assumption | Value | Rationale |
|-----------|-------|-----------|
| Synthetic customers | 10,000 | Sufficient for segmentation |
| Observation period | 2022-2024 | 3 years of history |
| Products | 10 | Typical retail bank catalog |
| NIM (deposits) | 3.5% | Industry average |
| NIM (loans) | 8.5% | Blended rate |
| Funding rate | 2.0% | Cost of funds |
| LGD | 40% | Basel II standard |
| Discount rate | 8% | WACC proxy |

---

## 📝 License

Educational and portfolio purposes only. Synthetic data only — no real customer information.