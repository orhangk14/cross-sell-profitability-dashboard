# Metric Definitions

## Revenue Components

### Interest Income Proxy
**Formula:** `average_balance * net_interest_margin_rate * days_active / 365`
- `net_interest_margin_rate`: Assumed 3.5% for deposits, 8.5% for loans
- `average_balance`: Mean of monthly ending balances over observation period

### Fee Income Proxy
**Formula:** `sum(transaction_fees) + monthly_maintenance_fee * months_active + overdraft_fees`
- Transaction fees: \$0.25 per debit transaction beyond 20/month
- Maintenance fee: \$12/month (waived if balance > \$5,000)
- Overdraft fees: \$35 per occurrence

### Interchange Proxy
**Formula:** `total_card_spend * interchange_rate`
- `interchange_rate`: 1.8% for credit, 0.5% for debit

## Cost Components

### Servicing Cost Proxy
**Formula:** `base_servicing_cost + (num_support_contacts * cost_per_contact) + (num_branch_visits * cost_per_visit)`
- `base_servicing_cost`: \$5/month
- `cost_per_contact`: \$8 (call center), \$2 (digital)
- `cost_per_visit`: \$15

### Risk Cost Proxy
**Formula:** `outstanding_balance * probability_of_default * loss_given_default`
- `probability_of_default`: Derived from credit score band
- `loss_given_default`: Assumed 40%

### Funding Cost Proxy
**Formula:** `average_balance * funding_rate`
- `funding_rate`: Assumed 2.0% (cost of funds)

## Derived Metrics

### Customer Profit
**Formula:** `interest_income + fee_income + interchange_income - servicing_cost - risk_cost - funding_cost`

### Risk-Adjusted Profit
**Formula:** `customer_profit - expected_loss_reserve`

### CLV Proxy (3-Year)
**Formula:** `customer_profit * (1 + growth_rate) * discount_factor_3yr`
- `growth_rate`: Based on balance trend (capped at 15%)
- `discount_factor_3yr`: 1 / (1 + 0.08)^1.5 (mid-period discounting at 8%)

## Cross-Sell Metrics

### Product Penetration Ratio
**Formula:** `num_products_held / total_products_available`

### RFM Score
- **Recency:** Days since last transaction (lower = better)
- **Frequency:** Number of transactions in observation period
- **Monetary:** Total transaction value in observation period
- Each scored 1-5 using quintile binning

### Under-Penetration Index
**Formula:** `segment_avg_products / overall_avg_products`
- Values < 1.0 indicate under-penetration