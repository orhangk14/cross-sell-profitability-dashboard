# Data Dictionary

## customers table
| Field | Type | Description |
|-------|------|-------------|
| customer_id | STRING | Unique customer identifier |
| age | INT | Customer age in years |
| gender | STRING | M/F/Other |
| income_band | STRING | Low/Medium/High/Very High |
| annual_income | FLOAT | Estimated annual income |
| credit_score | INT | Credit score (300-850) |
| tenure_months | INT | Months since account opening |
| region | STRING | Geographic region |
| channel_preference | STRING | Branch/Online/Mobile/Mixed |
| acquisition_cohort | STRING | YYYY-MM of first product |
| is_active | BOOL | Active in last 90 days |

## transactions table
| Field | Type | Description |
|-------|------|-------------|
| transaction_id | STRING | Unique transaction ID |
| customer_id | STRING | FK to customers |
| transaction_date | DATE | Date of transaction |
| amount | FLOAT | Transaction amount |
| transaction_type | STRING | Debit/Credit/Transfer/Fee/Interest |
| category | STRING | Transaction category |
| channel | STRING | Branch/ATM/Online/Mobile/POS |
| product_id | STRING | FK to products |

## products table
| Field | Type | Description |
|-------|------|-------------|
| product_id | STRING | Unique product ID |
| product_name | STRING | Product display name |
| product_category | STRING | Deposits/Loans/Cards/Insurance/Investment |
| monthly_fee | FLOAT | Monthly product fee |
| annual_rate | FLOAT | Associated interest rate |

## product_holdings table
| Field | Type | Description |
|-------|------|-------------|
| customer_id | STRING | FK to customers |
| product_id | STRING | FK to products |
| open_date | DATE | Date product was opened |
| balance | FLOAT | Current balance |
| status | STRING | Active/Closed/Dormant |