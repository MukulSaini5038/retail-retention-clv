# Customer Segmentation, Churn Prediction & Probabilistic CLV Optimization

An end-to-end data science and decision-optimization pipeline built on **1.06M+ e-commerce transactions** (UCI Online Retail II) to identify high-risk, high-value customers and maximize retention marketing ROI.

---

## 1. Business Problem
Blanket retention discounting destroys marketing margins: offering incentives to all customers—or even to all predicted churners—wastes budget on low-value one-time buyers whose expected gross profit is lower than the cost of the offer.

This project answers three core commercial questions:
1. **Behavioral Personas:** What distinct buyer segments exist across purchasing cadence, basket diversity, and spend?
2. **Leak-Free Risk & Value Estimation:** Which customers are likely to churn over the next 90 days, and what is their expected 90-day Customer Lifetime Value (CLV)?
3. **Budget Allocation Policy:** Which customers should receive retention vouchers, which should get VIP early access, and which likely churners should be left alone to protect net profit?

---

## 2. Architecture & Leak-Free Temporal Pipeline

To prevent target leakage, the two-year transaction log (`2009-12-01` to `2011-12-09`) is strictly partitioned at **`2011-09-09`**:

* **Data Cleaning Funnel:** Filtered 1,067,371 raw rows down to **776,606 valid product purchases** across **5,852 unique customers** (£17.07M revenue) by removing 34,335 duplicate records, 243,007 anonymous guest rows, cancelled invoices (`C`-prefixed—retained separately to engineer customer cancellation features), and non-product fees (`POST`, `DOT`, `M`, `BANK CHARGES`, etc.).
* **Observation Window (`2009-12-01` to `2011-09-08`):** Engineered 13 behavioral features strictly prior to cutoff across **5,253 active customers**, including Recency, Frequency, Monetary, product catalog diversity, average days between orders, basket size, UK residency, and historical cancellation rate.
* **Prediction Window (`2011-09-09` to `2011-12-09` — 90 Days):** Used exclusively to compute ground-truth labels (`56.33%` 90-day churn rate) and out-of-sample financial simulation benchmarks.

---

## 3. Customer Segmentation (Log-Scaled K-Means)

Applying `log1p` transformation and `StandardScaler` prior to K-Means clustering prevents wholesale outliers from distorting distance metrics, separating the 5,253 customers into four actionable personas:

| Cluster | Business Persona | Customers | Median Recency | Median Frequency | Median Spend | Unique Items | 90d Churn Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2** | **Champions / Wholesale VIPs** | 943 | 21 days | 13 | £5,242.18 | 163 | 17.0% |
| **1** | **At-Risk Core Regulars** | 1,572 | 97 days | 5 | £1,266.92 | 68 | 46.0% |
| **3** | **Dormant Seasonal Buyers** | 1,416 | 307 days | 1 | £564.76 | 30 | 74.0% |
| **0** | **Hibernating Low-Value** | 1,322 | 302 days | 1 | £182.90 | 11 | 79.0% |

---

## 4. Predictive Modeling Results

* **Churn Classification (`LightGBM`):** Evaluated via 5-fold Stratified Cross-Validation and a 20% held-out test split:
  * **5-Fold CV ROC-AUC:** `0.7896 (+/- 0.0083)`
  * **Test ROC-AUC:** `0.7997` | **Test PR-AUC:** `0.8229` | **Churn Recall:** `0.82`
  * **Top Predictors:** `recency_days`, `total_units`, `product_diversity`, `avg_days_between_orders`, and `avg_order_value`.
* **Probabilistic CLV (`BG/NBD + Gamma-Gamma`):** Modeled expected 90-day purchase frequency and conditional average order value via the `lifetimes` library (median predicted 90-day CLV: **£148.35**).

---

## 5. 2×2 Retention Action Matrix & Financial ROI Simulation

Combining predicted churn probability (`threshold = 0.50`) with predicted 90-day CLV (`threshold = £148.35`) segments the customer base into four operational tiers:

| Action Segment | Customers | Avg Churn Prob | Actual Churn | Avg 90d CLV | Recommended Strategy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Priority Retention Offer** *(High CLV + High Risk)* | 847 | 0.69 | 81.0% | £378.34 | Targeted £25 win-back voucher / outreach |
| **2. VIP Loyalty & Early Access** *(High CLV + Low Risk)* | 1,780 | 0.23 | 18.0% | £919.06 | No discounting; reward with early access |
| **3. Automated Nurture / Upsell** *(Low CLV + Low Risk)* | 257 | 0.41 | 20.0% | £93.87 | Zero-cost email cross-sell recommendations |
| **4. Do Not Spend / Let Churn** *(Low CLV + High Risk)* | 2,369 | 0.78 | 81.0% | £54.63 | Exclude from paid offers (negative unit economics) |

### Campaign Financial Simulation
*Assumptions: £25 retention voucher cost per targeted customer, 40% gross margin, and 25% save rate among true churners.*

| Retention Policy | Customers Targeted | Campaign Cost | Expected Saved Gross Profit | Net Profit / Loss | Net ROI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Blanket Offer to Everyone** | 5,253 | £131,325.00 | £53,022.41 | **-£78,302.59** | **-59.6%** |
| **B. Offer to ALL Predicted Churners** | 3,216 | £80,400.00 | £37,005.03 | **-£43,394.97** | **-54.0%** |
| **C. Targeted High-CLV + High-Risk Only** | **847** | **£21,175.00** | **£27,091.77** | **+£5,916.77** | **+27.9%** |

> **Key Takeaway:** Targeting only Segment 1 cuts campaign spend by **73.7%** compared to targeting all predicted churners and swings campaign profitability from a **-£43,395 net loss (-54.0% ROI)** to a **+£5,917 net profit (+27.9% ROI)**.

![2x2 Action Matrix](figures/action_matrix_2x2.png)
![ROI Comparison](figures/roi_comparison.png)

---

## 6. Repository Structure & Setup

```text
retail-retention-clv/
├── data/                                    # Raw & processed parquet files (gitignored)
├── figures/                                 # Exported 2x2 matrix & ROI charts
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb            # Anomaly audit, cancellation extraction & cleaning
│   ├── 02_features_and_segmentation.ipynb   # Temporal split, feature engineering & K-Means
│   ├── 03_churn_and_clv_modeling.ipynb      # LightGBM churn classifier & BG/NBD + Gamma-Gamma CLV
│   └── 04_roi_policy_simulation.ipynb       # 2x2 decision matrix & financial ROI simulation
├── requirements.txt
└── README.md