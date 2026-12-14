# E-Commerce Customer Intelligence & Purchase Prediction - DEPI Grad Project

An end-to-end Data Science project that turns real-world e-commerce transaction data into actionable business insights using **SQL, Python, Machine Learning, RFM customer segmentation, and interactive Streamlit dashboards**.

The project uses the **Olist Brazilian E-Commerce Public Dataset** to build a relational data layer, answer business questions, understand customer and product behavior, and estimate customers' future merchandise spending.

<p align="center">
  <a href="https://e-commerce-customer-value-purchase-prediction.streamlit.app/"><strong>🚀 Open the Live Dashboard</strong></a>
  &nbsp; | &nbsp;
  <a href="https://github.com/Karas-Ebrahim/E-Commerce-Customer-Value-Purchase-Prediction"><strong>GitHub Repository</strong></a>
</p>

<p align="center">
  <img src="Project%20Infographic.png" alt="E-Commerce Customer Intelligence Project Infographic" width="900">
</p>

---

## Table of Contents

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [Project Objectives](#-project-objectives)
- [Data Source](#-data-source)
- [Solution Architecture](#-solution-architecture)
- [Database Design and SQL](#-database-design-and-sql)
- [EDA and Preprocessing](#-eda-and-preprocessing)
- [Machine Learning: Customer-Value Regression](#-machine-learning-customer-value-regression)
- [Interactive Streamlit Dashboard](#-interactive-streamlit-dashboard)
- [Automated Testing](#-automated-testing)
- [Technology Stack](#-technology-stack)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Team and Responsibilities](#-team-and-responsibilities)
- [Project Documents](#-project-documents)
- [Limitations and Implementation Notes](#-limitations-and-implementation-notes)

---

## 📌 Project Overview

**E-Commerce Customer Intelligence** is a DEPI graduation project that combines relational data management, SQL business analytics, exploratory analysis, feature engineering, supervised machine learning, and an interactive dashboard in one workflow.

The platform is built around two complementary goals:

1. **Business intelligence:** understand customer purchasing frequency, revenue, average order value, product performance, and repeat-purchase behavior.
2. **Predictive intelligence:** estimate the merchandise value a customer may generate during a defined future period, based on historical customer behavior.

Rather than treating the Olist files as one large flat table, the project preserves their relational structure, validates keys and relationships, and creates analytical datasets at clearly defined levels of detail.

## 🎯 Business Problem

An e-commerce business may collect large volumes of customer, order, product, payment, and review data without having a unified view of its performance or customer behavior.

This makes it harder to answer questions such as:

- How frequently do customers place delivered orders?
- How does order payment value change over time and across customer locations?
- What is the Average Order Value (AOV), both at order level and customer level?
- Which product categories and individual products contribute most to product sales?
- How long does it typically take customers to place a second order?
- Which customers may deserve more attention based on their expected future spending?

The project turns these disconnected records into a structured analytics and prediction workflow that can support business monitoring and customer prioritization.

## ✅ Project Objectives

- Build a relational PostgreSQL database from the nine Olist source tables.
- Validate primary keys, foreign keys, referential integrity, and relationship cardinality.
- Create SQL views and analytical queries without multiplying rows during one-to-many joins.
- Answer 12 SQL business questions across customer frequency, revenue, AOV, product performance, and repeat-purchase patterns.
- Perform EDA, missing-value analysis, outlier investigation, correlation analysis, and feature selection.
- Engineer customer-level historical features and define a future-spending regression target.
- Compare baseline and tuned regression models and evaluate their predictive and customer-ranking behavior.
- Deliver the analysis through an interactive Streamlit dashboard.
- Add automated tests for analytics, model integrity, RFM logic, dashboard behavior, and repository paths.

---

## 📊 Data Source

The project is based on the **[Olist Brazilian E-Commerce Public Dataset on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)**.

The original source is split into nine related CSV files:

| Source table | What it contains |
|---|---|
| `olist_customers_dataset.csv` | Customer identifiers and customer location. |
| `olist_orders_dataset.csv` | Orders, order status, and purchase/delivery timestamps. |
| `olist_order_items_dataset.csv` | Product line items within each order, including item price and freight. |
| `olist_order_payments_dataset.csv` | Payment records, payment types, installments, and payment values. |
| `olist_order_reviews_dataset.csv` | Customer review identifiers, scores, comments, and timestamps. |
| `olist_products_dataset.csv` | Product attributes and product-category identifiers. |
| `olist_sellers_dataset.csv` | Seller identifiers and seller locations. |
| `olist_geolocation_dataset.csv` | ZIP-code prefixes and geographic coordinates. |
| `product_category_name_translation.csv` | Portuguese-to-English product-category translations. |

### Dataset availability

The original CSV files are **not included in this GitHub repository** because of their combined size (approximately 150 MB in the project setup). Download the dataset from Kaggle and place the nine CSV files locally under:

```text
data/
└── raw/
    └── csv/
        ├── olist_customers_dataset.csv
        ├── olist_orders_dataset.csv
        ├── olist_order_items_dataset.csv
        ├── olist_order_payments_dataset.csv
        ├── olist_order_reviews_dataset.csv
        ├── olist_products_dataset.csv
        ├── olist_sellers_dataset.csv
        ├── olist_geolocation_dataset.csv
        └── product_category_name_translation.csv
```

The `data/unprocessed/` and `data/processed/` outputs are generated by the notebooks and are also expected to be available locally when running the complete workflow or the model-dependent dashboard features.

To avoid accidentally staging large local datasets, add these patterns to `.gitignore` if you intend to keep data files outside Git:

```gitignore
# Local Olist source files and generated modeling datasets
data/raw/csv/
data/unprocessed/
data/processed/
```

---

## 🏗️ Solution Architecture

The project separates source data, relational modeling, business analytics, customer-level modeling data, and presentation layers.

```text
                 OLIST SOURCE DATA
                    9 CSV TABLES
                         │
                         ▼
              POSTGRESQL DATA LAYER
                 ┌──────────────┐
                 │  raw schema  │  Original imported tables
                 └──────┬───────┘
                        ▼
                 ┌──────────────┐
                 │ core schema  │  Typed tables + PK/FK constraints
                 └──────┬───────┘
                        ▼
                RELATIONAL VALIDATION
             Keys · Cardinality · Integrity
                        │
             ┌──────────┴───────────┐
             ▼                      ▼
       SQL BUSINESS ANALYTICS   CUSTOMER-LEVEL DATA
       12 Business Questions    Historical Features + Target
             │                      │
             ▼                      ▼
       STREAMLIT ANALYTICS       EDA & PREPROCESSING
       Overview / Revenue       Cleaning / Feature Selection
       Customers / Products              │
       RFM / Predictions                ▼
                                  REGRESSION MODEL
                                  Model Comparison
                                  Evaluation & Targeting
                                         │
                                         ▼
                              STREAMLIT MODEL PREDICTIONS
```

### Important implementation detail

- **PostgreSQL** is used in the database-setup notebook to create the `raw` and typed `core` schemas, define constraints, and build the relational data layer.
- The SQL Business Questions notebook and the Streamlit dashboard use the project's analytical SQL definitions. The dashboard recreates the required analytical views in an **in-memory SQLite database** from the local CSV files; it does not open a PostgreSQL connection at dashboard runtime.
- The trained model is loaded by the dashboard through the project's model-service module and saved model artifact.

---

## 🗄️ Database Design and SQL

### PostgreSQL schemas

The database notebook imports the nine original tables into a `raw` schema and builds a typed `core` schema while leaving the raw source tables unchanged.

The `core` layer includes:

- Explicit primary keys and foreign keys for the validated relationships.
- `TIMESTAMP` columns for timestamp fields instead of keeping them as text.
- Exact `NUMERIC(12,2)` types for monetary values.
- A composite key for order items: `(order_id, order_item_id)`.
- A composite key for payments: `(order_id, payment_sequential)`.
- A composite key for reviews: `(review_id, order_id)`.
- A ZIP-level geolocation table (`geolocation_zip`) with one representative record per ZIP prefix.

The geolocation source contains multiple points per ZIP prefix, so it is aggregated before being represented as a one-row-per-prefix lookup. Category translations are also handled so product-category references can be represented consistently in the relational layer.

### SQL business analytics — 12 questions

The SQL analysis notebook addresses five business objectives:

| Objective | Questions | What is analyzed |
|---|---:|---|
| Customer Purchase Frequency | Q1–Q2 | Distribution of delivered orders per customer and monthly purchasing activity. |
| Revenue | Q3–Q5 | Total order payment value over time and by customer city/state. |
| Average Order Value | Q6–Q7 | Order-level AOV over time and customer-level AOV segments. |
| Product Performance | Q8–Q9 | Category and product rankings by product revenue and sales volume. |
| Repeat-Purchase Patterns | Q10–Q12 | 90-day repeat-purchase rates, time between the first and second order, and repeat rates by first-order category. |

A supporting analysis also examines review scores for high-volume product categories.

### Metric definitions matter

The project keeps different monetary definitions separate:

- **Order payment value:** aggregated `payment_value` from payment records; it represents what customers paid for delivered orders and includes freight.
- **Product revenue / merchandise value:** sum of `order_items.price`; freight is excluded.
- **Freight value:** shipping charges, analyzed separately from item prices.

This distinction prevents payment totals, product revenue, and merchandise value from being treated as interchangeable metrics.

---

## 🔍 EDA and Preprocessing

The EDA workflow starts from the customer-level unprocessed regression dataset and documents each transformation before it is applied.

Main activities include:

- Dataset shape, data types, missing-value patterns, and duplicate checks.
- Missing-value investigation based on the reason a value is absent, rather than applying one imputation rule to every column.
- Validity and consistency checks for engineered features.
- Outlier investigation that distinguishes implausible records from legitimate high-value customers.
- Distribution analysis for numeric and categorical features.
- Correlation analysis and redundancy checks.
- Feature engineering for meaningful missingness indicators, including whether a customer had a historical review.
- Feature selection supported by cross-validation checks.
- Automated profiling reports using `ydata-profiling`.

The saved EDA workflow documents the decision to remove five customers with implausible historical delivery-time values and to remove redundant or non-informative features where the checks support doing so.

Generated profiling reports are stored under `reports/`.

---

## 🤖 Machine Learning: Customer-Value Regression

### Prediction objective

The final supervised-learning task is **Customer-Value Regression**.

The model estimates the customer's merchandise value over the six months following the cutoff date:

```text
Target: future_merchandise_value_6m
Cutoff date: 2018-03-01
Target period: 2018-03-01 to 2018-08-31
```

The target is based on item prices (`order_items.price`) and **excludes freight**. It is a future merchandise-spend measure, not profit and not a complete Customer Lifetime Value calculation.

### Modeling population

| Item | Value |
|---|---:|
| Customers in the processed modeling dataset | 52,008 |
| Model input features | 45 |
| Customers with positive future spend | 594 (1.14%) |
| Customers with zero future spend | 98.86% |
| Training / test split | 80% / 20% |
| Training / test rows | 41,606 / 10,402 |

The target is highly zero-inflated. For that reason, the modeling notebook compares the models with constant baselines and reports ranking/targeting metrics in addition to regression metrics.

### Models compared

The modeling notebook evaluates:

- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- K-Nearest Neighbors Regressor
- Tweedie Regressor
- Histogram-based Gradient Boosting with Poisson loss

Hyperparameters are tuned using `GridSearchCV` with 3-fold cross-validation on the training set. The workflow also reports 5-fold cross-validation and bootstrap-based uncertainty estimates.

### Selected model and test results

The selected artifact is a tuned **Random Forest Regressor** with 100 trees, `max_depth=5`, and `min_samples_leaf=100`.

| Metric | Random Forest | Always-mean baseline |
|---|---:|---:|
| Test RMSE | 19.7159 | 19.7218 |
| Test R² | 0.0006 | approximately 0.0000 |
| Test MAE | 3.0158 | 3.0343 |
| Test ROC-AUC* | 0.5367 | 0.5000 |
| Test PR-AUC* | 0.0158 | 0.0114 |
| Share of test spend in the top predicted 10% | 23.5% | 12.1% (constant-ranking reference) |

\* ROC-AUC and PR-AUC are used as supplementary ranking views by distinguishing customers with positive future spend from customers with zero future spend. The main ML problem remains regression.

### Honest interpretation

The model's test RMSE is only marginally lower than the always-mean baseline, and its R² is close to zero. Therefore, the model should **not** be presented as a highly accurate point forecast of an individual customer's future spend.

Its more defensible use is as a **modest customer-prioritization / ranking signal**: the top 10% of test customers ranked by predicted value contained 23.5% of the observed future merchandise spend and 20 of the 119 test buyers. The result is uncertain because the test set contains relatively few positive-spend customers.

The dashboard presents model performance and limitations rather than claiming that a high prediction guarantees a purchase.

---

## 📈 Interactive Streamlit Dashboard

**Live application:** [E-Commerce Customer Intelligence Dashboard](https://e-commerce-customer-value-purchase-prediction.streamlit.app/)

The Streamlit dashboard contains six pages:

| Page | Main content |
|---|---|
| **Overview** | Headline KPIs, monthly trends, geographic highlights, and the separate populations used by SQL analytics, RFM, and model predictions. |
| **Revenue Analytics** | Monthly order payment value, month-over-month and year-over-year comparisons, city/state analysis, and AOV views. |
| **Customer Analytics** | Purchase frequency, active customers, customer AOV segments, repeat-purchase rates, and time to second order. |
| **Product Analytics** | Product-category and product rankings, sales volume, product revenue, and review-score analysis. |
| **Customer Segmentation** | RFM scoring, eight RFM segments, an R/F/M view, and a customer explorer with CSV export. |
| **Model Predictions** | Saved model performance, model comparison, prediction distribution, customer lookup, and customer-value prioritization. |

### Different pages use different analytical populations

The populations are intentionally not forced to match because each analysis has its own eligibility rules:

- **SQL revenue/customer/product analytics:** delivered orders with a payment record, covering the available analysis period.
- **RFM segmentation:** customers with delivered orders containing items before the RFM reference date.
- **Model predictions:** the 52,008 customers eligible for the regression dataset at the 2018-03-01 cutoff.

The Overview page explains these populations so dashboard users do not compare counts as though they describe an identical cohort.

---

## 🧪 Automated Testing

The repository includes a `pytest` test suite covering the core analytical and dashboard behavior.

| Test module | What it checks |
|---|---|
| `test_analytics_vs_sql.py` | Dashboard analytics against the SQL Business Questions definitions, including metric calculations and filters. |
| `test_rfm.py` | RFM population, monetary totals, recency, score rules, and segment assignments. |
| `test_model.py` | Model pipeline, feature order, split, saved metrics, predictions, model integrity, and encoders. |
| `test_app.py` | Dashboard page rendering, filters, customer/product/revenue views, and model-prediction interactions. |
| `test_paths.py` | Required data and artifact paths. |

The checked-in `dashboard/TEST_RESULTS.md` records **63 automated tests passed** in the documented test environment. It also documents a separate Chromium browser smoke test covering the six pages and dashboard tabs.

Run the automated suite locally with:

```bash
python -m pytest
```

The source CSVs and generated modeling data must be available locally for the data-dependent tests to pass.

---

## 🛠️ Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Relational database | PostgreSQL |
| SQL analysis | SQL, PostgreSQL, SQLite (in-memory dashboard analytics) |
| Data manipulation | pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| EDA and profiling | Jupyter Notebook, ydata-profiling |
| Machine Learning | scikit-learn |
| Model persistence | joblib |
| Dashboard | Streamlit |
| Configuration | python-dotenv |
| Testing | pytest |
| Version control | Git and GitHub |

---

## 📁 Repository Structure

The structure below reflects the project folder and files included in the repository snapshot. The raw Olist data and generated CSV datasets are kept locally and are not bundled with the repository.

```text
E-Commerce-Customer-Intelligence/
│
├── .streamlit/
│   └── config.toml
│
├── artifacts/
│   ├── categorical_encoders.joblib
│   ├── categorical_encoding_map.csv
│   ├── customer_labels.csv
│   ├── feature_drop_cv_results.csv
│   ├── feature_selection_decisions.csv
│   ├── model_comparison.csv
│   ├── models.json
│   └── target_correlations.csv
│
├── dashboard/
│   ├── app.py
│   ├── data.py
│   ├── ui.py
│   ├── views/
│   │   ├── customers.py
│   │   ├── overview.py
│   │   ├── predictions.py
│   │   ├── products.py
│   │   ├── revenue.py
│   │   └── segmentation.py
│   ├── README.md
│   ├── CHANGES.md
│   ├── TEST_RESULTS.md
│   └── requirements.txt
│
├── data/                         # Local data; source CSVs are not committed
│   ├── raw/
│   │   └── csv/                  # 9 original Olist CSV files
│   ├── unprocessed/              # SQL-generated customer regression dataset
│   └── processed/                # EDA/preprocessing output used by the model
│
├── models/
│   └── final_model_random_forest.joblib
│
├── notebooks/
│   ├── sql/
│   │   ├── 01_Database_Setup.ipynb
│   │   ├── business questions/
│   │   │   └── 02_Business_Questions_Olist_SQL.ipynb
│   │   └── Customer_Value_Regression_Data_Description.pdf
│   │
│   ├── eda & preprocessing/
│   │   ├── 03_eda_preprocessing.ipynb
│   │   └── 04_ydata_profiling.ipynb
│   │
│   └── modeling & evaluation/
│       └── 05_modeling_evaluation.ipynb
│
├── reports/
│   ├── eda_profile.html
│   └── eda_profile_raw.html
│
├── src/
│   ├── analytics.py
│   ├── config.py
│   ├── data.py
│   ├── model_service.py
│   ├── models.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── rfm.py
│   ├── sql_views.py
│   ├── train.py
│   └── __init__.py
│
├── tests/
│   ├── browser_smoke.py
│   ├── conftest.py
│   ├── test_analytics_vs_sql.py
│   ├── test_app.py
│   ├── test_model.py
│   ├── test_paths.py
│   ├── test_rfm.py
│   └── __init__.py
│
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── ECommerce_Customer_Value_Presentation.pptx
├── Project Documentation.pdf
├── Project Infographic.png
└── README.md
```

> `.devcontainer/` appears at the workspace level beside the `E-Commerce-Customer-Intelligence/` folder in the supplied VS Code screenshot; it is not shown as a child of the project root above.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Karas-Ebrahim/E-Commerce-Customer-Value-Purchase-Prediction.git
cd E-Commerce-Customer-Value-Purchase-Prediction
```

If the repository contains the project inside the `E-Commerce-Customer-Intelligence/` subfolder, enter that folder before running the commands below:

```bash
cd E-Commerce-Customer-Intelligence
```

### 2. Create a Python environment

Python **3.12.3** is the environment documented for the dashboard's clean-room test run.

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the project requirements:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download and place the Olist data

Download the [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), then place all nine CSV files under:

```text
data/raw/csv/
```

The repository does not include the raw CSVs. The SQL notebook, dashboard analytics, and data-dependent tests require these local files.

### 4. Configure PostgreSQL for the database notebook

Copy `.env.example` to `.env` and set the credentials for your local PostgreSQL server:

```dotenv
DB_USER=postgres
DB_PASSWORD=your_password_here
DB_HOST=localhost
DB_PORT=5432
DB_NAME=Olist_DB
```

Keep `.env` private and never commit it. Start PostgreSQL before running the database setup notebook.

### 5. Run the notebooks in sequence

Open the notebooks in VS Code or Jupyter and run them in this order:

1. `notebooks/sql/01_Database_Setup.ipynb` — import the source tables, create the PostgreSQL schemas, validate relationships, and prepare the customer-level regression data.
2. `notebooks/sql/business questions/02_Business_Questions_Olist_SQL.ipynb` — answer the SQL business questions.
3. `notebooks/eda & preprocessing/03_eda_preprocessing.ipynb` — clean, analyze, engineer, and preprocess the customer-level dataset.
4. `notebooks/eda & preprocessing/04_ydata_profiling.ipynb` — generate automated profiling reports.
5. `notebooks/modeling & evaluation/05_modeling_evaluation.ipynb` — train, tune, compare, and evaluate regression models; save the selected model and artifacts.

The notebooks create files under `data/unprocessed/`, `data/processed/`, `artifacts/`, and `reports/` as their respective stages run.

### 6. Run the Streamlit dashboard

Run from the project root so Streamlit can read `.streamlit/config.toml` and the application can resolve project paths:

```bash
streamlit run dashboard/app.py
```

Then open the local address printed by Streamlit (usually `http://localhost:8501`).

### 7. Run the tests

```bash
python -m pytest
```

The model artifact was saved with **scikit-learn 1.9.1**. Use a compatible scikit-learn version when loading `models/final_model_random_forest.joblib`; the dashboard checks model-version compatibility and reports a clear message if the installed version is incompatible.

---

## 👥 Team and Responsibilities

The team follows shared integration and review. Each lead owns a primary workstream, while all members contribute to understanding the complete project and preparing the final delivery.

| Team member | Role | Main responsibilities |
|---|---|---|
| **Karas Ebrahim** | **Team Leader & Integration Lead** | Team leadership, GitHub coordination, PostgreSQL database setup, project integration, presentation, and full-project participation. |
| **Mina Raouf** | **Analytics & Dashboard Lead** | GitHub coordination, SQL Business Questions (Q1–Q12), interactive Streamlit dashboard, and RFM integration. |
| **Toqa Tawfiq** | **EDA & Preprocessing Lead** | Exploratory Data Analysis, missing-value and outlier treatment, correlation and redundancy pruning, and the feature-engineering pipeline. |
| **Mariam Nabil** | **ML & Evaluation Lead** | Baseline and tuned model training, GridSearchCV, cross-validation, bootstrap uncertainty, and targeting-lift evaluation. |
| **Mariam Mohammed** | **ML & Evaluation Lead** | Baseline and tuned model training, GridSearchCV, cross-validation, bootstrap uncertainty, and targeting-lift evaluation. |

Task ownership identifies each member's primary responsibility; it does not mean that the workstreams operate independently. Integration, review, documentation, and presentation are shared activities.

---

## 📚 Project Documents

- [Project Documentation (PDF)](Project%20Documentation.pdf)
- [Project Presentation (PPTX)](ECommerce_Customer_Value_Presentation.pptx)
- [Project Infographic](Project%20Infographic.png)
- [Dashboard documentation](dashboard/README.md)
- [Dashboard changes](dashboard/CHANGES.md)
- [Dashboard test results](dashboard/TEST_RESULTS.md)

---

## ⚠️ Limitations and Implementation Notes

- **Historical data:** Olist covers a limited historical period (approximately October 2016 to August 2018). Findings should not be interpreted as a complete view of customers' lifetime behavior.
- **Zero-inflated target:** most eligible customers have zero merchandise spend in the six-month target window. This makes point predictions difficult and means the baseline comparison is essential.
- **Model strength:** the selected Random Forest is only marginally better than the always-mean baseline on test RMSE, with an R² close to zero. Its more defensible use is cautious customer ranking/targeting, not a precise spend forecast.
- **Different analytical populations:** SQL analytics, RFM segmentation, and model predictions use different eligibility rules. Their customer counts and totals should not be compared without considering those definitions.
- **Data files:** raw Olist CSVs and generated modeling datasets are not bundled with this repository; users must obtain or generate them locally.
- **Deployment scope:** the current user-facing application is the Streamlit dashboard. The supplied repository snapshot does not contain a standalone FastAPI service or an active MLflow experiment-tracking implementation, so neither is described as a completed component here.
- **Cloud/container tools:** Azure and Docker are not required by the current project setup.

---

<p align="center">
  <strong>From relational data to business insights and customer-value predictions.</strong><br>
  DEPI Graduation Project · E-Commerce Customer Intelligence
</p>
