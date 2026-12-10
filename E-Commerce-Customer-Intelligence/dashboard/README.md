# E-Commerce Customer Intelligence Platform: Streamlit dashboard

A six-page dashboard on the Olist Brazilian e-commerce data: **Overview, Revenue Analytics, Customer Analytics,
Product Analytics, Customer Segmentation (RFM) and Model Predictions**. Every number comes from the project's own
definitions: the SQL Business Questions notebook, the approved RFM rules and the existing validated Random Forest.

## Quick start

1. **Merge this package into the project repository.** Unzip it at the repository root so that the folder
   `E-Commerce Customer Intelligence/` merges with the existing one. Only two existing files change
   (`src/config.py` and `requirements.txt`, see `dashboard/CHANGES.md`); everything else is new. The raw data,
   processed dataset and notebooks are **not** duplicated in this package: they must already be in the repo.
2. **Create an environment (Python 3.12 recommended; tested on 3.12.3):**
   ```bash
   cd "E-Commerce Customer Intelligence"
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Run the dashboard from the project folder** (so that `.streamlit/config.toml` is picked up):
   ```bash
   streamlit run dashboard/app.py
   ```
   Open http://localhost:8501. The first page load builds the SQL base from the CSVs, computes the RFM segments and
   scores the model (about 20 seconds in testing); afterwards everything is cached and pages open in a few seconds.
4. **Run the tests (about 70 seconds):** `python -m pytest`

## Files the dashboard needs

| Path (inside `E-Commerce Customer Intelligence/`) | Source | Used for |
|---|---|---|
| `data/raw/csv/` (9 Olist CSVs; the SQL base reads 7 of them, RFM reads 3 of those) | repo | revenue, customer, product analytics and RFM |
| `data/processed/customer_value_processed.csv` | repo | model scoring (52,008 customers, 45 features) |
| `artifacts/categorical_encoders.joblib`, `artifacts/customer_labels.csv` | repo | only used by one test |
| `models/final_model_random_forest.joblib` | this package | the fitted Pipeline (preprocessing + Random Forest) |
| `artifacts/models.json`, `artifacts/model_comparison.csv` | this package | metadata, 45 feature names/order, recorded metrics, comparison |
| `notebooks/modeling/05_modeling.ipynb` | this package | how the model was built (not read by the app) |

If a model file is missing, the Model Predictions page says which one instead of failing.

## Pages

| Page | Content | Notebook questions |
|---|---|---|
| Overview | headline KPIs, monthly trend, top states, which population each section uses | Q1, Q3, Q5, Q6, Q10 |
| Revenue Analytics | month-range and state filters, monthly revenue with MoM/YoY growth, cities and states, AOV by quarter | Q3 to Q6 |
| Customer Analytics | purchase frequency, orders per active customer, customer AOV bands, 90-day repeat rate (0-90 or strict 1-90 days), time to second order | Q1, Q2, Q7, Q10, Q11 |
| Product Analytics | month and category filters, category and product rankings, review scores, repeat rate by first-order category | Q8, Q9, supporting question, Q12 |
| Customer Segmentation | eight RFM segments, R x M heatmap, filterable customer explorer with CSV download, score cut-offs | n/a (new) |
| Model Predictions | recorded test metrics, model comparison, gains curve, deciles, training vs test labelling, prediction explorer, customer lookup, feature importance | n/a (existing model) |

## Definitions and how the sections fit together

The three analysis populations are different **on purpose**; the Overview page shows them side by side.

| | SQL analytics (Revenue, Customer, Product) | RFM segmentation | Model predictions |
|---|---|---|---|
| Customers | 93,357 | 93,358 | 52,008 |
| Population | delivered orders **with a payment record**, Oct 2016 to Aug 2018 | delivered orders **with items**, purchased before 2018-09-01 | customers with a delivered order before **2018-03-01** |
| Money | order payment value (price + freight); product revenue = item price | sum of item `price` (freight excluded) | merchandise spend (item price) in the next 6 months |

* **SQL definitions are used as they are.** `src/sql_views.py` contains the three analysis views copied verbatim from
  the notebook (`vw_delivered_orders`, `vw_delivered_items`, `vw_customers`), run in memory on SQLite from the CSVs.
  The dashboard computes the metrics in pandas so that filters can work; with no filter they equal the notebook's
  SQL results (checked by `tests/test_analytics_vs_sql.py`, which runs the notebook's own queries).
* **Filters:** when a filter is active the page says so, because the numbers then describe the selection and differ
  from the notebook's full-period totals. Equal-period growth (Jan-Aug vs Jan-Aug) ignores the month filter.
* **RFM** (`src/rfm.py`): recency = days from the last delivered order's purchase date to 2018-09-01; frequency =
  delivered orders; monetary = sum of `order_items.price`. R and M are quintile scores (5 = best); F uses fixed
  tiers (1, 2, 3+ orders) because 97% of customers ordered once. Eight mutually exclusive segments, first match wins:
  Champions, Loyal Customers, At-Risk Repeat, New Customers, Promising, Need Attention, High-Value Lapsed, Lapsed.
  The full rules and cut-offs are on the page and in the code docstring. RFM has one more customer than the SQL base
  because it counts the single delivered order that has no payment record. 59 delivered orders were delivered after
  2018-09-01; they are kept because the approved rule is based on order status.
* **Model** (`src/model_service.py`): the existing Pipeline is loaded and **never retrained or modified**. Training
  and test customers are labelled by rebuilding the notebook's stratified 80/20 split (seed 42): 41,606 / 10,402.
  Recorded metrics are shown from `models.json` and re-computed live as an integrity check.

### Reading the model page correctly
The model is **experimental and weak**: test R² 0.0006, RMSE 19.716 against 19.722 for "always predict the average",
ROC-AUC 0.537 (interval contains 0.5), top-10% capture 23.5% of spend. Predictions are expected merchandise spend over the
6 months after 2018-03-01, are not probabilities, and exist only for the 52,008 modeling customers. Predictions for
training customers are in-sample.

## Project layout (new files marked *)

```
E-Commerce Customer Intelligence/
├── .streamlit/config.toml            * theme
├── requirements.txt                  * pinned and verified (replaces the original)
├── requirements-notebooks.txt        * the original notebook/PostgreSQL packages (unverified minimums)
├── pytest.ini                        *
├── dashboard/
│   ├── app.py                        * entry point and navigation
│   ├── ui.py, data.py                * look and feel, cached data access
│   ├── views/                        * one module per page
│   └── README.md, CHANGES.md, TEST_RESULTS.md   *
├── src/
│   ├── config.py                     (changed: raw path fix + new constants)
│   ├── sql_views.py                  * notebook SQL views on in-memory SQLite
│   ├── analytics.py                  * metrics Q1 to Q12 in pandas
│   ├── rfm.py                        * RFM engine (also: python -m src.rfm writes CSVs to artifacts/)
│   └── model_service.py              * model loading, split labels, scoring, metrics, checks
├── models/final_model_random_forest.joblib   *
├── artifacts/models.json, model_comparison.csv   *
├── notebooks/modeling/05_modeling.ipynb      *
└── tests/                            * 63 automated tests + optional browser smoke test
```
Existing placeholders `src/models.py`, `src/predict.py` and `src/train.py` (empty) are untouched.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "The model was saved with scikit-learn 1.9.1 but this environment has ..." | Install the pinned versions: `pip install -r requirements.txt` |
| "Missing model file: ..." | Copy the package's `models/` and `artifacts/` files into the project |
| `FileNotFoundError` for `data/raw/CSVs` | You are running an old `src/config.py`; the folder is `data/raw/csv` (fixed in this package) |
| Theme or colours look different | Start Streamlit from `E-Commerce Customer Intelligence/` so `.streamlit/config.toml` is found |
| Pip conflict when installing notebook packages | Use a separate environment for `requirements-notebooks.txt` |

## Not covered
Windows/macOS runs, Python versions other than 3.12.3, deployment (for example Streamlit Community Cloud) and mobile layouts
were not tested. The dashboard does not connect to PostgreSQL: the notebook's SQL runs on SQLite from the CSVs, which is
what the Business Questions notebook itself does. Nothing was pushed to GitHub.
