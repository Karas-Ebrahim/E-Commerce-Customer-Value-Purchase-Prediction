# Test results

All results below come from runs performed while building the dashboard. Nothing here is claimed without a run.

## Environment
Clean-room check: a fresh copy of the GitHub repository (`main`), this package unzipped over it, and a **new virtual
environment installed only from `requirements.txt`**: Python 3.12.3, streamlit 1.68.0, plotly 7.2.0, pandas 3.0.6,
numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, category_encoders 2.13.0, pytest 9.2.0.
`pip check`: *No broken requirements found.* Linux only.

## 1. Automated suite: 63 passed, 0 failed (70 s)

| File | Tests | What it proves |
|---|---|---|
| `test_analytics_vs_sql.py` | 19 | Every metric Q1 to Q12 and the supporting review analysis equals the **notebook's own SQL**, executed on the same data (values compared within the SQL's own rounding). Also: analysis base (96,477 orders, 93,357 customers, 15,422,461.77), the notebook's headline numbers, and that month, state and category **filters** equal SQL with a `WHERE` clause, including month-over-month growth under a state filter |
| `test_rfm.py` | 19 | 93,358 customers, unique ids; monetary total equals the raw item prices of delivered orders to the cent; recency definition; scores re-derived independently; every R/F/M combination maps to exactly one of 8 segments; 13 rule cases; **the RFM engine reproduces frequency, merchandise value and recency of all 52,008 customers in the processed ML dataset** (at the ML cutoff with the ML delivered-before-cutoff rule) |
| `test_model.py` | 8 | Pipeline is the Random Forest with 45 features in the same names and order as the processed dataset and `models.json`; split is 41,606 / 10,402 (475 / 119 buyers); **all 8 recorded test metrics and the train RMSE are reproduced to 1e-9**; predictions are valid, independent of column order and robust to NaN; clear error when the model file is missing; the repo encoders reproduce the processed state/category columns |
| `test_app.py` | 15 | Each page runs without exception; Overview KPIs equal the notebook; widget interactions (state filter -> SP revenue 5,770,266.19 as in Q5, month filter, empty selection, strict repeat definition, 365+ day population, category filter -> Q8 values, segment explorer incl. empty selection, prediction lookup, split radio); the Model page states that performance is weak, shows the 52,008-customer scope and labels training vs test; missing model files produce an explanation, not a crash |
| `test_paths.py` | 2 | `data/raw/csv` exists with 9 files (case fix); all declared artifact paths exist |

### The tests can fail
Three deliberate bugs were injected and each was caught (then reverted): an AOV band edge changed from 100 to 101
(Q7 test failed), the month-over-month range started a month early (Q3 test failed), and the repeat-rate denominator
changed to all customers (Overview test failed).

## 2. Real browser run (Chromium, real Streamlit server, clean-room environment)
All 6 pages and all 14 tabs were opened and clicked: **0 Streamlit exception boxes, 0 JavaScript errors**.
Re-run with `tests/browser_smoke.py`. Full-page screenshots were reviewed by eye.
Timing (this sandbox): first Overview load about 17 to 22 s (builds SQL base, RFM and model scores); other pages 4 to 6 s.
`python -m src.rfm` also ran successfully (93,358 customers).

## 3. Problems found by testing and fixed
| Found by | Problem | Fix |
|---|---|---|
| test suite | `load_bundle` crashed while building its "missing file" message for a path outside the project | safe relative-path helper |
| browser review | dead `/overview` URL ("Page not found" dialog) | default page has no custom URL |
| browser review | legend overlapped chart titles; orders axis started below zero | legend moved under the title; both axes start at 0 |
| browser review | truncated KPI labels/values; clipped bar label | shorter labels, wider axis range |
| wording review | "weak but positive signal" and "only 57.7%" overstated the model; "one large purchase" overstated High-Value Lapsed | reworded to match the evidence |
| test development | my test helper compared text columns as numbers; pandas 3 rejects writing NaN into integer columns | test-code fixes only |

## 4. Not tested
Windows or macOS, Python versions other than 3.12.3, browsers other than Chromium, mobile screens, deployment
(for example Streamlit Community Cloud), multi-user load, and a PostgreSQL connection (the dashboard does not use one).
The uncertainty figures on the Model page (bootstrap and cross-validation intervals) are **quoted from the notebook's
printed output**; they are not recomputed by the dashboard, whereas all other model metrics are.
