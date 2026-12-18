# Olist Delivery & Review Intelligence — Streamlit dashboard

MITS SIP 2026 · Project 4. Interactive dashboard on top of the **already-trained** models from
`Ecommerce_delivery_model.ipynb`. Nothing is retrained and no number is hard-coded — every metric is
computed from your data files and the saved model outputs.

## What is inside `models/olist_models.joblib`

| Key | Content |
|---|---|
| `days_model` | sklearn `Pipeline`: `ColumnTransformer` (OneHotEncoder for 3 text columns + StandardScaler for 19 numbers) → **LGBMRegressor** (objective `mae`, 63 leaves, lr 0.03, 500 trees) |
| `review_model` | Same preprocessing → **LGBMClassifier** (31 leaves, lr 0.01, 300 trees, `class_weight="balanced"`) |
| `inputs` | The 22 model inputs, in order: `category, customer_state, seller_state, items_count, sellers_count, total_price, total_freight, total_weight, total_volume, paid_total, installments, payment_count, distance_km, no_location, promised_days, month, weekday, hour, same_state, seller_orders_before, seller_avg_days_before, km_per_day` |
| `cut_off` | 0.50 — a bad-review alert is raised when the probability is ≥ this value |
| `train_medians` | Training-set medians used to fill gaps in `distance_km, km_per_day, seller_avg_days_before, total_weight, total_volume, paid_total, installments, payment_count` |

`features.py` rebuilds those 22 columns from `orders_full.csv` with exactly the notebook's steps.
It was checked that the rebuilt test rows give **identical** predictions to `test_delivery_predictions.csv`
and `test_review_predictions.csv` (maximum difference 0.0), and the recomputed training medians match the bundle.

## Folder layout

```
olist_dashboard/
├── dashboard.py            ← run this
├── data_loader.py          ← loads model + files, computes metrics (cached)
├── features.py             ← notebook feature engineering, input-row builder
├── ui.py                   ← colours, KPI cards, chart template
├── views/                  ← one file per page
├── .streamlit/config.toml  ← theme
├── models/olist_models.joblib
├── data/orders_full.csv                  (from dashboard_data.zip)
├── data/test_delivery_predictions.csv    (from Olist_Final_Results.zip)
├── data/test_review_predictions.csv      (from Olist_Final_Results.zip)
├── data/days_results.csv                 (optional — model comparison)
└── data/review_results.csv               (optional — model comparison)
```

The other summary CSVs in `dashboard_data.zip` (states, categories, seller_table, late_vs_review, worst_categories)
were saved **without their index**, so they lost the state / category / seller names. The dashboard therefore
recomputes all of these from `orders_full.csv`. For `days_results.csv` and `review_results.csv` the model names are
restored from the notebook's printed order and then verified against metrics recomputed from the saved predictions;
if they ever don't match, the comparison is hidden instead of showing wrong labels.

## Run on Windows (VS Code terminal, PowerShell)

Use Python 3.11, 3.12 or 3.13.

```powershell
cd path\to\olist_dashboard
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run dashboard.py
```

The app opens at http://localhost:8501.
If PowerShell blocks the activate script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use Command Prompt with `.venv\Scripts\activate.bat`.

## Pages

1. **Overview** — total / delivered orders, average delivery vs promise, test MAE, R², bad-review share, PR-AUC.
2. **Regression analytics** — actual vs predicted, calibration, residuals, ± k-day accuracy, error by state/category/month, model comparison.
3. **Classification analytics** — confusion matrix (counts and %), classification report, risk distribution, PR & ROC curves, what-if threshold, model comparison.
4. **State-wise** — customer states, seller states, state × category heatmap, seller → customer routes (year filter).
5. **Category-wise** — furniture, food & groceries, electronics, home, health & beauty or all categories; monthly trends.
6. **Seller analysis** — ranking, single seller by `seller_id`, year-wise seller trends.
7. **Year-wise** — orders, delivery vs promise, late share, review mix, active sellers, year × region.
8. **Live prediction** — enter a new order (or check a real test order) → delivery days + bad-review probability.

## Live prediction — where each input comes from

| Input | How it is supplied |
|---|---|
| category, customer_state, seller_state | dropdowns of the values the models saw in training |
| distance_km | defaults to the median real distance of that seller-state → customer-state route; editable |
| promised_days | defaults to the median promised window of that route; editable |
| items, sellers, price, freight, weight, volume, paid, instalments, payment methods | entered by the user (validated) |
| month, weekday, hour | from the purchase date / hour you pick |
| seller_orders_before, seller_avg_days_before | from a real `seller_id`'s history, or typed in for a new seller (default = training median, exactly how training filled this gap) |
| same_state, km_per_day, no_location | computed automatically, exactly as in training |

## Troubleshooting

- **`AttributeError: Can't get attribute '_RemainderColsList'`** or an *InconsistentVersionWarning* → wrong scikit-learn.
  Run `pip install scikit-learn==1.6.1`.
- **"Files missing" page** → put the files in `models/` and `data/` as shown above.
- First load takes ~10–20 s (reading 99k orders and rebuilding features); after that everything is cached.
