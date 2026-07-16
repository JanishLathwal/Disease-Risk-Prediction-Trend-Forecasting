# Intelligent Disease Risk Prediction & Hospital Demand Forecasting Dashboard

A production-ready Streamlit dashboard, **fully self-contained** — your real trained models and
real (date-augmented) admissions data are already bundled inside `models/`. Just install and run;
no uploads required to get started.

- `logistic_model.pkl` — multinomial logistic regression, 333 symptom features → 754 conditions
- `label_encoder.pkl` — maps predicted class indices back to disease names
- `feature_columns.pkl` — the exact 333 symptom column names/order the model expects
- `hospital_dataset_with_dates.csv` — your real 246,945-row dataset, with a persisted `Date`
  column (simulated once, then saved, so it's stable across runs — see "About the Data" below)
- `timeseries_aggregated.csv` — the same data pre-aggregated into a daily Date × disease count table
- `future_predictions.pkl` — a small pre-computed forecast (5 diseases, 7 days) from your notebook,
  shown as a reference "Previously Saved Forecast" panel on the Demand Forecasting page

## 1. Project Structure

```
disease_risk_dashboard/
├── app.py                        # Main entry point — run this
├── config.py                     # Paths, theme colors, static metrics
├── .streamlit/
│   └── config.toml               # Streamlit's native theme (matches config.py's THEME)
├── models/                       # Everything the app needs, already included
│   ├── logistic_model.pkl
│   ├── label_encoder.pkl
│   ├── feature_columns.pkl
│   ├── hospital_dataset_with_dates.csv
│   ├── timeseries_aggregated.csv
│   └── future_predictions.pkl
├── utils/
│   ├── model_loader.py           # Cached, error-handled artifact loading
│   ├── risk_prediction.py        # Inference logic
│   ├── forecasting.py            # RandomForest demand forecasting + saved-artifact loading
│   ├── evaluation.py             # Live metrics/confusion matrix
│   └── styling.py                # Theme CSS + kpi_card / badge / risk_banner helpers
├── sections/
│   ├── overview.py                # Section 1 — Executive Overview & KPIs
│   ├── risk_prediction.py         # Section 2 — Patient-level risk prediction
│   ├── demand_forecasting.py      # Section 3 — Hospital demand forecasting
│   └── model_performance.py       # Section 4 — Model performance & EDA
├── save_timeseries_dataset.py    # Optional: regenerate models/hospital_dataset_with_dates.csv
├── save_forecast_results.py      # Optional: pre-train and save forecast_models.pkl for instant forecasts
├── requirements.txt
└── README.md
```

## 2. Install Dependencies

Python 3.10+ recommended (the model was trained with scikit-learn 1.8; if you retrain,
keep your local scikit-learn version aligned to avoid unpickling warnings).

```bash
cd disease_risk_dashboard
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run the Dashboard

```bash
streamlit run app.py
```

This opens the dashboard at `http://localhost:8501`. **No file upload needed** — the Demand
Forecasting and Model Performance pages both auto-detect and load the real data already sitting
in `models/`.

## 4. Theming — Dark Mode

The dashboard uses a near-black dark theme instead of the default white Streamlit look. Three
files work together, and all colors trace back to one place:

- **`config.py`** — the `THEME` dict is the single source of truth for every color: background,
  card background, borders, text, and a `palette` list used to give KPI cards and multi-series
  charts distinct colors instead of repeating one accent everywhere.
- **`.streamlit/config.toml`** — Streamlit's own native `[theme]` block, set to match `THEME` so
  built-in widgets (inputs, sliders, the sidebar) don't fight the custom CSS. **Requires an app
  restart to take effect** — it won't hot-reload.
- **`utils/styling.py`** — `inject_global_css()` turns `THEME` into actual CSS (sidebar, buttons,
  headings, cards), and exposes three small rendering helpers used throughout `sections/`:
  - `kpi_card(title, value, subtitle, accent=None)` — a metric card; pass `accent=THEME["palette"][i]`
    to color each card in a row differently.
  - `badge(kind, label)` — a small status pill (`kind` is `"live"`, `"simulated"`, or `"demo"`).
  - `risk_banner(risk_level, predicted_disease, predicted_probability)` — the color-coded banner
    on the Risk Prediction page (green/amber/red by risk level).

**To re-skin the app**, change the hex values in `THEME` (and mirror `bg`/`card_bg`/`primary`
into `.streamlit/config.toml`'s `backgroundColor`/`secondaryBackgroundColor`/`primaryColor`) —
every card, chart, and heading pulls from there, so nothing needs to change file-by-file.

Note that `low`/`moderate`/`high` in `THEME` are reserved for actual risk meaning (used by
`risk_banner` and the risk-banding thresholds) — reuse `palette` instead for anything decorative,
so a color never accidentally implies risk where none is meant.

## 5. Using Each Section

### Executive Overview
KPI cards (conditions covered, symptoms tracked, top-1/top-5 accuracy) plus a next-day demand
preview, computed from your real saved data.

### Disease Risk Prediction
1. Search and select every symptom the patient is reporting (the field supports typing to
   filter across all 333 tracked symptoms).
2. Click **Predict Risk**.
3. You'll get a color-coded risk/confidence banner (Green < 35%, Amber 35–65%, Red > 65%) for the
   top predicted condition, plus a **top-5 differential diagnosis** bar chart — the model's own
   validation shows the true condition lands in the top 5 about 98% of the time, vs. ~87% for the
   top guess alone, so always review the full list.

Your symptom selections persist in session state if you switch pages and come back.

### Hospital Demand Forecasting
- **Loads automatically** from `models/hospital_dataset_with_dates.csv` — no upload needed.
- Filter by region/department (if your data has those columns), pick a forecast horizon
  (7/14/30 days), and choose how many top conditions to forecast. Each condition gets its own
  small RandomForestRegressor trained on the fly (lag-1, lag-2, 7-day rolling mean, day-of-week).
- If you've pre-trained models with `save_forecast_results.py`, matching diseases forecast
  **instantly** by reusing the saved model instead of retraining — you'll see an "⚡ Used
  pre-trained models" note when this happens.
- At the bottom, a **"Previously Saved Forecast"** panel shows the small forecast your notebook
  already computed and saved to `future_predictions.pkl`, as a static reference.
- You can still upload a different CSV any time to override with fresh data.

### Model Performance & Insights
- **Checkbox to evaluate using the saved dataset** — on by default, no upload needed. A warning
  is shown because this is the same data the model trained on, so the numbers will look better
  than true generalization performance.
- For an **honest** evaluation, upload a CSV of records the model has never seen — accuracy, top-5
  accuracy, macro F1, ROC-AUC, a confusion matrix, and an EDA snapshot are all computed live.

## 6. About the Data — Please Read

The original dataset (`kamruzzaman-asif/Diseases_Dataset` on HuggingFace) has only three columns:
`Disease`, `Symptoms`, `Treatments` — **no timestamps, no hospital, no region**. The `Date` column
in `hospital_dataset_with_dates.csv` was **simulated once** (random dates across a 60-day window,
fixed seed for reproducibility) and then saved, so:

- ✅ Forecasts are reproducible and consistent every time you run the app
- ❌ They do **not** reflect real hospital admission timing — treat all demand trends as an
  illustration of the forecasting *technique*, not a real operational signal, unless you swap in
  genuine timestamped admissions data

## 7. Regenerating the Saved Data (optional)

If you get a newer/different `hospital_dataset`, regenerate everything with:

```bash
python save_timeseries_dataset.py --data hospital_dataset
python save_forecast_results.py --data hospital_dataset --top-n 15 --days 30
```

Both write directly into `models/`, and the app picks them up automatically on next launch.

## 8. Retraining / Updating the Risk Model

If you retrain and re-export new `.pkl` files, just overwrite the three files in `models/` —
`model_loader.py` cross-checks that the model's expected feature count and class count match
`feature_columns.pkl` and `label_encoder.pkl` respectively, and will surface a clear warning if
they've drifted out of sync.

## 9. Clinical Disclaimer

This dashboard is a decision-support and educational tool. Predictions are generated by a
statistical model trained on historical data and are **not** a medical diagnosis. All outputs
should be reviewed by a licensed clinician before any care decision is made.

