"""
forecasting.py
---------------
Hospital demand forecasting logic, ported from time_series.ipynb.

IMPORTANT CONTEXT FOR MAINTAINERS
----------------------------------
Unlike the risk-prediction model, the original notebook does NOT save a
trained forecasting model to disk — it trains a fresh RandomForestRegressor
per disease, on demand, using lag features (lag1, lag2, 7-day rolling mean,
day-of-week) built from admission counts. We replicate that exact approach
here so the dashboard behaves identically to the notebook, and we train
on-the-fly (cached) whenever the user changes the selected diseases/horizon.

The notebook's source data (`hospital_dataset`) was not provided to this
dashboard, and the notebook itself assigns SIMULATED admission dates at
random (`pd.date_range` + `np.random.choice`) because the raw dataset has
no timestamp column. To keep the dashboard honest:

  - If the user uploads their own admissions log (with a real Date column,
    and optionally Region/Department columns), we use it as-is.
  - If the user uploads the same wide symptom-matrix CSV used for training
    (no Date column), we simulate dates exactly like the notebook did, and
    the UI clearly labels the result as SIMULATED.
  - If nothing is uploaded, we generate a small demo dataset from the
    model's own class list purely so the page is explorable out of the box.
    This is also clearly labeled as DEMO DATA.
"""

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

from config import MODEL_DIR

DEMO_REGIONS = ["North Wing", "South Wing", "East Campus", "West Campus"]
DEMO_DEPARTMENTS = ["Emergency", "General Medicine", "Pediatrics", "Surgery", "ICU"]


@dataclass
class LoadResult:
    df: "pd.DataFrame | None"
    is_simulated_dates: bool
    is_demo_data: bool
    has_region: bool
    has_department: bool
    message: str


def _simulate_dates(n_rows: int, n_days: int = 60, seed: int = 42) -> pd.DatetimeIndex:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2024-01-01", periods=n_days)
    return pd.DatetimeIndex(rng.choice(dates, size=n_rows))


@st.cache_data(show_spinner=False)
def generate_demo_admissions(disease_classes: tuple, n_rows: int = 4000, seed: int = 7) -> pd.DataFrame:
    """
    Build a small synthetic admissions log so the Demand Forecasting page
    is explorable before any real data is uploaded. Frequencies are
    weighted so a handful of common conditions dominate, which mirrors
    real-world admission patterns and gives the forecaster something
    meaningful to learn from.
    """
    rng = np.random.default_rng(seed)
    classes = list(disease_classes)
    n_classes = len(classes)

    # Zipf-like weighting so a few diseases are much more common than others
    weights = 1.0 / np.arange(1, n_classes + 1)
    weights = weights / weights.sum()

    disease_choices = rng.choice(classes, size=n_rows, p=weights)
    dates = _simulate_dates(n_rows, n_days=60, seed=seed)
    regions = rng.choice(DEMO_REGIONS, size=n_rows)
    departments = rng.choice(DEMO_DEPARTMENTS, size=n_rows)

    df = pd.DataFrame(
        {
            "Date": dates,
            "disease": disease_choices,
            "Region": regions,
            "Department": departments,
        }
    )
    return df


def load_uploaded_admissions(uploaded_file) -> LoadResult:
    """
    Flexibly parse a user-uploaded CSV for the forecasting page.

    Accepts either:
      (a) A long-format admissions log with a 'disease' column and
          ideally a 'Date' column (+ optional Region/Department), or
      (b) The same wide symptom-matrix schema used to train the risk
          model (one row per patient, one column per symptom, plus a
          'disease' column) — dates will be simulated in this case,
          exactly as time_series.ipynb does.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:  # noqa: BLE001
        return LoadResult(None, False, False, False, False, f"Could not read CSV: {e}")

    if "disease" not in df.columns:
        return LoadResult(
            None, False, False, False, False,
            "Uploaded file has no 'disease' column — cannot aggregate admissions by condition.",
        )

    has_date = "Date" in df.columns
    has_region = "Region" in df.columns
    has_department = "Department" in df.columns

    if has_date:
        try:
            df["Date"] = pd.to_datetime(df["Date"])
        except Exception as e:  # noqa: BLE001
            return LoadResult(None, False, False, False, False, f"Could not parse 'Date' column: {e}")
        is_simulated = False
        msg = "Loaded uploaded admissions log with real timestamps."
    else:
        df = df.copy()
        df["Date"] = _simulate_dates(len(df))
        is_simulated = True
        msg = (
            "Uploaded file had no 'Date' column, so admission dates were "
            "simulated across a 60-day window (same approach as the "
            "original notebook). Treat trends as illustrative only."
        )

    keep_cols = ["Date", "disease"] + (["Region"] if has_region else []) + (
        ["Department"] if has_department else []
    )
    return LoadResult(df[keep_cols], is_simulated, False, has_region, has_department, msg)


def build_time_series(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """
    Aggregate an admissions log into a Date x disease count matrix,
    exactly like `df.groupby(['Date','disease']).size().unstack()` in
    time_series.ipynb. If group_col is given (Region/Department), the
    aggregation is additionally filtered to that dimension upstream by
    the caller — this function just does the pivot.
    """
    ts = df.groupby(["Date", "disease"]).size().unstack(fill_value=0)
    ts = ts.sort_index()
    ts["Total"] = ts.sum(axis=1)
    return ts


@st.cache_data(show_spinner=False)
def top_diseases_by_volume(df: pd.DataFrame, n: int = 5) -> list:
    counts = df["disease"].value_counts()
    return counts.head(n).index.tolist()


def forecast_disease(ts_data: pd.DataFrame, disease: str, days: int = 7) -> pd.Series:
    """
    Ported directly from time_series.ipynb's `forecast_disease` function.
    Trains a small RandomForestRegressor on lag/rolling/day-of-week
    features for a single disease's daily admission counts, then
    recursively forecasts `days` steps ahead.
    """
    if disease not in ts_data.columns:
        return pd.Series(dtype=float)

    df_d = ts_data[[disease]].copy()
    df_d["lag1"] = df_d[disease].shift(1)
    df_d["lag2"] = df_d[disease].shift(2)
    df_d["rolling_mean"] = df_d[disease].rolling(7).mean()
    df_d["day_of_week"] = df_d.index.dayofweek
    df_d = df_d.dropna()

    if len(df_d) < 10:
        # Not enough history for a meaningful model — fall back to a
        # flat forecast at the recent mean rather than crashing.
        recent_mean = ts_data[disease].tail(7).mean() if len(ts_data) else 0.0
        future_dates = pd.date_range(start=ts_data.index[-1], periods=days + 1)[1:]
        return pd.Series([recent_mean] * days, index=future_dates)

    X = df_d[["lag1", "lag2", "rolling_mean", "day_of_week"]]
    y = df_d[disease]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    history = list(df_d[disease].values)
    preds = []
    last_date = ts_data.index[-1]

    for step in range(days):
        lag1 = history[-1]
        lag2 = history[-2]
        rolling_mean = np.mean(history[-7:]) if len(history) >= 7 else np.mean(history)
        next_date = last_date + pd.Timedelta(days=step + 1)
        day_of_week = next_date.dayofweek

        x_next = pd.DataFrame(
            [[lag1, lag2, rolling_mean, day_of_week]],
            columns=["lag1", "lag2", "rolling_mean", "day_of_week"],
        )
        pred = max(0.0, float(model.predict(x_next)[0]))
        preds.append(pred)
        history.append(pred)

    future_dates = pd.date_range(start=last_date, periods=days + 1)[1:]
    return pd.Series(preds, index=future_dates, name=disease)


def forecast_disease_with_model(ts_data: pd.DataFrame, disease: str, days: int = 7):
    """
    Same logic as forecast_disease(), but also returns the trained
    RandomForestRegressor so it can be pickled and reused later instead
    of retraining from scratch every time.

    Returns (forecast_series, trained_model_or_None). model is None in
    the short-history fallback case, since no model was actually trained.
    """
    if disease not in ts_data.columns:
        return pd.Series(dtype=float), None

    df_d = ts_data[[disease]].copy()
    df_d["lag1"] = df_d[disease].shift(1)
    df_d["lag2"] = df_d[disease].shift(2)
    df_d["rolling_mean"] = df_d[disease].rolling(7).mean()
    df_d["day_of_week"] = df_d.index.dayofweek
    df_d = df_d.dropna()

    if len(df_d) < 10:
        recent_mean = ts_data[disease].tail(7).mean() if len(ts_data) else 0.0
        future_dates = pd.date_range(start=ts_data.index[-1], periods=days + 1)[1:]
        return pd.Series([recent_mean] * days, index=future_dates), None

    X = df_d[["lag1", "lag2", "rolling_mean", "day_of_week"]]
    y = df_d[disease]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    history = list(df_d[disease].values)
    preds = []
    last_date = ts_data.index[-1]

    for step in range(days):
        lag1 = history[-1]
        lag2 = history[-2]
        rolling_mean = np.mean(history[-7:]) if len(history) >= 7 else np.mean(history)
        next_date = last_date + pd.Timedelta(days=step + 1)
        day_of_week = next_date.dayofweek

        x_next = pd.DataFrame(
            [[lag1, lag2, rolling_mean, day_of_week]],
            columns=["lag1", "lag2", "rolling_mean", "day_of_week"],
        )
        pred = max(0.0, float(model.predict(x_next)[0]))
        preds.append(pred)
        history.append(pred)

    future_dates = pd.date_range(start=last_date, periods=days + 1)[1:]
    return pd.Series(preds, index=future_dates, name=disease), model


@st.cache_resource(show_spinner="Loading saved time-series artifacts...")
def load_saved_timeseries_artifacts():
    """
    Load whatever pre-saved artifacts exist in models/. Everything here
    is OPTIONAL — if a file is missing, its slot is simply None/empty
    and the calling page falls back to demo data / on-demand training
    instead of crashing.

    Returns a dict with keys:
      df_with_dates      -> full hospital_dataset + a persisted 'Date' column, or None
      ts_aggregated       -> the aggregated Date x disease count table, or None
      forecast_models     -> dict {disease: trained RandomForestRegressor}, or {}
      forecast_results     -> pre-computed forecast DataFrame, or None
      legacy_predictions   -> raw dict {disease: [n_days of predicted counts]}
                              from a notebook's future_predictions.pkl, or None
                              (no dates attached yet — see legacy_predictions_to_df)
      loaded              -> list of which files were found (for a status message)
    """
    result = {
        "df_with_dates": None,
        "ts_aggregated": None,
        "forecast_models": {},
        "forecast_results": None,
        "legacy_predictions": None,
        "loaded": [],
    }

    def _try_load_pickle(path, key):
        if path.exists():
            try:
                with open(path, "rb") as f:
                    result[key] = pickle.load(f)
                result["loaded"].append(path.name)
                return True
            except Exception:  # noqa: BLE001 - a corrupted cache file should never crash the app
                return False
        return False

    # Prefer the compact CSV over the (much larger) full pickle for the main
    # dataset — a pickle of the wide symptom matrix can run into the hundreds
    # of MB, while the CSV compresses far better for distribution and still
    # loads in a few seconds.
    csv_path = MODEL_DIR / "hospital_dataset_with_dates.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            df["Date"] = pd.to_datetime(df["Date"])
            result["df_with_dates"] = df
            result["loaded"].append(csv_path.name)
        except Exception:  # noqa: BLE001
            pass
    if result["df_with_dates"] is None:
        _try_load_pickle(MODEL_DIR / "hospital_dataset_with_dates.pkl", "df_with_dates")

    ts_csv_path = MODEL_DIR / "timeseries_aggregated.csv"
    if ts_csv_path.exists():
        try:
            ts = pd.read_csv(ts_csv_path, index_col=0, parse_dates=True)
            result["ts_aggregated"] = ts
            result["loaded"].append(ts_csv_path.name)
        except Exception:  # noqa: BLE001
            pass
    if result["ts_aggregated"] is None:
        _try_load_pickle(MODEL_DIR / "timeseries_aggregated.pkl", "ts_aggregated")

    _try_load_pickle(MODEL_DIR / "forecast_models.pkl", "forecast_models")
    _try_load_pickle(MODEL_DIR / "forecast_results.pkl", "forecast_results")
    _try_load_pickle(MODEL_DIR / "future_predictions.pkl", "legacy_predictions")

    if result["forecast_models"] is None:
        result["forecast_models"] = {}

    return result


def legacy_predictions_to_df(legacy_predictions: dict, last_known_date: pd.Timestamp) -> pd.DataFrame:
    """
    Convert a notebook-style future_predictions.pkl (a plain dict of
    {disease: [n_days of raw predicted values]}, no dates attached) into
    a proper Date-indexed DataFrame, so it can be plotted and compared
    like any other forecast in the dashboard.
    """
    if not legacy_predictions:
        return pd.DataFrame()

    n_days = max(len(v) for v in legacy_predictions.values())
    future_dates = pd.date_range(start=last_known_date + pd.Timedelta(days=1), periods=n_days)

    df = pd.DataFrame(
        {disease: (list(values) + [None] * (n_days - len(values)))[:n_days] for disease, values in legacy_predictions.items()},
        index=future_dates,
    )
    df.index.name = "Date"
    return df


def forecast_from_trained_model(ts_data: pd.DataFrame, disease: str, model, days: int = 7) -> pd.Series:
    """
    Recursively forecast `days` steps ahead using an ALREADY-TRAINED
    model (loaded from forecast_models.pkl) — skips the model.fit()
    step entirely, so this is much faster than forecast_disease() for
    diseases that were pre-trained by save_forecast_results.py.

    Falls back to the caller if the disease/model isn't available;
    this function assumes both are valid.
    """
    if disease not in ts_data.columns:
        return pd.Series(dtype=float)

    history = list(ts_data[disease].values)
    if len(history) < 2:
        return pd.Series(dtype=float)

    preds = []
    last_date = ts_data.index[-1]

    for step in range(days):
        lag1 = history[-1]
        lag2 = history[-2]
        rolling_mean = np.mean(history[-7:]) if len(history) >= 7 else np.mean(history)
        next_date = last_date + pd.Timedelta(days=step + 1)
        day_of_week = next_date.dayofweek

        x_next = pd.DataFrame(
            [[lag1, lag2, rolling_mean, day_of_week]],
            columns=["lag1", "lag2", "rolling_mean", "day_of_week"],
        )
        pred = max(0.0, float(model.predict(x_next)[0]))
        preds.append(pred)
        history.append(pred)

    future_dates = pd.date_range(start=last_date, periods=days + 1)[1:]
    return pd.Series(preds, index=future_dates, name=disease)


def forecast_multiple_smart(
    ts_data: pd.DataFrame, diseases: tuple, days: int, saved_models: dict
) -> pd.DataFrame:
    """
    Forecast several diseases, reusing a pre-trained model from
    saved_models when one is available for that disease (fast path),
    and falling back to training fresh (forecast_disease) otherwise.
    Not cached itself — the fast path is already near-instant, and the
    slow path still benefits from forecast_disease's own caching
    upstream if called repeatedly with identical inputs.
    """
    preds = {}
    used_pretrained = []
    for d in diseases:
        if d in saved_models:
            preds[d] = forecast_from_trained_model(ts_data, d, saved_models[d], days=days)
            used_pretrained.append(d)
        else:
            preds[d] = forecast_disease(ts_data, d, days=days)
    return pd.DataFrame(preds), used_pretrained


@st.cache_data(show_spinner="Training demand forecasting models...")
def forecast_multiple(ts_data: pd.DataFrame, diseases: tuple, days: int = 7) -> pd.DataFrame:
    """Forecast several diseases at once and return a wide DataFrame."""
    preds = {d: forecast_disease(ts_data, d, days=days) for d in diseases}
    return pd.DataFrame(preds)
