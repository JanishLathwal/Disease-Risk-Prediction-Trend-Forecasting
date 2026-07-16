"""
save_forecast_results.py
--------------------------
Standalone script (run separately from the dashboard) that:

  1. Loads your admissions data (hospital_dataset by default).
  2. Builds the Date x disease time series (simulating dates, same as
     time_series.ipynb, since the raw data has no real timestamps).
  3. Trains a RandomForestRegressor per top-N disease and forecasts
     forward `--days` days.
  4. Saves TWO pickle files into models/:
       - forecast_results.pkl  -> the forecasted numbers (a DataFrame),
         so you can reload predictions instantly without retraining.
       - forecast_models.pkl   -> a dict {disease: trained_model}, so you
         can reuse the actual trained RandomForest objects later.

Usage:
    python save_forecast_results.py
    python save_forecast_results.py --data hospital_dataset.csv --top-n 20 --days 30

Both output files can then be loaded like any other pickle:
    import pickle
    with open("models/forecast_results.pkl", "rb") as f:
        forecast_df = pickle.load(f)
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

MODEL_DIR = Path(__file__).resolve().parent / "models"


def forecast_disease_with_model(ts_data: pd.DataFrame, disease: str, days: int = 7):
    """
    Trains a RandomForestRegressor on lag/rolling/day-of-week features
    for one disease's daily admission counts, forecasts `days` steps
    ahead recursively, and returns both the forecast and the trained
    model (so it can be pickled and reused). Mirrors the logic in
    utils/forecasting.py — duplicated here so this script has zero
    dependency on Streamlit and can run standalone.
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


def simulate_dates(n_rows: int, n_days: int = 60, seed: int = 42) -> pd.DatetimeIndex:
    """Same simulated-date approach used in time_series.ipynb and the
    dashboard's forecasting page, since the raw dataset has no real
    admission timestamps."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2024-01-01", periods=n_days)
    return pd.DatetimeIndex(rng.choice(dates, size=n_rows))


def build_time_series(df: pd.DataFrame) -> pd.DataFrame:
    ts = df.groupby(["Date", "disease"]).size().unstack(fill_value=0)
    ts = ts.sort_index()
    return ts


def main():
    parser = argparse.ArgumentParser(description="Train and save hospital demand forecasting results.")
    parser.add_argument(
        "--data", default="hospital_dataset",
        help="Path to the admissions CSV (must contain a 'disease' column). Default: hospital_dataset",
    )
    parser.add_argument("--top-n", type=int, default=20, help="How many top diseases (by volume) to forecast.")
    parser.add_argument("--days", type=int, default=30, help="Forecast horizon in days.")
    parser.add_argument("--sim-days", type=int, default=60, help="Window size for simulated admission dates.")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: could not find '{data_path}'. Pass the correct path with --data.")
        sys.exit(1)

    print(f"Loading {data_path} ...")
    df = pd.read_csv(data_path)

    if "disease" not in df.columns:
        print("ERROR: input file must have a 'disease' column.")
        sys.exit(1)

    if "Date" not in df.columns:
        print(f"No 'Date' column found — simulating dates across a {args.sim_days}-day window "
              "(same approach as the training notebook). Treat trends as illustrative only.")
        df = df.copy()
        df["Date"] = simulate_dates(len(df), n_days=args.sim_days)
    else:
        df["Date"] = pd.to_datetime(df["Date"])

    print("Building time series ...")
    ts = build_time_series(df[["Date", "disease"]])

    top_diseases = df["disease"].value_counts().head(args.top_n).index.tolist()
    print(f"Training forecasting models for top {len(top_diseases)} diseases by volume ...")

    forecast_results = {}
    trained_models = {}

    for i, disease in enumerate(top_diseases, start=1):
        print(f"  [{i}/{len(top_diseases)}] {disease} ...")
        series, model = forecast_disease_with_model(ts, disease, days=args.days)
        forecast_results[disease] = series
        if model is not None:
            trained_models[disease] = model

    forecast_df = pd.DataFrame(forecast_results)

    MODEL_DIR.mkdir(exist_ok=True)

    results_path = MODEL_DIR / "forecast_results.pkl"
    with open(results_path, "wb") as f:
        pickle.dump(forecast_df, f)
    print(f"\nSaved forecast results  -> {results_path}  ({forecast_df.shape[0]} days x {forecast_df.shape[1]} diseases)")

    models_path = MODEL_DIR / "forecast_models.pkl"
    with open(models_path, "wb") as f:
        pickle.dump(trained_models, f)
    print(f"Saved trained models    -> {models_path}  ({len(trained_models)} RandomForest models)")

    # Also drop a CSV copy of the results for quick viewing in Excel/anywhere
    csv_path = MODEL_DIR / "forecast_results.csv"
    forecast_df.to_csv(csv_path)
    print(f"Saved CSV copy          -> {csv_path}")

    print("\nDone. To reload later:")
    print("  import pickle")
    print(f"  forecast_df = pickle.load(open('{results_path}', 'rb'))")
    print(f"  trained_models = pickle.load(open('{models_path}', 'rb'))")


if __name__ == "__main__":
    main()
