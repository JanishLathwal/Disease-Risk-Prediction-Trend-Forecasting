"""
save_timeseries_dataset.py
----------------------------
Persists the "time series version" of your data so you don't have to
re-simulate dates every time you run something. Produces THREE files
in models/:

  1. hospital_dataset_with_dates.csv / .pkl
     Your full hospital_dataset, unchanged, PLUS a 'Date' column
     (simulated once here, with a fixed seed, so it's reproducible and
     stable across runs — this is the "save timeseries data in hospital
     dataset" part).

  2. timeseries_aggregated.pkl / .csv
     The aggregated Date x disease admission-count table (i.e. the
     actual time series the forecaster trains on) — useful to inspect
     directly or feed into other tools without re-aggregating.

Usage:
    python save_timeseries_dataset.py
    python save_timeseries_dataset.py --data hospital_dataset --sim-days 60 --seed 42
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "models"


def simulate_dates(n_rows: int, n_days: int, seed: int) -> pd.DatetimeIndex:
    """Same simulated-date approach as time_series.ipynb — the raw
    dataset has no real admission timestamps, so we assign each row a
    date drawn at random from a fixed window. Using a fixed seed makes
    this reproducible: re-running this script gives back the exact
    same dates every time, rather than a new random set."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2024-01-01", periods=n_days)
    return pd.DatetimeIndex(rng.choice(dates, size=n_rows))


def main():
    parser = argparse.ArgumentParser(description="Save a date-augmented hospital_dataset + aggregated time series.")
    parser.add_argument("--data", default="hospital_dataset", help="Path to the raw hospital_dataset file.")
    parser.add_argument("--sim-days", type=int, default=60, help="Window size (days) for simulated dates.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed, for reproducible dates.")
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

    print(f"Simulating dates across a {args.sim_days}-day window (seed={args.seed}) ...")
    df = df.copy()
    df["Date"] = simulate_dates(len(df), n_days=args.sim_days, seed=args.seed)

    MODEL_DIR.mkdir(exist_ok=True)

    # --- 1. Save the full dataset with Date attached -----------------
    dated_csv = MODEL_DIR / "hospital_dataset_with_dates.csv"
    dated_pkl = MODEL_DIR / "hospital_dataset_with_dates.pkl"
    df.to_csv(dated_csv, index=False)
    with open(dated_pkl, "wb") as f:
        pickle.dump(df, f)
    print(f"Saved dated dataset  -> {dated_csv}")
    print(f"Saved dated dataset  -> {dated_pkl}  ({df.shape[0]} rows x {df.shape[1]} cols)")

    # --- 2. Save the aggregated Date x disease time series ------------
    print("Aggregating into a daily Date x disease time series ...")
    ts = df.groupby(["Date", "disease"]).size().unstack(fill_value=0).sort_index()

    ts_csv = MODEL_DIR / "timeseries_aggregated.csv"
    ts_pkl = MODEL_DIR / "timeseries_aggregated.pkl"
    ts.to_csv(ts_csv)
    with open(ts_pkl, "wb") as f:
        pickle.dump(ts, f)
    print(f"Saved aggregated series -> {ts_csv}")
    print(f"Saved aggregated series -> {ts_pkl}  ({ts.shape[0]} days x {ts.shape[1]} diseases)")

    print("\nDone. To reload later:")
    print("  import pickle")
    print(f"  df_with_dates = pickle.load(open('{dated_pkl}', 'rb'))")
    print(f"  ts = pickle.load(open('{ts_pkl}', 'rb'))")
    print(
        "\nNote: these dates are SIMULATED (the source dataset has no real timestamps). "
        "Treat any trend you see in the aggregated series as illustrative, not a real "
        "operational pattern, unless you swap this for genuine admission timestamps."
    )


if __name__ == "__main__":
    main()
