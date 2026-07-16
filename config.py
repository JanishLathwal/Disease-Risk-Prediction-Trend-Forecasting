"""
config.py
---------
Central configuration: file paths, theme colors, and static metadata used
across the dashboard. Keeping this in one place makes the app easy to
re-skin or re-point at new model artifacts.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "logistic_model.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

# --------------------------------------------------------------------------
# Static metrics (captured from the last logged training run in
# training_.ipynb). These are shown as a fallback on the Model Performance
# page whenever the user hasn't uploaded a labeled evaluation CSV.
# --------------------------------------------------------------------------
LAST_TRAINING_METRICS = {
    "accuracy": 0.8664,
    "macro_f1": 0.8296,
    "top5_accuracy": 0.9822,
    "n_classes": 754,
    "n_features": 333,
    "model_type": "Logistic Regression (C=10, class_weight='balanced', penalty='l2')",
}

# --------------------------------------------------------------------------
# Theme — dark mode: deep navy/charcoal backgrounds, teal/cyan accents,
# clear alert colors that still pop against a dark background
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Theme — near-black dark UI with one unified cyan accent (single accent
# family, not mixed teal+green, so nothing clashes) and charcoal cards
# --------------------------------------------------------------------------
THEME = {
    "primary": "#22D3EE",         # cyan — headline numbers, links, buttons
    "primary_light": "#67E8F9",
    "accent": "#A78BFA",          # violet — genuinely distinct 2nd accent
    "accent_light": "#C4B5FD",
    "slate": "#C4CCD6",           # secondary text on dark
    "slate_light": "#8A93A3",
    "bg": "#0A0E14",              # near-black background
    "card_bg": "#141922",         # charcoal cards/panels
    "border": "#232B36",
    "low": "#34D399",             # green — reserved for risk/status meaning
    "moderate": "#FBBF24",        # amber — reserved for risk/status meaning
    "high": "#F87171",            # red — reserved for risk/status meaning
    "text": "#F2F5F8",            # near-white body text
    "muted": "#8A93A3",
    # Categorical palette for KPI cards and multi-series charts — cycle
    # through these (not primary/accent alone) so adjacent items never
    # land on the same color.
    "palette": ["#22D3EE", "#A78BFA", "#FB923C", "#F472B6", "#34D399", "#FBBF24"],
}

# Risk banding thresholds for top prediction probability
RISK_THRESHOLDS = {
    "low": 0.35,      # < 35%  -> Green
    "moderate": 0.65, # 35-65% -> Amber, >=65% -> Red
}

APP_TITLE = "Intelligent Disease Risk Prediction & Hospital Demand Forecasting"
APP_SUBTITLE = "Machine Learning Decision-Support Dashboard for Clinical & Operational Teams"
