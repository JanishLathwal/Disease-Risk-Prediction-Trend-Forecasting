"""
sections/overview.py
---------------------
Section 1: Executive Overview & KPI Metrics.
"""

import streamlit as st

from config import LAST_TRAINING_METRICS, THEME
from utils.styling import kpi_card, badge
from utils.model_loader import artifacts_ready
from utils.forecasting import generate_demo_admissions, build_time_series, forecast_multiple


def render(artifacts: dict):
    st.markdown(
        """
        <div class="section-intro">
        <b>Purpose.</b> This tool gives clinicians and hospital administrators a single pane of glass
        spanning two decision layers: (1) <b>patient-level</b> risk prediction from reported symptoms,
        and (2) <b>facility-level</b> forecasts of upcoming admission demand. It is a decision-support
        aid intended to prioritize attention and resources — <b>not</b> a replacement for clinical
        judgment or a certified diagnostic device.
        </div>
        """,
        unsafe_allow_html=True,
    )

    palette = THEME["palette"]

    st.subheader("System KPIs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "Conditions Covered",
            f"{LAST_TRAINING_METRICS['n_classes']}",
            "Distinct diagnoses the risk model can predict",
            accent=palette[0],
        )
    with c2:
        kpi_card(
            "Symptoms Tracked",
            f"{LAST_TRAINING_METRICS['n_features']}",
            "Binary symptom indicators used as model inputs",
            accent=palette[1],
        )
    with c3:
        kpi_card(
            "Top-1 Accuracy",
            f"{LAST_TRAINING_METRICS['accuracy'] * 100:.1f}%",
            "Held-out test accuracy, last training run",
            accent=palette[2],
        )
    with c4:
        kpi_card(
            "Top-5 Accuracy",
            f"{LAST_TRAINING_METRICS['top5_accuracy'] * 100:.1f}%",
            "True condition within top-5 predictions",
            accent=palette[3],
        )

    st.markdown("")
    st.subheader("At a Glance: Forecasted Peak Demand (Next 7 Days)")

    if not artifacts_ready(artifacts):
        st.info("Load the risk model artifacts to preview demand forecasts here.")
        return

    label_encoder = artifacts["label_encoder"]
    demo_df = generate_demo_admissions(tuple(label_encoder.classes_))
    badge("demo", "Demo Data")
    st.caption(
        "No hospital admissions log has been uploaded yet, so this preview runs on simulated "
        "demo data. Upload your real dataset on the **Hospital Demand Forecasting** page for "
        "live forecasts."
    )

    ts = build_time_series(demo_df)
    top5 = ts.drop(columns="Total").sum().sort_values(ascending=False).head(5).index.tolist()
    forecasts = forecast_multiple(ts, tuple(top5), days=7)
    next_day_totals = forecasts.iloc[0].sort_values(ascending=False)

    cols = st.columns(len(next_day_totals))
    for i, (col, (disease, value)) in enumerate(zip(cols, next_day_totals.items())):
        with col:
            kpi_card(
                disease.title()[:24],
                f"{value:.1f}",
                "predicted admissions, tomorrow",
                accent=palette[i % len(palette)],
            )

    st.markdown("")
    st.subheader("How to Use This Dashboard")
    st.markdown(
        """
- **Disease Risk Prediction** — select a patient's reported symptoms to get an instant differential
  diagnosis with confidence scores and a transparent breakdown of contributing symptoms.
- **Hospital Demand Forecasting** — upload (or explore demo) admissions data to forecast bed/ward
  demand over the next 7–30 days, filterable by region and department.
- **Model Performance & Insights** — review the model's validation metrics, and optionally upload a
  labeled test file for a live evaluation on your own data.
        """
    )
