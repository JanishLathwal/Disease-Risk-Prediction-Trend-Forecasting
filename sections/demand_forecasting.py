"""
sections/demand_forecasting.py
--------------------------------
Section 3: Hospital Demand Forecasting (Facility/Aggregate Level).
"""

import plotly.graph_objects as go
import streamlit as st

from config import THEME
from utils.model_loader import artifacts_ready
from utils.styling import badge, kpi_card
from utils.forecasting import (
    generate_demo_admissions,
    load_uploaded_admissions,
    load_saved_timeseries_artifacts,
    build_time_series,
    top_diseases_by_volume,
    forecast_multiple_smart,
)


def _apply_dark_chart_layout(fig, height, **extra_layout):
    """Applies the shared dark-theme chart chrome (transparent/dark
    backgrounds, theme-matched fonts and gridlines) on top of whatever
    layout kwargs the caller passes in."""
    fig.update_layout(
        plot_bgcolor=THEME["card_bg"],
        paper_bgcolor=THEME["card_bg"],
        font=dict(color=THEME["text"]),
        height=height,
        **extra_layout,
    )
    fig.update_xaxes(gridcolor=THEME["border"], zerolinecolor=THEME["border"])
    fig.update_yaxes(gridcolor=THEME["border"], zerolinecolor=THEME["border"])
    return fig


def render(artifacts: dict):
    st.markdown(
        """
        <div class="section-intro">
        Forecast upcoming admission volume per condition to help plan staffing, beds, and supplies.
        Models are trained on demand (lag features + 7-day rolling averages + day-of-week) for
        whichever conditions you select, mirroring the approach in the project's forecasting notebook.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts_ready(artifacts):
        st.error("The disease class list could not be loaded, so demo data cannot be generated. See sidebar.")
        return

    label_encoder = artifacts["label_encoder"]
    saved = load_saved_timeseries_artifacts()

    # ---------------------------------------------------------------- data
    st.subheader("1. Admissions Data Source")
    uploaded_file = st.file_uploader(
        "Upload a different admissions log CSV (optional — only needed to override the saved data)",
        type=["csv"],
        help=(
            "Either a long-format log with columns like Date, disease, Region, Department — "
            "or the same wide symptom-matrix schema used for model training."
        ),
    )

    if uploaded_file is not None:
        load_result = load_uploaded_admissions(uploaded_file)
        if load_result.df is None:
            st.error(load_result.message)
            return
        df = load_result.df
        if load_result.is_simulated_dates:
            badge("simulated", "Simulated Dates")
        else:
            badge("live", "Live Data")
        st.caption(load_result.message)
        active_forecast_models = {}  # an upload overrides the saved dataset, so no pre-trained models apply

    elif saved["df_with_dates"] is not None:
        df = saved["df_with_dates"]
        badge("simulated", "Saved Dataset (Dates Persisted)")
        n_models = len(saved["forecast_models"])
        st.caption(
            f"Loaded {len(df):,} records from your saved `models/hospital_dataset_with_dates` file — "
            f"no upload needed. Dates were simulated once (source data has no real timestamps) and saved, "
            f"so they're stable across runs. {n_models} disease(s) also have a pre-trained forecasting "
            "model available for instant results; anything else trains on the fly."
        )
        active_forecast_models = saved["forecast_models"]

    else:
        df = generate_demo_admissions(tuple(label_encoder.classes_))
        badge("demo", "Demo Data")
        st.caption(
            "No saved dataset found and no file uploaded — showing simulated demo admissions so you can "
            "explore the page. Run `save_timeseries_dataset.py` once to persist your real data here, or "
            "upload a CSV above."
        )
        active_forecast_models = {}

    st.markdown("")

    # -------------------------------------------------------------- filters
    st.subheader("2. Forecast Settings")
    fcol1, fcol2 = st.columns(2)

    with fcol1:
        horizon = st.selectbox("Forecast horizon", ["7 days", "14 days", "30 days"], index=0)
        horizon_days = int(horizon.split()[0])

    with fcol2:
        top_n = st.slider("Number of top conditions to forecast", min_value=3, max_value=10, value=5)

    filtered = df
    top_diseases = top_diseases_by_volume(filtered, n=top_n)

    ts = build_time_series(filtered)

    st.markdown("")
    st.subheader("3. Forecast Results")

    with st.spinner("Generating forecasts..."):
        forecasts, used_pretrained = forecast_multiple_smart(
            ts, tuple(top_diseases), horizon_days, active_forecast_models
        )

    if used_pretrained:
        st.caption(
            f"⚡ Used pre-trained models (instant) for: {', '.join(d.title() for d in used_pretrained)}. "
            f"Remaining condition(s) trained fresh just now."
        )

    # KPI row: predicted peak day totals
    peak_totals = forecasts.sum(axis=1)
    peak_day = peak_totals.idxmax()
    palette = THEME["palette"]
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Historical Records", f"{len(filtered):,}", "Admissions in dataset", accent=palette[0])
    with k2:
        kpi_card(
            "Predicted Peak Day", peak_day.strftime("%b %d"),
            f"{peak_totals.max():.1f} total admissions", accent=palette[1],
        )
    with k3:
        kpi_card(
            "Highest-Demand Condition",
            forecasts.sum().idxmax().title()[:22],
            f"{forecasts.sum().max():.1f} projected over {horizon_days}d",
            accent=palette[2],
        )

    st.markdown("##### Admission Trend: History + Forecast")
    fig = go.Figure()
    palette = THEME["palette"]
    for i, disease in enumerate(top_diseases):
        color = palette[i % len(palette)]
        hist = ts[disease]
        fig.add_trace(
            go.Scatter(
                x=hist.index, y=hist.values, mode="lines", name=f"{disease.title()} (history)",
                line=dict(color=color, width=1.5),
            )
        )
        fut = forecasts[disease]
        fig.add_trace(
            go.Scatter(
                x=fut.index, y=fut.values, mode="lines+markers", name=f"{disease.title()} (forecast)",
                line=dict(color=color, width=2.5, dash="dot"),
            )
        )
    _apply_dark_chart_layout(
        fig,
        height=420,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis_title="Date",
        yaxis_title="Admissions",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### Projected Demand by Condition")
    totals_df = forecasts.sum().sort_values(ascending=False).reset_index()
    totals_df.columns = ["Condition", f"Projected admissions ({horizon})"]
    totals_df["Condition"] = totals_df["Condition"].str.title()
    fig_bar = go.Figure(
        go.Bar(
            x=totals_df["Condition"],
            y=totals_df[f"Projected admissions ({horizon})"],
            marker_color=THEME["primary_light"],
        )
    )
    _apply_dark_chart_layout(fig_bar, height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_bar, use_container_width=True)
