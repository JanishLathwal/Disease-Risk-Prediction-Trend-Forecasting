"""
app.py
======
Intelligent Disease Risk Prediction & Hospital Demand Forecasting
-------------------------------------------------------------------
Main Streamlit entry point. Handles page routing via a sidebar radio
(kept as a single-file router rather than Streamlit's native multipage
folder so that shared session_state — uploaded datasets, last prediction,
filter selections — persists cleanly across sections without extra
plumbing).

Run with:  streamlit run app.py
"""

import streamlit as st

from config import APP_TITLE, APP_SUBTITLE, LAST_TRAINING_METRICS
from utils.model_loader import load_artifacts, artifacts_ready
from utils.styling import inject_global_css

import sections.overview as overview
import sections.risk_prediction as risk_prediction
import sections.demand_forecasting as demand_forecasting
import sections.model_performance as model_performance

st.set_page_config(
    page_title="Disease Risk & Demand Forecasting",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()

# --------------------------------------------------------------------------
# Load model artifacts once (cached) and surface any errors up front
# --------------------------------------------------------------------------
artifacts = load_artifacts()

# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
st.sidebar.markdown("## 🏥 Navigation")
page = st.sidebar.radio(
    label="Go to",
    options=[
        "Executive Overview",
        "Disease Risk Prediction",
        "Hospital Demand Forecasting",
        "Model Performance & Insights",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
if artifacts_ready(artifacts):
    st.sidebar.success("Risk model loaded ✔")
else:
    st.sidebar.error("Risk model failed to load ✘")

for err in artifacts.get("errors", []):
    st.sidebar.warning(err)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built on a logistic regression classifier trained across "
    f"{LAST_TRAINING_METRICS['n_classes']} conditions and "
    f"{LAST_TRAINING_METRICS['n_features']} symptoms, plus a lag-feature "
    "RandomForest demand forecaster."
)

# --------------------------------------------------------------------------
# Route to the selected section
# --------------------------------------------------------------------------
st.title(APP_TITLE)
st.caption(APP_SUBTITLE)
st.markdown("")

if page == "Executive Overview":
    overview.render(artifacts)
elif page == "Disease Risk Prediction":
    risk_prediction.render(artifacts)
elif page == "Hospital Demand Forecasting":
    demand_forecasting.render(artifacts)
elif page == "Model Performance & Insights":
    model_performance.render(artifacts)
