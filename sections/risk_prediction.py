"""
sections/risk_prediction.py
----------------------------
Section 2: Intelligent Disease Risk Prediction (Patient Level).
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from config import THEME
from utils.model_loader import artifacts_ready
from utils.risk_prediction import predict
from utils.styling import risk_banner


def render(artifacts: dict):
    st.markdown(
        """
        <div class="section-intro">
        Select every symptom the patient is currently reporting, then click <b>Predict Risk</b>.
        The model returns a ranked differential diagnosis (top-5 most likely conditions) along with
        a plain-language breakdown of which reported symptoms drove the top prediction.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts_ready(artifacts):
        st.error(
            "The risk prediction model could not be loaded, so this section is unavailable. "
            "Check the sidebar for details, and confirm `models/logistic_model.pkl`, "
            "`models/label_encoder.pkl`, and `models/feature_columns.pkl` are all present."
        )
        return

    model = artifacts["model"]
    label_encoder = artifacts["label_encoder"]
    feature_columns = artifacts["feature_columns"]

    # Persist symptom selections across reruns/page switches
    if "selected_symptoms" not in st.session_state:
        st.session_state.selected_symptoms = []

    left, right = st.columns([1.1, 1.4])

    with left:
        st.subheader("Patient Symptom Intake")

        with st.form(key="symptom_form"):
            patient_label = st.text_input(
                "Patient reference (optional)",
                placeholder="e.g. Bed 12 / MRN-00234",
                help="For display on the report only — not used by the model.",
            )

            selected = st.multiselect(
                "Reported symptoms",
                options=sorted(feature_columns),
                default=st.session_state.selected_symptoms,
                help="Start typing to search across all 333 tracked symptoms.",
            )

            submitted = st.form_submit_button("🔎 Predict Risk", use_container_width=True)

        st.caption(
            f"{len(selected)} symptom(s) currently selected. "
            "Selections are preserved if you switch pages and come back."
        )

        if submitted:
            st.session_state.selected_symptoms = selected

    with right:
        st.subheader("Prediction Result")

        symptoms_to_use = st.session_state.selected_symptoms

        if not submitted and not symptoms_to_use:
            st.info("Fill in the symptom intake form on the left and click **Predict Risk** to begin.")
            return

        if submitted and not selected:
            st.warning("Select at least one symptom before predicting.")
            return

        if not symptoms_to_use:
            return

        try:
            result = predict(symptoms_to_use, model, label_encoder, feature_columns, top_k=5)
        except Exception as e:  # noqa: BLE001
            st.error(f"Prediction failed: {e}")
            return

        if patient_label:
            st.caption(f"Report for: **{patient_label}**")

        risk_banner(result.risk_level, result.predicted_disease, result.predicted_probability)

        st.markdown("")
        st.markdown("##### Top-5 Differential Diagnosis")
        st.caption(
            "This model's own validation shows the true condition falls within the top-5 "
            "predictions ~98% of the time, versus ~87% for the single top guess — review the "
            "full list, not just the top line."
        )

        top5_df = pd.DataFrame(
            {
                "Condition": [d.title() for d in result.top5_diseases],
                "Probability": result.top5_probabilities,
            }
        )
        fig = px.bar(
            top5_df.sort_values("Probability"),
            x="Probability",
            y="Condition",
            orientation="h",
            text=[f"{p*100:.1f}%" for p in top5_df.sort_values("Probability")["Probability"]],
            color="Probability",
            color_continuous_scale=[THEME["low"], THEME["moderate"], THEME["high"]],
        )
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_tickformat=".0%",
            margin=dict(l=10, r=10, t=10, b=10),
            height=260,
            plot_bgcolor=THEME["card_bg"],
            paper_bgcolor=THEME["card_bg"],
            font=dict(color=THEME["text"]),
        )
        fig.update_xaxes(gridcolor=THEME["border"], zerolinecolor=THEME["border"])
        fig.update_yaxes(gridcolor=THEME["border"], zerolinecolor=THEME["border"])
        st.plotly_chart(fig, use_container_width=True)
