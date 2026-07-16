"""
sections/model_performance.py
-------------------------------
Section 4: Model Performance & Data Insights.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import LAST_TRAINING_METRICS, THEME
from utils.model_loader import artifacts_ready
from utils.styling import kpi_card, badge
from utils.evaluation import evaluate_labeled_dataset, eda_snapshot
from utils.forecasting import load_saved_timeseries_artifacts


def _apply_dark_chart_layout(fig, height, **extra_layout):
    """Shared dark-theme chart chrome for this page's Plotly figures."""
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
        Review the risk model's validation performance, and optionally upload a labeled dataset
        (same schema as training: one row per patient, symptom columns + a <code>disease</code>
        column) to compute a live evaluation and exploratory snapshot on your own data.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts_ready(artifacts):
        st.error("The risk model could not be loaded, so performance metrics are unavailable. See sidebar.")
        return

    model = artifacts["model"]
    label_encoder = artifacts["label_encoder"]
    feature_columns = artifacts["feature_columns"]

    saved = load_saved_timeseries_artifacts()
    has_saved_dataset = saved.get("df_with_dates") is not None

    uploaded_file = st.file_uploader(
        "Upload a different labeled evaluation CSV (optional)",
        type=["csv"],
        help="Wide-format file: symptom columns matching training, plus a 'disease' column with the true label.",
    )

    use_saved = False
    if uploaded_file is None and has_saved_dataset:
        use_saved = st.checkbox(
            f"Evaluate using the saved dataset instead ({len(saved['df_with_dates']):,} records)",
            value=True,
            help=(
                "⚠️ Note: this is the same data the model was trained on, so accuracy shown here "
                "will look better than true real-world performance. For an honest test, upload a "
                "held-out CSV the model has never seen."
            ),
        )

    st.subheader("Validation Metrics")

    df_to_evaluate = None
    if uploaded_file is not None:
        try:
            df_to_evaluate = pd.read_csv(uploaded_file)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read uploaded file: {e}")
    elif use_saved:
        df_to_evaluate = saved["df_with_dates"].drop(columns=["Date"], errors="ignore")
        st.info(
            "⚠️ Evaluating on the saved training dataset — these numbers will look better than "
            "true generalization performance. Upload a genuinely held-out CSV for an honest test.",
            icon="⚠️",
        )

    if df_to_evaluate is not None:
        try:
            metrics = evaluate_labeled_dataset(df_to_evaluate, model, label_encoder, feature_columns, top_n_classes=15)
        except ValueError as e:
            st.error(str(e))
            metrics = None
        except Exception as e:  # noqa: BLE001
            st.error(f"Evaluation failed: {e}")
            metrics = None

        if metrics:
            badge("live", "Live Evaluation")
            source_label = "uploaded" if uploaded_file is not None else "saved"
            st.caption(
                f"Evaluated on {metrics['n_samples']:,} {source_label} records "
                f"({metrics['n_dropped_unknown_class']} dropped — unseen disease labels)."
            )
            palette = THEME["palette"]
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                kpi_card("Top-1 Accuracy", f"{metrics['accuracy']*100:.1f}%", "On uploaded data", accent=palette[0])
            with c2:
                kpi_card("Top-5 Accuracy", f"{metrics['top5_accuracy']*100:.1f}%", "On uploaded data", accent=palette[1])
            with c3:
                kpi_card("Macro F1", f"{metrics['macro_f1']:.3f}", "On uploaded data", accent=palette[2])
            with c4:
                auc_display = f"{metrics['roc_auc_macro_top_n']:.3f}" if metrics["roc_auc_macro_top_n"] else "N/A"
                kpi_card("Macro ROC-AUC", auc_display, f"Top-{metrics['top_n_classes']} classes, OVR", accent=palette[3])

            st.markdown("##### Confusion Matrix — Top 15 Most Frequent Conditions")
            cm = metrics["confusion_matrix"]
            labels = [l.title()[:20] for l in metrics["confusion_matrix_labels"]]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm, x=labels, y=labels, colorscale="Teal", showscale=True,
                )
            )
            _apply_dark_chart_layout(
                fig_cm,
                height=520,
                xaxis_title="Predicted", yaxis_title="Actual",
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            st.markdown("##### Exploratory Data Snapshot")
            snapshot = eda_snapshot(df_to_evaluate, feature_columns)
            e1, e2 = st.columns(2)
            with e1:
                if "top_diseases" in snapshot:
                    top_d = snapshot["top_diseases"].reset_index()
                    top_d.columns = ["Condition", "Count"]
                    top_d["Condition"] = top_d["Condition"].str.title()
                    fig = px.bar(top_d, x="Count", y="Condition", orientation="h",
                                 color_discrete_sequence=[THEME["palette"][0]])
                    _apply_dark_chart_layout(
                        fig, height=420, title="Most Frequent Conditions",
                        margin=dict(l=10, r=10, t=30, b=10),
                    )
                    st.plotly_chart(fig, use_container_width=True)
            with e2:
                if "top_symptoms" in snapshot:
                    top_s = snapshot["top_symptoms"].reset_index()
                    top_s.columns = ["Symptom", "Count"]
                    top_s["Symptom"] = top_s["Symptom"].str.title()
                    fig = px.bar(top_s, x="Count", y="Symptom", orientation="h",
                                 color_discrete_sequence=[THEME["palette"][1]])
                    _apply_dark_chart_layout(
                        fig, height=420, title="Most Frequent Symptoms",
                        margin=dict(l=10, r=10, t=30, b=10),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            if "symptoms_per_record" in snapshot:
                st.markdown("##### Symptom Count Distribution")
                fig = px.histogram(snapshot["symptoms_per_record"], nbins=30,
                                    color_discrete_sequence=[THEME["primary_light"]])
                _apply_dark_chart_layout(
                    fig, height=320, showlegend=False,
                    xaxis_title="Symptoms reported per patient",
                    yaxis_title="Number of patients",
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)
            return

    # ---- Fallback: static metrics from the last logged training run ----
    badge("demo", "Last Training Run")
    st.caption(
        "No evaluation file uploaded — showing metrics captured from the most recent training run "
        "logged in `training_.ipynb`. Upload a labeled CSV above for a live evaluation."
    )
    palette = THEME["palette"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Top-1 Accuracy", f"{LAST_TRAINING_METRICS['accuracy']*100:.2f}%", "Held-out test set", accent=palette[0])
    with c2:
        kpi_card("Top-5 Accuracy", f"{LAST_TRAINING_METRICS['top5_accuracy']*100:.2f}%", "Held-out test set", accent=palette[1])
    with c3:
        kpi_card("Macro F1", f"{LAST_TRAINING_METRICS['macro_f1']:.4f}", "Held-out test set", accent=palette[2])
    with c4:
        kpi_card("Model", "Logistic Regression", "C=10, class_weight='balanced'", accent=palette[3])

    st.markdown("##### Why Top-5 Accuracy Matters Here")
    st.markdown(
        f"""
        With **{LAST_TRAINING_METRICS['n_classes']} possible conditions** sharing overlapping
        symptom profiles, many diseases are genuinely difficult to separate from a symptom list
        alone (e.g. different types of otitis media, or overlapping viral syndromes). The model's
        top-1 accuracy of **{LAST_TRAINING_METRICS['accuracy']*100:.1f}%** understates its practical
        value — when the correct condition doesn't rank first, it is almost always still in the
        top 5 (**{LAST_TRAINING_METRICS['top5_accuracy']*100:.1f}%** of the time), which is why the
        Risk Prediction page always surfaces a full differential rather than a single guess.
        """
    )

    st.info(
        "Want a live confusion matrix, ROC-AUC, and EDA on your own data? Upload a labeled CSV "
        "(same symptom-column schema as training, plus a `disease` column) using the uploader above."
    )
