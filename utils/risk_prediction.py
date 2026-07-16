"""
risk_prediction.py
-------------------
Real-time inference logic for the patient-level disease risk model.

The trained model is a multinomial Logistic Regression over 333 binary
symptom indicators, predicting one of 754 possible conditions
(see training_.ipynb). For a given patient we surface:

  1. The top-5 most probable conditions (mirrors the notebook's own
     top-5 evaluation, which is far more reliable than top-1 given 754
     classes — top-5 accuracy was ~98% vs ~87% for top-1).
  2. A risk/confidence band (Green/Amber/Red) for the top prediction.
  3. A transparent, whitebox "why" breakdown: because the model is
     linear, the contribution of each symptom the patient reported to
     the predicted class's log-odds is simply
     coefficient[predicted_class, symptom] * 1. This is an exact,
     not approximate, decomposition — no SHAP/LIME sampling needed.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import RISK_THRESHOLDS


@dataclass
class PredictionResult:
    top5_diseases: list
    top5_probabilities: list
    predicted_disease: str
    predicted_probability: float
    risk_level: str  # "low" | "moderate" | "high"
    contributions: pd.DataFrame  # symptom -> contribution to predicted class
    input_vector: pd.DataFrame = field(repr=False)


def build_input_vector(selected_symptoms: list, feature_columns: list) -> pd.DataFrame:
    """Turn a list of reported symptom names into the model's expected
    binary feature vector, as a single-row DataFrame with the exact
    column names/order used at training time (avoids sklearn's
    "X does not have valid feature names" warning and keeps column
    alignment explicit rather than positional).
    """
    selected_set = set(selected_symptoms)
    row = {col: (1 if col in selected_set else 0) for col in feature_columns}
    return pd.DataFrame([row], columns=feature_columns)


def risk_band(probability: float) -> str:
    if probability < RISK_THRESHOLDS["low"]:
        return "low"
    elif probability < RISK_THRESHOLDS["moderate"]:
        return "moderate"
    return "high"


def predict(
    selected_symptoms: list,
    model,
    label_encoder,
    feature_columns: list,
    top_k: int = 5,
) -> PredictionResult:
    """Run inference for one patient and package everything the UI needs."""
    if not selected_symptoms:
        raise ValueError("Select at least one symptom before predicting.")

    x_df = build_input_vector(selected_symptoms, feature_columns)
    probs = model.predict_proba(x_df)[0]

    top_idx = np.argsort(probs)[-top_k:][::-1]
    top_diseases = label_encoder.inverse_transform(top_idx)
    top_probs = probs[top_idx]

    predicted_idx = top_idx[0]
    predicted_disease = top_diseases[0]
    predicted_probability = float(top_probs[0])

    contributions = explain_prediction(x_df, model, predicted_idx, feature_columns)

    return PredictionResult(
        top5_diseases=list(top_diseases),
        top5_probabilities=[float(p) for p in top_probs],
        predicted_disease=predicted_disease,
        predicted_probability=predicted_probability,
        risk_level=risk_band(predicted_probability),
        contributions=contributions,
        input_vector=x_df,
    )


def explain_prediction(
    x_df: pd.DataFrame, model, predicted_class_idx: int, feature_columns: list, top_n: int = 10
) -> pd.DataFrame:
    """
    Whitebox contribution breakdown for a single prediction.

    For multinomial logistic regression, the log-odds contribution of
    feature j to class c is simply coef_[c, j] * x[j]. We report the
    top contributing *reported* symptoms (x[j] == 1) sorted by their
    positive influence on the predicted class.
    """
    coefs = model.coef_[predicted_class_idx]  # shape: (n_features,)
    x_row = x_df.values[0]
    reported_idx = np.where(x_row == 1)[0]

    rows = []
    for j in reported_idx:
        rows.append(
            {
                "symptom": feature_columns[j],
                "contribution": float(coefs[j]),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values("contribution", ascending=False).reset_index(drop=True)
    return df.head(top_n)
