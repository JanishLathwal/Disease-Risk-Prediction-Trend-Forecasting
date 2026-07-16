"""
evaluation.py
-------------
Live evaluation logic for the Model Performance & Data Insights page.

With 754 possible classes, a full confusion matrix or per-class ROC curve
set is unreadable and expensive to render. We therefore:
  - Restrict confusion matrices / ROC curves to the top-N most frequent
    classes in whatever labeled data the user supplies.
  - Always report both top-1 and top-5 accuracy, since the notebook's own
    analysis shows top-5 is the more meaningful measure of this model's
    real-world usefulness (98% vs 87%).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    top_k_accuracy_score,
    roc_auc_score,
)


def evaluate_labeled_dataset(df: pd.DataFrame, model, label_encoder, feature_columns, top_n_classes: int = 15):
    """
    Evaluate the model against a user-supplied labeled CSV that follows the
    same wide schema as training (symptom columns + a 'disease' column).

    Returns a dict of metrics, or raises ValueError with a user-facing
    message if the file doesn't match the expected schema.
    """
    if "disease" not in df.columns:
        raise ValueError("Evaluation file must include a 'disease' column with the true diagnosis.")

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"Evaluation file is missing {len(missing)} expected symptom columns "
            f"(e.g. '{missing[0]}'). It must use the same schema as the training data."
        )

    # Keep only classes the label encoder actually knows about
    known_mask = df["disease"].isin(label_encoder.classes_)
    n_dropped = (~known_mask).sum()
    df = df[known_mask]
    if df.empty:
        raise ValueError("None of the diseases in this file were seen during training.")

    X = df[feature_columns]  # keep as a named DataFrame to match training-time feature names
    y_true = label_encoder.transform(df["disease"])

    probs = model.predict_proba(X)
    y_pred = model.predict(X)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    top5_acc = top_k_accuracy_score(y_true, probs, k=5, labels=model.classes_)

    # Restrict confusion matrix / per-class view to most frequent true classes
    top_classes = pd.Series(y_true).value_counts().head(top_n_classes).index.tolist()
    mask = np.isin(y_true, top_classes)
    cm = confusion_matrix(y_true[mask], y_pred[mask], labels=top_classes)
    cm_labels = label_encoder.inverse_transform(top_classes)

    # Macro ROC-AUC restricted to the same top-N classes (one-vs-rest)
    try:
        class_to_col = {c: i for i, c in enumerate(model.classes_)}
        cols = [class_to_col[c] for c in top_classes]
        y_true_top_bin = np.zeros((mask.sum(), len(top_classes)))
        y_true_sub = y_true[mask]
        for i, c in enumerate(top_classes):
            y_true_top_bin[:, i] = (y_true_sub == c).astype(int)
        auc = roc_auc_score(y_true_top_bin, probs[mask][:, cols], average="macro", multi_class="ovr")
    except Exception:  # noqa: BLE001
        auc = None

    return {
        "n_samples": len(df),
        "n_dropped_unknown_class": int(n_dropped),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "top5_accuracy": float(top5_acc),
        "roc_auc_macro_top_n": float(auc) if auc is not None else None,
        "confusion_matrix": cm,
        "confusion_matrix_labels": cm_labels,
        "top_n_classes": top_n_classes,
    }


def eda_snapshot(df: pd.DataFrame, feature_columns: list, top_n: int = 20):
    """Basic exploratory summaries for a wide-format symptom dataset."""
    out = {}
    if "disease" in df.columns:
        out["top_diseases"] = df["disease"].value_counts().head(top_n)
    present_symptom_cols = [c for c in feature_columns if c in df.columns]
    if present_symptom_cols:
        out["top_symptoms"] = df[present_symptom_cols].sum().sort_values(ascending=False).head(top_n)
        out["symptoms_per_record"] = df[present_symptom_cols].sum(axis=1)
    return out
