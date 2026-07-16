"""
model_loader.py
----------------
Loads the trained artifacts (logistic regression model, label encoder,
feature column list) exactly as they were pickled in training_.ipynb.

All loaders are wrapped in try/except and return (object, error_message)
tuples so the calling UI code can render a graceful warning banner instead
of crashing the whole app if a file is missing or incompatible.
"""

import pickle
from pathlib import Path

import streamlit as st

from config import MODEL_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS_PATH


def _safe_load_pickle(path: Path):
    """Load a pickle file, returning (obj, None) or (None, error_str)."""
    try:
        if not path.exists():
            return None, f"File not found: `{path.name}`. Expected at `{path}`."
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj, None
    except (pickle.UnpicklingError, EOFError) as e:
        return None, f"Could not unpickle `{path.name}` — file may be corrupted. ({e})"
    except ModuleNotFoundError as e:
        return None, (
            f"`{path.name}` needs a package that isn't installed ({e}). "
            "Check requirements.txt / scikit-learn version compatibility."
        )
    except Exception as e:  # noqa: BLE001 - surface any unexpected error to the UI
        return None, f"Unexpected error loading `{path.name}`: {e}"


@st.cache_resource(show_spinner="Loading trained model artifacts...")
def load_artifacts():
    """
    Load the classifier, label encoder, and feature column list.

    Returns
    -------
    dict with keys: model, label_encoder, feature_columns, errors (list[str])
    Cached for the lifetime of the Streamlit server process so models are
    read from disk only once.
    """
    model, err1 = _safe_load_pickle(MODEL_PATH)
    label_encoder, err2 = _safe_load_pickle(LABEL_ENCODER_PATH)
    feature_columns, err3 = _safe_load_pickle(FEATURE_COLUMNS_PATH)

    errors = [e for e in (err1, err2, err3) if e]

    # Cross-validate shapes so a mismatched trio of files fails loudly
    # and clearly rather than throwing a cryptic sklearn error mid-prediction.
    if model is not None and feature_columns is not None:
        n_expected = getattr(model, "n_features_in_", None)
        if n_expected is not None and n_expected != len(feature_columns):
            errors.append(
                f"Feature mismatch: model expects {n_expected} features but "
                f"feature_columns.pkl has {len(feature_columns)}. "
                "Make sure all three files come from the same training run."
            )

    if model is not None and label_encoder is not None:
        n_model_classes = getattr(model, "classes_", [])
        n_encoder_classes = getattr(label_encoder, "classes_", [])
        if len(n_model_classes) and len(n_encoder_classes) and (
            len(n_model_classes) != len(n_encoder_classes)
        ):
            errors.append(
                f"Class-count mismatch: model has {len(n_model_classes)} classes "
                f"but label_encoder.pkl has {len(n_encoder_classes)}. "
                "Make sure all three files come from the same training run."
            )

    return {
        "model": model,
        "label_encoder": label_encoder,
        "feature_columns": feature_columns,
        "errors": errors,
    }


def artifacts_ready(artifacts: dict) -> bool:
    """True only if all three core artifacts loaded successfully."""
    return (
        artifacts.get("model") is not None
        and artifacts.get("label_encoder") is not None
        and artifacts.get("feature_columns") is not None
    )
