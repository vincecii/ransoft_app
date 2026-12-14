import json
import os
from datetime import datetime
from pathlib import Path

import gdown
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from db import init_db, insert_prediction, fetch_latest


MODEL_FILE_ID = "1tArBjUIOgLUAehV5IlLNgC53tARrztfu"        # random_forest_tuned_model.pkl       
THRESHOLD_FILE_ID = "1Dpw0Aj5ek2Zc7wapHRjtON2m2DY2JTy6"    # decision_thresholds.pkl
FEATURES_FILE_ID = "1hZOqQYILFXBFL3mvga5QjMrsn-rZquzF"     # feature_columns.pkl

MODEL_FILE = "random_forest_tuned_model.pkl"
THRESHOLD_FILE = "decision_thresholds.pkl"
FEATURES_FILE = "feature_columns.pkl"
THRESHOLD_KEY = "Random Forest"          

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
SEARCH_DIRS = [APP_DIR / "models", ROOT / "models", APP_DIR]

LABELS = {0: "Goodware", 1: "Ransomware"}

# backup feature columns 
FALLBACK_FEATURES = [
    "event.code", "CallTrace", "CommandLine", "Company", "CurrentDirectory",
    "Description", "Details", "EventType", "GrantedAccess", "Image", "ImageLoaded",
    "IntegrityLevel", "IsExecutable", "OriginalFileName", "ParentCommandLine",
    "ParentImage", "ParentUser", "Product", "RuleName", "Signature",
    "SignatureStatus", "Signed", "SourceUser", "TargetImage", "TargetObject",
    "TargetUser", "User", "task",
]


DEFAULT_EMBEDDING = -0.025143
DEFAULT_EVENT_CODE = 11


# ------------------------------ artifacts ------------------------------
def get_setting(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def locate(filename: str, file_id: str = ""):
    """Find the file locally; otherwise download it from Google Drive."""
    for folder in SEARCH_DIRS:
        path = folder / filename
        if path.exists():
            return path

    file_id = file_id or get_setting(filename.split(".")[0].upper() + "_FILE_ID")
    if file_id:
        target = SEARCH_DIRS[0] / filename
        os.makedirs(target.parent, exist_ok=True)
        gdown.download(f"https://drive.google.com/uc?id={file_id}", str(target), quiet=False)
        if target.exists():
            return target
    return None


@st.cache_resource
def load_artifacts():
    model_path = locate(MODEL_FILE, MODEL_FILE_ID)
    if model_path is None:
        raise FileNotFoundError(
            f"'{MODEL_FILE}' was not found. Put it in a 'models/' folder next to the app, "
            "or set MODEL_FILE_ID to its Google Drive file id."
        )
    threshold_path = locate(THRESHOLD_FILE, THRESHOLD_FILE_ID)
    if threshold_path is None:
        raise FileNotFoundError(
            f"'{THRESHOLD_FILE}' was not found. It stores the tuned decision threshold and "
            "is required, otherwise the model would silently fall back to the 0.50 cut-off."
        )

    model = joblib.load(model_path)

    thresholds = joblib.load(threshold_path)
    threshold = float(thresholds[THRESHOLD_KEY] if isinstance(thresholds, dict) else thresholds)

    features_path = locate(FEATURES_FILE, FEATURES_FILE_ID)
    if features_path is not None:
        features = list(joblib.load(features_path))
    elif hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)
    else:
        features = FALLBACK_FEATURES

    return model, features, threshold


# ------------------------------ prediction -----------------------------
def predict_with_threshold(model, X: pd.DataFrame, threshold: float):
    """Probability of ransomware + label using the TUNED threshold (not 0.50)."""
    ransomware_idx = list(model.classes_).index(1)
    proba = model.predict_proba(X)[:, ransomware_idx]
    labels = (proba >= threshold).astype(int)
    return proba, labels


def run_batch_predictions(model, df: pd.DataFrame, features, threshold: float):
    X = df[features].apply(pd.to_numeric, errors="coerce")
    proba, labels = predict_with_threshold(model, X, threshold)

    out = df.copy()
    out["ransomware_probability"] = proba
    out["predicted_class"] = labels
    out["prediction"] = pd.Series(labels, index=out.index).map(LABELS)
    return out


def labeled_metrics(df_out: pd.DataFrame):
    """If the uploaded CSV has a 0/1 'class' column, return metrics, else None."""
    if "class" not in df_out.columns:
        return None
    y_true = pd.to_numeric(df_out["class"], errors="coerce")
    if y_true.isna().any() or not set(y_true.unique()).issubset({0, 1}):
        return None
    y_true = y_true.astype(int)
    y_pred = df_out["predicted_class"]

    metrics = pd.DataFrame(
        {
            "Score": {
                "Accuracy": accuracy_score(y_true, y_pred),
                "Ransomware Precision": precision_score(y_true, y_pred, zero_division=0),
                "Ransomware Recall": recall_score(y_true, y_pred, zero_division=0),
                "Ransomware F1": f1_score(y_true, y_pred, zero_division=0),
            }
        }
    )
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        index=["Actual Goodware", "Actual Ransomware"],
        columns=["Predicted Goodware", "Predicted Ransomware"],
    )
    return metrics, cm


# --------------------------------- UI ----------------------------------
def main():
    st.set_page_config(page_title="Ransomware Detector", page_icon="🛡️")
    st.title("Ransomware Detector")
    init_db()

    try:
        model, features, threshold = load_artifacts()
    except Exception as e:
        st.error(f"Could not load the model files: {e}")
        st.stop()

    st.caption(
        "Tuned Random Forest trained on Sysmon event logs (SILRAD, fastText-embedded fields). "
        "Predicts whether an event is **Goodware** or **Ransomware**."
    )

    with st.sidebar:
        st.header("Model")
        st.metric("Decision threshold (tuned)", f"{threshold:.4f}")
        st.write(
            f"An event is flagged **Ransomware** when its ransomware probability is "
            f"**≥ {threshold:.4f}** (instead of the default 0.50)."
        )
        st.write(f"Input features: **{len(features)}**")

    mode = st.radio("Mode", ["Manual Input", "CSV Upload", "History"], horizontal=True)

    
    # ------------------ MANUAL INPUT ------------------
    if mode == "Manual Input":
        st.subheader("Input Features")
        st.caption(
            "Each field is the fastText embedding value of a Sysmon log field. "
            "For efficiency and ease of use, uploading a CSV file is recommended"
        )

        inputs = {}
        cols = st.columns(3)
        for i, col in enumerate(features):
            with cols[i % 3]:
                if col == "event.code":
                    inputs[col] = st.number_input(col, value=DEFAULT_EVENT_CODE, step=1, key=col)
                else:
                    inputs[col] = st.number_input(
                        col, value=DEFAULT_EMBEDDING, step=0.0001, format="%.8f", key=col
                    )

        if st.button("Predict"):
            X = pd.DataFrame([inputs], columns=features)
            proba, labels = predict_with_threshold(model, X, threshold)
            proba, label = float(proba[0]), int(labels[0])

            insert_prediction(
                datetime.now().isoformat(timespec="seconds"),
                json.dumps(inputs),
                proba,
                threshold,
                LABELS[label],
            )

            if label == 1:
                st.error("🚨 Prediction: **Ransomware**")
            else:
                st.success("✅ Prediction: **Goodware**")

            c1, c2, c3 = st.columns(3)
            c1.metric("Ransomware probability", f"{proba:.2%}")
            c2.metric("Threshold used", f"{threshold:.4f}")
            c3.metric("Decision", LABELS[label])
            st.progress(min(max(proba, 0.0), 1.0))

    # ------------------ CSV UPLOAD ------------------
    elif mode == "CSV Upload":
        st.subheader("Upload CSV for Batch Prediction")
        st.caption("Required columns:")
        st.code(", ".join(features))
        st.caption(
            "Extra columns are ignored. If the file has a 0/1 `class` column, "
            "performance metrics are shown as well."
        )

        file = st.file_uploader("Upload CSV", type=["csv"])
        if file:
            df = pd.read_csv(file)
            st.dataframe(df.head(20))

            if st.button("Predict CSV"):
                missing = [c for c in features if c not in df.columns]
                if missing:
                    st.error(f"Missing columns: {missing}")
                    return
                st.session_state["csv_result"] = run_batch_predictions(
                    model, df, features, threshold
                )

            # keep in session running  after dl
            out = st.session_state.get("csv_result")
            if out is not None and len(out) == len(df):
                n_ransom = int(out["predicted_class"].sum())
                st.success(f"Predicted {len(out)} rows using threshold {threshold:.4f}.")

                c1, c2 = st.columns(2)
                c1.metric("Flagged as Ransomware", f"{n_ransom:,}")
                c2.metric("Flagged as Goodware", f"{len(out) - n_ransom:,}")

                st.dataframe(out.head(50))

                result = labeled_metrics(out)
                if result is not None:
                    metrics, cm = result
                    st.subheader("Performance on the uploaded labeled data")
                    st.dataframe(metrics.round(4))
                    st.dataframe(cm)

                st.download_button(
                    "Download predictions.csv",
                    out.to_csv(index=False).encode("utf-8"),
                    "predictions.csv",
                    "text/csv",
                )

    # ------------------ HISTORY ------------------
    else:
        st.subheader("Recent Predictions (DB)")
        rows = fetch_latest(30)
        if rows:
            df_hist = pd.DataFrame(
                rows,
                columns=[
                    "id", "created_at", "features_json",
                    "probability", "threshold", "prediction",
                ],
            )
            df_hist["probability"] = df_hist["probability"].map(lambda x: f"{x:.2%}")
            df_hist["threshold"] = df_hist["threshold"].map(lambda x: f"{x:.4f}")
            st.dataframe(df_hist)
        else:
            st.info("No predictions yet.")


if __name__ == "__main__":
    main()
