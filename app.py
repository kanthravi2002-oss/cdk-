import joblib
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st

# -------------------------
# Basic configuration
# -------------------------

st.set_page_config(
    page_title="CKD Prediction",
    page_icon="🩺",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "ckd_model.pkl"

# Metadata for building the input form
NUMERIC_FIELDS = [
    {"key": "age", "label": "Age (years)", "min": 1, "max": 110, "value": 45, "step": 1},
    {"key": "blood_pressure", "label": "Blood Pressure (mm Hg)", "min": 40, "max": 220, "value": 120, "step": 1},
    {"key": "blood_sugar", "label": "Blood Sugar (mg/dL)", "min": 50, "max": 500, "value": 140, "step": 1},
    {"key": "creatinine", "label": "Serum Creatinine (mg/dL)", "min": 0.1, "max": 15.0, "value": 1.2, "step": 0.1},
    {"key": "hemoglobin", "label": "Hemoglobin (g/dL)", "min": 3.0, "max": 20.0, "value": 13.5, "step": 0.1},
]

CATEGORICAL_FIELDS = {
    "hypertension": {
        "label": "Hypertension",
        "options": ["No", "Yes"],
        "default": "No",
    },
    "diabetes": {
        "label": "Diabetes",
        "options": ["No", "Yes"],
        "default": "No",
    },
}


# -------------------------
# Utilities
# -------------------------


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at: {MODEL_PATH}. Please keep 'ckd_model.pkl' next to app.py")
        st.stop()
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Could not load model: {exc}")
        st.stop()
    return model


def build_input_dataframe(
    numeric_inputs: Dict[str, float],
    categorical_inputs: Dict[str, str],
) -> pd.DataFrame:
    """Create a single‑row DataFrame in the same format used during training."""
    numeric_values = {k: float(v) for k, v in numeric_inputs.items()}
    bool_values = {
        "hypertension": 1.0 if categorical_inputs.get("hypertension") == "Yes" else 0.0,
        "diabetes": 1.0 if categorical_inputs.get("diabetes") == "Yes" else 0.0,
    }

    data = {**numeric_values, **bool_values}
    df = pd.DataFrame([data])

    # If the model remembers the column order, align to it
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        cols = [c for c in feature_names if c in df.columns]
        df = df[cols]
    return df


def positive_probability(model, X: pd.DataFrame) -> Tuple[Optional[float], object]:
    """Return (probability_of_ckd, raw_prediction)."""
    y_pred = None
    proba_value: Optional[float] = None

    try:
        y_pred = model.predict(X)[0]
    except Exception:
        y_pred = None

    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X)[0]
            classes = getattr(model, "classes_", None)
            target_idx = None
            if classes is not None:
                for idx, cls in enumerate(classes):
                    cls_str = str(cls).strip().lower()
                    if cls == 1 or cls_str in {"1", "ckd", "yes", "true", "positive"}:
                        target_idx = idx
                        break
            if target_idx is None:
                if len(probs) == 2:
                    target_idx = 1
                else:
                    target_idx = int(np.argmax(probs))
            proba_value = float(probs[target_idx])
        except Exception:
            proba_value = None

    return proba_value, y_pred


def risk_category(risk: float) -> str:
    if risk >= 0.80:
        return "Very Dangerous"
    if risk >= 0.50:
        return "Dangerous"
    return "Normal"


def classify_range(value: float, normal_low: float, normal_high: float) -> str:
    if value < normal_low:
        return "Low"
    if value > normal_high:
        return "High"
    return "Normal"


def show_metric_diagram(
    label: str,
    value: float,
    unit: str,
    min_v: float,
    max_v: float,
    normal_low: float,
    normal_high: float,
):
    st.markdown(f"**{label}:** {value} {unit}")
    status = classify_range(value, normal_low, normal_high)

    if max_v <= min_v:
        pct = 0
    else:
        pct = int(max(0, min(100, (value - min_v) / (max_v - min_v) * 100)))

    st.progress(pct)
    st.caption(
        f"Status: **{status}**  ·  Normal range ≈ {normal_low}–{normal_high} {unit} (for typical adults, may vary)."
    )


def show_diagram_view(risk: float, numeric_inputs: Dict[str, float]):
    st.header("CKD Diagram / Graph View")

    st.subheader("Overall CKD Risk")
    pct = int(round(risk * 100))
    band = risk_category(risk)
    st.metric("Predicted CKD Risk", f"{pct} %", band)

    st.progress(pct)
    st.caption(
        "This is the model‑predicted probability of chronic kidney disease (CKD). "
        "This tool is only for educational use and does not replace professional medical advice."
    )

    st.markdown("---")
    st.subheader("Body Parameters Overview")

    bp = float(numeric_inputs.get("blood_pressure", 0.0))
    show_metric_diagram(
        label="Blood Pressure",
        value=bp,
        unit="mm Hg",
        min_v=40,
        max_v=220,
        normal_low=90,
        normal_high=140,
    )

    bgr = float(numeric_inputs.get("blood_sugar", 0.0))
    show_metric_diagram(
        label="Blood Sugar",
        value=bgr,
        unit="mg/dL",
        min_v=50,
        max_v=500,
        normal_low=70,
        normal_high=180,
    )

    sc = float(numeric_inputs.get("creatinine", 0.0))
    show_metric_diagram(
        label="Serum Creatinine",
        value=sc,
        unit="mg/dL",
        min_v=0.1,
        max_v=15.0,
        normal_low=0.6,
        normal_high=1.3,
    )

    hemo = float(numeric_inputs.get("hemoglobin", 0.0))
    show_metric_diagram(
        label="Hemoglobin",
        value=hemo,
        unit="g/dL",
        min_v=3.0,
        max_v=20.0,
        normal_low=12.0,
        normal_high=16.0,
    )

    st.info(
        "These ranges are rough general references only. Actual healthy ranges depend on age, sex, and other factors. "
        "For real decisions always consult a qualified doctor."
    )


# -------------------------
# Main UI
# -------------------------

model = load_model()

st.title("Chronic Kidney Disease (CKD) Predictor")
st.caption(
    "Enter basic clinical details to estimate the model‑predicted risk of chronic kidney disease. "
    "This is a demo / educational tool, not a medical diagnostic system."
)

with st.form("patient_form"):
    st.subheader("Patient Information")

    numeric_inputs: Dict[str, float] = {}
    cols = st.columns(2)
    for idx, field in enumerate(NUMERIC_FIELDS):
        col = cols[idx % 2]
        with col:
            numeric_inputs[field["key"]] = st.number_input(
                field["label"],
                min_value=field["min"],
                max_value=field["max"],
                value=field["value"],
                step=field["step"],
            )

    st.subheader("Existing Conditions")
    categorical_inputs: Dict[str, str] = {}
    for key, meta in CATEGORICAL_FIELDS.items():
        categorical_inputs[key] = st.radio(
            meta["label"],
            options=meta["options"],
            index=meta["options"].index(meta["default"]),
            horizontal=True,
        )

    submitted = st.form_submit_button("Predict CKD Risk")

if submitted:
    try:
        X = build_input_dataframe(numeric_inputs, categorical_inputs)
        prob, y_pred = positive_probability(model, X)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        prob, y_pred = None, None

    if prob is not None:
        pct = prob * 100
        band = risk_category(prob)
        base_msg = "Model prediction: CKD" if prob >= 0.5 else "Model prediction: Not CKD"
        st.success(f"{base_msg}  ·  Risk ≈ {pct:.1f}%  ·  Category: {band}")
        st.session_state["last_numeric_inputs"] = numeric_inputs
        st.session_state["last_probability"] = float(prob)
    else:
        st.warning("Model could not compute a probability. Check the input values.")

    with st.expander("Model input snapshot"):
        display_row = {**numeric_inputs, **categorical_inputs}
        st.table(pd.DataFrame([display_row]))

if "last_probability" in st.session_state and "last_numeric_inputs" in st.session_state:
    st.markdown("---")
    st.subheader("Visual Analysis")
    diagram_button = st.button("Diagram / Graph View", type="primary")
    if diagram_button:
        show_diagram_view(
            risk=st.session_state["last_probability"],
            numeric_inputs=st.session_state["last_numeric_inputs"],
        )

from typing import Optional as _Optional


def feature_importance_frame(model) -> _Optional[pd.DataFrame]:
    feature_names = getattr(model, "feature_names_in_", None)
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = getattr(model, "feature_importances_")
    elif hasattr(model, "coef_"):
        coef = np.asarray(getattr(model, "coef_"))
        if coef.ndim > 1:
            coef = coef[0]
        importances = np.abs(coef)
    if importances is None:
        return None
    if feature_names is None:
        feature_names = [f"feature_{idx}" for idx in range(len(importances))]
    if len(feature_names) != len(importances):
        return None
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df.sort_values("importance", ascending=False)


importance_df = feature_importance_frame(model)
if importance_df is not None and not importance_df.empty:
    st.subheader("Feature Importance")
    st.bar_chart(importance_df.set_index("feature"))
else:
    st.caption("Feature importance is unavailable for this model.")
