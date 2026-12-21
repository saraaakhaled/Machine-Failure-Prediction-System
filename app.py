import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

# The saved pipeline calls features.add_engineered_features, so the module
# must be importable before the model is unpickled.
import features  # noqa: F401
from features import RAW_FEATURES

# =========================
# Page configuration
# =========================

st.set_page_config(
    page_title="Machine Failure Early Warning",
    page_icon="🏭",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "machine_failure_artifacts"
MODEL_PATH = ART_DIR / "machine_failure_pipeline.joblib"
BACKGROUND_PATH = ART_DIR / "shap_background.npy"
METADATA_PATH = ART_DIR / "model_metadata.json"

FRIENDLY_NAMES = {
    "Air_temperature": "Air Temperature",
    "Process_temperature": "Process Temperature",
    "Rotational_speed": "Rotational Speed",
    "Torque": "Torque",
    "Tool_wear": "Tool Wear",
    "Temp_diff": "Temperature Difference (process − air)",
    "Power": "Mechanical Power",
    "Wear_x_Torque": "Tool Wear × Torque (strain)",
    "Type": "Product Type",
}

UNITS = {
    "Air_temperature": "K",
    "Process_temperature": "K",
    "Rotational_speed": "rpm",
    "Torque": "Nm",
    "Tool_wear": "min",
}


# =========================
# Load model, metadata and SHAP explainer
# =========================

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    background = np.load(BACKGROUND_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    return model, background, metadata


@st.cache_resource
def load_explainer(_model, _background, feature_names):
    classifier = _model.named_steps["model"]
    return shap.Explainer(
        lambda data: classifier.predict_proba(data)[:, 1],
        _background,
        feature_names=list(feature_names),
        seed=42,
    )


try:
    model, background, metadata = load_artifacts()
except Exception as exc:  # missing file, version mismatch, corrupt pickle
    st.error(
        "The prediction model could not be loaded. Check that the "
        "`machine_failure_artifacts` folder is complete and that the package "
        "versions in `requirements.txt` are installed."
    )
    st.caption(f"Technical detail: {type(exc).__name__}")
    st.stop()

# Schema check: the app inputs must match the trained pipeline exactly.
trained_schema = list(model.feature_names_in_)
if trained_schema != RAW_FEATURES or trained_schema != metadata["features"]:
    st.error(
        "Feature schema mismatch between the app and the trained pipeline. "
        f"Model expects {trained_schema}; app sends {RAW_FEATURES}."
    )
    st.stop()

preprocess = model[:-1]  # feature engineering + imputation/scaling/encoding
transformed_names = [n.split("__", 1)[1] for n in model[-2].get_feature_names_out()]
explainer = load_explainer(model, background, tuple(transformed_names))

training_ranges = metadata["training_ranges"]
temp_diff_range = metadata["temp_diff_range"]
categories = sorted(metadata["categories"]["Type"], key=lambda c: "LMH".find(c) % 10)
threshold = metadata.get("decision_threshold", 0.5)


# =========================
# Header
# =========================

st.title("🏭 Machine Failure Early Warning System")
st.write(
    "Enter the current operating measurements of a machine to get a failure "
    "warning and see which measurements drive it."
)

with st.expander("About this model"):
    m = metadata["test_metrics"]
    st.markdown(
        f"""
- **Model:** {metadata['selected_model']} ({metadata['selected_version']}), trained on the
  UCI AI4I 2020 Predictive Maintenance dataset.
- **Test-set results:** recall {m['Recall']:.1%} (share of real failures caught),
  precision {m['Precision']:.1%} (share of warnings that were real failures),
  F1 {m['F1']:.3f}, PR-AUC {m['PR_AUC']:.3f}.
- **Limitation:** the training data is synthetic. Use the output to prioritise inspections,
  not as a safety guarantee. A maintenance expert makes the final decision.
"""
    )

st.divider()


# =========================
# Inputs
# =========================

st.header("Machine Information")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Product Type",
        categories,
        index=None,
        placeholder="Select L, M or H",
        help="Product quality variant: L = low, M = medium, H = high.",
    )
    air_temperature = st.number_input(
        "Air Temperature (K)", min_value=295.3, max_value=350.0, value=300.0, step=0.1
    )
    process_temperature = st.number_input(
        "Process Temperature (K)", min_value=305.7, max_value=400.0, value=310.0, step=0.1
    )

with col2:
    rotational_speed = st.number_input(
        "Rotational Speed (rpm)", min_value=1168.0, max_value=4000, value=1500, step=10
    )
    torque = st.number_input(
        "Torque (Nm)", min_value=3.8, max_value=100.0, value=40.0, step=0.5
    )
    tool_wear = st.number_input(
        "Tool Wear (min)", min_value=0, max_value=300, value=100, step=1
    )

st.divider()


def validate(values):
    """Return (errors, warnings). Errors block the prediction."""
    errors, warnings = [], []

    missing = [FRIENDLY_NAMES[k] for k, v in values.items() if v is None or v == ""]
    if missing:
        errors.append("Please fill in: " + ", ".join(missing) + ".")
        return errors, warnings

    if values["Type"] not in categories:
        errors.append(
            f"Unknown product type '{values['Type']}'. Allowed values: {', '.join(categories)}."
        )

    for col in UNITS:
        if not isinstance(values[col], (int, float, np.number)):
            errors.append(f"{FRIENDLY_NAMES[col]} must be a number.")
    if errors:
        return errors, warnings

    temp_diff = values["Process_temperature"] - values["Air_temperature"]
    if temp_diff <= 0:
        errors.append(
            "Process temperature must be higher than air temperature "
            f"(entered difference: {temp_diff:+.1f} K). Please check the readings."
        )
    elif not temp_diff_range[0] <= temp_diff <= temp_diff_range[1]:
        warnings.append(
            f"Temperature difference {temp_diff:.1f} K is outside the training range "
            f"({temp_diff_range[0]:.1f}–{temp_diff_range[1]:.1f} K)."
        )

    for col, (low, high) in training_ranges.items():
        v = values[col]
        if not low <= v <= high:
            warnings.append(
                f"{FRIENDLY_NAMES[col]} = {v:g} {UNITS[col]} is outside the training range "
                f"({low:g}–{high:g} {UNITS[col]})."
            )
    return errors, warnings


# =========================
# Prediction
# =========================

if st.button("Predict Machine Failure", type="primary"):

    values = {
        "Type": machine_type,
        "Air_temperature": air_temperature,
        "Process_temperature": process_temperature,
        "Rotational_speed": rotational_speed,
        "Torque": torque,
        "Tool_wear": tool_wear,
    }

    errors, warnings = validate(values)
    if errors:
        for message in errors:
            st.error(message)
        st.stop()

    if warnings:
        st.warning(
            "Some inputs are outside the data the model was trained on, so this "
            "result is less reliable:\n\n- " + "\n- ".join(warnings)
        )

    input_data = pd.DataFrame([values])[RAW_FEATURES]

    try:
        risk_score = float(model.predict_proba(input_data)[0, 1])
        prediction = int(risk_score >= threshold)
    except Exception as exc:
        st.error("The model could not score these inputs. Please check the values and try again.")
        st.caption(f"Technical detail: {type(exc).__name__}")
        st.stop()

    st.subheader("Prediction Result")
    result_col, score_col = st.columns(2)

    with result_col:
        if prediction == 1:
            st.error("⚠️ Machine Failure Warning")
            st.write(
                "The model flags a likely failure for these conditions. "
                "Inspect the machine and schedule maintenance."
            )
        else:
            st.success("✅ No Machine Failure Predicted")
            st.write("The model does not flag a failure for these conditions.")

    with score_col:
        st.metric("Failure risk score (0–1)", f"{risk_score:.3f}")
        st.caption(
            f"A warning is raised when the score is at least {threshold:.2f}. "
            "The score ranks risk; it is **not** a calibrated probability of failure, "
            "because calibration on the test data was not reliable enough to claim one."
        )

    st.caption("This is a model prediction, not a guarantee of the actual machine condition.")
    st.divider()

    # =========================
    # SHAP explanation
    # =========================

    st.header("🔍 Why this result? (SHAP)")
    st.write(
        "Each bar shows how much a measurement pushed the risk score up (red) "
        "or down (green) compared with an average machine."
    )

    try:
        transformed = preprocess.transform(input_data)
        shap_row = explainer(transformed).values[0]
    except Exception as exc:
        st.error("The explanation could not be computed for this input.")
        st.caption(f"Technical detail: {type(exc).__name__}")
        st.stop()

    contributions = {}
    for name, value in zip(transformed_names, shap_row):
        key = "Type" if name.startswith("Type_") else name
        contributions[FRIENDLY_NAMES.get(key, key)] = contributions.get(FRIENDLY_NAMES.get(key, key), 0.0) + value

    explanation_df = pd.DataFrame(
        {"Feature": list(contributions.keys()), "SHAP Impact": list(contributions.values())}
    )
    explanation_df["Absolute Impact"] = explanation_df["SHAP Impact"].abs()
    explanation_df = explanation_df.sort_values("Absolute Impact", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=explanation_df["SHAP Impact"],
            y=explanation_df["Feature"],
            orientation="h",
            marker=dict(color=["#E05252" if v > 0 else "#16A36A" for v in explanation_df["SHAP Impact"]]),
            text=[f"{v:+.4f}" for v in explanation_df["SHAP Impact"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>SHAP impact: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#888888")
    fig.update_layout(
        title={"text": "Feature contributions to the failure risk score", "x": 0.02},
        xaxis_title="SHAP value (change in risk score)",
        template="plotly_dark",
        height=440,
        margin=dict(l=20, r=80, t=70, b=50),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, config={"displaylogo": False})

    # Plain-language summary
    ranked = explanation_df.sort_values("SHAP Impact", ascending=False)
    up = ranked[ranked["SHAP Impact"] > 0.001]["Feature"].head(2).tolist()
    down = ranked[ranked["SHAP Impact"] < -0.001]["Feature"].tail(2).tolist()[::-1]
    summary = []
    if up:
        summary.append("Raised the risk most: **" + "**, **".join(up) + "**.")
    if down:
        summary.append("Lowered the risk most: **" + "**, **".join(down) + "**.")
    if summary:
        st.markdown(" ".join(summary))

    display_df = explanation_df.sort_values("Absolute Impact", ascending=False)[["Feature", "SHAP Impact"]].copy()
    display_df["Effect"] = np.select(
        [display_df["SHAP Impact"] > 0, display_df["SHAP Impact"] < 0],
        ["Increases failure risk", "Decreases failure risk"],
        default="No impact",
    )
    display_df["SHAP Impact"] = display_df["SHAP Impact"].map(lambda v: f"{v:+.4f}")
    st.dataframe(display_df, hide_index=True)

    st.info(
        "SHAP values describe how the model reached this score; they do not prove "
        "that a measurement causes a failure. Engineered features (temperature "
        "difference, power, wear × torque) are computed automatically from your inputs."
    )
