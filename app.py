
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

# Required before loading the saved pipeline
import features  # noqa: F401
from features import RAW_FEATURES


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Machine Failure Prediction System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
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
    "Temp_diff": "Temperature Difference",
    "Power": "Mechanical Power",
    "Wear_x_Torque": "Tool Wear × Torque",
    "Type": "Product Type",
}

UNITS = {
    "Air_temperature": "K",
    "Process_temperature": "K",
    "Rotational_speed": "rpm",
    "Torque": "Nm",
    "Tool_wear": "min",
}


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background:
        radial-gradient(circle at 80% 0%, rgba(20,105,190,.20), transparent 28%),
        linear-gradient(135deg, #050d1c 0%, #08172e 52%, #071126 100%);
        color: #f4f8ff;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c2343, #08172e);
        border-right: 1px solid rgba(69,166,255,.25);
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: #f5f9ff !important;
    }

    p, label {
        color: #dce8fa;
    }

    .hero {
        padding: 28px;
        margin-bottom: 25px;
        border-radius: 22px;
        border: 1px solid rgba(52,177,255,.38);
        background: linear-gradient(
            105deg,
            rgba(8,35,72,.98),
            rgba(10,26,52,.96),
            rgba(18,54,91,.92)
        );
        box-shadow: 0 12px 35px rgba(0,0,0,.22);
    }

    .hero-kicker {
        color: #45d2ff;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .hero-title {
        font-size: clamp(1.7rem, 3vw, 2.55rem);
        font-weight: 800;
        margin: 8px 0;
        color: white;
    }

    .hero-sub {
        color: #c2d8f4;
        font-size: 1rem;
    }

    .section-heading {
        font-size: 1.2rem;
        font-weight: 800;
        color: #f5f9ff;
        margin-bottom: 15px;
    }

    .metric-card {
        background: linear-gradient(145deg, #183151, #0e1f39);
        border: 1px solid rgba(77,156,237,.30);
        border-radius: 15px;
        padding: 15px;
        min-height: 90px;
        margin-bottom: 10px;
    }

    .metric-label {
        color: #9fb9d9;
        font-size: .82rem;
    }

    .metric-value {
        color: #f6faff;
        font-size: 1.3rem;
        font-weight: 800;
        margin-top: 7px;
    }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: #0b1930 !important;
        color: #f6faff !important;
        border: 1px solid rgba(88,158,230,.34) !important;
        border-radius: 10px !important;
    }

    div[data-testid="stNumberInput"] button {
        color: #54cfff !important;
    }

    div.stButton > button[kind="primary"] {
        width: 100%;
        min-height: 3.25rem;
        border: 0;
        border-radius: 13px;
        color: white;
        font-weight: 800;
        font-size: 1.05rem;
        background: linear-gradient(95deg, #0798f5, #245cf5, #8a35ed);
        box-shadow: 0 8px 24px rgba(18,116,246,.28);
    }

    div.stButton > button[kind="primary"]:hover {
        color: white;
        transform: translateY(-1px);
        box-shadow: 0 10px 30px rgba(26,139,255,.42);
    }

    .result-failure {
        background: linear-gradient(110deg, #461027, #23122b);
        border: 1px solid #ff456b;
        border-radius: 18px;
        padding: 22px;
    }

    .result-normal {
        background: linear-gradient(110deg, #08413c, #0d2b36);
        border: 1px solid #21d6a0;
        border-radius: 18px;
        padding: 22px;
    }

    .result-label {
        color: #c4d2e6;
        font-size: .86rem;
        font-weight: 600;
    }

    .result-failure-title {
        color: #ff5275;
        font-size: 2rem;
        font-weight: 800;
        margin: 7px 0;
    }

    .result-normal-title {
        color: #37e2b0;
        font-size: 2rem;
        font-weight: 800;
        margin: 7px 0;
    }

    .small-note {
        color: #a9bfdc;
        font-size: .85rem;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(82,157,235,.25);
        border-radius: 12px;
    }

    hr {
        border-color: rgba(110,160,220,.22);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD MODEL AND ARTIFACTS
# =========================================================

@st.cache_resource
def load_artifacts():

    model = joblib.load(MODEL_PATH)
    background = np.load(BACKGROUND_PATH)

    with open(METADATA_PATH, encoding="utf-8") as f:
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

except Exception as exc:

    st.error(
        "The prediction model could not be loaded. "
        "Check the machine_failure_artifacts folder "
        "and requirements.txt."
    )

    st.caption(f"Technical detail: {type(exc).__name__}")
    st.stop()


# Check model schema

trained_schema = list(model.feature_names_in_)

if trained_schema != RAW_FEATURES or trained_schema != metadata["features"]:

    st.error(
        "Feature schema mismatch between the app and trained pipeline."
    )

    st.stop()


preprocess = model[:-1]

transformed_names = [
    name.split("__", 1)[1]
    for name in model[-2].get_feature_names_out()
]

explainer = load_explainer(
    model,
    background,
    tuple(transformed_names),
)

training_ranges = metadata["training_ranges"]
temp_diff_range = metadata["temp_diff_range"]

categories = sorted(
    metadata["categories"]["Type"],
    key=lambda c: "LMH".find(c) % 10,
)

threshold = metadata.get("decision_threshold", 0.5)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="font-size:3.2rem;text-align:center">
            🏭
        </div>

        <h2 style="color:white;text-align:center">
            Machine Failure
        </h2>

        <h3 style="color:#28c7ff;text-align:center">
            Prediction System
        </h3>

        <p style="text-align:center;color:#a9bfdc">
            Predict • Prevent • Maintain
        </p>

        <hr>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "About the Model",
            "Data Insights",
            "SHAP Explanation",
        ],
    )

    st.markdown(
        """
        <div style="
            background:#1b3658;
            border:1px solid #3974a8;
            border-radius:15px;
            padding:15px;
            margin-top:20px;
        ">
            <b>🚀 About This Project</b>

            <p style="font-size:.85rem;color:#c6d9f2">
            An explainable machine-learning system
            that estimates machine failure risk
            using operating measurements.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">

        <div class="hero-kicker">
            PREDICTIVE MAINTENANCE • INDUSTRIAL AI
        </div>

        <div class="hero-title">
            Machine Failure Prediction
        </div>

        <p class="hero-sub">
            Smart maintenance for a more reliable industry.
        </p>

    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# INPUT VALIDATION
# =========================================================

def validate(values):

    errors = []
    warnings = []

    missing = [
        FRIENDLY_NAMES[k]
        for k, v in values.items()
        if v is None or v == ""
    ]

    if missing:

        errors.append(
            "Please fill in: " + ", ".join(missing)
        )

        return errors, warnings

    if values["Type"] not in categories:

        errors.append(
            f"Unknown product type '{values['Type']}'."
        )

    for col in UNITS:

        if not isinstance(values[col], (int, float, np.number)):

            errors.append(
                f"{FRIENDLY_NAMES[col]} must be a number."
            )

    if errors:
        return errors, warnings

    temp_diff = (
        values["Process_temperature"]
        - values["Air_temperature"]
    )

    if temp_diff <= 0:

        errors.append(
            "Process temperature must be higher than air temperature."
        )

    elif not temp_diff_range[0] <= temp_diff <= temp_diff_range[1]:

        warnings.append(
            f"Temperature difference {temp_diff:.1f} K is outside "
            f"the training range "
            f"({temp_diff_range[0]:.1f}–{temp_diff_range[1]:.1f} K)."
        )

    for col, (low, high) in training_ranges.items():

        value = values[col]

        if not low <= value <= high:

            warnings.append(
                f"{FRIENDLY_NAMES[col]} = {value:g} {UNITS[col]} "
                f"is outside the training range "
                f"({low:g}–{high:g} {UNITS[col]})."
            )

    return errors, warnings


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        '<div class="section-heading">⚙️ Machine Information</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Enter the current sensor readings to predict machine failure risk."
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:

        machine_type = st.selectbox(
            "📦 Product Type",
            categories,
            index=None,
            placeholder="Select L, M or H",
            help="L = Low, M = Medium, H = High.",
        )

        air_temperature = st.number_input(
            "🌡️ Air Temperature (K)",
            min_value=295.3,
            max_value=350.0,
            value=300.0,
            step=0.1,
        )

    with col2:

        process_temperature = st.number_input(
            "🌡️ Process Temperature (K)",
            min_value=305.7,
            max_value=400.0,
            value=310.0,
            step=0.1,
        )

        rotational_speed = st.number_input(
            "⚙️ Rotational Speed (rpm)",
            min_value=1168,
            max_value=4000,
            value=1500,
            step=10,
        )

    with col3:

        torque = st.number_input(
            "🔩 Torque (Nm)",
            min_value=3.8,
            max_value=100.0,
            value=40.0,
            step=0.5,
        )

        tool_wear = st.number_input(
            "⏱️ Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100,
            step=1,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    predict = st.button(
        "▶  Predict Machine Failure",
        type="primary",
        use_container_width=True,
    )

    if predict:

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

            st.session_state.pop("last_result", None)

        else:

            input_data = pd.DataFrame([values])[RAW_FEATURES]

            try:

                risk_score = float(
                    model.predict_proba(input_data)[0, 1]
                )

                prediction = int(risk_score >= threshold)

            except Exception as exc:

                st.error(
                    "The model could not score these inputs."
                )

                st.caption(f"Technical detail: {type(exc).__name__}")
                st.stop()

            contributions = {}
            shap_error = None

            try:

                transformed = preprocess.transform(input_data)

                shap_row = explainer(transformed).values[0]

                for name, value in zip(
                    transformed_names,
                    shap_row,
                ):

                    key = (
                        "Type"
                        if name.startswith("Type_")
                        else name
                    )

                    label = FRIENDLY_NAMES.get(key, key)

                    contributions[label] = (
                        contributions.get(label, 0.0)
                        + float(value)
                    )

            except Exception as exc:

                shap_error = type(exc).__name__

            st.session_state["last_result"] = {
                "values": values,
                "risk_score": risk_score,
                "prediction": prediction,
                "warnings": warnings,
                "contributions": contributions,
                "shap_error": shap_error,
            }


    # =====================================================
    # PREDICTION RESULT
    # =====================================================

    result = st.session_state.get("last_result")

    if result:

        if result["warnings"]:

            st.warning(
                "Some inputs are outside the data the model was trained on, "
                "so this result is less reliable:\n\n- "
                + "\n- ".join(result["warnings"])
            )

        failure = result["prediction"] == 1

        left, middle, right = st.columns(
            [1.1, 2.2, 1.25],
            gap="medium",
        )

        with left:

            if failure:

                st.markdown(
                    """
                    <div class="result-failure" style="text-align:center">
                        <div style="font-size:3rem">🚨</div>
                        <b style="color:#ff6684">ALERT</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    """
                    <div class="result-normal" style="text-align:center">
                        <div style="font-size:3rem">🛡️</div>
                        <b style="color:#38e0b0">NORMAL</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with middle:

            if failure:

                st.markdown(
                    """
                    <div class="result-failure">

                        <div class="result-label">
                            PREDICTION RESULT
                        </div>

                        <div class="result-failure-title">
                            Machine Failure
                        </div>

                        <div style="color:#f6dce5">
                            ⚠️ The model flags a likely failure
                            for these conditions. Inspect the machine
                            and schedule maintenance.
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    """
                    <div class="result-normal">

                        <div class="result-label">
                            PREDICTION RESULT
                        </div>

                        <div class="result-normal-title">
                            No Failure Flagged
                        </div>

                        <div style="color:#d8f7ee">
                            ✓ The model does not flag a failure
                            for these conditions.
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with right:

            gauge_color = (
                "#ff4d70" if failure else "#22d6a2"
            )

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["risk_score"] * 100,
                    number={
                        "suffix": "%",
                        "font": {
                            "size": 30,
                            "color": "#f4f8ff",
                        },
                    },
                    title={
                        "text": "Risk Score",
                        "font": {
                            "size": 14,
                            "color": "#c6d9f2",
                        },
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "visible": False,
                        },
                        "bar": {
                            "color": gauge_color,
                            "thickness": .28,
                        },
                        "bgcolor": "rgba(0,0,0,0)",
                        "borderwidth": 0,
                        "steps": [
                            {
                                "range": [0, 100],
                                "color": "rgba(116,145,184,.16)",
                            }
                        ],
                    },
                )
            )

            gauge.update_layout(
                height=155,
                margin=dict(l=5, r=5, t=28, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#f4f8ff",
            )

            st.plotly_chart(
                gauge,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        st.caption(
            f"Decision threshold: {threshold:.2f}. "
            "This is a model risk score, not a calibrated probability "
            "or a guarantee of actual machine condition."
        )

        # Machine summary

        st.markdown(
            '<div class="section-heading">📊 Machine Parameters Summary</div>',
            unsafe_allow_html=True,
        )

        metric_cols = st.columns(3)

        summary_items = [
            ("Product Type", result["values"]["Type"]),
            (
                "Air Temperature",
                f'{result["values"]["Air_temperature"]:.1f} K',
            ),
            (
                "Process Temperature",
                f'{result["values"]["Process_temperature"]:.1f} K',
            ),
            (
                "Rotational Speed",
                f'{result["values"]["Rotational_speed"]} rpm',
            ),
            (
                "Torque",
                f'{result["values"]["Torque"]:.1f} Nm',
            ),
            (
                "Tool Wear",
                f'{result["values"]["Tool_wear"]} min',
            ),
        ]

        for i, (label, value) in enumerate(summary_items):

            with metric_cols[i % 3]:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        info_col1, info_col2 = st.columns(2)

        with info_col1:

            st.info(
                "💡 Model Insights: Visit the SHAP Explanation page "
                "to understand which measurements influenced this prediction."
            )

        with info_col2:

            st.info(
                "🛡️ Maintenance Note: Use this prediction to prioritise "
                "inspection. Confirm machine condition with physical checks."
            )

    else:

        st.info(
            "Choose a product type, enter the machine readings, "
            "and select Predict Machine Failure."
        )


# =========================================================
# ABOUT THE MODEL
# =========================================================

elif page == "About the Model":

    st.markdown(
        '<div class="section-heading">🧠 About the Model</div>',
        unsafe_allow_html=True,
    )

    metrics = metadata["test_metrics"]

    st.markdown(
        f"""
        <div class="metric-card">

            <h3>{metadata['selected_model']}</h3>

            <p>Version: {metadata['selected_version']}</p>

            <p>Dataset:
            <b>UCI AI4I 2020 Predictive Maintenance</b></p>

            <p class="small-note">
            This dataset is synthetic. The system is a
            decision-support prototype, not a safety guarantee.
            </p>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Test Set Performance")

    metric_cols = st.columns(4)

    metric_values = [
        ("Recall", metrics["Recall"], True),
        ("Precision", metrics["Precision"], True),
        ("F1", metrics["F1"], False),
        ("PR-AUC", metrics["PR_AUC"], False),
    ]

    for col, (label, value, percentage) in zip(
        metric_cols,
        metric_values,
    ):

        with col:

            display_value = (
                f"{value:.1%}"
                if percentage
                else f"{value:.3f}"
            )

            st.metric(label, display_value)

    st.info(
        "Recall measures the share of real failures caught. "
        "Precision measures the share of warnings that were real failures. "
        "The displayed score is not claimed to be a calibrated probability."
    )


# =========================================================
# DATA INSIGHTS
# =========================================================

elif page == "Data Insights":

    st.markdown(
        '<div class="section-heading">📈 Data & Training Ranges</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "These ranges come from the training metadata and help "
        "identify inputs outside the model's observed data."
    )

    rows = []

    for feature, limits in training_ranges.items():

        rows.append(
            {
                "Measurement": FRIENDLY_NAMES.get(feature, feature),
                "Minimum": round(float(limits[0]), 2),
                "Maximum": round(float(limits[1]), 2),
                "Unit": UNITS.get(feature, ""),
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Temperature Difference")

    st.metric(
        "Training Range (Process − Air)",
        f"{temp_diff_range[0]:.2f} – {temp_diff_range[1]:.2f} K",
    )

    st.caption(
        "Inputs outside these observed ranges may be less reliable "
        "because the model has less or no training evidence for them."
    )


# =========================================================
# SHAP EXPLANATION
# =========================================================

elif page == "SHAP Explanation":

    st.markdown(
        '<div class="section-heading">🔍 SHAP Explanation</div>',
        unsafe_allow_html=True,
    )

    result = st.session_state.get("last_result")

    if not result:

        st.info(
            "Run a prediction from the Home page first. "
            "The individual SHAP explanation will appear here."
        )

    elif result.get("shap_error"):

        st.error(
            "The SHAP explanation could not be computed "
            "for the last prediction."
        )

        st.caption(
            f"Technical detail: {result['shap_error']}"
        )

    elif not result.get("contributions"):

        st.info(
            "No SHAP contributions are available for this prediction."
        )

    else:

        st.write(
            "Each bar shows how a feature pushed the model score up "
            "(red) or down (green) relative to the explainer background."
        )

        explanation_df = pd.DataFrame(
            {
                "Feature": list(result["contributions"].keys()),
                "SHAP Impact": list(result["contributions"].values()),
            }
        )

        explanation_df["Absolute Impact"] = (
            explanation_df["SHAP Impact"].abs()
        )

        explanation_df = explanation_df.sort_values(
            "Absolute Impact",
            ascending=True,
        )

        fig = go.Figure(
            go.Bar(
                x=explanation_df["SHAP Impact"],
                y=explanation_df["Feature"],
                orientation="h",
                marker=dict(
                    color=[
                        "#ff5575" if value > 0 else "#20c997"
                        for value in explanation_df["SHAP Impact"]
                    ]
                ),
                text=[
                    f"{value:+.4f}"
                    for value in explanation_df["SHAP Impact"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "SHAP impact: %{x:.4f}<extra></extra>"
                ),
            )
        )

        fig.add_vline(
            x=0,
            line_width=1,
            line_color="#8da6c5",
        )

        fig.update_layout(
            title={
                "text": "Feature Contributions to Failure Risk",
                "x": .02,
            },
            xaxis_title="SHAP value (change in model score)",
            template="plotly_dark",
            height=470,
            margin=dict(l=20, r=80, t=70, b=50),
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displaylogo": False},
        )

        # Summary of feature impacts

        ranked = explanation_df.sort_values(
            "SHAP Impact",
            ascending=False,
        )

        up = ranked[
            ranked["SHAP Impact"] > 0.001
        ]["Feature"].head(2).tolist()

        down = ranked[
            ranked["SHAP Impact"] < -0.001
        ]["Feature"].tail(2).tolist()[::-1]

        summary = []

        if up:

            summary.append(
                "**Raised the score most:** "
                + ", ".join(up)
                + "."
            )

        if down:

            summary.append(
                "**Lowered the score most:** "
                + ", ".join(down)
                + "."
            )

        if summary:

            st.markdown(" ".join(summary))

        display_df = explanation_df.sort_values(
            "Absolute Impact",
            ascending=False,
        )[["Feature", "SHAP Impact"]].copy()

        display_df["Effect"] = np.select(
            [
                display_df["SHAP Impact"] > 0,
                display_df["SHAP Impact"] < 0,
            ],
            [
                "Increases model score",
                "Decreases model score",
            ],
            default="No impact",
        )

        display_df["SHAP Impact"] = display_df[
            "SHAP Impact"
        ].map(lambda value: f"{value:+.4f}")

        st.dataframe(
            display_df,
            hide_index=True,
            use_container_width=True,
        )

        st.info(
            "SHAP values explain how the model reached this score; "
            "they do not prove that a measurement causes a failure. "
            "Engineered features are calculated automatically by the pipeline."
        )
