
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

import features  # Required to load the saved pipeline
from features import RAW_FEATURES


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Machine Failure Prediction",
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
    "Wear_x_Torque": "Wear × Torque",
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
# CUSTOM DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background:
        radial-gradient(circle at 80% 0%, rgba(20,105,190,.20), transparent 28%),
        linear-gradient(135deg, #050d1c, #08172e 55%, #071126);
        color: #f4f8ff;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c2343, #08172e);
        border-right: 1px solid rgba(69,166,255,.25);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, p, label {
        color: #f4f8ff;
    }

    .hero {
        padding: 30px;
        margin-bottom: 25px;
        border-radius: 22px;
        border: 1px solid rgba(52,177,255,.38);
        background: linear-gradient(105deg, #082348, #10294c, #12365b);
        box-shadow: 0 12px 35px rgba(0,0,0,.22);
    }

    .hero-kicker {
        color: #45d2ff;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .hero-title {
        font-size: clamp(1.8rem, 3vw, 2.6rem);
        font-weight: 800;
        margin: 10px 0;
        color: white;
    }

    .hero-sub {
        color: #c2d8f4;
        font-size: 1rem;
        margin-bottom: 0;
    }

    .section-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #f5f9ff;
        margin-bottom: 8px;
    }

    .metric-card {
        background: linear-gradient(145deg, #183151, #0e1f39);
        border: 1px solid rgba(77,156,237,.30);
        border-radius: 15px;
        padding: 16px;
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

    .result-failure {
        background: linear-gradient(110deg, #461027, #23122b);
        border: 1px solid #ff456b;
        border-radius: 18px;
        padding: 22px;
        min-height: 150px;
    }

    .result-normal {
        background: linear-gradient(110deg, #08413c, #0d2b36);
        border: 1px solid #21d6a0;
        border-radius: 18px;
        padding: 22px;
        min-height: 150px;
    }

    .result-title-red {
        color: #ff6684;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 8px 0;
    }

    .result-title-green {
        color: #37e2b0;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 8px 0;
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
        min-height: 3.2rem;
        border: 0;
        border-radius: 13px;
        color: white;
        font-weight: 800;
        font-size: 1rem;
        background: linear-gradient(95deg, #0798f5, #245cf5, #8a35ed);
        box-shadow: 0 8px 24px rgba(18,116,246,.28);
    }

    div.stButton > button[kind="primary"]:hover {
        color: white;
        border: 1px solid #60c9ff;
    }

    hr {
        border-color: rgba(110,160,220,.22);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    background = np.load(BACKGROUND_PATH)

    with open(METADATA_PATH, encoding="utf-8") as file:
        metadata = json.load(file)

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


# Check the saved model schema

trained_schema = list(model.feature_names_in_)

if trained_schema != RAW_FEATURES or trained_schema != metadata["features"]:
    st.error("Feature schema mismatch between the app and trained model.")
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

    st.html(
        """
        <div style="text-align:center; padding:15px 0;">
            <div style="font-size:3.5rem;">🏭</div>
            <h2 style="color:white; margin-bottom:0;">Machine Failure</h2>
            <h3 style="color:#28c7ff; margin-top:5px;">Prediction System</h3>
            <p style="color:#a9bfdc;">Predict • Prevent • Maintain</p>
        </div>
        <hr style="border-color:#294768;">
        """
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

    st.html(
        """
        <div style="
            background:#1b3658;
            border:1px solid #3974a8;
            border-radius:15px;
            padding:15px;
            margin-top:20px;
        ">
            <b style="color:white;">🚀 About This Project</b>
            <p style="font-size:.85rem;color:#c6d9f2;">
                An explainable machine-learning system that estimates
                machine failure risk using operating measurements.
            </p>
        </div>
        """
    )


# =========================================================
# HEADER
# =========================================================

st.html(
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
    """
)


# =========================================================
# VALIDATION
# =========================================================

def validate(values):

    errors = []
    warnings = []

    missing = [
        FRIENDLY_NAMES[k]
        for k, value in values.items()
        if value is None or value == ""
    ]

    if missing:
        errors.append("Please fill in: " + ", ".join(missing) + ".")
        return errors, warnings

    if values["Type"] not in categories:
        errors.append("Please select a valid product type.")

    for col in UNITS:
        if not isinstance(values[col], (int, float, np.number)):
            errors.append(f"{FRIENDLY_NAMES[col]} must be a number.")

    if errors:
        return errors, warnings

    temp_diff = (
        values["Process_temperature"] - values["Air_temperature"]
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
        '<div class="section-title">⚙️ Machine Information</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Enter the current sensor readings to predict machine failure risk."
    )

    col1, col2, col3 = st.columns(3)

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

    st.divider()

    predict = st.button(
        "🚀  Predict Machine Failure",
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
                st.error("The model could not score these inputs.")
                st.caption(f"Technical detail: {type(exc).__name__}")
                st.stop()

            contributions = {}
            shap_error = None

            try:
                transformed = preprocess.transform(input_data)
                shap_row = explainer(transformed).values[0]

                for name, value in zip(transformed_names, shap_row):

                    key = "Type" if name.startswith("Type_") else name
                    label = FRIENDLY_NAMES.get(key, key)

                    contributions[label] = (
                        contributions.get(label, 0.0) + float(value)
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

    # Display the last prediction

    result = st.session_state.get("last_result")

    if result:

        if result["warnings"]:
            st.warning(
                "Some inputs are outside the data the model was trained on. "
                "This result may be less reliable:\n\n- "
                + "\n- ".join(result["warnings"])
            )

        st.markdown(
            '<div class="section-title">📊 Prediction Result</div>',
            unsafe_allow_html=True,
        )

        failure = result["prediction"] == 1

        result_col, score_col = st.columns([2, 1])

        with result_col:

            if failure:
                st.html(
                    """
                    <div class="result-failure">
                        <div style="font-size:2.5rem;">🚨</div>
                        <div class="result-title-red">
                            Machine Failure Warning
                        </div>
                        <p style="color:#f6dce5;">
                            The model flags a likely failure for these
                            operating conditions. Inspect the machine
                            and schedule maintenance.
                        </p>
                    </div>
                    """
                )

            else:
                st.html(
                    """
                    <div class="result-normal">
                        <div style="font-size:2.5rem;">🛡️</div>
                        <div class="result-title-green">
                            No Failure Predicted
                        </div>
                        <p style="color:#d8f7ee;">
                            The model does not flag a failure
                            for these operating conditions.
                        </p>
                    </div>
                    """
                )

        with score_col:

            score_color = "#ff5275" if failure else "#22d6a2"

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["risk_score"] * 100,
                    number={
                        "suffix": "%",
                        "font": {"size": 30, "color": "#f4f8ff"},
                    },
                    title={
                        "text": "Failure Risk Score",
                        "font": {"size": 14, "color": "#c6d9f2"},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "visible": False,
                        },
                        "bar": {
                            "color": score_color,
                            "thickness": 0.3,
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
                height=180,
                margin=dict(l=5, r=5, t=30, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(
                gauge,
                use_container_width=True,
                config={"displayModeBar": False},
            )

        st.caption(
            f"Decision threshold: {threshold:.2f}. "
            "The risk score is not a calibrated probability or a guarantee "
            "of the actual machine condition."
        )

        st.divider()

        st.markdown(
            '<div class="section-title">📋 Machine Parameters Summary</div>',
            unsafe_allow_html=True,
        )

        summary_items = [
            ("Product Type", result["values"]["Type"]),
            ("Air Temperature", f'{result["values"]["Air_temperature"]:.1f} K'),
            (
                "Process Temperature",
                f'{result["values"]["Process_temperature"]:.1f} K',
            ),
            (
                "Rotational Speed",
                f'{result["values"]["Rotational_speed"]} rpm',
            ),
            ("Torque", f'{result["values"]["Torque"]:.1f} Nm'),
            ("Tool Wear", f'{result["values"]["Tool_wear"]} min'),
        ]

        metric_cols = st.columns(3)

        for index, (label, value) in enumerate(summary_items):
            with metric_cols[index % 3]:
                st.html(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">{label}</div>
                        <div class="metric-value">{value}</div>
                    </div>
                    """
                )

        st.info(
            "💡 Visit the SHAP Explanation page to understand "
            "which measurements influenced this prediction."
        )

    else:
        st.info(
            "Select the machine type, enter the sensor readings, "
            "and click Predict Machine Failure."
        )


# =========================================================
# ABOUT THE MODEL
# =========================================================

elif page == "About the Model":

    st.markdown(
        '<div class="section-title">🧠 About the Model</div>',
        unsafe_allow_html=True,
    )

    metrics = metadata["test_metrics"]

    st.markdown(
        f"""
        **Selected Model:** {metadata['selected_model']}

        **Model Version:** {metadata['selected_version']}

        **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset
        """
    )

    st.divider()

    st.subheader("Test Set Performance")

    metric_cols = st.columns(4)

    values = [
        ("Recall", metrics["Recall"], True),
        ("Precision", metrics["Precision"], True),
        ("F1 Score", metrics["F1"], False),
        ("PR-AUC", metrics["PR_AUC"], False),
    ]

    for col, (label, value, percentage) in zip(metric_cols, values):
        with col:
            display = f"{value:.1%}" if percentage else f"{value:.3f}"
            st.metric(label, display)

    st.info(
        "Recall measures the share of actual failures detected. "
        "Precision measures the share of warnings that were actual failures. "
        "The dataset is synthetic, so this model should support inspections, "
        "not replace expert maintenance decisions."
    )


# =========================================================
# DATA INSIGHTS
# =========================================================

elif page == "Data Insights":

    st.markdown(
        '<div class="section-title">📈 Training Data Insights</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "The following ranges were recorded in the training data. "
        "They help identify inputs that may be unfamiliar to the model."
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

    st.subheader("Temperature Difference")

    st.metric(
        "Observed Training Range",
        f"{temp_diff_range[0]:.2f} – {temp_diff_range[1]:.2f} K",
    )

    st.caption(
        "Temperature difference is calculated automatically as "
        "Process Temperature minus Air Temperature."
    )



# =========================================================
# SHAP EXPLANATION
# =========================================================

elif page == "SHAP Explanation":

    # SHAP page styling
    st.markdown(
        """
        <style>
        .shap-hero {
            background: linear-gradient(120deg, #102e50, #10213c);
            border: 1px solid rgba(65, 180, 255, .35);
            border-radius: 20px;
            padding: 25px;
            margin-bottom: 22px;
        }

        .shap-kicker {
            color: #43caff;
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 2px;
        }

        .shap-heading {
            color: #ffffff;
            font-size: 27px;
            font-weight: 800;
            margin: 8px 0;
        }

        .shap-description {
            color: #bdd2ed;
            font-size: 14px;
            margin-bottom: 0;
        }

        .shap-card {
            background: linear-gradient(145deg, #142e4d, #0c1d35);
            border: 1px solid rgba(74, 157, 225, .3);
            border-radius: 16px;
            padding: 20px;
            margin: 12px 0;
        }

        .shap-card-title {
            color: #48caff;
            font-size: 17px;
            font-weight: 800;
            margin-bottom: 12px;
        }

        .shap-note {
            background: #102a47;
            border-left: 4px solid #27a9f5;
            border-radius: 10px;
            padding: 15px;
            color: #d7e9ff;
            margin-top: 18px;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid #28527c;
            border-radius: 13px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.html(
        """
        <div class="shap-hero">
            <div class="shap-kicker">
                EXPLAINABLE ARTIFICIAL INTELLIGENCE
            </div>
            <div class="shap-heading">
                🔍 Understanding the Prediction
            </div>
            <p class="shap-description">
                Discover which machine measurements influenced
                the predicted failure risk and how they affected the model score.
            </p>
        </div>
        """
    )

    result = st.session_state.get("last_result")

    if not result:

        st.info(
            "Run a prediction from the Home page first. "
            "Your SHAP explanation will appear here."
        )

    elif result.get("shap_error"):

        st.error("The SHAP explanation could not be computed.")
        st.caption(f"Technical detail: {result['shap_error']}")

    elif not result.get("contributions"):

        st.info("No SHAP contributions are available.")

    else:

        st.html(
            """
            <div class="shap-card">
                <div class="shap-card-title">
                    📊 Feature Contribution Analysis
                </div>
                <p style="color:#c2d8f2; margin:0;">
                    Positive values increase the model's failure risk score.
                    Negative values decrease it.
                </p>
            </div>
            """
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

        # SHAP bar chart
        fig = go.Figure(
            go.Bar(
                x=explanation_df["SHAP Impact"],
                y=explanation_df["Feature"],
                orientation="h",
                marker=dict(
                    color=[
                        "#ff5575" if value > 0 else "#20c997"
                        for value in explanation_df["SHAP Impact"]
                    ],
                    line=dict(
                        color="rgba(255,255,255,.18)",
                        width=1,
                    ),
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
            line_width=1.5,
            line_color="#9bb9dc",
        )

        fig.update_layout(
            title={
                "text": "Feature Contributions to Failure Risk",
                "font": {
                    "color": "#48caff",
                    "size": 20,
                },
                "x": 0.02,
            },
            xaxis_title="SHAP Impact (change in model score)",
            xaxis=dict(
                color="#dce8fa",
                gridcolor="rgba(100,160,220,.15)",
                zerolinecolor="#8da6c5",
            ),
            yaxis=dict(
                color="#f4f8ff",
                gridcolor="rgba(100,160,220,.10)",
            ),
            template="plotly_dark",
            height=470,
            margin=dict(l=20, r=90, t=75, b=55),
            showlegend=False,
            plot_bgcolor="#0b1930",
            paper_bgcolor="#102846",
            font=dict(
                family="Inter, sans-serif",
                color="#eaf4ff",
            ),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displayModeBar": False,
                "displaylogo": False,
            },
        )

        # Plain-language interpretation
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

        st.html(
            """
            <div class="shap-card">
                <div class="shap-card-title">
                    💡 Prediction Insights
                </div>
            """
        )

        if up:
            st.markdown(
                "**🔴 Measurements increasing the model score:** "
                + ", ".join(up)
            )

        if down:
            st.markdown(
                "**🟢 Measurements decreasing the model score:** "
                + ", ".join(down)
            )

        if not up and not down:
            st.write("No individual feature has a strong contribution.")

        st.html("</div>")

        # Feature impact table
        st.html(
            """
            <div class="shap-card">
                <div class="shap-card-title">
                    📋 Feature Impact Details
                </div>
                <p style="color:#bdd2ed;">
                    Detailed contribution of each machine measurement.
                </p>
            </div>
            """
        )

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
                "Increases failure risk",
                "Decreases failure risk",
            ],
            default="No impact",
        )

        display_df["SHAP Impact"] = display_df[
            "SHAP Impact"
        ].map(lambda value: f"{value:+.4f}")

        # Styled table
        styled_df = (
            display_df.style
            .map(
                lambda value: (
                    "color: #ff6684; font-weight: bold;"
                    if value == "Increases failure risk"
                    else "color: #37e2b0; font-weight: bold;"
                    if value == "Decreases failure risk"
                    else "color: #48caff; font-weight: bold;"
                ),
                subset=["Effect"],
            )
            .set_properties(
                **{
                    "background-color": "#102846",
                    "color": "#eaf4ff",
                    "border-color": "#28527c",
                    "padding": "12px",
                    "text-align": "left",
                }
            )
            .set_table_styles(
                [
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#173b60"),
                            ("color", "#48caff"),
                            ("font-weight", "bold"),
                            ("border-color", "#28527c"),
                            ("padding", "13px"),
                        ],
                    },
                    {
                        "selector": "td",
                        "props": [
                            ("border-color", "#28527c"),
                        ],
                    },
                ]
            )
        )

        st.dataframe(
            styled_df,
            use_container_width=True,
            hide_index=True,
        )

        st.html(
            """
            <div class="shap-note">
                <b>Important:</b> SHAP explains how the model reached
                its score. It does not prove that a measurement causes
                a machine failure. Engineered features are calculated
                automatically by the prediction pipeline.
            </div>
            """
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Machine Failure Prediction System | Explainable AI | "
    "UCI AI4I 2020 Predictive Maintenance Dataset"
)
