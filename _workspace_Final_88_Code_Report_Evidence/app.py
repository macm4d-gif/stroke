import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_stroke_model.pkl"
CONFIG_PATH = BASE_DIR / "app_config.json"

st.set_page_config(
    page_title="Stroke History Classification",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── App background ── */
.stApp {
    background: #070C18;
}

.block-container {
    padding-top: 0 !important;
    padding-bottom: 2rem;
    max-width: 1360px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0D1525 !important;
    border-right: 1px solid rgba(59,130,246,.15) !important;
}
section[data-testid="stSidebar"] * {
    color: #94A3B8 !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] strong,
section[data-testid="stSidebar"] .stSuccess {
    color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #3B82F6 !important;
    font-family: 'Space Grotesk', monospace !important;
    font-size: 1.6rem !important;
}
section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: .76rem !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.07) !important;
}
section[data-testid="stSidebar"] .stSuccess {
    background: rgba(59,130,246,.12) !important;
    border: 1px solid rgba(59,130,246,.25) !important;
    border-radius: 6px !important;
    color: #93C5FD !important;
}
section[data-testid="stSidebar"] .stCaption {
    color: #475569 !important;
    font-size: .74rem !important;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(108deg, #0F1F45 0%, #111D3A 45%, #0C2233 100%);
    border-bottom: 1px solid rgba(59,130,246,.18);
    padding: 2.4rem 2.8rem 2rem;
    margin: -1rem -1rem 2rem -1rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 320px; height: 320px;
    background: radial-gradient(circle, rgba(59,130,246,.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 20%;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(16,185,129,.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-tag {
    display: inline-block;
    background: rgba(59,130,246,.15);
    border: 1px solid rgba(59,130,246,.3);
    color: #93C5FD;
    font-size: .7rem;
    font-weight: 600;
    letter-spacing: .12em;
    text-transform: uppercase;
    padding: .25rem .75rem;
    border-radius: 4px;
    margin-bottom: 1rem;
}
.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    color: #F1F5F9;
    font-size: 2.25rem;
    font-weight: 700;
    margin: 0 0 .5rem 0;
    line-height: 1.2;
    letter-spacing: -.02em;
}
.hero h1 span { color: #60A5FA; }
.hero p {
    color: #64748B;
    font-size: .92rem;
    margin: 0;
    max-width: 520px;
    line-height: 1.6;
}

/* ── Section headings ── */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.0rem;
    font-weight: 700;
    color: #CBD5E1;
    margin: 0 0 .2rem 0;
    letter-spacing: -.01em;
}
.section-sub {
    color: #475569;
    font-size: .83rem;
    margin-bottom: 1rem;
    line-height: 1.5;
}

/* ── Info / content cards ── */
.info-card {
    background: #0D1525;
    border: 1px solid rgba(255,255,255,.07);
    border-radius: 8px;
    padding: 1.1rem 1.2rem;
}
.info-card h4 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: .88rem;
    font-weight: 600;
    margin: 0 0 .45rem 0;
    letter-spacing: .01em;
}
.info-card p {
    font-size: .84rem;
    line-height: 1.6;
    margin: 0;
}
.info-card hr {
    border: 0;
    border-top: 1px solid rgba(255,255,255,.06);
    margin: .85rem 0;
}

/* ── Result metric cards ── */
.metric-card {
    background: #0D1525;
    border: 1px solid rgba(255,255,255,.07);
    border-radius: 8px;
    padding: 1.1rem 1.2rem;
    min-height: 104px;
    position: relative;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #3B82F6, #10B981);
    border-radius: 8px 8px 0 0;
}
.metric-label {
    color: #475569;
    font-size: .72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .09em;
}
.metric-value {
    font-family: 'Space Grotesk', sans-serif;
    color: #E2E8F0;
    font-size: 1.7rem;
    font-weight: 700;
    margin-top: .3rem;
    letter-spacing: -.02em;
}
.metric-note {
    color: #475569;
    font-size: .74rem;
    margin-top: .2rem;
}

/* ── Form ── */
div[data-testid="stForm"] {
    background: #0D1525 !important;
    border: 1px solid rgba(255,255,255,.07) !important;
    padding: 1.4rem !important;
    border-radius: 8px !important;
}

/* Input elements */
div[data-baseweb="input"] input,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] textarea {
    background: #0A0F1E !important;
    border-color: rgba(255,255,255,.1) !important;
    color: #CBD5E1 !important;
    border-radius: 5px !important;
}
div[data-baseweb="input"] input:focus,
div[data-baseweb="select"] > div:focus-within {
    border-color: rgba(59,130,246,.5) !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,.1) !important;
}
label[data-testid="stWidgetLabel"] p {
    color: #64748B !important;
    font-size: .8rem !important;
    font-weight: 500 !important;
}

/* Submit button */
.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(100deg, #2563EB, #0EA5E9) !important;
    color: white !important;
    border: 0 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: .9rem !important;
    padding: .7rem 1.5rem !important;
    letter-spacing: .01em !important;
    transition: filter .15s ease !important;
}
.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    filter: brightness(1.1) !important;
    color: white !important;
    border: 0 !important;
}

/* ── Tabs ── */
div[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid rgba(255,255,255,.07) !important;
    gap: .25rem;
}
div[data-testid="stTabs"] button[role="tab"] {
    background: transparent !important;
    color: #475569 !important;
    font-weight: 600 !important;
    font-size: .84rem !important;
    border-radius: 6px 6px 0 0 !important;
    border: 0 !important;
    padding: .5rem .9rem !important;
    transition: color .15s, background .15s !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #60A5FA !important;
    background: rgba(59,130,246,.08) !important;
    border-bottom: 2px solid #3B82F6 !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
    color: #94A3B8 !important;
}

/* ── Alerts ── */
div[data-testid="stAlert"] {
    border-radius: 6px !important;
    border-left-width: 3px !important;
    font-size: .86rem !important;
    background: rgba(15,23,42,.6) !important;
}
div[data-testid="stAlert"][data-baseweb="notification"] {
    border-color: #3B82F6 !important;
}

/* ── Dividers ── */
hr {
    border-color: rgba(255,255,255,.07) !important;
}

/* ── Captions ── */
.stCaption, small {
    color: #475569 !important;
    font-size: .78rem !important;
}

/* ── Dataframe ── */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(255,255,255,.07) !important;
    border-radius: 6px !important;
    overflow: hidden !important;
}

/* ── General text colors ── */
p, li, span:not([class]) {
    color: #94A3B8;
}
h2, h3, h4 { color: #CBD5E1; }
strong { color: #CBD5E1; }

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- Load artifacts -----------------------------
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH.name}")
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing configuration file: {CONFIG_PATH.name}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    model = joblib.load(MODEL_PATH)
    return model, config

try:
    model, config = load_artifacts()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.code(str(exc))
    st.markdown(
        "Install the versions listed in `requirements.txt`, then restart the app. "
        "Scikit-learn model files should be loaded with the same scikit-learn version "
        "used when they were trained."
    )
    st.stop()

num_features = config["numerical_features"]
cat_features = config["categorical_features"]
threshold = float(config.get("selected_threshold", 0.5))
model_name = config.get("model_name", "Selected machine-learning model")

# ----------------------------- Header -----------------------------
st.markdown("""
<div class="hero">
  <div class="hero-tag">Clinical Analytics &nbsp;·&nbsp; Machine Learning &nbsp;·&nbsp; Explainable AI</div>
  <h1>Stroke History <span>Classification</span></h1>
  <p>An interactive interface for exploring a model's classification of recorded stroke history based on clinical and demographic variables.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## Stroke Analytics")
    st.caption("Patient-level classification workspace")
    st.markdown("---")
    st.markdown("**Selected model**")
    st.success(model_name)
    st.markdown("**Decision threshold**")
    st.metric("Classification threshold", f"{threshold:.2f}")
    st.markdown("---")
    st.markdown("**Workflow**")
    st.markdown("1. Enter clinical and demographic details")
    st.markdown("2. Run the classification")
    st.markdown("3. Review probability and explanation")
    st.markdown("---")
    st.caption("Research prototype only. Not a medical diagnostic tool.")

# ----------------------------- Input form -----------------------------
left, right = st.columns([1.25, .75], gap="large")

with left:
    st.markdown('<div class="section-title">Patient information</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Enter the available clinical and demographic variables.</div>', unsafe_allow_html=True)

    with st.form("patient_input_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=45.0, step=1.0)
            gender = st.selectbox("Gender", config["categorical_options"]["gender"])
            ever_married = st.selectbox("Ever married", config["categorical_options"]["ever_married"])
            work_type = st.selectbox("Work type", config["categorical_options"]["work_type"])
            residence = st.selectbox("Residence type", config["categorical_options"]["Residence_type"])
        with c2:
            hypertension_label = st.selectbox("Hypertension", ["No", "Yes"])
            heart_disease_label = st.selectbox("Heart disease", ["No", "Yes"])
            glucose = st.number_input("Average glucose level", min_value=0.0, max_value=1000.0, value=100.0, step=1.0)
            bmi = st.number_input("BMI", min_value=5.0, max_value=100.0, value=27.0, step=0.1)
            smoking = st.selectbox("Smoking status", config["categorical_options"]["smoking_status"])

        submitted = st.form_submit_button("Classify recorded stroke history", use_container_width=True)

with right:
    st.markdown('<div class="section-title">About this tool</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-card">
      <h4 style="color:#60A5FA">What the model does</h4>
      <p style="color:#64748B">The selected machine-learning pipeline analyses the supplied clinical and demographic information and returns a classification score for recorded stroke history.</p>
      <hr>
      <h4 style="color:#34D399">What it does not do</h4>
      <p style="color:#64748B">It does not diagnose a person, estimate a clinically validated future stroke risk, or replace assessment by a qualified healthcare professional.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="info-card">
      <div style="font-weight:700;color:#CBD5E1;margin-bottom:.5rem;font-size:.88rem">Input variables</div>
      <div style="color:#64748B;font-size:.84rem;line-height:1.6">Age, gender, hypertension, heart disease, marital status, work type, residence, average glucose, BMI and smoking status.</div>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------- Prediction -----------------------------
if submitted:

    patient = pd.DataFrame([{
        "age": float(age),
        "hypertension": 1 if hypertension_label == "Yes" else 0,
        "heart_disease": 1 if heart_disease_label == "Yes" else 0,
        "avg_glucose_level": float(glucose),
        "bmi": float(bmi),
        "gender": str(gender),
        "ever_married": str(ever_married),
        "work_type": str(work_type),
        "Residence_type": str(residence),
        "smoking_status": str(smoking),
    }])

    # ----------------------------- Feature Validation -----------------------------
    try:
        expected_features = num_features + cat_features

        missing_features = [
            feature for feature in expected_features
            if feature not in patient.columns
        ]

        if missing_features:
            st.error(f"Missing required features: {missing_features}")
            st.stop()

        patient = patient[expected_features].copy()

        # Validate numerical values
        for feature in num_features:
            patient[feature] = pd.to_numeric(
                patient[feature], errors="raise"
            )

        # Validate categorical values against training configuration
        for feature in cat_features:
            allowed_values = config["categorical_options"][feature]

            if patient[feature].iloc[0] not in allowed_values:
                st.error(
                    f"Invalid value for {feature}: "
                    f"{patient[feature].iloc[0]}"
                )
                st.stop()

    except Exception as exc:
        st.error("Input validation failed.")
        st.code(str(exc))
        st.stop()

    # ----------------------------- Model Prediction -----------------------------
    try:

        # Obtain probabilities directly from the saved pipeline
        probabilities = model.predict_proba(patient)[0]

        # Retrieve the actual class labels from the trained model
        class_labels = list(model.classes_)

        if 0 not in class_labels or 1 not in class_labels:
            st.error(
                f"The loaded model does not contain expected classes 0 and 1. "
                f"Found: {class_labels}"
            )
            st.stop()

        # Find the correct probability index for Class 1
        class_0_index = class_labels.index(0)
        class_1_index = class_labels.index(1)

        probability_0 = float(probabilities[class_0_index])
        probability_1 = float(probabilities[class_1_index])

        # Apply the threshold saved during model development
        predicted_class = int(probability_1 >= threshold)

    except Exception as exc:
        st.error(
            "Prediction failed. Check the saved model and "
            "feature definitions."
        )
        st.code(str(exc))
        st.stop()

    # ----------------------------- Debug Information -----------------------------
    with st.expander("Model Debug Information", expanded=False):

        st.write("Selected model:", model_name)
        st.write("Model classes:", class_labels)

        st.write(
            "Probability of Class 0:",
            f"{probability_0:.6f}"
        )

        st.write(
            "Probability of Class 1:",
            f"{probability_1:.6f}"
        )

        st.write(
            "Selected threshold:",
            f"{threshold:.6f}"
        )

        st.write(
            "Prediction:",
            predicted_class
        )

        st.write("Input features sent to model:")
        st.dataframe(patient, use_container_width=True)

        st.write(
            "Probability sum:",
            round(probability_0 + probability_1, 6)
        )

    # ----------------------------- Results Header -----------------------------
    st.markdown("---")

    st.markdown(
        '<div class="section-title">Classification result</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-sub">'
        'The result below is generated by the selected model '
        'and configured classification threshold.'
        '</div>',
        unsafe_allow_html=True
    )

    # ----------------------------- Metric Cards -----------------------------
    r1, r2, r3 = st.columns(3)

    with r1:

        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Model probability score</div>
          <div class="metric-value">{probability_1:.1%}</div>
          <div class="metric-note">Probability for Class 1</div>
        </div>
        """, unsafe_allow_html=True)

    with r2:

        label = (
            "Class 1 — recorded stroke"
            if predicted_class == 1
            else "Class 0 — no recorded stroke"
        )

        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Classification</div>
          <div class="metric-value"
               style="font-size:1.1rem;margin-top:.5rem">
               {label}
          </div>
          <div class="metric-note">
               Using threshold {threshold:.2f}
          </div>
        </div>
        """, unsafe_allow_html=True)

    with r3:

        threshold_status = (
            "Above"
            if probability_1 >= threshold
            else "Below"
        )

        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">Threshold comparison</div>
          <div class="metric-value">{threshold_status}</div>
          <div class="metric-note">
              Score {probability_1:.3f} vs threshold {threshold:.2f}
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ----------------------------- Classification Message -----------------------------
    if predicted_class == 1:

        st.warning(
            "The model classifies this input as Class 1 "
            "(recorded stroke history). This is a model output, "
            "not a clinical diagnosis."
        )

    else:

        st.info(
            "The model classifies this input as Class 0 "
            "(no recorded stroke history). This does not "
            "rule out stroke or other medical concerns."
        )

    # ----------------------------- Probability Gauge -----------------------------
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_1 * 100,

            number={
                "suffix": "%",
                "font": {
                    "size": 34,
                    "color": "#E2E8F0",
                    "family": "Space Grotesk"
                }
            },

            title={
                "text": "Model probability score",
                "font": {
                    "size": 14,
                    "color": "#64748B"
                }
            },

            gauge={
                "axis": {
                    "range": [0, 100],
                    "ticksuffix": "%",
                    "tickcolor": "#334155",
                    "tickfont": {"color": "#475569"}
                },

                "bar": {"color": "#3B82F6"},

                "bgcolor": "rgba(13,21,37,0)",
                "borderwidth": 0,

                "steps": [
                    {
                        "range": [0, threshold * 100],
                        "color": "rgba(59,130,246,.08)"
                    },
                    {
                        "range": [threshold * 100, 100],
                        "color": "rgba(16,185,129,.08)"
                    }
                ],

                "threshold": {
                    "line": {
                        "color": "#10B981",
                        "width": 3
                    },
                    "thickness": .75,
                    "value": threshold * 100
                }
            }
        )
    )

    gauge.update_layout(
        height=280,
        margin=dict(l=30, r=30, t=60, b=10),
        paper_bgcolor="rgba(13,21,37,0)",
        font={"color": "#94A3B8"}
    )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    # ----------------------------- Explainability -----------------------------
    st.markdown("---")

    st.markdown(
        '<div class="section-title">Understand the model output</div>',
        unsafe_allow_html=True
    )

    tab_local, tab_global, tab_details = st.tabs([
        "Patient-level SHAP explanation",
        "Model feature importance",
        "Entered patient details"
    ])

    # ----------------------------- Local SHAP -----------------------------
    with tab_local:

        st.markdown(
            "**Which transformed features influenced "
            "this individual model output?**"
        )

        try:

            import shap
            import matplotlib.pyplot as plt

            fitted_preprocessor = model.named_steps["preprocessor"]
            fitted_classifier = model.named_steps["classifier"]

            transformed_patient = fitted_preprocessor.transform(patient)

            feature_names = (
                fitted_preprocessor.get_feature_names_out()
            )

            explainer = shap.TreeExplainer(
                fitted_classifier
            )

            shap_raw = explainer.shap_values(
                transformed_patient
            )

            if isinstance(shap_raw, list):

                values = np.asarray(shap_raw[1])[0]

            else:

                values_arr = np.asarray(shap_raw)

                if values_arr.ndim == 3:

                    values = values_arr[0, :, class_1_index]

                elif values_arr.ndim == 2:

                    values = values_arr[0]

                else:

                    raise ValueError(
                        f"Unexpected SHAP output shape: "
                        f"{values_arr.shape}"
                    )

            expected_value = explainer.expected_value

            if isinstance(
                expected_value,
                (list, tuple, np.ndarray)
            ):

                expected_value = np.asarray(
                    expected_value
                ).reshape(-1)

                base_value = float(
                    expected_value[
                        class_1_index
                        if len(expected_value) > class_1_index
                        else 0
                    ]
                )

            else:

                base_value = float(expected_value)

            explanation = shap.Explanation(
                values=values,
                base_values=base_value,
                data=np.asarray(
                    transformed_patient
                )[0],
                feature_names=list(feature_names)
            )

            fig, ax = plt.subplots(
                figsize=(10, 5.5)
            )

            plt.sca(ax)

            shap.plots.waterfall(
                explanation,
                max_display=12,
                show=False
            )

            st.pyplot(
                fig,
                clear_figure=True,
                use_container_width=True
            )

            plt.close(fig)

            st.caption(
                "SHAP values explain how the fitted model's "
                "features contribute to this individual prediction. "
                "They do not establish causation or clinical importance."
            )

        except Exception as exc:

            st.warning(
                "A patient-level SHAP plot could not be "
                "generated in this environment."
            )

            st.caption(
                f"Technical detail: {exc}"
            )

            st.info(
                "The classification result remains available. "
                "Check the installed SHAP and scikit-learn "
                "versions if you need the explanation plot."
            )

    # ----------------------------- Global Feature Importance -----------------------------
    with tab_global:

        st.markdown(
            "**Random Forest feature importance**"
        )

        try:

            fitted_preprocessor = model.named_steps["preprocessor"]
            fitted_classifier = model.named_steps["classifier"]

            names = (
                fitted_preprocessor.get_feature_names_out()
            )

            importances = (
                fitted_classifier.feature_importances_
            )

            importance_df = pd.DataFrame({
                "Feature": names,
                "Importance": importances
            }).sort_values(
                "Importance",
                ascending=True
            ).tail(15)

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=[
                    "#1E3A5F",
                    "#3B82F6",
                    "#10B981"
                ],
                title="Top model feature importances"
            )

            fig.update_layout(
                height=520,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,21,37,.6)",
                coloraxis_showscale=False,
                xaxis_title=(
                    "Random Forest impurity-based importance"
                ),
                yaxis_title="",
                font={
                    "color": "#94A3B8",
                    "family": "Inter"
                },
                title_font={
                    "color": "#CBD5E1",
                    "size": 14
                },
                xaxis={
                    "gridcolor": "rgba(255,255,255,.05)",
                    "color": "#64748B"
                },
                yaxis={
                    "gridcolor": "rgba(255,255,255,.03)",
                    "color": "#64748B"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "This is the Random Forest model's built-in "
                "feature importance, not global SHAP importance. "
                "It describes model usage and should not be "
                "interpreted as causal influence."
            )

        except Exception as exc:

            st.warning(
                f"Feature importance could not be displayed: {exc}"
            )

    # ----------------------------- Patient Details -----------------------------
    with tab_details:

        display_patient = patient.copy()

        display_patient["hypertension"] = (
            display_patient["hypertension"]
            .map({0: "No", 1: "Yes"})
        )

        display_patient["heart_disease"] = (
            display_patient["heart_disease"]
            .map({0: "No", 1: "Yes"})
        )

        # Cast to string so the transposed frame has a single dtype and
        # serialises cleanly to Arrow (mixed numeric/object columns otherwise
        # trigger a conversion warning).
        display_patient = display_patient.astype(str)

        st.dataframe(
            display_patient.T.rename(
                columns={0: "Entered value"}
            ),
            use_container_width=True
        )

    # ----------------------------- Interpretation Note -----------------------------
    st.markdown("---")

    st.markdown("""
    <div class="info-card">
      <div style="font-weight:700;color:#CBD5E1;
                  font-size:.88rem;margin-bottom:.4rem">
        Important interpretation note
      </div>
      <p style="color:#64748B;font-size:.84rem;
                margin:0;line-height:1.6">
      The dataset target represents recorded stroke history (0/1).
      The displayed score is a machine-learning model output for
      that historical classification task. It is not a validated
      estimate of future stroke risk, a diagnosis, or a substitute
      for medical advice.
      </p>
    </div>
    """, unsafe_allow_html=True)

else:

    st.markdown("---")

    st.markdown("""
    <div class="info-card">
      <div style="font-weight:700;color:#CBD5E1;
                  font-size:.92rem">
        Ready when you are
      </div>
      <div style="color:#64748B;margin-top:.35rem;
                  font-size:.86rem;line-height:1.6">
      Complete the patient information form and select
      <strong style="color:#93C5FD">
      Classify recorded stroke history
      </strong>
      to view the model output and explanation.
      </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------------- Footer -----------------------------
st.markdown(
    "<br><div style='text-align:center;color:#334155;"
    "font-size:.74rem;letter-spacing:.04em'>"
    "Stroke History Classification &nbsp;·&nbsp;"
    "Academic research prototype"
    "</div>",
    unsafe_allow_html=True
)

