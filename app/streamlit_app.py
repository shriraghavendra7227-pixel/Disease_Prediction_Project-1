"""
=====================================================================
  Disease Prediction — Streamlit Web Application
  app/streamlit_app.py
  Run: streamlit run app/streamlit_app.py
=====================================================================
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
APP_DIR   = os.path.dirname(os.path.abspath(__file__))
BASE_DIR  = os.path.dirname(APP_DIR)
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
IMAGE_DIR  = os.path.join(BASE_DIR, "images")

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Hero header */
.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    border: 1px solid rgba(255,255,255,0.08);
}
.hero h1 { color: #ffffff; font-size: 2.4rem; font-weight: 700; margin: 0; }
.hero p  { color: rgba(255,255,255,0.7); font-size: 1.05rem; margin: 0.5rem 0 0 0; }
.hero .accent { color: #e94560; }

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    border: 1px solid rgba(255,255,255,0.06);
    text-align: center;
    margin: 0.3rem 0;
}
.metric-card .label {
    color: rgba(255,255,255,0.5);
    font-size: 0.82rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.metric-card .value {
    color: #ffffff;
    font-size: 2rem;
    font-weight: 700;
    margin: 0.2rem 0;
}
.metric-card .sub { color: rgba(255,255,255,0.4); font-size: 0.78rem; }

/* Prediction box */
.pred-positive {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 2px solid #f87171;
    border-radius: 16px;
    padding: 1.8rem;
    text-align: center;
    color: white;
}
.pred-negative {
    background: linear-gradient(135deg, #14532d, #166534);
    border: 2px solid #4ade80;
    border-radius: 16px;
    padding: 1.8rem;
    text-align: center;
    color: white;
}
.pred-positive h2, .pred-negative h2 { margin: 0; font-size: 1.8rem; }
.pred-positive p,  .pred-negative p  { margin: 0.4rem 0 0 0; opacity: 0.85; }

/* Section headers */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 1.2rem 0 0.6rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid rgba(255,255,255,0.07);
}

/* Info box */
.info-box {
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.3);
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    font-size: 0.88rem;
    color: #bae6fd;
    margin: 0.8rem 0;
}

/* Stmetric override */
[data-testid="metric-container"] {
    background: #1e293b;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    border: 1px solid rgba(255,255,255,0.06);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
section[data-testid="stSidebar"] .css-1lcbmhc { padding: 1.5rem 1rem; }

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #e94560, #c62a47);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.75rem 2.5rem;
    font-size: 1rem;
    font-weight: 600;
    width: 100%;
    cursor: pointer;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    box-shadow: 0 4px 15px rgba(233,69,96,0.35);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(233,69,96,0.5);
}
</style>
""", unsafe_allow_html=True)


# ─── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained model bundle from disk."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


payload = load_model()

# ─── Hero header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🫀 Heart Disease <span class="accent">Predictor</span></h1>
  <p>AI-powered cardiovascular risk assessment using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ─── Model not found warning ──────────────────────────────────────────────────
if payload is None:
    st.error(
        "**Model not found!** Please run the training pipeline first:\n\n"
        "```bash\npython main.py\n```",
        icon="⚠️"
    )
    st.stop()

model         = payload["model"]
scaler        = payload["scaler"]
feature_names = payload["feature_names"]
model_name    = type(model).__name__

# ─── Sidebar — Patient inputs ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👤 Patient Information")
    st.markdown('<div class="info-box">Fill in the patient\'s clinical parameters to get a risk prediction.</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">Demographics</div>', unsafe_allow_html=True)
    age = st.slider("Age (years)", 20, 80, 55, 1)
    sex = st.radio("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male",
                   horizontal=True)

    st.markdown('<div class="section-title">Cardiac Symptoms</div>', unsafe_allow_html=True)
    cp = st.selectbox("Chest Pain Type",
                      options=[0, 1, 2, 3],
                      format_func=lambda x: {
                          0: "Typical Angina",
                          1: "Atypical Angina",
                          2: "Non-anginal Pain",
                          3: "Asymptomatic"
                      }[x])
    exang = st.radio("Exercise-Induced Angina", [0, 1],
                     format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)

    st.markdown('<div class="section-title">Vitals & Lab Results</div>', unsafe_allow_html=True)
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 90, 200, 130, 1)
    chol     = st.slider("Serum Cholesterol (mg/dL)",      100, 600, 240, 1)
    thalach  = st.slider("Max Heart Rate Achieved (bpm)",   60, 220, 150, 1)
    fbs      = st.radio("Fasting Blood Sugar > 120 mg/dL", [0, 1],
                        format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)

    st.markdown('<div class="section-title">ECG & Stress Test</div>', unsafe_allow_html=True)
    restecg = st.selectbox("Resting ECG Results",
                           options=[0, 1, 2],
                           format_func=lambda x: {
                               0: "Normal",
                               1: "ST-T Wave Abnormality",
                               2: "Left Ventricular Hypertrophy"
                           }[x])
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 7.0, 1.0, 0.1)
    slope   = st.selectbox("Slope of Peak ST Segment",
                           options=[0, 1, 2],
                           format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x])

    st.markdown('<div class="section-title">Angiography</div>', unsafe_allow_html=True)
    ca   = st.selectbox("Major Vessels Coloured by Fluoroscopy", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia Type",
                        options=[3, 6, 7],
                        format_func=lambda x: {3: "Normal (3)", 6: "Fixed Defect (6)",
                                               7: "Reversible Defect (7)"}[x])

    predict_button = st.button("🔍 Predict Risk", use_container_width=True)

# ─── Main content ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.markdown("### 📊 Prediction Result")

    if predict_button:
        # Build sample aligned to feature_names
        raw_input = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope,
            "ca": float(ca), "thal": float(thal),
        }
        row = {f: 0 for f in feature_names}
        for k, v in raw_input.items():
            if k in row:
                row[k] = v
        X_input  = pd.DataFrame([row])[feature_names]
        X_scaled = scaler.transform(X_input)

        prediction  = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]

        prob_disease    = probability[1]
        prob_no_disease = probability[0]

        if prediction == 1:
            st.markdown(f"""
            <div class="pred-positive">
              <h2>🔴 High Risk Detected</h2>
              <p>This patient shows signs of heart disease.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-negative">
              <h2>🟢 Low Risk — No Disease</h2>
              <p>No significant indicators of heart disease detected.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("#### Probability Breakdown")
        c1, c2 = st.columns(2)
        c1.metric("🔴 Disease Probability",   f"{prob_disease*100:.1f}%")
        c2.metric("🟢 Healthy Probability",   f"{prob_no_disease*100:.1f}%")

        # Probability gauge (matplotlib)
        fig, ax = plt.subplots(figsize=(6, 0.8))
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")
        ax.barh(0, 1, color="#1e293b", height=0.55, linewidth=0)
        ax.barh(0, prob_disease, color="#e94560", height=0.55, linewidth=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, 0.5)
        ax.axis("off")
        ax.text(0, -0.45, "0%",  color="gray", fontsize=9, ha="left",  va="top")
        ax.text(1, -0.45, "100%",color="gray", fontsize=9, ha="right", va="top")
        ax.text(prob_disease / 2, 0, f"{prob_disease*100:.1f}%",
                color="white", fontsize=11, ha="center", va="center", fontweight="bold")
        st.pyplot(fig, use_container_width=True)

        # Risk level
        if prob_disease < 0.3:
            risk_label, risk_color = "🟢 LOW RISK", "#4ade80"
        elif prob_disease < 0.6:
            risk_label, risk_color = "🟡 MODERATE RISK", "#facc15"
        else:
            risk_label, risk_color = "🔴 HIGH RISK", "#f87171"

        st.markdown(
            f"<h4 style='text-align:center; color:{risk_color};'>{risk_label}</h4>",
            unsafe_allow_html=True
        )

        st.markdown('<div class="info-box">⚠️ <strong>Disclaimer:</strong> '
                    'This tool is for educational/research purposes only and does not constitute '
                    'medical advice. Always consult a qualified healthcare professional.</div>',
                    unsafe_allow_html=True)
    else:
        st.info("👈 Fill in the patient details in the sidebar and click **Predict Risk**.", icon="💡")

with col_right:
    st.markdown("### 📋 Patient Summary")
    summary_data = {
        "Parameter"     : ["Age", "Sex", "Chest Pain", "Resting BP",
                           "Cholesterol", "Fasting BS", "Max Heart Rate",
                           "Exercise Angina", "ST Depression"],
        "Value"         : [
            f"{age} yrs",
            "Male" if sex == 1 else "Female",
            {0:"Typical Angina",1:"Atypical Angina",2:"Non-anginal",3:"Asymptomatic"}[cp],
            f"{trestbps} mmHg",
            f"{chol} mg/dL",
            "Yes" if fbs == 1 else "No",
            f"{thalach} bpm",
            "Yes" if exang == 1 else "No",
            f"{oldpeak}",
        ]
    }
    st.dataframe(pd.DataFrame(summary_data), hide_index=True, use_container_width=True)

    st.markdown(f"### 🤖 Model Info")
    st.markdown(f"""
    <div class="metric-card">
      <div class="label">Active Model</div>
      <div class="value" style="font-size:1.2rem;">{model_name}</div>
      <div class="sub">Trained on UCI Heart Disease Dataset</div>
    </div>
    """, unsafe_allow_html=True)

# ─── Sample plots if available ────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📈 Model Training Visualisations")

plot_files = {
    "Correlation Heatmap"   : "correlation_heatmap.png",
    "ROC Curves"            : "roc_curves.png",
    "Model Comparison"      : "model_comparison.png",
    "Feature Importances"   : "feature_importance.png",
    "Class Distribution"    : "class_distribution.png",
}

available = {label: os.path.join(IMAGE_DIR, fname)
             for label, fname in plot_files.items()
             if os.path.exists(os.path.join(IMAGE_DIR, fname))}

if available:
    tabs = st.tabs(list(available.keys()))
    for tab, (label, path) in zip(tabs, available.items()):
        with tab:
            st.image(path, use_column_width=True)
else:
    st.info("Run `python main.py` to generate training plots, then refresh this page.", icon="📊")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr style="border: none; border-top: 1px solid rgba(255,255,255,0.07); margin: 2rem 0 1rem 0;">
<p style="text-align:center; color: rgba(255,255,255,0.25); font-size:0.8rem;">
  Disease Prediction from Medical Data &nbsp;|&nbsp; UCI Heart Disease Dataset &nbsp;|&nbsp;
  Built with Streamlit & scikit-learn
</p>
""", unsafe_allow_html=True)
