import streamlit as st
import numpy as np
import os
import pickle
import joblib

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

# -------------------- ROBUST MODEL LOADER --------------------
@st.cache_resource
def load_model():
    base_path = os.path.dirname(__file__)

    model_path = os.path.join(base_path, "model.pkl")
    scaler_path = os.path.join(base_path, "scaler.pkl")

    # ---- FILE EXIST CHECK ----
    if not os.path.exists(model_path):
        st.error(f"❌ Model file not found at:\n{model_path}")
        st.stop()

    if not os.path.exists(scaler_path):
        st.error(f"❌ Scaler file not found at:\n{scaler_path}")
        st.stop()

    # ---- LOAD MODEL SAFELY ----
    def safe_load(path):
        try:
            return joblib.load(path)
        except:
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                st.error(f"❌ Failed to load file: {path}\n\nReason: {e}")
                st.stop()

    model = safe_load(model_path)
    scaler = safe_load(scaler_path)

    return model, scaler


model, scaler = load_model()

# -------------------- CUSTOM UI --------------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #141e30, #243b55);
}

.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: white;
}

.subtitle {
    text-align: center;
    color: #cfcfcf;
    margin-bottom: 25px;
}

.card {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 16px;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
    color: white;
}
</style>
""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown('<div class="title">📊 Student Performance Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Clean Inputs • Smart Prediction • Beautiful UI</div>', unsafe_allow_html=True)

# -------------------- SIDEBAR INPUT --------------------
st.sidebar.header("📥 Student Inputs")

hours_studied = st.sidebar.slider("Hours Studied per Day", 0.0, 24.0, 5.0)
previous_score = st.sidebar.slider("Previous Exam Score (%)", 0, 100, 70)
sleep_hours = st.sidebar.slider("Sleep Hours per Day", 0.0, 12.0, 7.0)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 80)

extracurricular = st.sidebar.selectbox("Extracurricular Participation", ["No", "Yes"])
internet_access = st.sidebar.selectbox("Internet Access", ["No", "Yes"])

extracurricular = 1 if extracurricular == "Yes" else 0
internet_access = 1 if internet_access == "Yes" else 0

# -------------------- SUMMARY CARDS --------------------
st.markdown("### 📋 Student Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Study Hours", f"{hours_studied} hrs")
col2.metric("Previous Score", f"{previous_score}%")
col3.metric("Attendance", f"{attendance}%")

# -------------------- PREDICTION --------------------
st.markdown("### 🎯 Prediction")

if st.button("🚀 Predict Performance"):

    try:
        input_data = np.array([[
            hours_studied,
            previous_score,
            sleep_hours,
            attendance,
            extracurricular,
            internet_access
        ]])

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)

        score = round(prediction[0], 2)

        st.markdown('<div class="card">', unsafe_allow_html=True)

        st.subheader(f"📈 Predicted Score: {score}")
        st.progress(int(score))

        if score >= 75:
            st.success("🔥 Excellent performance expected")
        elif score >= 50:
            st.warning("⚡ Moderate performance — improvement possible")
        else:
            st.error("⚠️ Low performance — needs attention")

        st.markdown('</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")

# -------------------- FOOTER --------------------
st.markdown("---")
st.caption("✨ Built with Streamlit • Robust Model Loading • Premium UI")