import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

# --------------------- Page Config ---------------------
st.set_page_config(
    page_title="AI Digital Wellbeing Predictor",
    page_icon="🧠",
    layout="wide"
)

# --------------------- Custom CSS ---------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2C3E50;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        color: #7F8C8D;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton button {
        width: 100%;
        background: linear-gradient(45deg, #3498DB, #2ECC71);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem;
        border-radius: 10px;
        transition: all 0.3s;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🧠 AI Digital Wellbeing Predictor</h1>', unsafe_allow_html=True)

st.markdown('<p style="text-align:center; color:#95A5A6; font-size:1rem;">Developed by Hamza Malik</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyze your digital habits and improve your wellbeing</p>', unsafe_allow_html=True)
st.markdown("---")


# --------------------- Load Models & Assets ---------------------
@st.cache_resource
def load_assets():
    scaler = joblib.load("models/scaler.pkl")
    encoders = joblib.load("models/encoders.pkl")
    features = joblib.load("models/feature_names.pkl")
    model_screen = joblib.load("models/model_screen.pkl")
    model_mental = joblib.load("models/model_mental.pkl")
    model_productivity = joblib.load("models/model_productivity.pkl")
    model_risk = joblib.load("models/model_risk.pkl")
    kmeans = joblib.load("models/kmeans.pkl")
    return scaler, encoders, features, model_screen, model_mental, model_productivity, model_risk, kmeans

scaler, encoders, feature_names, model_screen, model_mental, model_productivity, model_risk, kmeans = load_assets()

# --------------------- Modern Gauge Function ---------------------
def gauge(score, title):
    if score >= 80:
        bar_color = "#2ECC71"
        text_color = "#27AE60"
    elif score >= 60:
        bar_color = "#3498DB"
        text_color = "#2980B9"
    elif score >= 40:
        bar_color = "#F39C12"
        text_color = "#D68910"
    else:
        bar_color = "#E74C3C"
        text_color = "#C0392B"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={'text': title, 'font': {'size': 20, 'color': text_color}},
        number={'font': {'size': 40, 'color': text_color}, 'suffix': '/100'},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#34495E"},
            'bar': {'color': bar_color, 'thickness': 0.8},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#BDC3C7",
            'steps': [
                {'range': [0, 40], 'color': '#FADBD8'},
                {'range': [40, 60], 'color': '#FDEBD0'},
                {'range': [60, 80], 'color': '#D5F4E6'},
                {'range': [80, 100], 'color': '#D4EFDF'}
            ]
        }
    ))
    fig.update_layout(height=280, margin=dict(t=50, b=10, l=20, r=20),
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return fig

# --------------------- Interpretation Table ---------------------
def show_interpretation_table():
    st.table(pd.DataFrame({
        "Score Range": ["80 – 100", "60 – 79", "40 – 59", "20 – 39", "< 20"],
        "Meaning": [
            "🟢 Excellent well-being",
            "🟡 Good but improvable",
            "🟠 Moderate risk",
            "🔴 High risk",
            "🚨 Critical condition"
        ]
    }))

# --------------------- Sidebar Inputs ---------------------
with st.sidebar:
    st.header("👤 User Information")
    with st.expander("Basic Info", expanded=True):
        age = st.number_input("Age", 10, 100, 25)
        gender = st.selectbox("Gender", encoders["gender"].classes_)
        region = st.selectbox("Region", encoders["region"].classes_)
        income_classes = list(encoders["income_level"].classes_) + ["None"]
        income = st.selectbox("Income Level", income_classes)
        education = st.selectbox("Education Level", encoders["education_level"].classes_)
        role = st.selectbox("Daily Role", encoders["daily_role"].classes_)
        device_type_classes = list(encoders["device_type"].classes_) + ["Other"]
        device_type = st.selectbox("Primary Device", device_type_classes)

    st.header("📱 Digital Usage")
    with st.expander("Digital Behavior", expanded=True):
        device_hours = st.slider("Device Hours / Day", 0.0, 24.0, 5.0)
        phone_unlocks = st.number_input("Phone Unlocks / Day", 0, 1000, 80)
        notifications = st.number_input("Notifications / Day", 0, 2000, 150)
        social_mins = st.number_input("Social Media Minutes", 0, 1440, 120)
        social_hours = social_mins / 60
        study_mins = st.number_input("Study / Work Minutes", 0, 1440, 240)

    st.header("🧠 Health & Lifestyle")
    with st.expander("Health Metrics", expanded=True):
        physical_days = st.slider("Physical Activity Days / Week", 0, 7, 3)
        sleep_hours = st.slider("Sleep Hours", 0.0, 12.0, 7.0)
        sleep_quality = st.slider("Sleep Quality (1–5)", 1, 5, 3)
        stress = st.slider("Stress Level (0–10)", 0, 10, 4)
        happiness = st.slider("Happiness Score (0–10)", 0, 10, 7)
        depression = st.slider("Depression Score (0–10)", 0, 10, 3)
        anxiety = st.slider("Anxiety Score (0–10)", 0, 10, 3)

# --------------------- Prepare Input ---------------------
# Compute PHQ9 and GAD7
PHQ9_total = min(depression * 2.7, 27)
GAD7_total = min(anxiety * 2.1, 21)

input_df = pd.DataFrame([{
    "age": age,
    "gender": gender,
    "region": region,
    "income_level": income,
    "education_level": education,
    "daily_role": role,
    "device_type": device_type,
    "device_hours_per_day": device_hours,
    "phone_unlocks": phone_unlocks,
    "notifications_per_day": notifications,
    "social_media_mins": social_hours,
    "study_mins": study_mins,
    "physical_activity_days": physical_days,
    "sleep_hours": sleep_hours,
    "sleep_quality": sleep_quality,
    "stress_level": stress,
    "happiness_score": happiness,
    "PHQ9_total": PHQ9_total,       # ✅ Added
    "GAD7_total": GAD7_total        # ✅ Added
}])

# Encode categorical features safely
for col in encoders:
    if col in input_df.columns:
        value = input_df[col][0]
        if value not in encoders[col].classes_:
            value = encoders[col].classes_[0]
        input_df[col] = encoders[col].transform([value])
        
input_df = input_df[feature_names]  # Now PHQ9_total and GAD7_total exist
input_scaled = scaler.transform(input_df)

# --------------------- Main Tabs ---------------------
st.title("🧩 AI Digital Wellbeing Predictor")
st.markdown("---")

tabs = st.tabs([
    "📊 EDA",
    "📱 Screen Health",
    "🧠 Mental Health",
    "💼 Productivity",
    "⚠️ Addiction Risk",
    "🏆 Overall Score",
    "👥 User Segment"
])

# --------------------- EDA Tab ---------------------
with tabs[0]:
    st.header("Exploratory Data Analysis (EDA)")
    st.markdown("Visualize dataset and trends")
    try:
        df = pd.read_csv("notebook/digital_wellbeing_dataset.csv")
        st.write("Sample Data:", df.head())
        st.subheader("Basic Statistics")
        st.dataframe(df.describe(), height=200)
        st.subheader("Missing Values")
        st.bar_chart(df.isnull().sum())
        st.subheader("Feature Distributions")
        cols = ["device_hours_per_day", "social_media_mins", "stress_level", "happiness_score"]
        for col in cols:
            fig = px.histogram(df, x=col, nbins=20, title=f"Distribution of {col}")
            st.plotly_chart(fig, use_container_width=True)
    except:
        st.warning("EDA dataset not found. Add 'digital_wellbeing_dataset.csv' to enable EDA tab.")

# --------------------- Prediction Helper ---------------------
def predict_and_display(model, title):
    score = model.predict(input_scaled)[0]
    st.plotly_chart(gauge(score, title))
    st.subheader("🧮 Interpretation of the Score")
    show_interpretation_table()
    return score

# --------------------- Prediction Tabs ---------------------
with tabs[1]:
    if st.button("Predict Screen Health"):
        predict_and_display(model_screen, "Screen Health Score")

with tabs[2]:
    if st.button("Predict Mental Health"):
        predict_and_display(model_mental, "Mental Health Score")

with tabs[3]:
    if st.button("Predict Productivity"):
        predict_and_display(model_productivity, "Productivity Score")

with tabs[4]:
    if st.button("Calculate Addiction Risk"):
        risk_score = model_risk.predict_proba(input_scaled)[0][1] * 100
        st.plotly_chart(gauge(risk_score, "Addiction Risk %"))
        st.subheader("🧮 Interpretation of the Score")
        show_interpretation_table()

with tabs[5]:
    if st.button("Generate Overall Wellbeing"):
        screen = model_screen.predict(input_scaled)[0]
        mental = model_mental.predict(input_scaled)[0]
        productivity = model_productivity.predict(input_scaled)[0]
        risk = model_risk.predict_proba(input_scaled)[0][1] * 100
        overall = mental*0.4 + screen*0.25 + productivity*0.2 + (100-risk)*0.15
        st.subheader("Overall Wellbeing Score")
        st.progress(overall/100)
        st.metric("Score", f"{overall:.2f} / 100", delta_color="normal")
        st.subheader("🧮 Interpretation of the Score")
        show_interpretation_table()
        st.subheader("📌 Recommendations")
        if screen < 50: st.info("• Reduce screen time and enable digital wellbeing limits")
        if mental < 60: st.warning("• Practice stress reduction and mindfulness routines")
        if productivity < 50: st.info("• Create structured focus sessions and sleep routine")
        if risk > 70: st.error("• Seek behavioral counseling or digital detox plan")

with tabs[6]:
    if st.button("Identify My Segment"):
        cluster = kmeans.predict(input_scaled)[0]
        segments = {0: "Balanced User", 1: "Heavy Digital User", 2: "Productivity-Oriented User"}
        st.success(f"Segment: {segments.get(cluster, 'Unknown')}")
        st.subheader("🧮 Interpretation of the Score")
        show_interpretation_table()

st.markdown("---")
st.markdown("### Developed by Hamza Malik")
