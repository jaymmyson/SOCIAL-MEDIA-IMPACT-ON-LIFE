
import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Social Media Impact Predictor",
    page_icon="🧠",
    layout="wide"
)

# Safely load the model and columns
@st.cache_resource
def load_artifacts():
    model = joblib.load('social_media_impact_model.pkl')
    model_columns = joblib.load('model_columns.pkl')
    return model, model_columns

try:
    model, model_columns = load_artifacts()
except Exception as e:
    st.error(f"Could not load the predictive model: {e}")
    st.stop()

st.title("🧠 Student Wellbeing: Social Media Impact Predictor")
st.write("Predict whether social media has a Beneficial, Neutral, or Negative impact on a student's life.")

st.write("### Input Student Profiles & Habits")

col_p1, col_p2 = st.columns(2)

with col_p1:
    age = st.slider("Age", 13, 30, 20)
    gender = st.selectbox("Gender", ["Female", "Male", "Non-Binary", "Prefer not to say"])
    academic_level = st.selectbox("Academic Level", ["High School", "Undergraduate", "Postgraduate"])
    daily_hours = st.slider("Daily Usage (Hours)", 0.0, 24.0, 4.5, step=0.5)
    weekend_hours = st.slider("Extra Weekend Hours", 0.0, 12.0, 2.0, step=0.5)

with col_p2:
    late_night = st.selectbox("Frequent Late Night Usage?", ["Yes", "No"])
    primary_platform = st.selectbox("Primary Platform", ["Instagram", "TikTok", "YouTube", "Snapchat", "Reddit", "LinkedIn", "X (Twitter)"])
    social_comparison = st.selectbox("Social Comparison", ["Never", "Rarely", "Sometimes", "Frequently"])
    sleep_duration = st.slider("Sleep Duration (Hours)", 3.0, 12.0, 7.0, step=0.5)
    sleep_quality = st.slider("Sleep Quality (1-10)", 1, 10, 6)
    gpa = st.slider("Academic GPA", 0.0, 4.0, 3.2, step=0.1)
    perceived_stress = st.slider("Perceived Stress Score (1-10)", 1, 10, 5)
    mental_health = st.slider("Mental Health Index (1-10)", 1, 10, 7)

predict_btn = st.button("Predict Impact Classification")

if predict_btn:
    input_dict = {
        'Age': age,
        'Daily_Usage_Hours': daily_hours,
        'Weekend_Extra_Hours': weekend_hours,
        'Sleep_Duration_Hours': sleep_duration,
        'Sleep_Quality_Score': sleep_quality,
        'Late_Night_Usage': 1 if late_night == "Yes" else 0,
        'Perceived_Stress_Score': perceived_stress,
        'Mental_Health_Index': mental_health,
        'Academic_Performance_GPA': gpa,
        'Gender_Male': 1 if gender == "Male" else 0,
        'Gender_Non-Binary': 1 if gender == "Non-Binary" else 0,
        'Gender_Prefer not to say': 1 if gender == "Prefer not to say" else 0,
        'Academic_Level_Postgraduate': 1 if academic_level == "Postgraduate" else 0,
        'Academic_Level_Undergraduate': 1 if academic_level == "Undergraduate" else 0,
        'Primary_Platform_LinkedIn': 1 if primary_platform == "LinkedIn" else 0,
        'Primary_Platform_Reddit': 1 if primary_platform == "Reddit" else 0,
        'Primary_Platform_Snapchat': 1 if primary_platform == "Snapchat" else 0,
        'Primary_Platform_TikTok': 1 if primary_platform == "TikTok" else 0,
        'Primary_Platform_X (Twitter)': 1 if primary_platform == "X (Twitter)" else 0,
        'Primary_Platform_YouTube': 1 if primary_platform == "YouTube" else 0,
        'Social_Comparison_Frequency_Frequently': 1 if social_comparison == "Frequently" else 0,
        'Social_Comparison_Frequency_Never': 1 if social_comparison == "Never" else 0,
        'Social_Comparison_Frequency_Rarely': 1 if social_comparison == "Rarely" else 0,
        'Social_Comparison_Frequency_Sometimes': 1 if social_comparison == "Sometimes" else 0
    }

    input_df = pd.DataFrame([input_dict])
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_df)[0]

    st.write("### Prediction Result")
    if prediction == 'Beneficial':
        st.success("✨ BENEFICIAL IMPACT")
        st.info("The model forecasts a healthy and positive interaction with social media.")
    elif prediction == 'Neutral':
        st.warning("⚖️ NEUTRAL IMPACT")
        st.info("No significant positive or negative impacts on overall lifestyle.")
    else:
        st.error("⚠️ NEGATIVE IMPACT")
        st.info("Risk of academic decline or stress detected. Consider reduced usage habits.")

    try:
        probs = model.predict_proba(input_df)[0]
        classes = model.classes_
        st.write("### Confidence Analysis")
        for cls, val in zip(classes, probs):
            st.progress(float(val), text=f"{cls}: {val*100:.1f}%")
    except Exception:
        pass
