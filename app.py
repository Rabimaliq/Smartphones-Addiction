import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set up page configurations
st.set_page_config(page_title="Smartphone Addiction Predictor", page_icon="📱", layout="centered")
st.title("📱 SmartPhone Addiction Risk Predictor")
st.write("Enter your habits below to see if your screen usage patterns suggest an addiction risk.")

# 1. Load the saved model and columns safely
@st.cache_resource
def load_assets():
    with open('addiction_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        model_columns = pickle.load(f)
    return model, model_columns

try:
    model, model_columns = load_assets()
except FileNotFoundError:
    st.error("Error: 'addiction_model.pkl' or 'model_columns.pkl' not found. Please run your training script first.")
    st.stop()

# 2. Build User Interface Input Forms
st.header("User Information & Habits")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=25)
    gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
    daily_screen_time = st.slider("Daily Screen Time (Hours)", 0.0, 24.0, 4.5)
    social_media = st.slider("Social Media Usage (Hours)", 0.0, 24.0, 2.0)
    gaming = st.slider("Gaming Usage (Hours)", 0.0, 24.0, 1.0)
    work_study = st.slider("Work/Study Screen Time (Hours)", 0.0, 24.0, 3.0)

with col2:
    sleep = st.slider("Sleep Duration (Hours)", 0.0, 24.0, 7.0)
    notifications = st.number_input("Notifications per Day", min_value=0, value=50)
    app_opens = st.number_input("App Opens per Day", min_value=0, value=40)
    weekend_screen = st.slider("Weekend Screen Time (Hours)", 0.0, 24.0, 5.0)
    stress_level = st.selectbox("Stress Level", options=["Low", "Medium", "High"])
    academic_work_impact = st.selectbox("Academic / Work Impact", options=["Low", "Medium", "High"])
    addiction_level = st.selectbox("Self-Assessed Addiction Level", options=["Low", "Medium", "High"])

# 3. Process inputs when user clicks button
if st.button("Predict Addiction Risk", type="primary"):
    
    # Map ordinal variables to numbers exactly like training
    mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    
    # Store user inputs in a raw dictionary format
    input_data = {
        'age': age,
        'gender': gender,
        'daily_screen_time_hours': daily_screen_time,
        'social_media_hours': social_media,
        'gaming_hours': gaming,
        'work_study_hours': work_study,
        'sleep_hours': sleep,
        'notifications_per_day': notifications,
        'app_opens_per_day': app_opens,
        'weekend_screen_time': weekend_screen,
        'stress_level': mapping[stress_level],
        'academic_work_impact': mapping[academic_work_impact],
        'addiction_level': mapping[addiction_level]
    }
    
    # Convert input to DataFrame and apply One-Hot Encoding for Gender
    df_input = pd.DataFrame([input_data])
    df_encoded = pd.get_dummies(df_input, columns=['gender'], dtype=int)
    
    # Reindex columns to perfectly align with what the Random Forest expects
    # This automatically adds missing gender columns as 0s if they weren't selected
    df_final = df_encoded.reindex(columns=model_columns, fill_value=0)
    
    # Generate prediction and risk percentages
    prediction = model.predict(df_final)[0]
    probabilities = model.predict_proba(df_final)[0]
    
    # Display Results UI
    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ **High Risk of Screen Addiction** (Confidence: {probabilities[1]*100:.1f}%)")
    else:
        st.success(f"✅ **Low Risk of Screen Addiction** (Confidence: {probabilities[0]*100:.1f}%)")


# 5. Visual Footer Credit
st.markdown("---")  # Adds a clean horizontal divider line
st.markdown(
    """
    <div style="text-align: center; color: #7f8c8d; font-size: 14px; padding-top: 10px;">
        Created by: <strong>Rabimalik</strong>
    </div>
    """,
    unsafe_allow_html=True
)
