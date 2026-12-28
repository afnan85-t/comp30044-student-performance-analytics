import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📊",
    layout="centered",
)

scaler = joblib.load("scaler.joblib")
model = joblib.load("best_model.joblib")

st.title("Student Performance Index Predictor")
st.caption("COMP 30044.1 — Mining and Predictive Analytics (Student Performance Dataset)")

with st.form("prediction_form"):
    hours = st.slider("Hours Studied", min_value=1.0, max_value=9.0, value=5.0, step=0.5)
    prev_score = st.slider("Previous Scores", min_value=40.0, max_value=100.0, value=70.0, step=1.0)
    extra = st.selectbox("Extracurricular Activities", options=["No", "Yes"])
    sleep = st.slider("Sleep Hours", min_value=4.0, max_value=9.0, value=7.0, step=0.5)
    papers = st.slider("Sample Question Papers Practiced", min_value=0, max_value=10, value=5, step=1)
    submitted = st.form_submit_button("Predict Performance Index")

if submitted:
    extra_encoded = 1 if extra == "Yes" else 0
    features = np.array([[hours, prev_score, extra_encoded, sleep, papers]])
    features_scaled = scaler.transform(features)
    prediction = float(model.predict(features_scaled)[0])
    prediction = max(0.0, min(100.0, prediction))

    st.metric(label="Predicted Performance Index", value=f"{prediction:.2f}")
    st.info(
        "Note: Predictions are generated from a synthetic 10,000-row dataset and "
        "should be validated on real institutional data before advising students."
    )
