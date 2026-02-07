import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("credit_risk_model.pkl")

# Title
st.title("💳 Credit Risk Prediction App")

st.write("Enter customer details:")

# Inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)

credit_amount = st.number_input(
    "Credit Amount",
    min_value=100,
    value=1000
)

duration = st.number_input(
    "Loan Duration (months)",
    min_value=1,
    value=12
)

employment = st.selectbox(
    "Employment Status",
    ("Unemployed", "1-4 years", "4-7 years", "7+ years")
)

# Employment encoding
emp_map = {
    "Unemployed": 0,
    "1-4 years": 1,
    "4-7 years": 2,
    "7+ years": 3
}

employment_val = emp_map[employment]

# Prediction button
if st.button("Predict Risk"):

    input_data = np.array([
        [age, credit_amount, duration, employment_val]
    ])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ Low Credit Risk — Loan Approved")
    else:
        st.error("❌ High Credit Risk — Loan Rejected")
