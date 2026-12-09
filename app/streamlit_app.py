import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📡", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/churn_model.joblib")
    feature_cols = joblib.load("models/feature_columns.joblib")
    return model, feature_cols

st.title("📡 Telecom Customer Churn Predictor")
st.write("Enter customer details below to predict churn probability and risk level.")

try:
    model, feature_cols = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found in `models/`. Please run `notebooks/05_model_optimization.ipynb` first.")
    st.stop()

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly_charges), step=10.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

    with col2:
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    # Build a single-row DataFrame aligned with training feature_columns
    row = pd.DataFrame(0, index=[0], columns=feature_cols, dtype=float)

    # Numerical features (approximate standardized values if scaler wasn't saved separately)
    avg_monthly = total_charges / (tenure + 1)
    total_services = sum(1 for s in [tech_support, online_security] if s == "Yes")

    for col, val in [
        ("tenure", tenure),
        ("MonthlyCharges", monthly_charges),
        ("TotalCharges", total_charges),
        ("AvgMonthlySpend", avg_monthly),
        ("TotalServices", total_services),
        ("SeniorCitizen", 1 if senior_citizen == "Yes" else 0),
    ]:
        if col in row.columns:
            row[col] = val

    # One-hot encoded categorical flags
    one_hot_flags = [
        f"Contract_{contract}",
        f"InternetService_{internet_service}",
        f"PaymentMethod_{payment_method}",
        f"TechSupport_{tech_support}",
        f"OnlineSecurity_{online_security}",
        f"PaperlessBilling_{paperless_billing}",
    ]
    for flag in one_hot_flags:
        if flag in row.columns:
            row[flag] = 1

    prob = float(model.predict_proba(row)[0][1])

    st.subheader("Prediction Result")
    if prob >= 0.70:
        risk = "🔴 High Risk"
    elif prob >= 0.40:
        risk = "🟡 Medium Risk"
    else:
        risk = "🟢 Low Risk"

    st.metric("Churn Probability", f"{prob * 100:.1f}%", delta=risk)
    st.progress(min(max(prob, 0.0), 1.0))
