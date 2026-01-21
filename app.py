import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib


# -----------------------------
# Model functions (same as training)
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_proba(X_np, w, b):
    return sigmoid(X_np @ w + b)


# -----------------------------
# Load artifacts
# -----------------------------
@st.cache_resource
def load_artifacts():
    artifacts = np.load("model_artifacts.npz")
    w = artifacts["w"].astype(np.float64)
    b = float(artifacts["b"])
    threshold = float(artifacts["threshold"])

    with open("columns.json", "r") as f:
        feature_columns = json.load(f)

    scaler = joblib.load("scaler.joblib")
    return w, b, threshold, feature_columns, scaler


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Telco Churn Predictor", layout="centered")
st.title("Telco Customer Churn Predictor")
st.write(
    "Введи параметри клієнта — сервіс порахує **ймовірність churn** (відтоку) "
    "та дасть рішення за оптимальним порогом."
)

w, b, threshold, feature_columns, scaler = load_artifacts()

with st.form("input_form"):
    st.subheader("Customer profile")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("SeniorCitizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    with col2:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        monthly = st.number_input("MonthlyCharges", min_value=0.0, max_value=500.0, value=70.0, step=0.1)
        total = monthly * tenure
        st.caption(f"TotalCharges auto-calculated: {total:.2f}")

    st.subheader("Services & billing")

    col3, col4 = st.columns(2)

    with col3:
        phone = st.selectbox("PhoneService", ["Yes", "No"])
        multiple = st.selectbox("MultipleLines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("InternetService", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("OnlineSecurity", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("OnlineBackup", ["Yes", "No", "No internet service"])

    with col4:
        device_protection = st.selectbox("DeviceProtection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("TechSupport", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("StreamingTV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("StreamingMovies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    paperless = st.selectbox("PaperlessBilling", ["Yes", "No"])
    payment = st.selectbox(
        "PaymentMethod",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    submitted = st.form_submit_button("Predict")


# -----------------------------
# Prediction pipeline
# -----------------------------
if submitted:
    # 1) create single-row raw input in the ORIGINAL schema
    raw = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total),
    }])

    # 2) one-hot encode like training (IMPORTANT: same strategy)
    enc = pd.get_dummies(raw, drop_first=True)

    # 3) align columns to training feature space
    X_input = enc.reindex(columns=feature_columns, fill_value=0)

    # 4) scale numeric features exactly like training
    num_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    # If any numeric column got lost (shouldn't), guard:
    present_num = [c for c in num_features if c in X_input.columns]
    X_input[present_num] = scaler.transform(X_input[present_num])

    # 5) predict
    X_np = X_input.astype(np.float64).to_numpy()
    proba = float(predict_proba(X_np, w, b)[0])

    churn_pred = int(proba >= threshold)

    st.divider()
    st.subheader("Result")

    st.metric("Churn probability", f"{proba:.3f}")
    st.write(f"Threshold used: **{threshold:.2f}**")

    if churn_pred == 1:
        st.error("Prediction: **Churn (Yes)** — високий ризик відтоку.")
        st.write("Рекомендація: запропонувати знижку/бонус або перевести на довший контракт.")
    else:
        st.success("Prediction: **No Churn (No)** — низький ризик відтоку.")
        st.write("Рекомендація: стандартна підтримка, можна пропонувати upsell/додаткові сервіси.")

    # Optional: show feature vector (debug)
    with st.expander("Show model input vector (debug)"):
        st.dataframe(X_input)