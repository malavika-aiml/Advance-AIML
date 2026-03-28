import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="Order Cancellation Predictor", layout="wide")

st.title("📦 Order Cancellation Prediction App")

# -----------------------------
# Load Model Safely
# -----------------------------
try:
    with open("order_cancellation_model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    st.error(f"❌ Model loading failed: {e}")
    st.stop()

# -----------------------------
# Load Dropdown Values Safely
# -----------------------------
try:
    with open("dropdown_values.pkl", "rb") as f:
        dropdown_values = pickle.load(f)
except Exception as e:
    st.error(f"❌ Dropdown file loading failed: {e}")
    st.stop()

# DEBUG (remove later)
st.write("Dropdown Keys:", dropdown_values.keys())

# -----------------------------
# Input Section
# -----------------------------
st.subheader("🧾 Enter Order Details")

col1, col2, col3 = st.columns(3)

with col1:
    ORDER_CHANNEL = st.selectbox(
        "Order Channel",
        sorted(dropdown_values.get("ORDER_CHANNEL", []))
    )

    ORDER_QUANTITY = st.number_input(
        "Order Quantity",
        min_value=1,
        value=10
    )

with col2:
    DELIVERY_SITE = st.selectbox(
        "Delivery Site",
        sorted(dropdown_values.get("DELIVERY_SITE", []))
    )

    ORDER_COST = st.number_input(
        "Order Cost",
        min_value=0.0,
        value=1000.0
    )

with col3:
    SUPPLIER_COUNTRY = st.selectbox(
        "Supplier Country",
        sorted(dropdown_values.get("SUPPLIER_COUNTRY", []))
    )

    Lead_time = st.number_input(
        "Lead Time (days)",
        min_value=0,
        value=5
    )

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Cancellation"):

    try:
        input_data = pd.DataFrame({
            'ORDER_CHANNEL': [ORDER_CHANNEL],
            'DELIVERY_SITE': [DELIVERY_SITE],
            'SUPPLIER_COUNTRY': [SUPPLIER_COUNTRY],
            'ORDER_QUANTITY': [ORDER_QUANTITY],
            'ORDER_COST': [ORDER_COST],
            'Lead_time': [Lead_time]
        })

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("📊 Prediction Result")

        if prediction == 1:
            st.error("⚠️ Order Likely to be Cancelled")
        else:
            st.success("✅ Order Likely to be Completed")

        st.write(f"📈 Cancellation Probability: **{round(probability * 100, 2)}%**")
        st.progress(float(probability))

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")