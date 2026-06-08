import streamlit as st
import numpy as np
import joblib

# 1. Load the trained AI model we saved earlier
@st.cache_resource
def load_my_model():
    return joblib.load('fraud_detector_model.pkl')

model = load_my_model()

# 2. Configure the Web Page Layout
st.set_page_config(page_title="Bank Shield AI", layout="centered")
st.title("🛡️ Bank Shield: AI Fraud Detection Portal")
st.write("Enter the transaction details below to evaluate the real-time fraud risk score.")

st.divider()

# 3. Form inputs for the transaction data
col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=50.0, step=10.0)
    purchase_hour = st.slider("Time of Day (Hour)", min_value=0, max_value=23, value=12)

with col2:
    dist_from_home = st.number_input("Distance from Home (km)", min_value=0.0, value=5.0, step=5.0)
    is_international = st.selectbox("International Transaction?", options=["No", "Yes"])

# Convert "Yes"/"No" back to 1/0 for the AI model
intl_mapping = {"No": 0, "Yes": 1}
intl_val = intl_mapping[is_international]

st.divider()

# 4. Predict Button and Risk Scoring Logic
if st.button("Analyze Transaction Risk", type="primary"):
    # Format inputs into the array format the AI model expects
    # [amount, dist_from_home, purchase_hour, is_international]
    input_data = np.array([[amount, dist_from_home, purchase_hour, intl_val]])
    
    # Run predictions
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)
    fraud_probability = probabilities[0][1] * 100
    
    # Display Results
    if prediction[0] == 1 or fraud_probability > 50.0:
        st.error(f"🚨 **CRITICAL ALERT: Potential Fraud Detected!**")
        st.metric(label="Fraud Probability Score", value=f"{fraud_probability:.2f}%", delta="HIGH RISK", delta_color="inverse")
        st.write("We recommend placing a temporary hold on this account immediately.")
    else:
        st.success(f"✅ **Transaction Approved**")
        st.metric(label="Fraud Probability Score", value=f"{fraud_probability:.2f}%", delta="SAFE", delta_color="normal")
        st.write("The behavioral characteristics fall within standard secure thresholds.")