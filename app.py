import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="AI House Valuator", page_icon="🏠", layout="centered")

# --- CUSTOM STYLING ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007BFF;
        color: white;
        font-weight: bold;
    }
    .result-box {
        padding: 20px;
        background-color: #ffffff;
        border-radius: 10px;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    with open('house_model.pkl', 'rb') as file:
        return pickle.load(file)

model = load_model()

# --- APP HEADER ---
st.title("🏠 Smart House Price Predictor")
st.write("Get an accurate market valuation for your property using Artificial Intelligence.")
st.divider()

# --- INPUT SECTION ---
st.subheader("📍 Property Details")
col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Total Area (sq ft)", min_value=500, max_value=10000, value=1500, step=50)
    bedrooms = st.slider("Number of Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Number of Bathrooms", 1, 4, 2)

with col2:
    stories = st.selectbox("Number of Stories", [1, 2, 3, 4])
    parking = st.selectbox("Parking Spaces", [0, 1, 2, 3])
    mainroad = st.radio("Mainroad Access", ["Yes", "No"])

# Pre-processing input
mainroad_val = 1 if mainroad == "Yes" else 0

# --- PREDICTION LOGIC ---
if st.button("Calculate Market Value"):
    # Create input array
    input_data = np.array([[area, bedrooms, bathrooms, stories, mainroad_val, parking]])
    
    # Note: If you used a Scaler in your training, you must load it here and transform input_data
    # For simplicity, assuming direct prediction or pre-scaled inputs
    prediction = model.predict(input_data)
    
    # --- DISPLAY RESULT ---
    st.balloons()
    st.markdown("---")
    st.markdown(f"""
        <div class="result-box">
            <h3>Estimated Property Value</h3>
            <h1 style="color: #28a745;">${prediction[0]:,.2f}</h1>
            <p>Based on current market trends and AI analysis.</p>
        </div>
    """, unsafe_allow_html=True)

# --- FOOTER ---
st.sidebar.info("This tool uses a Linear Regression model to estimate prices based on your inputs.")
st.sidebar.markdown("Created with ❤️ by [Varshitha]")