
import os
import pickle
import pandas as pd
import streamlit as st

# 1. PAGE CONFIG

st.set_page_config(
    page_title="Diamond Price Prediction",
    page_icon="💎",
    layout="wide"
)

st.title("💎 Diamond Price Prediction")
st.write("Predict diamond prices using Machine Learning.")

# 2. LOAD SAVED MODEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_diamond_model.pkl")


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        model_data = pickle.load(file)

    return model_data


if not os.path.exists(MODEL_PATH):
    st.error("Model file not found: best_diamond_model.pkl")
    st.info("Please train the model using train_model.py and upload the generated PKL file.")
    st.stop()

try:
    model_data = load_model()
    model = model_data["Model"]
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

st.success(f"Model Loaded Successfully: {model_data['Model_Name']}")

# 3. MODEL PERFORMANCE

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("RMSE", f"{model_data['RMSE']:,.2f}")
col2.metric("MAE", f"{model_data['MAE']:,.2f}")
col3.metric("R2 Score", f"{model_data['R2_Score']:.4f}")

st.divider()

# 4. USER INPUTS

st.subheader("Enter Diamond Details")

col1, col2 = st.columns(2)

with col1:
    carat = st.number_input(
        "Carat",
        min_value=0.2,
        max_value=5.0,
        value=1.0,
        step=0.1
    )

    depth = st.number_input(
        "Depth",
        min_value=40.0,
        max_value=80.0,
        value=61.5,
        step=0.1
    )

    table = st.number_input(
        "Table",
        min_value=40.0,
        max_value=100.0,
        value=57.0,
        step=0.1
    )

with col2:
    x = st.number_input(
        "Length (x)",
        min_value=0.0,
        max_value=15.0,
        value=5.5,
        step=0.1
    )

    y = st.number_input(
        "Width (y)",
        min_value=0.0,
        max_value=15.0,
        value=5.5,
        step=0.1
    )

    z = st.number_input(
        "Depth (z)",
        min_value=0.0,
        max_value=15.0,
        value=3.4,
        step=0.1
    )

# 5. CATEGORICAL INPUTS

col3, col4, col5 = st.columns(3)

with col3:
    cut = st.selectbox(
        "Cut",
        ["Fair", "Good", "Very Good", "Premium", "Ideal"]
    )

with col4:
    color = st.selectbox(
        "Color",
        ["D", "E", "F", "G", "H", "I", "J"]
    )

with col5:
    clarity = st.selectbox(
        "Clarity",
        ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    )

# 6. PREDICTION

st.divider()

if st.button("Predict Diamond Price", type="primary", use_container_width=True):

    if x <= 0 or y <= 0 or z <= 0:
        st.error("Diamond dimensions must be greater than zero.")

    else:
        input_data = pd.DataFrame({
            "carat": [carat],
            "depth": [depth],
            "table": [table],
            "x": [x],
            "y": [y],
            "z": [z],
            "cut": [cut],
            "color": [color],
            "clarity": [clarity]
        })

        try:
            prediction = model.predict(input_data)[0]

            st.success("Prediction Completed!")

            st.subheader("Estimated Diamond Price")

            st.metric(
                label="Predicted Price",
                value=f"${prediction:,.2f}"
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# 7. MODEL DETAILS

with st.expander("View Best Model Details"):
    st.write("Model Name:", model_data["Model_Name"])
    st.write("Best Parameters:", model_data["Best_Parameters"])
    st.write("Features:", model_data["Features"])
    st.write("Target:", model_data["Target"])

import joblib

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model_data = load_model()
