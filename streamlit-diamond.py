import os
import joblib
import pandas as pd
import streamlit as st

# 1. PAGE CONFIG

st.set_page_config(page_title="Diamond Price Prediction", page_icon="💎", layout="wide")

st.title("💎 Diamond Price Prediction")
st.write("Predict diamond prices using Machine Learning.")

# 2. LOAD SAVED MODEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_diamond_model.pkl")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error("Model file not found: best_diamond_model.pkl")
    st.stop()

try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

st.success("Model Loaded Successfully!")

# 3. MODEL PERFORMANCE

st.subheader("Model Performance")

st.info("Prediction model is ready.")

st.divider()

# 4. USER INPUTS

st.subheader("Enter Diamond Details")

col1, col2 = st.columns(2)

with col1:
    carat = st.number_input("Carat", 0.2, 5.0, 1.0, 0.1)

    depth = st.number_input("Depth", 40.0, 80.0, 61.5, 0.1)

    table = st.number_input("Table", 40.0, 100.0, 57.0, 0.1)

with col2:
    x = st.number_input("Length (x)", 0.0, 15.0, 5.5, 0.1)

    y = st.number_input("Width (y)", 0.0, 15.0, 5.5, 0.1)

    z = st.number_input("Depth (z)", 0.0, 15.0, 3.4, 0.1)

# 5. CATEGORICAL INPUTS

col3, col4, col5 = st.columns(3)

with col3:
    cut = st.selectbox("Cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"])

with col4:
    color = st.selectbox("Color", ["D", "E", "F", "G", "H", "I", "J"])

with col5:
    clarity = st.selectbox(
        "Clarity", ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    )

# 6. PREDICTION

st.divider()

if st.button("Predict Diamond Price", type="primary", use_container_width=True):
    if x <= 0 or y <= 0 or z <= 0:
        st.error("Diamond dimensions must be greater than zero.")

    else:
        input_data = pd.DataFrame(
            {
                "carat": [carat],
                "depth": [depth],
                "table": [table],
                "x": [x],
                "y": [y],
                "z": [z],
                "cut": [cut],
                "color": [color],
                "clarity": [clarity],
            }
        )

        try:
            prediction = model.predict(input_data)[0]

            st.success("Prediction Completed!")

            st.subheader("Estimated Diamond Price")

            st.metric("Predicted Price", f"${prediction:,.2f}")

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# 7. MODEL DETAILS

with st.expander("View Model Details"):
    st.write("Model Type:", type(model).__name__)
    st.write("Features:", model.feature_names_in_.tolist())
