import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 House Price Prediction")
st.write("Enter the house details below to predict its price.")

# Load the trained Linear Regression model
model_path = Path(__file__).parent / "linear.pkl"

try:
    with open(model_path, "rb") as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("linear.pkl file not found. Keep linear.pkl in the same folder as app.py.")
    st.stop()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

st.subheader("Enter House Details")

square_footage = st.number_input("Square Footage", min_value=0.0, value=1500.0)
num_bedrooms = st.number_input("Number of Bedrooms", min_value=0, value=3, step=1)
num_bathrooms = st.number_input("Number of Bathrooms", min_value=0.0, value=2.0, step=0.5)
year_built = st.number_input("Year Built", min_value=1800, max_value=2100, value=2010, step=1)
lot_size = st.number_input("Lot Size", min_value=0.0, value=5000.0)
garage_size = st.number_input("Garage Size", min_value=0.0, value=2.0)
neighborhood_quality = st.number_input("Neighborhood Quality", min_value=0.0, value=5.0)

if st.button("Predict House Price"):
    input_data = pd.DataFrame([{
        "Square_Footage": square_footage,
        "Num_Bedrooms": num_bedrooms,
        "Num_Bathrooms": num_bathrooms,
        "Year_Built": year_built,
        "Lot_Size": lot_size,
        "Garage_Size": garage_size,
        "Neighborhood_Quality": neighborhood_quality
    }])

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted House Price: {prediction:,.2f}")
    except Exception as error:
        st.error(f"Prediction failed: {error}")
