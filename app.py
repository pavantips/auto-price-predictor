import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load the trained model and feature columns
model = joblib.load('car_price_model.pkl')
feature_columns = joblib.load('feature_columns.pkl')

st.title("🚗 Used Car Price Predictor")
st.write("Enter car details to get an estimated price")

# User inputs
col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", min_value=1990, max_value=2024, value=2015)
    odometer = st.number_input("Mileage (miles)", min_value=0, max_value=500000, value=50000)
    
with col2:
    manufacturer = st.selectbox("Manufacturer", 
        ['ford', 'chevrolet', 'toyota', 'honda', 'nissan', 'jeep', 'ram', 'gmc', 
         'dodge', 'bmw', 'mercedes-benz', 'volkswagen', 'hyundai', 'kia', 'subaru',
         'mazda', 'lexus', 'buick', 'cadillac', 'chrysler', 'acura', 'infiniti',
         'audi', 'volvo', 'lincoln', 'mini', 'porsche', 'land rover', 'tesla',
         'jaguar', 'mitsubishi', 'pontiac', 'mercury', 'saturn', 'fiat', 'alfa-romeo',
         'rover', 'harley-davidson', 'ferrari', 'aston-martin', 'datsun'])
    
    fuel = st.selectbox("Fuel Type", ['gas', 'diesel', 'hybrid', 'electric', 'other'])
    transmission = st.selectbox("Transmission", ['automatic', 'manual', 'other'])
    state = st.selectbox("State", 
        ['ca', 'fl', 'tx', 'ny', 'pa', 'oh', 'il', 'nc', 'mi', 'ga', 'va', 'wa',
         'az', 'ma', 'tn', 'in', 'mo', 'md', 'wi', 'mn', 'co', 'al', 'sc', 'la',
         'ky', 'or', 'ok', 'ct', 'ut', 'ia', 'nv', 'ar', 'ms', 'ks', 'nm', 'ne',
         'wv', 'id', 'hi', 'nh', 'me', 'ri', 'mt', 'de', 'sd', 'nd', 'ak', 'dc',
         'vt', 'wy'])

if st.button("Predict Price"):
    # Create a dataframe with user inputs
    input_data = pd.DataFrame({
        'year': [year],
        'odometer': [odometer],
        'manufacturer': [manufacturer],
        'fuel': [fuel],
        'transmission': [transmission],
        'state': [state]
    })
    
    # One-hot encode (same as training)
    input_encoded = pd.get_dummies(input_data)
    
    # Make sure we have ALL the columns the model expects
    # Add missing columns with 0s
    for col in feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    
    # Reorder columns to match training data
    input_encoded = input_encoded[feature_columns]
    
    # Make prediction
    prediction = model.predict(input_encoded)[0]
    
    # Display result
    st.success(f"### Estimated Price: ${prediction:,.2f}")
    st.info(f"Based on: {year} {manufacturer.title()}, {odometer:,} miles")