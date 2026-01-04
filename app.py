
import streamlit as st
import numpy as np
import joblib

# Load trained model and scaler
model = joblib.load("iris_model.pkl")
scaler = joblib.load("iris_scaler.pkl")

# App title
st.title("🌸 Iris Flower Prediction App")
st.write("Enter flower measurements to predict the Iris species")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width  = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width  = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# Predict button
if st.button("Predict Flower"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    classes = ["Setosa", "Versicolor", "Virginica"]

    st.success(f"🌼 Predicted Flower: {classes[prediction[0]]}")
