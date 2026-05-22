import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open('model/house_price_model.pkl', 'rb'))

# Title
st.title("House Price Prediction App")
st.write("Enter house details below:")

# Input fields
area = st.number_input("Area (sq ft)", min_value=500)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10)
stories = st.number_input("Stories", min_value=1, max_value=5)
parking = st.number_input("Parking", min_value=0, max_value=5)
mainroad = st.selectbox("Main Road Access", ["Yes", "No"])
guestroom = st.selectbox("Guest Room", ["Yes", "No"])
basement = st.selectbox("Basement", ["Yes", "No"])
hotwaterheating = st.selectbox("Hot Water Heating", ["Yes", "No"])
airconditioning = st.selectbox("Air Conditioning", ["Yes", "No"])
prefarea = st.selectbox("Preferred Area", ["Yes", "No"])
furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["Unfurnished", "Semi-Furnished", "Furnished"]
)

# Convert categorical inputs
mainroad = 1 if mainroad == "Yes" else 0
guestroom = 1 if guestroom == "Yes" else 0
basement = 1 if basement == "Yes" else 0
hotwaterheating = 1 if hotwaterheating == "Yes" else 0
airconditioning = 1 if airconditioning == "Yes" else 0
prefarea = 1 if prefarea == "Yes" else 0

if furnishingstatus == "Unfurnished":
    furnishingstatus = 0
elif furnishingstatus == "Semi-Furnished":
    furnishingstatus = 1
else:
    furnishingstatus = 2

# Prediction button
if st.button("Predict Price"):
    features = np.array([[
        area,
        bedrooms,
        bathrooms,
        stories,
        parking,
        mainroad,
        guestroom,
        basement,
        hotwaterheating,
        airconditioning,
        prefarea,
        furnishingstatus
    ]])
    prediction = model.predict(features)
    st.success(f"Estimated House Price: ₹ {prediction[0]:,.2f}")