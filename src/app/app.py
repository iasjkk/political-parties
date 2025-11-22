import streamlit as st
import requests

API_URL = "http://localhost:8000/predict"

st.title("Tweet Classification UI")

tweet_text = st.text_area("Enter Tweet:")

if st.button("Predict"):
    if tweet_text:
        response = requests.post(API_URL, json=[tweet_text])
        if response.status_code == 200:
            prediction = response.json()["prediction"][0]
            st.success(f"Predicted Class: {prediction}")
        else:
            st.error("Failed to get prediction from API")
    else:
        st.warning("Please enter a tweet to classify")
