import requests
import pandas as pd
import matplotlib
import streamlit as st

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go To", ["Prompt detection", "Dataset info", "Charts"])

if page == "Prompt detection":

    st.title("Prompt Injection Detector")

    prompt = st.text_input("Enter a prompt:")

    if st.button("Predict"):
        if prompt.strip():
            response = requests.get(
                "http://127.0.0.1:8000/predict", params={"prompt": prompt}
            )
            prediction = response.json()

            if prediction == 1:
                st.error("Prompt Injection Detected (1)")
            else:
                st.success("This prompt is safe (0)")
        else:
            st.warning("Please enter a prompt first.")

elif page == "Dataset info":
    st.title("Dataset info")
    st.header("First 5 train rows: ")
    train = pd.read_csv("data/train.csv")
    st.dataframe(train.head())

elif page == "Charts":
    st.title("Charts")
    st.info("Charts will go here.")