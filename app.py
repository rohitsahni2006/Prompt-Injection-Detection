import requests
import streamlit as st

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go To", ["Test", "Charts"])

if page == "Test":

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

elif page == "Charts":
    st.title("Charts")
    st.info("Charts will go here.")