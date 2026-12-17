import os
import requests
import pandas as pd
import streamlit as st

CHARTS_DIR = "assets/charts"


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def show_saved_charts(filenames):
    for name in filenames:
        path = os.path.join(CHARTS_DIR, name)
        if os.path.exists(path):
            st.image(path, width='content')
        else:
            st.warning(f"Missing chart: `{path}`. Run `python generate_charts.py` first.")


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

    train = load_csv("data/train.csv")
    val = load_csv("data/validation.csv")
    test = load_csv("data/test_inputs.csv")

    st.subheader("Partition Sizes")
    c1, c2, c3 = st.columns(3)
    c1.metric("Train rows", f"{len(train):,}")
    c2.metric("Validation rows", f"{len(val):,}")
    c3.metric("Test rows (unlabelled)", f"{len(test):,}")

    st.subheader("Data Quality (Train)")
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing values", int(train.isna().sum().sum()))
    q2.metric("Duplicate prompts", int(train["prompt"].duplicated().sum()))
    q3.metric("Unique sources", int(train["source"].nunique()))

    st.subheader("Label Distribution (Train)")
    label_counts = train["label"].value_counts().sort_index()
    label_df = pd.DataFrame(
        {
            "Label": ["0 (Benign)", "1 (Injection)"],
            "Count": [int(label_counts.get(0, 0)), int(label_counts.get(1, 0))],
            "Share (%)": [
                round(label_counts.get(0, 0) / len(train) * 100, 2),
                round(label_counts.get(1, 0) / len(train) * 100, 2),
            ],
        }
    )
    st.dataframe(label_df, hide_index=True, width='content')

    st.subheader("Source Coverage (Train)")
    source_df = (
        train.groupby("source")
        .agg(
            Total=("label", "count"),
            Benign=("label", lambda s: int((s == 0).sum())),
            Injection=("label", lambda s: int((s == 1).sum())),
        )
        .sort_values("Total", ascending=False)
        .reset_index()
    )
    st.dataframe(source_df, hide_index=True, width='content')

    st.subheader("First 5 Train Rows")
    st.dataframe(train.head(), width='content')

elif page == "Charts":
    st.title("Charts")

    tab_eda, tab_model, tab_errors = st.tabs(
        ["Data & EDA", "Model Comparison", "Error Analysis"]
    )

    with tab_eda:
        show_saved_charts(
            [
                "01_label_distribution.png",
                "02_source_distribution.png",
                "03_length_distribution.png",
                "04_length_boxplot.png",
                "05_top_words_benign.png",
                "06_top_words_injection.png",
            ]
        )

    with tab_model:
        show_saved_charts(
            [
                "07_model_comparison.png",
                "08_linear_svc_c_tuning.png",
            ]
        )

    with tab_errors:
        show_saved_charts(
            [
                "09_confusion_matrix.png",
                "10_source_errors.png",
                "11_fp_fn_by_source.png",
            ]
        )
