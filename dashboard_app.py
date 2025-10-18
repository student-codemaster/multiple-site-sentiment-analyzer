import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Title
st.title("📊 Sentiment Analysis Dashboard")

# Load dataset
try:
    df = pd.read_csv("merged_all.csv")
except FileNotFoundError:
    st.error("❌ merged_all.csv not found! Please place your dataset in this folder.")
    st.stop()

# If dataset is empty
if df.empty:
    st.warning("Dataset is empty. Add some data to merged_all.csv")
    st.stop()

# Show raw data
st.subheader("Raw Data Preview")
st.write(df.head())

# Filter by source if available
if "source" in df.columns:
    sources = df["source"].unique()
    choice = st.selectbox("Select source", ["All"] + list(sources))
    if choice != "All":
        df = df[df["source"] == choice]

# Sentiment distribution
if "label" in df.columns:
    st.subheader("Sentiment Distribution")
    sentiment_counts = df["label"].value_counts()

    fig, ax = plt.subplots()
    sentiment_counts.plot(kind="bar", ax=ax, color=["green","blue","red"])
    ax.set_ylabel("Count")
    st.pyplot(fig)
else:
    st.warning("No 'label' column found in dataset. Please add sentiment labels.")
