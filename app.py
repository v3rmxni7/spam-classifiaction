import os
import sys
import re
import string
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
import nltk

# Download stopwords once
nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from src.predict import load_artifacts, predict_message  # we’ll override predict_message below

# ---- Text preprocessing (same as during training) ----
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]
    return " ".join(words)

# ---- Load model & vectorizer ----
@st.cache_resource(show_spinner=False)
def get_artifacts():
    return load_artifacts()

model, vectorizer = get_artifacts()

# ---- Prediction helpers ----
def predict_messages(messages):
    cleaned = [clean_text(msg) for msg in messages]
    X = vectorizer.transform(cleaned)
    preds = model.predict(X)
    return ["Ham" if p == 0 else "Spam" for p in preds]

def predict_single(message):
    return predict_messages([message])[0]

# ---- Streamlit UI ----
st.set_page_config(page_title="📩 Spam Classifier", page_icon="📩", layout="wide")
st.title("📩 SMS Spam Classification App")

tab1, tab2 = st.tabs(["Single Message", "Batch Prediction"])

# ---- Single message prediction ----
with tab1:
    st.subheader("Classify a single SMS/Email message")
    user_input = st.text_area("Enter a message to classify:")
    if st.button("Predict", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter a message first.")
        else:
            prediction = predict_single(user_input)
            st.success(f"✅ The message is **{prediction.upper()}**")

# ---- Batch prediction ----
with tab2:
    st.subheader("Classify messages from a CSV file")
    st.write("Upload a CSV file containing a column named **`message`**")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if "message" not in df.columns:
                st.error("CSV must contain a column named 'message'")
            else:
                preds = predict_messages(df["message"].astype(str).tolist())
                df["prediction"] = preds
                st.success("Batch prediction completed ✅")
                st.dataframe(df, use_container_width=True)

                # Download button
                csv_out = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions",
                    data=csv_out,
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Error processing file: {e}")
