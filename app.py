# app.py

import streamlit as st
import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model

# Paths to artifacts
ARTIFACTS_PATH = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_PATH, "spam_model.h5")
VEC_PATH = os.path.join(ARTIFACTS_PATH, "tfidf_vectorizer.pkl")

# Load vectorizer
with open(VEC_PATH, "rb") as f:
    vectorizer = pickle.load(f)

# Load trained ANN model
model = load_model(MODEL_PATH)

# Streamlit UI
st.set_page_config(page_title="📩 Spam Classifier", page_icon="🤖", layout="centered")

st.title("📩 Spam Email/SMS Classifier")
st.write("Enter a message below and the model will classify it as **Spam** or **Ham**.")

# Input box
user_input = st.text_area("✍️ Type your message here:", height=150)

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message before predicting.")
    else:
        # Transform input
        X_input = vectorizer.transform([user_input])

        # Predict
        prediction = model.predict(X_input.toarray())[0][0]
        label = "🚨 Spam" if prediction > 0.5 else "✅ Ham"

        # Confidence score
        confidence = prediction if prediction > 0.5 else 1 - prediction

        # Show result
        st.subheader("🔎 Prediction Result")
        st.write(f"**Message:** {user_input}")
        st.write(f"**Class:** {label}")
        st.write(f"**Confidence:** {confidence*100:.2f}%")
