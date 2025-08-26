# src/predict.py

import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model

class SpamPredictor:
    def __init__(self, artifacts_path="../artifacts"):
        self.artifacts_path = artifacts_path
        self.model_path = os.path.join(self.artifacts_path, "spam_model.h5")
        self.vectorizer_path = os.path.join(self.artifacts_path, "tfidf_vectorizer.pkl")

        # Load the trained model
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Trained model not found at {self.model_path}")
        self.model = load_model(self.model_path)

        # Load the vectorizer used during feature extraction
        if not os.path.exists(self.vectorizer_path):
            raise FileNotFoundError(f"Vectorizer not found at {self.vectorizer_path}")
        with open(self.vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)

    def predict(self, text):
        """Predict whether the given text is spam or not"""
        # Convert input text to features using the trained vectorizer
        features = self.vectorizer.transform([text])

        # Predict using the ANN model
        prediction = self.model.predict(features.toarray())[0][0]

        # Interpret result
        label = "SPAM" if prediction >= 0.5 else "HAM"
        return label, float(prediction)

if __name__ == "__main__":
    predictor = SpamPredictor()

    # Example test cases
    test_messages = [
        "Congratulations! You won a $1000 Walmart gift card. Click here to claim.",
        "Hey, are we still meeting for lunch tomorrow?",
    ]

    for msg in test_messages:
        label, score = predictor.predict(msg)
        print(f"Message: {msg}\nPrediction: {label} (score={score:.4f})\n")
