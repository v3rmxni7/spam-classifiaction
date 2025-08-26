# src/feature_extraction.py

import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

class FeatureExtractor:
    def __init__(self, input_path="../data/spam_clean.csv", output_path="../artifacts"):
        self.input_path = input_path
        self.output_path = output_path
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        os.makedirs(self.output_path, exist_ok=True)

    def load_data(self):
        df = pd.read_csv(self.input_path)
        # Drop rows where 'message' is NaN or empty
        df = df.dropna(subset=["message"])
        df["message"] = df["message"].astype(str).str.strip()
        return df

    def extract_features(self, df):
        X = self.vectorizer.fit_transform(df["message"])
        y = df["label"].map({"ham": 0, "spam": 1})
        return X, y

    def save_vectorizer(self):
        vec_path = os.path.join(self.output_path, "tfidf_vectorizer.pkl")
        with open(vec_path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        print(f"Vectorizer saved at: {vec_path}")

    def run(self):
        df = self.load_data()
        X, y = self.extract_features(df)
        self.save_vectorizer()

        # Save features and labels
        X_path = os.path.join(self.output_path, "X_features.pkl")
        y_path = os.path.join(self.output_path, "y_labels.pkl")

        with open(X_path, "wb") as f:
            pickle.dump(X, f)
        with open(y_path, "wb") as f:
            pickle.dump(y, f)

        print(f"Features saved at: {X_path}")
        print(f"Labels saved at: {y_path}")


if __name__ == "__main__":
    extractor = FeatureExtractor()
    extractor.run()
