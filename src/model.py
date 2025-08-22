import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from preprocessing import DataPreprocessing


def train_and_save_model():
    preprocessing = DataPreprocessing()
    df = preprocessing.load_clean_data()
    df = preprocessing.preprocess_data(df)

    X = df["message"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.4f}")

    artifacts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    with open(os.path.join(artifacts_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)

    with open(os.path.join(artifacts_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Artifacts saved in {artifacts_dir}")


if __name__ == "__main__":
    train_and_save_model()
