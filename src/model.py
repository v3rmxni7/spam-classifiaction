# src/model_trainer.py

import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

class ModelTrainer:
    def __init__(self, input_path="../artifacts", output_path="../artifacts"):
        self.input_path = input_path
        self.output_path = output_path
        os.makedirs(self.output_path, exist_ok=True)

    def load_features(self):
        with open(os.path.join(self.input_path, "X_features.pkl"), "rb") as f:
            X = pickle.load(f)
        with open(os.path.join(self.input_path, "y_labels.pkl"), "rb") as f:
            y = pickle.load(f)
        return X, y

    def train_model(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print("Accuracy:", acc)
        print(classification_report(y_test, preds))
        return model

    def save_model(self, model):
        model_path = os.path.join(self.output_path, "spam_classifier.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"Model saved at: {model_path}")

    def run(self):
        X, y = self.load_features()
        model = self.train_model(X, y)
        self.save_model(model)


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
