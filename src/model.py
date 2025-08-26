# src/model.py

import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

class SpamClassifierANN:
    def __init__(self, input_path="../artifacts", output_path="../artifacts"):
        self.input_path = input_path
        self.output_path = output_path
        os.makedirs(self.output_path, exist_ok=True)

    def load_data(self):
        """Load extracted features and labels"""
        X_path = os.path.join(self.input_path, "X_features.pkl")
        y_path = os.path.join(self.input_path, "y_labels.pkl")

        with open(X_path, "rb") as f:
            X = pickle.load(f)
        with open(y_path, "rb") as f:
            y = pickle.load(f)

        return X, y

    def build_model(self, input_dim):
        """Build ANN model"""
        model = Sequential()
        model.add(Dense(128, activation="relu", input_dim=input_dim))
        model.add(Dropout(0.3))
        model.add(Dense(64, activation="relu"))
        model.add(Dropout(0.3))
        model.add(Dense(1, activation="sigmoid"))  # binary classification

        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def train(self, X, y):
        """Train the ANN model"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = self.build_model(X.shape[1])

        # Callbacks
        checkpoint_path = os.path.join(self.output_path, "best_model.h5")
        checkpoint = ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1)
        early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

        history = model.fit(
            X_train.toarray(),  # sparse → dense
            y_train,
            validation_data=(X_test.toarray(), y_test),
            epochs=10,
            batch_size=32,
            callbacks=[checkpoint, early_stop],
            verbose=1,
        )

        # Save final model
        model_path = os.path.join(self.output_path, "spam_model.h5")
        model.save(model_path)
        print(f"Model saved at: {model_path}")

        # Save history
        history_path = os.path.join(self.output_path, "training_history.pkl")
        with open(history_path, "wb") as f:
            pickle.dump(history.history, f)
        print(f"Training history saved at: {history_path}")

    def run(self):
        X, y = self.load_data()
        self.train(X, y)


if __name__ == "__main__":
    trainer = SpamClassifierANN()
    trainer.run()
