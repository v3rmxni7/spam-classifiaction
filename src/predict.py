import os
import pickle

def load_artifacts():
    artifacts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
    with open(os.path.join(artifacts_dir, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(artifacts_dir, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict_message(message: str) -> str:
    model, vectorizer = load_artifacts()
    X = vectorizer.transform([message])
    prediction = model.predict(X)[0]
    return "Spam" if prediction == 1 else "Ham"

if __name__ == "__main__":
    while True:
        msg = input("Enter a sample message (or type 'exit' to quit): ")
        if msg.lower() == "exit":
            break
        result = predict_message(msg)
        print(f"Prediction: {result}")
