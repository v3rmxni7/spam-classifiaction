import os
import pandas as pd
import re
import string
from sklearn.preprocessing import LabelEncoder
from nltk.corpus import stopwords
import nltk

nltk.download("stopwords")

class DataPreprocessing:
    def __init__(self):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.project_root, "data")
        self.cleaned_data_path = os.path.join(self.data_dir, "spam_clean.csv")
        self.preprocessed_data_path = os.path.join(self.data_dir, "spam_preprocessed.csv")

    def load_clean_data(self) -> pd.DataFrame:
        return pd.read_csv(self.cleaned_data_path)

    def preprocess_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\d+", "", text)
        words = text.split()
        stop_words = set(stopwords.words("english"))
        words = [word for word in words if word not in stop_words]
        return " ".join(words)

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        encoder = LabelEncoder()
        df["label"] = encoder.fit_transform(df["label"])
        df["message"] = df["message"].apply(self.preprocess_text)
        return df

    def save_preprocessed_data(self, df: pd.DataFrame):
        df.to_csv(self.preprocessed_data_path, index=False)
        print(f"Preprocessed data saved at: {self.preprocessed_data_path}")


if __name__ == "__main__":
    preprocessing = DataPreprocessing()
    data = preprocessing.load_clean_data()
    processed_data = preprocessing.preprocess_data(data)
    preprocessing.save_preprocessed_data(processed_data)
