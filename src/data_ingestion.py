import os
import pandas as pd

class DataIngestion:
    def __init__(self):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.project_root, "data")
        os.makedirs(self.data_dir, exist_ok=True)
        self.raw_data_path = os.path.join(self.data_dir, "spam.csv")
        self.cleaned_data_path = os.path.join(self.data_dir, "spam_clean.csv")

    def load_data(self) -> pd.DataFrame:
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(f"Dataset not found at {self.raw_data_path}")

        df = pd.read_csv(self.raw_data_path, encoding="latin1")

        if "v1" in df.columns and "v2" in df.columns:
            df = df[["v1", "v2"]]
            df.columns = ["label", "message"]

        print(f"Data loaded successfully. Shape: {df.shape}")
        return df

    def save_clean_data(self, df: pd.DataFrame):
        df.to_csv(self.cleaned_data_path, index=False)
        print(f"Cleaned data saved at: {self.cleaned_data_path}")


if __name__ == "__main__":
    ingestion = DataIngestion()
    data = ingestion.load_data()
    ingestion.save_clean_data(data)
