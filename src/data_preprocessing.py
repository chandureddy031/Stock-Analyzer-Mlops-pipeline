import os
import logging
import yaml
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib


from logger import get_logger

logger = get_logger("DataPreprocessing")


class DataPreprocessing:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)
        self.input_path = self.config["data_ingestion"]["output_path"]
        self.processed_path = self.config["data_preprocessing"]["processed_path"]
        self.scaler_path = self.config["data_preprocessing"]["scaler_path"]
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def _read_config(self, path: str) -> dict:
        logger.info("Reading config file")
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def load_data(self) -> pd.DataFrame:
        logger.info(f"Loading data from {self.input_path}")
        return pd.read_csv(self.input_path)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning data")

        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")

        df.ffill(inplace=True)

        return df

    def scale_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Scaling Close price for LSTM")

        # 🔥 IMPORTANT FIX (FORCES NUMERIC)
        df["Close"] = pd.to_numeric(df["Close"], errors="raise")

        scaled = self.scaler.fit_transform(df[["Close"]])

        df_scaled = pd.DataFrame(
            scaled,
            columns=["Close"]
        )

        return df_scaled

    def save_outputs(self, df_scaled: pd.DataFrame):
        os.makedirs(os.path.dirname(self.processed_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.scaler_path), exist_ok=True)

        df_scaled.to_csv(self.processed_path, index=False)
        joblib.dump(self.scaler, self.scaler_path)

        logger.info("Processed data and scaler saved")

    def run(self):
        logger.info("Data preprocessing started")

        df = self.load_data()
        df = self.clean_data(df)
        df_scaled = self.scale_data(df)
        self.save_outputs(df_scaled)

        logger.info("Data preprocessing completed")
        return df_scaled


if __name__ == "__main__":
    DataPreprocessing("config/config.yaml").run()
