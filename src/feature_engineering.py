import os
import logging
import yaml
import pandas as pd
import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("FeatureEngineering")


class FeatureEngineering:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)

        self.input_path = self.config["data_preprocessing"]["processed_path"]
        self.lookback = self.config["feature_engineering"]["lookback_window"]

        self.X_path = self.config["feature_engineering"]["X_path"]
        self.y_path = self.config["feature_engineering"]["y_path"]

    def _read_config(self, path: str) -> dict:
        logger.info("Reading config file")
        try:
            with open(path, "r") as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.error("Config file not found")
            raise
        except yaml.YAMLError:
            logger.error("Invalid YAML format")
            raise

    def load_data(self) -> pd.DataFrame:
        logger.info(f"Loading processed data from {self.input_path}")
        try:
            df = pd.read_csv(self.input_path)
        except FileNotFoundError:
            logger.error("Processed data file not found")
            raise

        if "Close" not in df.columns:
            raise ValueError("Close column missing in processed data")

        return df

    def create_sequences(self, data: np.ndarray):
        logger.info(f"Creating sequences with lookback window = {self.lookback}")

        if len(data) <= self.lookback:
            raise ValueError("Not enough data to create sequences")

        X, y = [], []

        for i in range(self.lookback, len(data)):
            X.append(data[i - self.lookback:i])
            y.append(data[i])

        X = np.array(X).reshape(-1, self.lookback, 1)
        y = np.array(y)

        logger.info(f"Sequences created | X shape: {X.shape}, y shape: {y.shape}")
        return X, y


    def save_outputs(self, X: np.ndarray, y: np.ndarray):
        os.makedirs(os.path.dirname(self.X_path), exist_ok=True)

        np.save(self.X_path, X)
        np.save(self.y_path, y)

        logger.info(f"X saved to {self.X_path}")
        logger.info(f"y saved to {self.y_path}")

    def run(self):
        logger.info("Feature engineering started")

        df = self.load_data()
        close_values = df["Close"].values

        X, y = self.create_sequences(close_values)
        self.save_outputs(X, y)

        logger.info("Feature engineering completed")
        return X, y 


if __name__ == "__main__":
    fe = FeatureEngineering(config_path="config/config.yaml")
    fe.run()
