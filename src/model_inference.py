import warnings
warnings.filterwarnings("ignore")

import yaml
import numpy as np
import joblib
from tensorflow.keras.models import load_model


class ModelInference:

    def __init__(self, config_path: str):
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)

        self.model_path = config["inference"]["model_path"]
        self.scaler_path = config["inference"]["scaler_path"]
        self.lookback = config["feature_engineering"]["lookback_window"]

        self.model = load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def prepare_input(self, prices):
        if len(prices) < self.lookback:
            raise ValueError(f"Need at least {self.lookback} prices")

        recent = np.array(prices[-self.lookback:]).reshape(-1, 1)
        scaled = self.scaler.transform(recent)
        return scaled.reshape(1, self.lookback, 1)

    def predict(self, prices):
        X = self.prepare_input(prices)
        scaled_pred = self.model.predict(X, verbose=0)
        pred = self.scaler.inverse_transform(scaled_pred)
        return float(pred[0][0])
