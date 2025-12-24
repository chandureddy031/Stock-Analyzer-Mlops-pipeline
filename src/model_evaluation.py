import logging
import yaml
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("ModelEvaluation")


class ModelEvaluation:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)

        self.model_path = self.config["evaluation"]["model_path"]
        self.scaler_path = self.config["evaluation"]["scaler_path"]

        self.X_test_path = self.config["evaluation"]["X_test_path"]
        self.y_test_path = self.config["evaluation"]["y_test_path"]

        self.model = load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

        logger.info("Model and scaler loaded for evaluation")

    def _read_config(self, path: str) -> dict:
        logger.info("Reading config file")
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def load_test_data(self):
        X_test = np.load(self.X_test_path)
        y_test = np.load(self.y_test_path)
        return X_test, y_test

    def evaluate(self):
        logger.info("Starting model evaluation")

        X_test, y_test = self.load_test_data()

        y_pred_scaled = self.model.predict(X_test, verbose=0)

        y_test = y_test.reshape(-1, 1)

        y_pred = self.scaler.inverse_transform(y_pred_scaled)
        y_true = self.scaler.inverse_transform(y_test)

        rmse = mean_squared_error(y_true, y_pred, squared=False)
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

        metrics = {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "MAPE": float(mape)
        }

        logger.info(f"Evaluation metrics: {metrics}")
        return metrics


if __name__ == "__main__":
    evaluator = ModelEvaluation(config_path="config/config.yaml")
    evaluator.evaluate()
