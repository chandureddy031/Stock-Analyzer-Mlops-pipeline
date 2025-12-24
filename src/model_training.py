import os
import logging
import yaml
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import warnings
warnings.filterwarnings("ignore")
from src.data_modeling import DataModeling

from logger import get_logger

logger = get_logger("ModelTraining")


class ModelTraining:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)

        self.X_path = self.config["training"]["X_path"]
        self.y_path = self.config["training"]["y_path"]

        self.model_output_path = self.config["training"]["model_output_path"]

        self.test_size = self.config["training"]["test_size"]
        self.epochs = self.config["training"]["epochs"]
        self.batch_size = self.config["training"]["batch_size"]

        self.X_test_path = self.config["training"]["X_test_path"]
        self.y_test_path = self.config["training"]["y_test_path"]

    def _read_config(self, path: str) -> dict:
        logger.info("Reading config file")
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def load_data(self):
        logger.info("Loading feature data")
        X = np.load(self.X_path)
        y = np.load(self.y_path)
        return X, y

    def split_data(self, X, y):
        logger.info("Splitting data (time-series safe)")

        split_index = int(len(X) * (1 - self.test_size))

        X_train, X_test = X[:split_index], X[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]

        return X_train, X_test, y_train, y_test

    def save_test_data(self, X_test, y_test):
        os.makedirs(os.path.dirname(self.X_test_path), exist_ok=True)

        np.save(self.X_test_path, X_test)
        np.save(self.y_test_path, y_test)

        logger.info("Test data saved for evaluation")

    def train(self):
        logger.info("Model training started")

        X, y = self.load_data()
        X_train, X_test, y_train, y_test = self.split_data(X, y)

        self.save_test_data(X_test, y_test)

        input_shape = (X_train.shape[1], X_train.shape[2])

        model_builder = DataModeling(config_path="config/config.yaml")
        model = model_builder.build_model(input_shape)

        callbacks = [
            EarlyStopping(
                monitor="loss",
                patience=5,
                restore_best_weights=True
            ),
            ModelCheckpoint(
                filepath=self.model_output_path,
                save_best_only=True,
                monitor="loss"
            )
        ]

        model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=1
        )

        logger.info("Model training completed")
        return model


if __name__ == "__main__":
    trainer = ModelTraining(config_path="config/config.yaml")
    trainer.train()
