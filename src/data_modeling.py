import logging
import yaml
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("DataModeling")


class DataModeling:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)
        self.model_cfg = self.config["model"]

    def _read_config(self, path: str) -> dict:
        logger.info("Reading config file")
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def build_model(self, input_shape: tuple):
        logger.info("Building LSTM model")

        model = Sequential()

        model.add(
            LSTM(
                units=self.model_cfg["lstm_units"],
                return_sequences=True,
                input_shape=input_shape
            )
        )
        model.add(Dropout(self.model_cfg["dropout"]))

        model.add(
            LSTM(
                units=self.model_cfg["lstm_units"],
                return_sequences=False
            )
        )
        model.add(Dropout(self.model_cfg["dropout"]))

        model.add(Dense(1))

        model.compile(
            optimizer=Adam(learning_rate=self.model_cfg["learning_rate"]),
            loss=self.model_cfg["loss"]
        )

        logger.info("LSTM model built and compiled successfully")
        return model
