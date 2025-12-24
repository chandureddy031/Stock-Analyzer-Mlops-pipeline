import logging
import yaml
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("DataValidation")


class DataValidation:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)
        self.input_path = self.config["data_ingestion"]["output_path"]
        self.lookback = self.config["feature_engineering"]["lookback_window"]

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
        logger.info(f"Loading raw data from {self.input_path}")
        try:
            return pd.read_csv(self.input_path)
        except FileNotFoundError:
            logger.error("Raw data file not found")
            raise

    def validate_columns(self, df: pd.DataFrame):
        required_columns = {"Date", "Open", "High", "Low", "Close", "Volume"}
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def validate_dates(self, df: pd.DataFrame):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        if df["Date"].isnull().any():
            raise ValueError("Invalid or null Date values found")

        if df["Date"].duplicated().any():
            raise ValueError("Duplicate Date values found")

        if not df["Date"].is_monotonic_increasing:
            raise ValueError("Date column is not strictly increasing")

    def validate_missing_values(self, df: pd.DataFrame):
        if df[["Close"]].isnull().any().any():
            raise ValueError("Missing values found in Close column")

    def validate_row_count(self, df: pd.DataFrame):
        if len(df) <= self.lookback:
            raise ValueError("Not enough data rows for lookback window")

    def run(self):
        logger.info("Data validation started")

        df = self.load_data()
        self.validate_columns(df)
        self.validate_dates(df)
        self.validate_missing_values(df)
        self.validate_row_count(df)

        logger.info("Data validation passed successfully")
        return True


if __name__ == "__main__":
    validator = DataValidation(config_path="config/config.yaml")
    validator.run()
