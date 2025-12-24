import os
import logging
import yaml
import yfinance as yf
import pandas as pd


from logger import get_logger
logger = get_logger("DataIngestion")


class DataIngestion:

    def __init__(self, config_path: str):
        self.config = self._read_config(config_path)
        self.output_path = self.config["data_ingestion"]["output_path"]

    def _read_config(self, path: str) -> dict:
        logger.info("Reading config file")
        with open(path, "r") as file:
            return yaml.safe_load(file)

    def fetch_data(self) -> pd.DataFrame:
        cfg = self.config["data_ingestion"]

        logger.info(
            f"Fetching data | Symbol={cfg['symbol']} "
            f"Interval={cfg['interval']} "
            f"Start={cfg['start_date']} End={cfg['end_date']}"
        )

        df = yf.download(
            tickers=cfg["symbol"],
            start=cfg["start_date"],
            end=cfg["end_date"],
            interval=cfg["interval"],
            auto_adjust=True,
            progress=False
        )

        if df.empty:
            raise ValueError("No data fetched from yfinance")

        df.reset_index(inplace=True)

        # 🔥 IMPORTANT FIX (THIS REMOVES 'AAPL' STRINGS)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        logger.info(f"Data fetched successfully | Rows={len(df)}")
        return df

    def save_data(self, df: pd.DataFrame):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        df.to_csv(self.output_path, index=False)
        logger.info(f"Data saved to {self.output_path}")

    def run(self):
        logger.info("Data ingestion started")
        df = self.fetch_data()
        self.save_data(df)
        logger.info("Data ingestion completed")
        return df


if __name__ == "__main__":
    DataIngestion("config/config.yaml").run()
