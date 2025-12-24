import logging

from src.data_injection import DataIngestion
from src.data_validation import DataValidation
from src.data_preprocessing import DataPreprocessing
from src.feature_engineering import FeatureEngineering
from src.model_training import ModelTraining
from src.model_evaluation import ModelEvaluation


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("Pipeline")


def run_pipeline():
    config_path = "config/config.yaml"

    logger.info("Pipeline started")

    DataIngestion(config_path).run()
    DataValidation(config_path).run()
    DataPreprocessing(config_path).run()
    FeatureEngineering(config_path).run()
    ModelTraining(config_path).train()
    ModelEvaluation(config_path).evaluate()

    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    run_pipeline()
