import os
import logging
import optuna
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "hyperparameter_tuning.log")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("HyperparameterTuning")

X_PATH = os.path.join(BASE_DIR, "data", "features", "X.npy")
Y_PATH = os.path.join(BASE_DIR, "data", "features", "y.npy")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "model", "artifacts", "best_model.keras")


def load_data():
    logger.info("Loading feature data")

    X = np.load(X_PATH)
    y = np.load(Y_PATH)

    split = int(len(X) * 0.8)

    logger.info(f"Train size: {split}, Test size: {len(X) - split}")
    return X[:split], X[split:], y[:split], y[split:]


def build_model(trial, input_shape):
    units = trial.suggest_int("lstm_units", 64, 128)
    dropout = trial.suggest_float("dropout", 0.05, 0.3)
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True)

    logger.info(
        f"Trial {trial.number} | units={units}, dropout={dropout:.3f}, lr={lr:.6f}"
    )

    model = Sequential()
    model.add(LSTM(units, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(dropout))
    model.add(LSTM(units))
    model.add(Dropout(dropout))
    model.add(Dense(1))

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="mae"
    )

    return model

def objective(trial):
    X_train, X_test, y_train, y_test = load_data()

    model = build_model(
        trial,
        input_shape=(X_train.shape[1], X_train.shape[2])
    )

    batch_size = trial.suggest_categorical("batch_size", [16, 32])
    logger.info(f"Trial {trial.number} | batch_size={batch_size}")

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=batch_size,
        verbose=0
    )

    preds = model.predict(X_test, verbose=0)
    rmse = mean_squared_error(y_test, preds, squared=False)

    logger.info(f"Trial {trial.number} | RMSE={rmse:.4f}")


    if trial.study.best_trial is None or rmse < trial.study.best_value:
        logger.info(
            f" New BEST model found (RMSE={rmse:.4f}). Saving model..."
        )
        os.makedirs(os.path.dirname(BEST_MODEL_PATH), exist_ok=True)
        model.save(BEST_MODEL_PATH)

    return rmse

if __name__ == "__main__":
    logger.info("========== STARTING HYPERPARAMETER TUNING ==========")

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=20)

    logger.info("========== TUNING COMPLETED ==========")
    logger.info(f"Best RMSE: {study.best_value:.4f}")
    logger.info(f"Best Parameters: {study.best_params}")
