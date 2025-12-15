import json
import logging
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.logging import RichHandler

from src.config import MODELS_DIR, RANDOM_STATE


def setup_logging(log_level: int = logging.INFO) -> logging.Logger:
    console = Console()
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
        force=True,
    )
    return logging.getLogger("linearly-sparse")


def set_global_seed(random_state: int = RANDOM_STATE) -> None:
    random.seed(random_state)
    np.random.seed(random_state)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if isinstance(value, (np.integer, np.floating)):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {str(key): _to_jsonable(inner_value) for key, inner_value in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(inner_value) for inner_value in value]

    return str(value)


def save_artifact(
    study_name: str,
    trial_number: int,
    model: Any,
    metrics: dict[str, Any],
    models_directory: Path = MODELS_DIR,
) -> tuple[Path, Path]:
    artifact_directory = models_directory / f"parameters-{study_name}"
    artifact_directory.mkdir(parents=True, exist_ok=True)

    model_path = artifact_directory / f"trial-{trial_number:04d}.pkl"
    metrics_path = artifact_directory / f"trial-{trial_number:04d}.json"

    with model_path.open("wb") as model_file:
        pickle.dump(model, model_file, protocol=pickle.HIGHEST_PROTOCOL)

    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(_to_jsonable(metrics), metrics_file, indent=2, sort_keys=True)

    return model_path, metrics_path


def create_submission_file(weights: np.ndarray, predictions: np.ndarray, filename: str) -> Path:
    number_of_predictions = len(predictions)
    repeated_weights = np.tile(weights, (number_of_predictions, 1))

    submission_data: dict[str, Any] = {
        "id": np.arange(1, number_of_predictions + 1),
        "y_pred": predictions,
    }

    for weight_index in range(len(weights)):
        submission_data[f"w{weight_index + 1}"] = repeated_weights[:, weight_index]

    submission_dataframe = pd.DataFrame(submission_data)
    submission_path = Path(f"{filename}.csv")
    submission_dataframe.to_csv(submission_path, index=False)
    return submission_path
