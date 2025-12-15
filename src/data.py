from pathlib import Path
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _get_sorted_feature_columns(column_names: Iterable[str]) -> list[str]:
    feature_columns: list[tuple[int, str]] = []
    for column_name in column_names:
        if not column_name.startswith("x"):
            continue

        suffix = column_name[1:]
        if not suffix.isdigit():
            continue

        feature_index = int(suffix)
        feature_columns.append((feature_index, column_name))

    feature_columns.sort(key=lambda pair: pair[0])
    return [column_name for _feature_index, column_name in feature_columns]


def load_data(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load training data from CSV and return (features, targets)."""
    dataframe = pd.read_csv(path)
    if "y" not in dataframe.columns:
        raise ValueError(f"Expected training data to contain target column 'y'. Got: {list(dataframe.columns)}")

    feature_columns = _get_sorted_feature_columns(dataframe.columns)
    if not feature_columns:
        raise ValueError("No feature columns found. Expected columns named like x1..x200.")

    feature_matrix = dataframe[feature_columns].to_numpy(dtype=float)
    target_values = dataframe["y"].to_numpy(dtype=float)
    return feature_matrix, target_values


def load_test_data(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load test data from CSV and return (identifiers, features)."""
    dataframe = pd.read_csv(path)

    if "id" in dataframe.columns:
        identifiers = dataframe["id"].to_numpy(dtype=int)
    else:
        identifiers = np.arange(1, len(dataframe) + 1, dtype=int)

    feature_columns = _get_sorted_feature_columns(dataframe.columns)
    if not feature_columns:
        raise ValueError("No feature columns found. Expected columns named like x1..x200.")

    feature_matrix = dataframe[feature_columns].to_numpy(dtype=float)
    return identifiers, feature_matrix


def preprocess_data(
    training_features: np.ndarray,
    other_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit a StandardScaler on training_features and transform both arrays."""
    scaler = StandardScaler()
    scaled_training_features = scaler.fit_transform(training_features)
    scaled_other_features = scaler.transform(other_features)
    return scaled_training_features, scaled_other_features, scaler
