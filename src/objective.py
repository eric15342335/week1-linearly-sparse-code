import random
from typing import Any

import numpy as np
import optuna
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

from src.config import N_FEATURES, N_FOLDS, RANDOM_STATE, SPARSITY_THRESHOLD
from src.data import preprocess_data
from src.model import enforce_sparsity, get_model
from src.utils import save_artifact


def calculate_custom_score(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
    weights: np.ndarray,
    number_of_features: int = N_FEATURES,
) -> float:
    mean_squared_error_value = mean_squared_error(true_values, predicted_values)
    number_of_nonzero_weights = int(np.count_nonzero(weights))
    penalty_value = 2.0 * ((number_of_nonzero_weights / number_of_features) ** 2)
    return float(mean_squared_error_value + penalty_value)


def objective(
    trial: optuna.Trial,
    feature_matrix: np.ndarray,
    target_values: np.ndarray,
    *,
    study_name: str | None = None,
    save_trial_artifacts: bool = True,
    sparsity_threshold: float = SPARSITY_THRESHOLD,
) -> float:
    cross_validator = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_scores: list[float] = []
    pruned_early = False

    folds = list(enumerate(cross_validator.split(feature_matrix, target_values)))
    random.shuffle(folds)

    for fold_index, (training_indices, validation_indices) in folds:
        training_features = feature_matrix[training_indices]
        validation_features = feature_matrix[validation_indices]
        training_targets = target_values[training_indices]
        validation_targets = target_values[validation_indices]

        scaled_training_features, scaled_validation_features, _scaler = preprocess_data(
            training_features,
            validation_features,
        )

        model = get_model(trial)
        model.fit(scaled_training_features, training_targets)

        sparse_weights = enforce_sparsity(model.coef_, threshold=sparsity_threshold)
        validation_predictions = scaled_validation_features @ sparse_weights + model.intercept_

        fold_score = calculate_custom_score(validation_targets, validation_predictions, sparse_weights)
        fold_scores.append(fold_score)

        trial.report(fold_score, step=fold_index)
        if trial.should_prune():
            pruned_early = True
            break

    mean_score = float(np.mean(fold_scores))

    if save_trial_artifacts and study_name:
        scaled_full_features, _unused_scaled, scaler = preprocess_data(feature_matrix, feature_matrix)

        full_model = get_model(trial)
        full_model.fit(scaled_full_features, target_values)

        full_sparse_weights = enforce_sparsity(full_model.coef_, threshold=sparsity_threshold)
        full_model.coef_ = full_sparse_weights

        trial.set_user_attr("pruned_early", pruned_early)
        trial.set_user_attr("mean_score", mean_score)
        trial.set_user_attr("nonzero_weights", int(np.count_nonzero(full_sparse_weights)))

        metrics: dict[str, Any] = {
            "mean_score": mean_score,
            "fold_scores": fold_scores,
            "pruned_early": pruned_early,
            "params": dict(trial.params),
            "sparsity_threshold": sparsity_threshold,
            "nonzero_weights": int(np.count_nonzero(full_sparse_weights)),
        }
        save_artifact(study_name, trial.number, {"model": full_model, "scaler": scaler}, metrics)

    return mean_score
