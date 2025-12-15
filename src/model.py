import numpy as np
import optuna
from sklearn.linear_model import ElasticNet

from src.config import RANDOM_STATE, SPARSITY_THRESHOLD


def get_model(trial: optuna.Trial) -> ElasticNet:
    regularization_strength = trial.suggest_float("alpha", 1e-5, 100.0, log=True)
    l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)

    return ElasticNet(
        alpha=regularization_strength,
        l1_ratio=l1_ratio,
        max_iter=5000,
        tol=1e-4,
        random_state=RANDOM_STATE,
    )


def enforce_sparsity(weights: np.ndarray, threshold: float = SPARSITY_THRESHOLD) -> np.ndarray:
    sparse_weights = np.array(weights, copy=True)
    sparse_weights[np.abs(sparse_weights) < threshold] = 0.0
    return sparse_weights
