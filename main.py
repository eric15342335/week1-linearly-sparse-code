import argparse
from dataclasses import dataclass

import numpy as np
import optuna
from optuna.pruners import WilcoxonPruner
from optuna.samplers import TPESampler
from sklearn.linear_model import ElasticNet

from src.config import (
    DB_URL,
    DEFAULT_STUDY_NAME,
    OPTUNA_N_TRIALS,
    OPTUNA_PRUNER_P_THRESHOLD,
    RANDOM_STATE,
    SPARSITY_THRESHOLD,
    TEST_PATH,
    TRAIN_PATH,
)
from src.data import load_data, load_test_data, preprocess_data
from src.model import enforce_sparsity
from src.objective import objective
from src.utils import create_submission_file, set_global_seed, setup_logging


@dataclass(frozen=True)
class Arguments:
    study_name: str
    number_of_trials: int
    random_state: int
    sparsity_threshold: float
    storage_url: str
    pruner_p_threshold: float


def _parse_arguments() -> Arguments:
    argument_parser = argparse.ArgumentParser(description="Linearly Sparse: ElasticNet + Optuna (TPE + Wilcoxon).")
    argument_parser.add_argument("--study-name", default=DEFAULT_STUDY_NAME)
    argument_parser.add_argument("--n-trials", type=int, default=OPTUNA_N_TRIALS)
    argument_parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    argument_parser.add_argument("--sparsity-threshold", type=float, default=SPARSITY_THRESHOLD)
    argument_parser.add_argument("--storage", default=DB_URL)
    argument_parser.add_argument("--p-threshold", type=float, default=OPTUNA_PRUNER_P_THRESHOLD)

    parsed_namespace = argument_parser.parse_args()
    return Arguments(
        study_name=str(parsed_namespace.study_name),
        number_of_trials=int(parsed_namespace.n_trials),
        random_state=int(parsed_namespace.seed),
        sparsity_threshold=float(parsed_namespace.sparsity_threshold),
        storage_url=str(parsed_namespace.storage),
        pruner_p_threshold=float(parsed_namespace.p_threshold),
    )


def main() -> None:
    arguments = _parse_arguments()

    logger = setup_logging()
    set_global_seed(arguments.random_state)

    training_features, target_values = load_data(TRAIN_PATH)
    _test_identifiers, test_features = load_test_data(TEST_PATH)

    study = optuna.create_study(
        study_name=arguments.study_name,
        storage=arguments.storage_url,
        sampler=TPESampler(seed=arguments.random_state),
        pruner=WilcoxonPruner(p_threshold=arguments.pruner_p_threshold),
        direction="minimize",
        load_if_exists=True,
    )

    logger.info("Starting optimization...")
    study.optimize(
        lambda trial: objective(
            trial,
            training_features,
            target_values,
            study_name=arguments.study_name,
            save_trial_artifacts=True,
            sparsity_threshold=arguments.sparsity_threshold,
        ),
        n_trials=arguments.number_of_trials,
    )

    best_params = study.best_params
    logger.info(f"Best score: {study.best_value:.6f}")
    logger.info(f"Best params: {best_params}")

    scaled_training_features, scaled_test_features, _scaler = preprocess_data(training_features, test_features)

    best_model = ElasticNet(
        alpha=float(best_params["alpha"]),
        l1_ratio=float(best_params["l1_ratio"]),
        max_iter=5000,
        tol=1e-4,
        random_state=arguments.random_state,
    )
    best_model.fit(scaled_training_features, target_values)

    final_weights = enforce_sparsity(best_model.coef_, threshold=arguments.sparsity_threshold)
    best_model.coef_ = final_weights

    test_predictions = scaled_test_features @ final_weights + best_model.intercept_
    submission_path = create_submission_file(final_weights, np.asarray(test_predictions), filename="submission")
    logger.info(f"Saved submission to: {submission_path}")


if __name__ == "__main__":
    main()
