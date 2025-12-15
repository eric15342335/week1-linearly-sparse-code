from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

_default_train_path = DATA_DIR / "train.csv"
_default_test_path = DATA_DIR / "test.csv"

TRAIN_PATH = _default_train_path if _default_train_path.exists() else PROJECT_ROOT / "train.csv"
TEST_PATH = _default_test_path if _default_test_path.exists() else PROJECT_ROOT / "test.csv"

OPTUNA_DB_PATH = PROJECT_ROOT / "optuna.db"
DB_URL = f"sqlite:///{OPTUNA_DB_PATH.as_posix()}"

N_FOLDS = 10
RANDOM_STATE = 42

N_FEATURES = 200
SPARSITY_THRESHOLD = 1e-5

OPTUNA_N_TRIALS = 1000
OPTUNA_PRUNER_P_THRESHOLD = 0.1
DEFAULT_STUDY_NAME = "linearly-sparse"
