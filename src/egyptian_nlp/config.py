from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED_DATA = REPO_ROOT / "data" / "seed" / "train.csv"
MODEL_DIR = Path(os.environ.get("ENLP_MODEL_DIR", REPO_ROOT / "models"))
MLFLOW_TRACKING_URI = os.environ.get("ENLP_MLFLOW_URI", f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
EXPERIMENT = os.environ.get("ENLP_EXPERIMENT", "egyptian-dialect")
