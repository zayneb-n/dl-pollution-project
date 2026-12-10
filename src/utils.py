"""Shared helpers: project paths, configuration, seeds and environment info."""
import os
import platform
import random
from pathlib import Path

import numpy as np
import yaml

# Project root = parent folder of src/, so every path stays relative
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "config.yaml"
DATA_RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "splits"
MODELS = ROOT / "models"
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the YAML configuration file."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Fix every random generator so a run can be repeated."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf  # imported here so data-only scripts do not need TensorFlow
    tf.keras.utils.set_random_seed(seed)


def print_environment() -> None:
    """Print library versions and hardware, required in the report."""
    import sklearn
    import tensorflow as tf

    print("Python      :", platform.python_version())
    print("TensorFlow  :", tf.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("NumPy       :", np.__version__)
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU         :", gpus if gpus else "none (CPU only)")