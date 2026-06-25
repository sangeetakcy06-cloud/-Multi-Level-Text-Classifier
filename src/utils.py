import os
import sys
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
PLOTS_DIR = PROJECT_ROOT / "plots"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def get_data_raw_path(filename="academic_papers.csv"):
    return str(DATA_RAW / filename)


def get_data_processed_path(filename="preprocessed_data.csv"):
    return str(DATA_PROCESSED / filename)


def get_plot_path(filename):
    return str(PLOTS_DIR / filename)


def save_json(data, filepath):
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def load_json(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r") as f:
        return json.load(f)
