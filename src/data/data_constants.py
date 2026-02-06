import os

# Project Root (assuming this file is in src/data/)
# .../PTP/src/data/constants.py -> .../PTP/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Data Directories
DATA_DIR = os.path.join(PROJECT_ROOT, "src", "data")
PRE_EXPERIMENT_DATA_DIR = os.path.join(DATA_DIR, "pre_experiment_data")
EXPERIMENT_DATA_DIR = os.path.join(DATA_DIR, "experiment_data")
ORIGINAL_DATASETS_DIR = os.path.join(PRE_EXPERIMENT_DATA_DIR, "original_datasets")
PROCESSED_DATASETS_DIR = os.path.join(PRE_EXPERIMENT_DATA_DIR, "processed_datasets")