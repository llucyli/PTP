# Experiment execution modes
MODE_SEQUENTIAL = "sequential"
MODE_PARALLEL = "parallel"

VALID_EXPERIMENT_MODES = [MODE_SEQUENTIAL, MODE_PARALLEL]

# Default number of parallel workers
# 4-5 is a good balance: fast enough but avoids API rate limits
DEFAULT_NUM_WORKERS = 5
