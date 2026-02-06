from enum import Enum


class OptimizationMode(str, Enum):
    """Optimization modes for prompt optimization experiments."""
    BASELINE = "baseline"
    NAIVE = "naive"
    # Future modes:
    # GRADIENT = "gradient"
    # BEAM_SEARCH = "beam_search"
