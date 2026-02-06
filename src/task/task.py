"""
Task runner for PTP experiments.
Dispatches to appropriate optimizer based on mode.
"""
from typing import Any

from .task_constants import OptimizationMode
from src.prompt_optimization.baseline import BaselineOptimizer, BaselineConfig
from src.data_loader.data_loader_config import DataLoaderConfig
from src.llm_utils.llm_config import LLMConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_task(config: dict[str, Any], llm_service=None) -> dict[str, Any]:
    """
    Run a task based on the mode specified in config.
    
    Args:
        config: Dict containing:
            - mode: "baseline" or "naive" (case insensitive)
            - llm_config: Dict with LLM configuration
            - data_loader_config: Dict with data loader configuration
            - naive_extra_instructions: (optional) Dict for naive mode
        llm_service: Optional pre-initialized LLM service to reuse.
            Passing an existing service avoids re-initialization overhead
            (especially for vLLM models on cluster).
    
    Returns:
        Dict with results including accuracy and experiment_dir
    
    Raises:
        ValueError: If mode is not recognized
    """
    mode_str = config.get("mode", "").lower()
    
    # Convert string to enum
    try:
        mode = OptimizationMode(mode_str)
    except ValueError:
        valid_modes = [m.value for m in OptimizationMode]
        raise ValueError(f"Unknown mode: '{mode_str}'. Valid modes: {valid_modes}")
    
    logger.info(f"Running task in mode: {mode.value}")
    
    # Build LLM config (handles string-to-enum conversion for model)
    llm_config_data = config.get("llm_config", {})
    llm_config = LLMConfig.from_dict(llm_config_data)
    
    # Build data loader config
    data_loader_config_data = config.get("data_loader_config", {})
    data_loader_config = DataLoaderConfig(**data_loader_config_data)
    
    # Build optimizer config with optional naive instructions
    naive_extra_instructions = config.get("naive_extra_instructions", None)
    if naive_extra_instructions:
        optimizer_config = BaselineConfig(
            llm_config=llm_config,
            data_loader_config=data_loader_config,
            naive_extra_instructions=naive_extra_instructions,
        )
    else:
        optimizer_config = BaselineConfig(
            llm_config=llm_config,
            data_loader_config=data_loader_config,
        )
    
    optimizer = BaselineOptimizer(optimizer_config, llm_service=llm_service)
    
    # Run appropriate method based on mode
    if mode == OptimizationMode.BASELINE:
        result = optimizer.run_baseline()
    elif mode == OptimizationMode.NAIVE:
        result = optimizer.run_naive_optimization()
    
    eval_results = result.get("evaluation", {})
    if "accuracy" in eval_results:
        logger.info(f"Task completed. Accuracy: {eval_results['accuracy']:.2%}")
    else:
        logger.info(f"Task completed. Results: {eval_results}")
    
    return result
