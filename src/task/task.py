"""
Task runner for PTP experiments.
Dispatches to appropriate optimizer based on mode.
"""
from typing import Any

from .task_constants import MODE_BASELINE, MODE_NAIVE, VALID_MODES
from src.prompt_optimization.baseline import BaselineOptimizer, BaselineConfig
from src.prompt_optimization.naive_optimization import NaiveOptimizer, NaiveOptimizationConfig
from src.data_loader.data_loader_config import DataLoaderConfig
from src.llm_utils.llm_config import LLMConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_task(config: dict[str, Any]) -> dict[str, Any]:
    """
    Run a task based on the mode specified in config.
    
    Args:
        config: Dict containing:
            - mode: "baseline" or "naive" (case insensitive)
            - llm_config: Dict with LLM configuration
            - data_loader_config: Dict with data loader configuration
            - naive_extra_instructions: (optional) Dict for naive mode
    
    Returns:
        Dict with results including accuracy and experiment_dir
    
    Raises:
        ValueError: If mode is not recognized
    """
    mode = config.get("mode", "").lower()
    
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: '{mode}'. Valid modes: {VALID_MODES}")
    
    logger.info(f"Running task in mode: {mode}")
    
    # Build LLM config (handles string-to-enum conversion for model)
    llm_config_data = config.get("llm_config", {})
    llm_config = LLMConfig.from_dict(llm_config_data)
    
    # Build data loader config
    data_loader_config_data = config.get("data_loader_config", {})
    data_loader_config = DataLoaderConfig(**data_loader_config_data)
    
    if mode == MODE_BASELINE:
        optimizer_config = BaselineConfig(
            llm_config=llm_config,
            data_loader_config=data_loader_config,
        )
        optimizer = BaselineOptimizer(optimizer_config)
        
    elif mode == MODE_NAIVE:
        naive_extra_instructions = config.get("naive_extra_instructions", None)
        if naive_extra_instructions:
            optimizer_config = NaiveOptimizationConfig(
                llm_config=llm_config,
                data_loader_config=data_loader_config,
                naive_extra_instructions=naive_extra_instructions,
            )
        else:
            optimizer_config = NaiveOptimizationConfig(
                llm_config=llm_config,
                data_loader_config=data_loader_config,
            )
        optimizer = NaiveOptimizer(optimizer_config)
    
    result = optimizer.run()
    logger.info(f"Task completed. Accuracy: {result['accuracy']:.2%}")
    
    return result
