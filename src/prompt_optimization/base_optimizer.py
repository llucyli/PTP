"""
Base optimizer class for PTP experiments.
Contains shared logic for experiment setup, logging, and result saving.
"""
import json
import logging
import os
from src.llm_utils.base_llm_service import BaseLLMService
from abc import ABC
from dataclasses import asdict
from typing import Any, Optional

from .prompt_optimization_config import PromptOptimizationConfig
from .prompt_optmization_constants import (
    LOG_FILE,
    RESULTS_FILE,
)
from src.data_loader.data_loader import DataLoader
from src.data_loader.data_loader_constants import MAP_FROM_DATASET_NAME_TO_CONSTANTS, QuestionType
from src.llm_utils.llm_service_factory import LLMServiceFactory
from src.utils.experiment import get_new_experiment_data_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BaseOptimizer(ABC):
    """
    Abstract base class for prompt optimizers.
    
    Provides common functionality:
    - Data loader and LLM service initialization (in setup(), called by __init__)
    - Experiment directory setup
    - File logging setup/cleanup
    - Final result saving
    """
    
    def __init__(self, config: PromptOptimizationConfig, llm_service: Optional[BaseLLMService] = None):
        """
        Initialize optimizer and call setup().
        
        Args:
            config: PromptOptimizationConfig containing llm_config, data_loader_config,
                    and evaluation_config
            llm_service: Optional pre-initialized LLM service. If None or invalid,
                        a new service will be created based on config.llm_config.
                        Passing an existing service allows reuse across tasks (e.g., 
                        avoiding vLLM re-initialization overhead).
        """
        self.config = config
        self.experiment_dir: Optional[str] = None
        self.data_loader: Optional[DataLoader] = None
        self.llm_service = llm_service
        self._file_handler: Optional[logging.StreamHandler] = None
        
        # Setup data loader and LLM service (if not provided)
        self.setup()
    
    # ==================== Experiment Directory ====================
    
    def _setup_experiment_dir(self, experiment_base_dir: str):
        """
        Set up experiment directory.
        
        If config.experiment_dir is provided, use it directly.
        Otherwise, create a new experiment directory with timestamp.
        
        Args:
            experiment_base_dir: Base directory for experiment outputs (used only if
                                 config.experiment_dir is None)
        """
        if self.config.experiment_dir:
            # Use provided experiment_dir
            self.experiment_dir = self.config.experiment_dir
            os.makedirs(self.experiment_dir, exist_ok=True)
            logger.info(f"Using provided experiment directory: {self.experiment_dir}")
        else:
            # Create new experiment directory with timestamp
            self.experiment_dir = get_new_experiment_data_dir(
                experiment_dir=experiment_base_dir,
                dataset=self.config.data_loader_config.name,
                model=self.config.llm_config.model.model_id if self.config.llm_config.model else None
            )
            logger.info(f"Created experiment directory: {self.experiment_dir}")
    
    # ==================== File Logging ====================
    
    def _setup_file_logging(self):
        """Set up file handler to save logs to experiment directory."""
        if self.experiment_dir is None:
            return
        
        log_path = os.path.join(self.experiment_dir, LOG_FILE)
        
        # Open file with line buffering (buffering=1) so each line is written immediately
        # This ensures logs are saved even if the experiment crashes
        log_stream = open(log_path, mode='w', encoding='utf-8', buffering=1)
        self._file_handler = logging.StreamHandler(log_stream)
        self._file_handler.setLevel(logging.DEBUG)
        
        # Use same format as console logger
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self._file_handler.setFormatter(formatter)
        
        # Add to root logger - all child logs propagate here
        logging.getLogger().addHandler(self._file_handler)
        
        logger.info(f"Logging to file: {log_path}")
    
    def _cleanup_file_logging(self):
        """Remove file handler and close the log file."""
        if self._file_handler is not None:
            self._file_handler.flush()
            logging.getLogger().removeHandler(self._file_handler)
            
            # Close the underlying stream (file)
            if hasattr(self._file_handler, 'stream') and self._file_handler.stream:
                self._file_handler.stream.close()
            self._file_handler.close()
            self._file_handler = None
    
    # ==================== Setup (called in __init__) ====================
    
    def _is_valid_llm_service(self) -> bool:
        """Check if the current LLM service is valid and usable."""
        from src.llm_utils.base_llm_service import BaseLLMService
        return isinstance(self.llm_service, BaseLLMService)
    
    def setup(self):
        """
        Initialize data loader and LLM service.
        Called automatically by __init__().
        
        LLM service is only created if not already provided or invalid.
        """
        # Setup data loader
        self.data_loader = DataLoader(self.config.data_loader_config)
        self.data_loader.load()
        logger.info(f"Loaded dataset: {self.config.data_loader_config.name}")
        
        # Setup LLM service only if not provided or invalid
        if self._is_valid_llm_service():
            logger.info(f"Using provided LLM service (reusing existing instance)")
        else:
            self.llm_service = LLMServiceFactory.create(
                model=self.config.llm_config.model,
                config=self.config.llm_config,
                temperature=self.config.llm_config.temperature,
                max_tokens=self.config.llm_config.max_tokens,
            )
            logger.info(f"Initialized LLM service: {self.config.llm_config.model.model_id}")
    
    def _setup_experiment_run(self, experiment_base_dir: str):
        """
        Setup for a specific run: experiment directory and file logging.
        
        Args:
            experiment_base_dir: Base directory for experiment outputs
        """
        self._setup_experiment_dir(experiment_base_dir)
        self._setup_file_logging()
    
    # ==================== Question Type ====================
    
    def _get_question_type(self) -> QuestionType:
        """Get the question type for the current dataset."""
        dataset_name = self.config.data_loader_config.name.lower()
        # Look up in constants (case-insensitive)
        name_lookup = {k.lower(): k for k in MAP_FROM_DATASET_NAME_TO_CONSTANTS.keys()}
        canonical_name = name_lookup.get(dataset_name)
        if canonical_name:
            info = MAP_FROM_DATASET_NAME_TO_CONSTANTS[canonical_name]
            question_type = info.get("question_type", QuestionType.CONSTRAINED)
            return question_type
        return QuestionType.CONSTRAINED
    
    # ==================== Result Saving ====================
    
    def _save_final_results(self, eval_results: dict[str, Any]):
        """
        Save final results with evaluation metrics and full config.
        
        Args:
            eval_results: Dict with evaluation metrics from Evaluator
        """
        results = {
            "evaluation": eval_results,
            "config": {
                "llm_config": asdict(self.config.llm_config),
                "data_loader_config": asdict(self.config.data_loader_config),
            }
        }
        
        # Convert LLMModel enum to string for JSON serialization
        if "model" in results["config"]["llm_config"]:
            model = results["config"]["llm_config"]["model"]
            results["config"]["llm_config"]["model"] = str(model)
        
        output_path = os.path.join(self.experiment_dir, RESULTS_FILE)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved final results to: {output_path}")
    
