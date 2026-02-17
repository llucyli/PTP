from dataclasses import dataclass, field
from typing import Any, Optional
from src.llm_utils.llm_config import LLMConfig
from src.data_loader.config import DataLoaderConfig
from src.evaluation.config import EvaluationConfig


@dataclass
class PromptOptimizationConfig:
    """Composite config for prompt optimization experiments."""
    llm_config: LLMConfig = field(default_factory=LLMConfig)
    data_loader_config: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    evaluation_config: EvaluationConfig = field(default_factory=EvaluationConfig)
    experiment_dir: Optional[str] = None  # If provided, use this instead of creating new

    def __post_init__(self):
        if not isinstance(self.llm_config, LLMConfig):
            raise TypeError(f"llm_config must be LLMConfig, got {type(self.llm_config)}")
        if not isinstance(self.data_loader_config, DataLoaderConfig):
            raise TypeError(f"data_loader_config must be DataLoaderConfig, got {type(self.data_loader_config)}")
        if not isinstance(self.evaluation_config, EvaluationConfig):
            raise TypeError(f"evaluation_config must be EvaluationConfig, got {type(self.evaluation_config)}")
        if self.experiment_dir is not None and not self.experiment_dir.strip():
            raise ValueError("experiment_dir must be a non-empty string or None")
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptOptimizationConfig":
        """Create config from nested dict/JSON.
        
        Example:
            config = PromptOptimizationConfig.from_dict({
                "llm_config": {"model": "gpt-4", "temperature": 0.7},
                "data_loader_config": {"name": "M3CoT", "seed": 123},
                "evaluation_config": {"use_llm_judge": True}
            })
        """
        llm_data = data.get("llm_config", {})
        data_loader_data = data.get("data_loader_config", {})
        evaluation_data = data.get("evaluation_config", {})
        experiment_dir = data.get("experiment_dir")
        
        return cls(
            llm_config=LLMConfig.from_dict(llm_data) if llm_data else LLMConfig(),
            data_loader_config=DataLoaderConfig(**data_loader_data) if data_loader_data else DataLoaderConfig(),
            evaluation_config=EvaluationConfig.from_dict(evaluation_data) if evaluation_data else EvaluationConfig(),
            experiment_dir=experiment_dir,
        )