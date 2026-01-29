from dataclasses import dataclass, field
from typing import Any
from src.llm_utils.llm_config import LLMConfig
from src.data_loader.data_loader_config import DataLoaderConfig


@dataclass
class PromptOptimizationConfig:
    """Composite config for prompt optimization experiments."""
    llm_config: LLMConfig = field(default_factory=LLMConfig)
    data_loader_config: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptOptimizationConfig":
        """Create config from nested dict/JSON.
        
        Example:
            config = PromptOptimizationConfig.from_dict({
                "llm_config": {"model": "gpt-4", "temperature": 0.7},
                "data_loader_config": {"name": "M3CoT", "seed": 123}
            })
        """
        llm_data = data.get("llm_config", {})
        data_loader_data = data.get("data_loader_config", {})
        
        return cls(
            llm_config=LLMConfig(**llm_data) if llm_data else LLMConfig(name="M3CoT"),
            data_loader_config=DataLoaderConfig(**data_loader_data) if data_loader_data else DataLoaderConfig(),
        )