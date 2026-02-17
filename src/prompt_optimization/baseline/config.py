from dataclasses import dataclass, field
from ..config import PromptOptimizationConfig


@dataclass
class BaselineConfig(PromptOptimizationConfig):
    """Config for baseline and naive optimization experiments."""
    naive_extra_instructions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.naive_extra_instructions, dict):
            raise TypeError(f"naive_extra_instructions must be a dict, got {type(self.naive_extra_instructions)}")
        for key, value in self.naive_extra_instructions.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError(f"naive_extra_instructions must have str keys and values, got key={type(key)}, value={type(value)}")