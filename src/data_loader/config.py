from dataclasses import dataclass
from typing import Optional


@dataclass
class DataLoaderConfig:
    """Configuration for loading a dataset."""
    name: str
    training_dataset_size_limit: int = 200
    test_dataset_size_limit: int = 200
    num_inspect_examples: int = 1

    sample_size: Optional[int] = None  # None = load all
    seed: int = 42
    test_dataset_ratio: float = 0.3
    label_existent_ratio_limit: float = 0.1
    # Column names
    data_id_column: str = "data_id"
    assembled_text_column: str = "assembled_text"
    images_column: str = "images"
    text_column: str = "text"
    label_column: str = "label"

    def __post_init__(self):
        if self.training_dataset_size_limit <= 0:
            raise ValueError(f"training_dataset_size_limit must be > 0, got {self.training_dataset_size_limit}")
        if self.test_dataset_size_limit <= 0:
            raise ValueError(f"test_dataset_size_limit must be > 0, got {self.test_dataset_size_limit}")
        if self.num_inspect_examples < 0:
            raise ValueError(f"num_inspect_examples must be >= 0, got {self.num_inspect_examples}")
        if self.sample_size is not None and self.sample_size <= 0:
            raise ValueError(f"sample_size must be > 0 or None, got {self.sample_size}")
        if not (0.0 < self.test_dataset_ratio < 1.0):
            raise ValueError(f"test_dataset_ratio must be in (0, 1), got {self.test_dataset_ratio}")
        if not (0.0 <= self.label_existent_ratio_limit <= 1.0):
            raise ValueError(f"label_existent_ratio_limit must be in [0, 1], got {self.label_existent_ratio_limit}")