from dataclasses import dataclass
from typing import Optional


@dataclass
class DataLoaderConfig:
    """Configuration for loading a dataset."""
    name: str
    training_dataset_size_limit: int = 200
    test_dataset_size_limit: int = 200
    num_inspect_examples: int = 3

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