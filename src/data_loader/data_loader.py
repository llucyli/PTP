"""
Unified DataLoader for PTP experiments.
Loads train and test datasets from HuggingFace.
"""
from datasets import load_dataset, concatenate_datasets
from typing import Any
import logging

from .data_loader_constants import MAP_FROM_DATASET_NAME_TO_CONSTANTS, MMMU_SUBJECTS
from .data_loader_config import DataLoaderConfig
from ..utils.logger import get_logger

# Silence verbose HTTP logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("datasets").setLevel(logging.WARNING)

logger = get_logger(__name__)


class DataLoader:
    
    # Build case-insensitive lookup (lowercase key -> original key)
    _name_lookup = {k.lower(): k for k in MAP_FROM_DATASET_NAME_TO_CONSTANTS.keys()}
    
    def __init__(self, config: DataLoaderConfig):
        self.config = config
        self.train_dataset = None
        self.test_dataset = None
        
        # Case-insensitive name matching
        name_lower = config.name.lower()
        if name_lower not in self._name_lookup:
            raise ValueError(f"Unknown dataset: {config.name}. Available: {list(MAP_FROM_DATASET_NAME_TO_CONSTANTS.keys())}")
        
        self._canonical_name = self._name_lookup[name_lower]
        self._info = MAP_FROM_DATASET_NAME_TO_CONSTANTS[self._canonical_name]
    
    def _get(self, key: str, default=None):
        """Get value from dataset info with optional default."""
        return self._info.get(key, default)
    
    def _filter_by_image_presence(self, dataset):
        """Filter dataset by image presence based on filter_has_image setting."""
        filter_has_image = self._get("filter_has_image")
        if dataset is None or filter_has_image is None:
            return dataset
        
        image_cols = self._get("image_columns", ["image"])
        keep_with_image = filter_has_image
        
        def has_image(example):
            for col in image_cols:
                if col in example and example[col] is not None:
                    return True
            return False
        
        if keep_with_image:
            # Keep rows WITH image
            filtered = dataset.filter(has_image)
            logger.info(f"Filtered to rows WITH image: {len(dataset)} -> {len(filtered)}")
        else:
            # Keep rows WITHOUT image
            filtered = dataset.filter(lambda x: not has_image(x))
            logger.info(f"Filtered to rows WITHOUT image: {len(dataset)} -> {len(filtered)}")
        
        return filtered
    
    def _check_label_existence_ratio(self, dataset) -> float:
        """Check the ratio of valid (non-empty, non-None, non-'?') labels in a dataset."""
        if dataset is None or len(dataset) == 0:
            return 0.0
        
        label_col = self._get("label_column", self.config.label_column)
        if label_col not in dataset.column_names:
            logger.warning(f"Label column '{label_col}' not found in dataset columns: {dataset.column_names}")
            return 0.0
        
        valid_count = 0
        for item in dataset:
            label_value = item.get(label_col)
            # Check if label is valid (not None, not empty string, not '?')
            if label_value is not None and label_value != '' and label_value != '?':
                valid_count += 1
        
        ratio = valid_count / len(dataset)
        return ratio
    
    def _filter_by_valid_labels(self, dataset):
        """Filter dataset to keep only rows with valid labels.
        
        Uses 'valid_labels' from config if defined. If not defined, no filtering.
        """
        valid_labels = self._get("valid_labels")
        if dataset is None or valid_labels is None:
            return dataset
        
        label_col = self._get("label_column", self.config.label_column)
        if label_col not in dataset.column_names:
            return dataset
        
        valid_set = set(valid_labels)
        original_len = len(dataset)
        
        def has_valid_label(example):
            label = example.get(label_col)
            return label in valid_set
        
        filtered = dataset.filter(has_valid_label)
        if len(filtered) < original_len:
            logger.info(f"Filtered by valid_labels ({valid_labels}): {original_len} -> {len(filtered)}")
        
        return filtered
    
    def _filter_by_choices_presence(self, dataset):
        """Filter dataset to keep only rows where choices_column has a value.
        
        Uses 'choices_column' from config. If not defined, no filtering.
        Excludes rows where choices is: None, empty list, empty string, or "[]".
        """
        choices_col = self._get("choices_column")
        if dataset is None or choices_col is None:
            return dataset
        
        if choices_col not in dataset.column_names:
            return dataset
        
        original_len = len(dataset)
        
        def has_choices(example):
            choices = example.get(choices_col)
            if choices is None:
                return False
            if isinstance(choices, list) and len(choices) == 0:
                return False
            if isinstance(choices, str) and (choices == "" or choices == "[]"):
                return False
            return True
        
        filtered = dataset.filter(has_choices)
        if len(filtered) < original_len:
            logger.info(f"Filtered by choices_column presence ({choices_col}): {original_len} -> {len(filtered)}")
        
        return filtered
    
    def _add_data_ids(self, dataset, start_id: int = 0):
        """Add sequential data_id column to dataset. IDs are stored as strings."""
        if dataset is None:
            return None, start_id
        
        # Add sequential IDs as strings
        ids = [str(i) for i in range(start_id, start_id + len(dataset))]
        dataset = dataset.add_column(self.config.data_id_column, ids)
        next_id = start_id + len(dataset)
        return dataset, next_id
    
    @staticmethod
    def _format_value(value) -> str:
        """Format a value for text assembly. Handles lists, None, etc."""
        if value is None:
            return ""
        if isinstance(value, list):
            # Format list as numbered options: "A. option1\nB. option2\n..."
            if len(value) == 0:
                return ""
            formatted = []
            for i, item in enumerate(value):
                letter = chr(ord('A') + i)  # A, B, C, D, ...
                formatted.append(f"{letter}. {item}")
            return "\n".join(formatted)
        return str(value)
    
    def _assemble_text(self, dataset):
        """Assemble text from specified columns into assembled_text column.
        
        Format: "column_name1: value1\ncolumn_name2: value2\n..."
        Appends response_label_formatting_str at the end if defined.
        """
        text_cols = self._get("text_columns", [])
        if dataset is None or len(text_cols) == 0:
            return dataset
        
        format_value = self._format_value  # Capture reference for closure
        response_format_str = self._get("response_label_formatting_str", "")
        assembled_text_col = self.config.assembled_text_column  # Capture for closure
        
        # Interpolate {valid_labels} if present
        if response_format_str and "{valid_labels}" in response_format_str:
            valid_labels = self._get("valid_labels", [])
            valid_labels_str = ", ".join(str(v) for v in valid_labels)
            response_format_str = response_format_str.replace("{valid_labels}", valid_labels_str)
        
        def assemble_row(example):
            parts = []
            for col in text_cols:
                if col in example:
                    value = format_value(example[col])
                    if value:  # Only include non-empty values
                        parts.append(f"{col}: {value}")
            
            assembled = "\n".join(parts)
            
            # Append response formatting instruction if defined
            if response_format_str:
                assembled = f"{assembled}\n\n{response_format_str}"
            
            return {assembled_text_col: assembled}
        
        dataset = dataset.map(assemble_row)
        return dataset
    
    def _assemble_images(self, dataset):
        """Assemble images from image_columns into a single 'images' column as a list.
        
        Collects all non-None images from the specified image columns into a list.
        """
        img_cols = self._get("image_columns", ["image"])
        if dataset is None or len(img_cols) == 0:
            return dataset
        
        images_col = self.config.images_column  # Capture for closure
        
        def assemble_row(example):
            images = []
            for col in img_cols:
                if col in example and example[col] is not None:
                    images.append(example[col])
            return {images_col: images}
        
        dataset = dataset.map(assemble_row)
        return dataset
    
    def _standardize_label_column(self, dataset):
        """Standardize the label column name.
        
        Renames the dataset-specific label column (e.g., 'target', 'correct_choice_idx')
        to the standardized config.label_column (default: 'label').
        """
        if dataset is None:
            return dataset
        
        source_col = self._get("label_column", self.config.label_column)
        target_col = self.config.label_column
        
        # Only rename if source and target are different and source exists
        if source_col != target_col and source_col in dataset.column_names:
            dataset = dataset.rename_column(source_col, target_col)
            logger.info(f"Standardized label column: '{source_col}' -> '{target_col}'")
        
        return dataset
    
    def _load_split(self, split: str):
        """Load a specific split from HuggingFace."""
        hf_id = self._info["hf_id"]
        subject = self._get("subject")
        subtype = self._get("subtype")
        
        if self._get("is_multi_subject", False):
            # Load all MMMU subjects and concatenate
            all_datasets = []
            for subj in MMMU_SUBJECTS:
                ds = load_dataset(hf_id, subj, split=split)
                all_datasets.append(ds)
            dataset = concatenate_datasets(all_datasets)
        elif subject:
            dataset = load_dataset(hf_id, subject, split=split)
        elif subtype:
            dataset = load_dataset(hf_id, subtype, split=split)
        else:
            dataset = load_dataset(hf_id, split=split)
        
        # Apply image presence filter if configured
        dataset = self._filter_by_image_presence(dataset)
        return dataset
    
    def load(self):
        """Load train and test datasets.
        
        Logic:
        - If train_split == test_split: load that split and split into train/test
        - If train_split != test_split: load them separately
        - Check label existence ratio, resplit from train if labels are insufficient
        - Apply size limits
        """
        logger.info(f"Loading {self.config.name} (ID: {self._info['hf_id']}, subject: {self._get('subject')})...")
        
        try:
            train_split = self._get("train_split", "train")
            test_split = self._get("test_split", "test")
            seed = self.config.seed
            test_ratio = self.config.test_dataset_ratio
            label_ratio_limit = self.config.label_existent_ratio_limit
            
            if train_split == test_split:
                # Same split -> load once and split into train/test
                dataset = self._load_split(train_split)
                logger.info(f"Loaded {train_split}: {len(dataset)} examples")
                
                split_result = dataset.train_test_split(test_size=test_ratio, seed=seed)
                self.train_dataset = split_result["train"]
                self.test_dataset = split_result["test"]
                logger.info(f"Split into train ({len(self.train_dataset)}) and test ({len(self.test_dataset)})")
            else:
                # Different splits -> load separately
                self.train_dataset = self._load_split(train_split)
                logger.info(f"Loaded train ({train_split}): {len(self.train_dataset)} examples")
                
                self.test_dataset = self._load_split(test_split)
                logger.info(f"Loaded test ({test_split}): {len(self.test_dataset)} examples")
            
            # Check label existence ratio in test dataset
            # If labels are missing/insufficient, resplit from train only (discard unlabeled test)
            if self.test_dataset is not None and self.train_dataset is not None:
                label_ratio = self._check_label_existence_ratio(self.test_dataset)
                logger.info(f"Test label existence ratio: {label_ratio:.2%} (limit: {label_ratio_limit:.0%})")
                
                if label_ratio < label_ratio_limit:
                    logger.warning(f"Test labels below threshold ({label_ratio:.2%} < {label_ratio_limit:.0%}), resplitting from train only")
                    # Only use train data for resplit (discard unlabeled test data)
                    split_result = self.train_dataset.train_test_split(test_size=test_ratio, seed=seed)
                    self.train_dataset = split_result["train"]
                    self.test_dataset = split_result["test"]
                    logger.info(f"Resplit train into train ({len(self.train_dataset)}) and test ({len(self.test_dataset)})")
            
            # Filter by valid_labels before size limiting (if defined)
            self.train_dataset = self._filter_by_valid_labels(self.train_dataset)
            self.test_dataset = self._filter_by_valid_labels(self.test_dataset)
            
            # Filter by choices_column presence before size limiting (if defined)
            self.train_dataset = self._filter_by_choices_presence(self.train_dataset)
            self.test_dataset = self._filter_by_choices_presence(self.test_dataset)
            
            # Apply dataset size limits (after filtering)
            if self.train_dataset and len(self.train_dataset) > self.config.training_dataset_size_limit:
                self.train_dataset = self.train_dataset.shuffle(seed=seed).select(range(self.config.training_dataset_size_limit))
                logger.info(f"Limited train to {self.config.training_dataset_size_limit} examples")
            if self.test_dataset and len(self.test_dataset) > self.config.test_dataset_size_limit:
                self.test_dataset = self.test_dataset.shuffle(seed=seed).select(range(self.config.test_dataset_size_limit))
                logger.info(f"Limited test to {self.config.test_dataset_size_limit} examples")
            
            # Add sequential data IDs to both train and test (train: 0 to N-1, test: N to N+M-1)
            self.train_dataset, next_id = self._add_data_ids(self.train_dataset, start_id=0)
            self.test_dataset, _ = self._add_data_ids(self.test_dataset, start_id=next_id)
            logger.info(f"Added {self.config.data_id_column} column (train: 0-{next_id-1}, test: {next_id}-{next_id + len(self.test_dataset) - 1})")
            
            # Assemble text from specified columns (with response format instruction if defined)
            text_cols = self._get("text_columns", [])
            if text_cols:
                self.train_dataset = self._assemble_text(self.train_dataset)
                self.test_dataset = self._assemble_text(self.test_dataset)
                response_fmt = self._get("response_label_formatting_str")
                if response_fmt:
                    logger.info(f"Assembled {self.config.assembled_text_column} from columns: {text_cols} (+ response format instruction)")
                else:
                    logger.info(f"Assembled {self.config.assembled_text_column} from columns: {text_cols}")
            
            # Assemble images from image_columns into a list
            img_cols = self._get("image_columns", ["image"])
            if img_cols:
                self.train_dataset = self._assemble_images(self.train_dataset)
                self.test_dataset = self._assemble_images(self.test_dataset)
                logger.info(f"Assembled {self.config.images_column} from columns: {img_cols}")
            
            # Standardize label column name
            self.train_dataset = self._standardize_label_column(self.train_dataset)
            self.test_dataset = self._standardize_label_column(self.test_dataset)
            
        except Exception as e:
            logger.error(f"Failed to load {self.config.name}: {e}")
            raise
    
    def inspect(self) -> dict[str, Any]:
        """Inspect the dataset schema and show sample examples."""
        if self.test_dataset is None:
            self.load()
        
        # Use test for inspection, fall back to train
        ds = self.test_dataset if self.test_dataset else self.train_dataset
        if ds is None:
            raise ValueError(f"No dataset loaded for {self.config.name}")
        
        num_examples = self.config.num_inspect_examples
        
        return {
            "name": self.config.name,
            "hf_id": self._info["hf_id"],
            "subject": self._get("subject"),
            "train_size": len(self.train_dataset) if self.train_dataset else 0,
            "test_size": len(self.test_dataset) if self.test_dataset else 0,
            "columns": list(ds.column_names),
            "features": {k: str(v) for k, v in ds.features.items()},
            "samples": [ds[i] for i in range(min(num_examples, len(ds)))],
        }
    
    def print_inspect(self):
        """Print inspection results in a readable format."""
        info = self.inspect()
        num_examples = self.config.num_inspect_examples
        
        print("\n" + "=" * 60)
        print(f"DATASET: {info['name']}")
        print("=" * 60)
        print(f"HF ID: {info['hf_id']}")
        print(f"Subject: {info['subject']}")
        print(f"Train Size: {info['train_size']}")
        print(f"Test Size: {info['test_size']}")
        print(f"\nColumns ({len(info['columns'])}):")
        for col in info['columns']:
            print(f"  - {col}: {info['features'].get(col, 'unknown')}")
        
        print(f"\nSample Examples ({num_examples}):")
        for i, sample in enumerate(info['samples']):
            print(f"\n--- Example {i+1} ---")
            for key, value in sample.items():
                print(f"  {key}: {value}")
        print("\n")


def get_available_datasets() -> list[str]:
    return list(MAP_FROM_DATASET_NAME_TO_CONSTANTS.keys())


def get_mmmu_subjects() -> list[str]:
    return MMMU_SUBJECTS
