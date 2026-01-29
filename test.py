"""
Test script to inspect multiple datasets.
"""
from src.data_loader import DataLoader, DataLoaderConfig

# All datasets to be used for PTP experiments
ALL_DATASETS = [
    # Multimodal datasets
    "M3CoT",
    "MathVista",
    "ScienceQA_text",
    "ScienceQA_image",
    "MathVision",
    "AI2D",
    "GQA",
    "A-OKVQA",
    # Text-only datasets
    "BBEH",
    "HellaSwag",
]

# Datasets to test (change this to test specific datasets)
DATASETS_TO_TEST = ["M3CoT",
    "MathVista",
    "ScienceQA_text",
    "ScienceQA_image",
    "MathVision"] # Test MMMU (multi-image) and BBEH (text-only)


def main():
    for name in DATASETS_TO_TEST:
        print(f"\n{'='*60}")
        print(f"Testing: {name}")
        print('='*60)
        try:
            config = DataLoaderConfig(name=name)
            loader = DataLoader(config)
            loader.print_inspect()
        except Exception as e:
            print(f"ERROR loading {name}: {e}")


if __name__ == "__main__":
    main()