# Dataset registry for PTP experiments
# Each dataset has: hf_id and optional subject (for MMMU)

# Main dataset registry
# Key: dataset name
# Value: dict with:
#   - hf_id: HuggingFace dataset ID
#   - train_split, test_split: split names to load
#     * If train_split == test_split: load that split and split it into train/test
#     * If different: load them separately
#   - label_column: column name for labels (for checking label existence)
#   - subtype: HuggingFace config/subset name (optional)
#   - image_columns: list of image column names (optional)
#   - filter_has_image: True=keep with image, False=keep without image (optional)
#   - choices_column: column name containing answer choices (optional)
#   - valid_labels: list of valid label values for filtering (optional)
#   - response_label_formatting_str: instruction for response format, appended to assembled_text (optional)
MAP_FROM_DATASET_NAME_TO_CONSTANTS = {
    "M3CoT": {
        "hf_id": "LightChen2333/M3CoT",
        "train_split": "train",
        "test_split": "test",
        "image_columns": ["image"],
        "text_columns": ["context", "question", "choices"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "choices",
        "valid_labels": ["A", "B", "C", "D"],
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "MathVision": {
        "hf_id": "MathLLMs/MathVision",
        "train_split": "test",
        "test_split": "test",  # Same -> will split (only test available)
        "image_columns": ["decoded_image"],
        "text_columns": ["question", "options"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "options",
    },
    "ScienceQA_text": {
        "hf_id": "derek-thomas/ScienceQA",
        "train_split": "train",
        "test_split": "test",
        "image_columns": ["image"],
        "text_columns": ["hint", "question", "choices"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "choices",
        "filter_has_image": False,  # Keep rows WITHOUT image
        "valid_labels": [0, 1, 2, 3],  # Integer indices
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "ScienceQA_image": {
        "hf_id": "derek-thomas/ScienceQA",
        "train_split": "train",
        "test_split": "test",
        "image_columns": ["image"],
        "text_columns": ["hint", "question", "choices"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "choices",
        "filter_has_image": True,  # Keep rows WITH image
        "valid_labels": [0, 1, 2, 3],  # Integer indices
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "A-OKVQA": {
        "hf_id": "HuggingFaceM4/A-OKVQA",
        "train_split": "train",
        "test_split": "test",
        "image_columns": ["image"],
        "text_columns": ["question", "choices"],  # For assembled_text
        "label_column": "correct_choice_idx",
        "choices_column": "choices",
        "valid_labels": [0, 1, 2, 3],  # Integer indices
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "AI2D": {
        "hf_id": "lmms-lab/ai2d",
        "train_split": "test",
        "test_split": "test",  # Same -> will split (only test available)
        "image_columns": ["image"],
        "text_columns": ["question", "options"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "options",
        "valid_labels": ["0", "1", "2", "3"],  # String indices
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "HellaSwag": {
        "hf_id": "Rowan/hellaswag",
        "train_split": "train",
        "test_split": "test",
        "image_columns": [],  # Text-only
        "text_columns": ["ctx", "endings"],  # For assembled_text
        "label_column": "label",
        "choices_column": "endings",
        "valid_labels": ["0", "1", "2", "3"],  # String indices
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "GQA": {
        "hf_id": "lmms-lab/GQA",
        "subtype": "train_balanced_instructions",
        "train_split": "train",
        "test_split": "train",  # Same -> will split (val has different subtype)
        "image_columns": [],
        "text_columns": ["question"],  # For assembled_text (short-answer VQA, no choices)
        "label_column": "answer",
        # No choices_column - open-ended VQA
        "valid_labels": ["yes", "no"],  # For balanced subset
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },
    "MathVista": {
        "hf_id": "AI4Math/MathVista",
        "train_split": "testmini",
        "test_split": "testmini",  # Same -> will split (no train available)
        "image_columns": ["decoded_image"],
        "text_columns": ["question", "choices", "query"],  # For assembled_text (query has format hint)
        "label_column": "answer",
        "choices_column": "choices",  # Can be None for free_form questions
        # No valid_labels - answers can be integers, floats, text, or letters
    },
    "BBEH": {
        "hf_id": "BBEH/bbeh",
        "train_split": "train",
        "test_split": "train",  # Same as train -> will split
        "image_columns": [],  # Text-only
        "text_columns": ["input"],  # For assembled_text
        "label_column": "target",
        "valid_labels": ["proved", "disproved", "(A)", "(B)", "(C)", "(D)", "(E)"],
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels} (no matter what choices given previously, just answer from the options here), and a detailed explanation for your answer.",
    },


    # ======================unused datasets======================
    # scienceqa should use text or image version
    # MMMU labeled data rows too few (test has answer='?')
    "ScienceQA": {
        "hf_id": "derek-thomas/ScienceQA",
        "train_split": "train",
        "test_split": "test",
        "image_columns": ["image"],
        "text_columns": ["hint", "question", "choices"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "choices",
        "valid_labels": [0, 1, 2, 3],
        "response_label_formatting_str": "Please respond with an answer from the following options: A, B, C, D, and a detailed explanation for your answer.",
    },
    # MMMU - random mixture of all subjects
    "MMMU": {
        "hf_id": "MMMU/MMMU",
        "train_split": "validation",
        "test_split": "validation",  # Same -> will split (test has no labels)
        "is_multi_subject": True,
        "image_columns": ["image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"],
        "text_columns": ["question", "options"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "options",
        "valid_labels": ["A", "B", "C", "D"],
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels}, and a detailed explanation for your answer.",
    },
    "MMMU_all": {
        "hf_id": "MMMU/MMMU",
        "train_split": "validation",
        "test_split": "validation",  # Same -> will split
        "is_multi_subject": True,
        "image_columns": ["image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"],
        "text_columns": ["question", "options"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "options",
        "valid_labels": ["A", "B", "C", "D"],
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels}, and a detailed explanation for your answer.",
    },
}

# MMMU subjects
MMMU_SUBJECTS = [
    "Accounting", "Agriculture", "Architecture_and_Engineering", "Art",
    "Art_Theory", "Basic_Medical_Science", "Biology", "Chemistry",
    "Clinical_Medicine", "Computer_Science", "Design", "Diagnostics_and_Laboratory_Medicine",
    "Economics", "Electronics", "Energy_and_Power", "Finance", "Geography",
    "History", "Literature", "Manage", "Marketing", "Materials", "Math",
    "Mechanical_Engineering", "Music", "Pharmacy", "Physics", "Psychology",  
    "Public_Health", "Sociology",
]

# Dynamically add MMMU_<Subject> entries (lowercase key for case-insensitivity)
for subject in MMMU_SUBJECTS:
    MAP_FROM_DATASET_NAME_TO_CONSTANTS[f"mmmu_{subject.lower()}"] = {
        "hf_id": "MMMU/MMMU",
        "train_split": "validation",
        "test_split": "validation",  # Same -> will split (test has no labels)
        "subject": subject,  # Keep original case for HF API
        "image_columns": ["image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"],
        "text_columns": ["question", "options"],  # For assembled_text
        "label_column": "answer",
        "choices_column": "options",
        "valid_labels": ["A", "B", "C", "D"],
        "response_label_formatting_str": "Please respond with an answer from the following options: {valid_labels}, and a detailed explanation for your answer.",
    }
