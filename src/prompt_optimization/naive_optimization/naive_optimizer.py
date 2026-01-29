"""
Naive optimizer for PTP experiments.
Evaluates test dataset with dataset-specific instructions added to prompts.
"""
import json
import re
import pandas as pd
from dataclasses import asdict
from typing import Any

from .naive_optimization_config import NaiveOptimizationConfig
from .naive_optimization_constants import (
    NAIVE_OPTIMIZATION_EXPERIMENT_DATA_DIR,
    INTERMEDIATE_RESULTS_FILE,
    RESULTS_FILE,
    ANSWER_FIELD,
    EXPLANATION_FIELD,
    RESPONSE_STR,
)
from src.data_loader.data_loader import DataLoader
from src.llm_utils.llm_service_factory import LLMServiceFactory
from src.utils.utils import get_new_experiment_data_dir
from src.utils.logger import get_logger

logger = get_logger(__name__)


class NaiveOptimizer:
    """Naive optimizer that evaluates test dataset with dataset-specific instructions."""
    
    def __init__(self, config: NaiveOptimizationConfig):
        """
        Initialize naive optimizer.
        
        Args:
            config: NaiveOptimizationConfig containing llm_config, data_loader_config, 
                    and naive_extra_instructions
        """
        self.config = config
        self.experiment_dir = None
        self.data_loader = None
        self.llm_service = None
    
    def _setup(self):
        """Set up experiment directory, data loader, and LLM service."""
        # Create experiment directory
        self.experiment_dir = get_new_experiment_data_dir(
            experiment_dir=NAIVE_OPTIMIZATION_EXPERIMENT_DATA_DIR,
            dataset=self.config.data_loader_config.name,
            model=self.config.llm_config.model.model_id if self.config.llm_config.model else None
        )
        logger.info(f"Created experiment directory: {self.experiment_dir}")
        
        # Initialize data loader and load data
        self.data_loader = DataLoader(self.config.data_loader_config)
        self.data_loader.load()
        logger.info(f"Loaded dataset: {self.config.data_loader_config.name}")
        
        # Initialize LLM service
        self.llm_service = LLMServiceFactory.create(
            model=self.config.llm_config.model,
            config=self.config.llm_config,
            temperature=self.config.llm_config.temperature,
            max_tokens=self.config.llm_config.max_tokens,
        )
        logger.info(f"Initialized LLM service: {self.config.llm_config.model.model_id}")
    
    def _get_extra_instruction(self) -> str:
        """
        Get the dataset-specific extra instruction.
        
        Returns:
            The instruction string for the current dataset, or empty string if not found.
        """
        dataset_name = self.config.data_loader_config.name
        instruction = self.config.naive_extra_instructions.get(dataset_name, "")
        if instruction:
            logger.info(f"Using extra instruction for dataset: {dataset_name}")
        else:
            logger.warning(f"No extra instruction found for dataset: {dataset_name}")
        return instruction
    
    def _prepare_conversations(self, test_dataset) -> list[tuple[str, list[tuple[str, Any]]]]:
        """
        Prepare conversations for batch_chat from test dataset.
        
        Adds extra instruction in front of the assembled text.
        
        Args:
            test_dataset: HuggingFace dataset with assembled_text and images columns
        
        Returns:
            List of (data_id, messages) tuples for batch_chat
        """
        extra_instruction = self._get_extra_instruction()
        dl_config = self.config.data_loader_config
        
        conversations = []
        for example in test_dataset:
            data_id = str(example[dl_config.data_id_column])
            assembled_text = example.get(dl_config.assembled_text_column, "")
            images = example.get(dl_config.images_column, [])
            
            # Add extra instruction in front of assembled text, then RESPONSE_STR at end
            if extra_instruction:
                prompt_text = f"{extra_instruction}\n\n{assembled_text}\n\n{RESPONSE_STR}"
            else:
                prompt_text = f"{assembled_text}\n\n{RESPONSE_STR}"
            
            # Create message tuple: (text, images or None)
            # If images is empty list, pass None; otherwise pass the images
            image_input = images if images else None
            messages = [(prompt_text, image_input)]
            
            conversations.append((data_id, messages))
        
        return conversations
    
    def _parse_response(self, response: str) -> dict[str, str]:
        """
        Parse LLM response to extract answer and explanation fields.
        
        Args:
            response: Raw LLM response string
        
        Returns:
            Dict with 'answer' and 'explanation' fields
        """
        result = {ANSWER_FIELD: "", EXPLANATION_FIELD: ""}
        
        if not response:
            return result
        
        # Try to extract JSON from <json>...</json> tags
        json_match = re.search(r'<json>\s*(.*?)\s*</json>', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
            try:
                parsed = json.loads(json_str)
                result[ANSWER_FIELD] = str(parsed.get(ANSWER_FIELD, ""))
                result[EXPLANATION_FIELD] = str(parsed.get(EXPLANATION_FIELD, ""))
                return result
            except json.JSONDecodeError:
                pass
        
        # Fallback: try to parse entire response as JSON
        try:
            parsed = json.loads(response)
            result[ANSWER_FIELD] = str(parsed.get(ANSWER_FIELD, ""))
            result[EXPLANATION_FIELD] = str(parsed.get(EXPLANATION_FIELD, ""))
            return result
        except json.JSONDecodeError:
            pass
        
        # Fallback: try to find JSON-like structure with regex
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                result[ANSWER_FIELD] = str(parsed.get(ANSWER_FIELD, ""))
                result[EXPLANATION_FIELD] = str(parsed.get(EXPLANATION_FIELD, ""))
                return result
            except json.JSONDecodeError:
                pass
        
        # Final fallback: return raw response as answer
        result[ANSWER_FIELD] = response.strip()
        return result
    
    def _calculate_accuracy(self, results_df: pd.DataFrame, label_column: str) -> float:
        """
        Calculate accuracy by comparing predicted answers to ground truth labels.
        
        Args:
            results_df: DataFrame with predictions and ground truth
            label_column: Name of the ground truth label column
        
        Returns:
            Accuracy as a float between 0 and 1
        """
        if len(results_df) == 0:
            return 0.0
        
        correct = 0
        for _, row in results_df.iterrows():
            predicted = str(row[ANSWER_FIELD]).strip().lower()
            ground_truth = str(row[label_column]).strip().lower()
            
            # Direct match
            if predicted == ground_truth:
                correct += 1
            # Check if predicted starts with ground truth (e.g., "A" matches "A. something")
            elif predicted.startswith(ground_truth):
                correct += 1
            # Check if ground truth is contained at start of predicted
            elif ground_truth and predicted.startswith(ground_truth[0]):
                # For single letter/digit answers
                if len(ground_truth) == 1:
                    correct += 1
        
        return correct / len(results_df)
    
    def _save_intermediate_results(self, test_dataset, responses: list[tuple[str, str]]):
        """
        Save intermediate results with original data and parsed responses.
        
        Args:
            test_dataset: Original test dataset
            responses: List of (data_id, response) tuples from LLM
        
        Returns:
            DataFrame with all results
        """
        import os
        
        dl_config = self.config.data_loader_config
        
        # Create response lookup by data_id
        response_lookup = {data_id: response for data_id, response in responses}
        
        # Build results rows
        rows = []
        for example in test_dataset:
            data_id = str(example[dl_config.data_id_column])
            raw_response = response_lookup.get(data_id, "")
            parsed = self._parse_response(raw_response)
            
            row = {
                dl_config.data_id_column: data_id,
                dl_config.assembled_text_column: example.get(dl_config.assembled_text_column, ""),
                dl_config.label_column: example.get(self.data_loader._get("label_column", dl_config.label_column), ""),
                "raw_response": raw_response,
                ANSWER_FIELD: parsed[ANSWER_FIELD],
                EXPLANATION_FIELD: parsed[EXPLANATION_FIELD],
            }
            rows.append(row)
        
        # Create DataFrame and save
        results_df = pd.DataFrame(rows)
        output_path = os.path.join(self.experiment_dir, INTERMEDIATE_RESULTS_FILE)
        results_df.to_csv(output_path, index=False)
        logger.info(f"Saved intermediate results to: {output_path}")
        
        return results_df
    
    def _save_final_results(self, accuracy: float):
        """
        Save final results with accuracy and full config.
        
        Args:
            accuracy: Calculated accuracy value
        """
        import os
        
        # Get the extra instruction used for this dataset
        extra_instruction = self._get_extra_instruction()
        
        results = {
            "accuracy": accuracy,
            "extra_instruction_used": extra_instruction,
            "config": {
                "llm_config": asdict(self.config.llm_config),
                "data_loader_config": asdict(self.config.data_loader_config),
                "naive_extra_instructions": self.config.naive_extra_instructions,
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
    
    def run(self) -> dict[str, Any]:
        """
        Run naive optimization evaluation.
        
        Returns:
            Dict with accuracy and experiment directory path
        """
        logger.info("Starting naive optimization evaluation...")
        
        # Setup
        self._setup()
        
        test_dataset = self.data_loader.test_dataset
        if test_dataset is None or len(test_dataset) == 0:
            raise ValueError("No test dataset available")
        
        logger.info(f"Evaluating {len(test_dataset)} test examples...")
        
        # Prepare conversations for batch_chat (with extra instructions)
        conversations = self._prepare_conversations(test_dataset)
        
        # Call LLM
        logger.info(f"Calling LLM for inference (model: {self.config.llm_config.model.model_id})...")
        responses = self.llm_service.batch_chat(conversations)
        logger.info(f"Received {len(responses)} responses")
        
        # Save intermediate results
        results_df = self._save_intermediate_results(test_dataset, responses)
        
        # Calculate accuracy
        label_column = self.data_loader._get("label_column", self.config.data_loader_config.label_column)
        accuracy = self._calculate_accuracy(results_df, label_column)
        logger.info(f"Accuracy: {accuracy:.2%}")
        
        # Save final results
        self._save_final_results(accuracy)
        
        return {
            "accuracy": accuracy,
            "experiment_dir": self.experiment_dir,
        }
