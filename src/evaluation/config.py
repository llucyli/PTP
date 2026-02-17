from dataclasses import dataclass, field
from typing import Optional, Any
from src.llm_utils.llm_config import LLMConfig
from src.llm_utils.llm_model import LLMModel


from .constants import (
    QUESTION_PLACEHOLDER,
    LABEL_PLACEHOLDER,
    PREDICTION_PLACEHOLDER,
    RANK_MAX_PLACEHOLDER,
    BINARY_PREDICTION_COLUMN,
    RANKED_PREDICTION_COLUMN,
    REASONING_FIELD,
)

def _default_judge_llm_config() -> LLMConfig:
    """Factory function for default judge LLM config."""
    return LLMConfig(model=LLMModel.GPT_5_NANO)


DEFAULT_EVALUATION_PROMPT = f"""You are an expert evaluator. Your task is to judge whether a model's prediction correctly answers the given question.

## Question:
{{{QUESTION_PLACEHOLDER}}}

## Reference Answer (Ground Truth):
{{{LABEL_PLACEHOLDER}}}

## Model's Prediction:
{{{PREDICTION_PLACEHOLDER}}}

## Instructions:
1. Determine if the prediction is correct ({BINARY_PREDICTION_COLUMN}):
   - 1 if the prediction captures the essential meaning of the reference answer
   - 0 if the prediction is wrong, incomplete, or misleading

2. Rate the quality of the prediction ({RANKED_PREDICTION_COLUMN}):
   - Use a scale from 0 to {{{RANK_MAX_PLACEHOLDER}}}
   - 0 = completely wrong or irrelevant
   - {{{RANK_MAX_PLACEHOLDER}}} = perfect answer, matches the reference exactly
   - Consider partial credit for partially correct answers

## Response Format:
<json>
{{{{
    "{BINARY_PREDICTION_COLUMN}": 1 (for correct) or 0 (for incorrect),
    "{RANKED_PREDICTION_COLUMN}": <integer from 0 to {{{RANK_MAX_PLACEHOLDER}}}>,
    "{REASONING_FIELD}": "<brief explanation for your judgment>"
}}}}
</json>
"""


@dataclass
class EvaluationConfig:
    """Configuration for evaluation, including LLM-as-Judge settings."""
    
    # LLM config for LLM-as-Judge (used for open-ended evaluation)
    # Uses a cheaper/faster model by default for cost efficiency
    judge_llm_config: Optional[LLMConfig] = field(default_factory=_default_judge_llm_config)
    
    # Maximum rank number for ranked predictions (0 to rank_max)
    rank_max: int = 3
    
    # Evaluation prompt template with placeholders
    evaluation_prompt: str = DEFAULT_EVALUATION_PROMPT
    
    def __post_init__(self):
        """Validate fields and set default judge LLM config if not provided."""
        if self.judge_llm_config is None:
            # Default to a cheaper model for evaluation
            self.judge_llm_config = LLMConfig(
                model=LLMModel.GPT_5_NANO,
                max_tokens=1024,
                temperature=0.0,
            )
        if self.rank_max < 1:
            raise ValueError(f"rank_max must be >= 1, got {self.rank_max}")
        if not self.evaluation_prompt or not self.evaluation_prompt.strip():
            raise ValueError("evaluation_prompt must be a non-empty string")
    
    def format_prompt(self, question: str, label: str, prediction: str) -> str:
        """
        Format the evaluation prompt with actual values.
        
        Args:
            question: The original question/context
            label: The ground truth answer
            prediction: The model's prediction
        
        Returns:
            Formatted prompt string ready for LLM judge
        """
        return self.evaluation_prompt.format(**{
            QUESTION_PLACEHOLDER: question,
            LABEL_PLACEHOLDER: label,
            PREDICTION_PLACEHOLDER: prediction,
            RANK_MAX_PLACEHOLDER: self.rank_max,
        })
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvaluationConfig":
        """Create EvaluationConfig from a dictionary.
        
        Args:
            data: Dict with config values. 'judge_llm_config' can be a nested dict.
        
        Returns:
            EvaluationConfig instance
        """
        if not data:
            return cls()
        
        data = data.copy()
        
        # Convert nested judge_llm_config dict to LLMConfig
        if "judge_llm_config" in data and isinstance(data["judge_llm_config"], dict):
            data["judge_llm_config"] = LLMConfig.from_dict(data["judge_llm_config"])
        
        return cls(**data)

