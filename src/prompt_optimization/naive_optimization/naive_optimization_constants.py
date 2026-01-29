from src.data.data_constants import EXPERIMENT_DATA_DIR
import os

NAIVE_OPTIMIZATION_EXPERIMENT_DATA_DIR = os.path.join(EXPERIMENT_DATA_DIR, "naive_optimization_experiment_data")

INTERMEDIATE_RESULTS_FILE = "intermediate_results.csv"
RESULTS_FILE = "results.json"
ANSWER_FIELD = "answer"
EXPLANATION_FIELD = "explanation"

# Response instruction with actual field names interpolated
RESPONSE_STR = f"""
Please respond in a json format.
<json>
{{
    "{ANSWER_FIELD}": "the answer",
    "{EXPLANATION_FIELD}": "the explanation"
}}
</json>
"""
