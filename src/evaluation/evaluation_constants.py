# Column names for open-ended evaluation
BINARY_PREDICTION_COLUMN = "binary_prediction"
RANKED_PREDICTION_COLUMN = "ranked_prediction"
BINARY_LABEL_COLUMN = "binary_label"
RANKED_LABEL_COLUMN = "ranked_label"

# Metric keys for categorical evaluation
ACCURACY = "accuracy"
PRECISION_MICRO = "precision_micro"
RECALL_MICRO = "recall_micro"
F1_MICRO = "f1_micro"
PRECISION_MACRO = "precision_macro"
RECALL_MACRO = "recall_macro"
F1_MACRO = "f1_macro"

# Metric keys for ranking/regression evaluation
MAE = "mae"
MSE = "mse"
RMSE = "rmse"
SPEARMAN_CORR = "spearman_correlation"
PEARSON_CORR = "pearson_correlation"

# Prefixed metric keys for open-ended evaluation (overlapping fields)
BINARY_ACCURACY = "binary_accuracy"
RANKED_ACCURACY = "ranked_accuracy"

# Evaluation prompt placeholders
QUESTION_PLACEHOLDER = "question"
LABEL_PLACEHOLDER = "label"
PREDICTION_PLACEHOLDER = "prediction"
RANK_MAX_PLACEHOLDER = "rank_max"
REASONING_FIELD = "reasoning"

# LLM judge response field values
CORRECT_VALUE = "correct"
INCORRECT_VALUE = "incorrect"
