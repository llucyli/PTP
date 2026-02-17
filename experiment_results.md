# Experiment Data

## Datasets Introduction

| Dataset         | Introduction                                                                     |
| --------------- | -------------------------------------------------------------------------------- |
| M3CoT           | Multi-modal chain-of-thought reasoning with images and multiple-choice questions |
| MathVision      | Mathematical problem solving with visual diagrams and competition-level problems |
| ScienceQA_text  | Science questions without images, covering various scientific concepts           |
| ScienceQA_image | Science questions with accompanying images and diagrams                          |
| A-OKVQA         | Visual question answering requiring external world knowledge                     |
| AI2D            | Science diagram understanding and reasoning                                      |
| HellaSwag       | Commonsense reasoning for sentence completion                                    |
| GQA             | Visual reasoning with yes/no questions about image content                       |
| MathVista       | Mathematical reasoning with charts, plots, and visual math problems              |
| BBEH            | Big-Bench Extra Hard logical reasoning and problem solving                       |
| MMVet           | Multi-modal veterinary visual question answering                                 |
| MMVetv2         | Multi-modal veterinary VQA version 2 with multiple images                        |
| NLVR2           | Natural language visual reasoning with image pairs (True/False)                  |
| GeoBenchVLM     | Geographic visual language model benchmark                                       |
| BLINK           | Visual perception benchmark with 14 subtypes                                     |
| TextVQA         | Visual question answering requiring text reading in images                       |
| DocVQA          | Document visual question answering                                               |
| InfographicVQA  | Infographic visual question answering                                            |
| VQAv2           | Visual question answering version 2                                              |
| Liar            | Political statement truthfulness rating (6-way ordinal scale)                    |
| Ethos_binary    | Hate speech detection with continuous scores (0.0-1.0)                           |
| ArSarcasm       | Arabic tweet sarcasm detection (binary classification)                           |

## Experiment Results

| Model       | Dataset         | Dataset Summary    | Question Type           | Mode     | Size | Eval_Model  | Accuracy | F1_Macro | MAE   | Spearman | Pearson |
| ----------- | --------------- | ------------------ | ----------------------- | -------- | ---- | ----------- | -------- | -------- | ----- | -------- | ------- |
| gpt-5-nano  | M3CoT           | Vision + Text      | constrained             | baseline | 100  | -           | 1.00     | -        | -     | -        | -       |
| gpt-5-nano  | ScienceQA_text  | Text               | constrained             | baseline | 50   | -           | 1.00     | -        | -     | -        | -       |
| gpt-5-nano  | ScienceQA_text  | Text               | constrained             | naive    | 50   | -           | 1.00     | -        | -     | -        | -       |
| gpt-5-nano  | ScienceQA_image | Vision + Text      | constrained             | baseline | 50   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | M3CoT           | Vision + Text      | constrained             | baseline | 40   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | MathVision      | Vision + Math      | constrained             | baseline | 40   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | ScienceQA_text  | Text               | constrained             | baseline | 40   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | HellaSwag       | Text               | constrained             | baseline | 40   | -           | 0.75     | -        | -     | -        | -       |
| gpt-4o-mini | HellaSwag       | Text               | constrained             | naive    | 40   | -           | 0.875    | -        | -     | -        | -       |
| gpt-4o-mini | MathVista       | Vision + Math      | constrained             | baseline | 40   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | GQA             | Vision + Text      | categorical_close_ended | baseline | 40   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | AI2D            | Vision + Diagram   | constrained             | baseline | 40   | -           | 1.00     | -        | -     | -        | -       |
| gpt-4o-mini | A-OKVQA         | Vision + Knowledge | constrained             | baseline | 40   | -           | 0.70     | -        | -     | -        | -       |
| gpt-4o-mini | BBEH            | Text               | constrained             | baseline | 40   | -           | 0.15     | -        | -     | -        | -       |
| gpt-4o-mini | A-OKVQA         | Vision + Knowledge | constrained             | naive    | 40   | -           | 0.65     | -        | -     | -        | -       |
| gpt-4o-mini | BBEH            | Text               | constrained             | naive    | 40   | -           | 0.075    | -        | -     | -        | -       |
| Pixtral-12B | M3CoT           | Vision + Text      | constrained             | baseline | 40   | -           | 0.775    | -        | -     | -        | -       |
| Pixtral-12B | M3CoT           | Vision + Text      | constrained             | naive    | 40   | -           | 0.80     | -        | -     | -        | -       |
| Pixtral-12B | MathVision      | Vision + Math      | constrained             | baseline | 40   | -           | 0.275    | -        | -     | -        | -       |
| Pixtral-12B | MathVision      | Vision + Math      | constrained             | naive    | 40   | -           | 0.275    | -        | -     | -        | -       |
| Pixtral-12B | ScienceQA_text  | Text               | constrained             | baseline | 40   | -           | 0.70     | -        | -     | -        | -       |
| Pixtral-12B | ScienceQA_text  | Text               | constrained             | naive    | 40   | -           | 0.70     | -        | -     | -        | -       |
| Pixtral-12B | ScienceQA_image | Vision + Text      | constrained             | baseline | 40   | -           | 0.40     | -        | -     | -        | -       |
| Pixtral-12B | ScienceQA_image | Vision + Text      | constrained             | naive    | 40   | -           | 0.65     | -        | -     | -        | -       |
| Pixtral-12B | A-OKVQA         | Vision + Knowledge | constrained             | baseline | 40   | -           | 0.20     | -        | -     | -        | -       |
| Pixtral-12B | A-OKVQA         | Vision + Knowledge | constrained             | naive    | 40   | -           | 0.35     | -        | -     | -        | -       |
| Pixtral-12B | AI2D            | Vision + Diagram   | constrained             | baseline | 40   | -           | 0.30     | -        | -     | -        | -       |
| Pixtral-12B | AI2D            | Vision + Diagram   | constrained             | naive    | 40   | -           | 0.35     | -        | -     | -        | -       |
| Pixtral-12B | HellaSwag       | Text               | constrained             | baseline | 40   | -           | 0.00     | -        | -     | -        | -       |
| Pixtral-12B | HellaSwag       | Text               | constrained             | naive    | 40   | -           | 0.125    | -        | -     | -        | -       |
| Pixtral-12B | GQA_categorical | Vision + Text      | categorical_close_ended | baseline | 21   | -           | 0.381    | 0.326    | -     | -        | -       |
| Pixtral-12B | GQA_categorical | Vision + Text      | categorical_close_ended | naive    | 21   | -           | 0.381    | 0.326    | -     | -        | -       |
| Pixtral-12B | GQA_open_ended  | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.25     | -        | -     | -        | -       |
| Pixtral-12B | GQA_open_ended  | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.25     | -        | -     | -        | -       |
| Pixtral-12B | MathVista       | Vision + Math      | constrained             | baseline | 40   | -           | 0.25     | -        | -     | -        | -       |
| Pixtral-12B | MathVista       | Vision + Math      | constrained             | naive    | 40   | -           | 0.275    | -        | -     | -        | -       |
| Pixtral-12B | BBEH            | Text               | constrained             | baseline | 40   | -           | 0.40     | -        | -     | -        | -       |
| Pixtral-12B | BBEH            | Text               | constrained             | naive    | 40   | -           | 0.40     | -        | -     | -        | -       |
| Pixtral-12B | MMVet           | Vision + Text      | constrained             | baseline | 12   | -           | 0.75     | -        | -     | -        | -       |
| Pixtral-12B | MMVet           | Vision + Text      | constrained             | naive    | 12   | -           | 0.75     | -        | -     | -        | -       |
| Pixtral-12B | MMVet           | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.55     | -        | -     | -        | -       |
| Pixtral-12B | MMVet           | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.55     | -        | -     | -        | -       |
| Pixtral-12B | MMVetv2         | Vision + Text      | constrained             | baseline | 6    | -           | 0.333    | -        | -     | -        | -       |
| Pixtral-12B | MMVetv2         | Vision + Text      | constrained             | naive    | 6    | -           | 0.333    | -        | -     | -        | -       |
| Pixtral-12B | MMVetv2         | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.575    | -        | -     | -        | -       |
| Pixtral-12B | MMVetv2         | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.575    | -        | -     | -        | -       |
| Pixtral-12B | NLVR2           | Vision + Text      | categorical_close_ended | baseline | 40   | -           | 0.85     | 0.850    | -     | -        | -       |
| Pixtral-12B | NLVR2           | Vision + Text      | categorical_close_ended | naive    | 40   | -           | 0.85     | 0.850    | -     | -        | -       |
| Pixtral-12B | GeoBenchVLM     | Vision + Text      | constrained             | baseline | 40   | -           | 0.375    | -        | -     | -        | -       |
| Pixtral-12B | GeoBenchVLM     | Vision + Text      | constrained             | naive    | 40   | -           | 0.375    | -        | -     | -        | -       |
| Pixtral-12B | BLINK           | Vision + Text      | constrained             | baseline | 40   | -           | 0.00     | -        | -     | -        | -       |
| Pixtral-12B | BLINK           | Vision + Text      | constrained             | naive    | 40   | -           | 0.00     | -        | -     | -        | -       |
| Pixtral-12B | TextVQA         | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.875    | -        | -     | -        | -       |
| Pixtral-12B | TextVQA         | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.875    | -        | -     | -        | -       |
| Pixtral-12B | DocVQA          | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.925    | -        | -     | -        | -       |
| Pixtral-12B | DocVQA          | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.925    | -        | -     | -        | -       |
| Pixtral-12B | InfographicVQA  | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.50     | -        | -     | -        | -       |
| Pixtral-12B | InfographicVQA  | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.50     | -        | -     | -        | -       |
| Pixtral-12B | VQAv2           | Vision + Text      | open_ended              | baseline | 40   | gpt-4o-mini | 0.80     | -        | -     | -        | -       |
| Pixtral-12B | VQAv2           | Vision + Text      | open_ended              | naive    | 40   | gpt-4o-mini | 0.825    | -        | -     | -        | -       |
| Pixtral-12B | Liar            | Text               | ranking                 | baseline | 1267 | -           | 0.258    | -        | 1.231 | 0.349    | 0.351   |
| Pixtral-12B | Liar            | Text               | ranking                 | naive    | 1267 | -           | 0.257    | -        | 1.228 | 0.353    | 0.355   |
| Pixtral-12B | Ethos_binary    | Text               | ranking                 | baseline | 200  | -           | 0.845    | -        | 0.187 | 0.806    | 0.787   |
| Pixtral-12B | Ethos_binary    | Text               | ranking                 | naive    | 200  | -           | 0.845    | -        | 0.187 | 0.806    | 0.787   |
| Pixtral-12B | ArSarcasm       | Text               | categorical_close_ended | baseline | 2110 | -           | 0.842    | 0.673    | -     | -        | -       |
| Pixtral-12B | ArSarcasm       | Text               | categorical_close_ended | naive    | 2110 | -           | 0.842    | 0.673    | -     | -        | -       |
