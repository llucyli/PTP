# Experiment Data

## Datasets Introduction

| Dataset | Introduction |
|---------|--------------|
| M3CoT | Multi-modal chain-of-thought reasoning with images and multiple-choice questions |
| MathVision | Mathematical problem solving with visual diagrams and competition-level problems |
| ScienceQA_text | Science questions without images, covering various scientific concepts |
| ScienceQA_image | Science questions with accompanying images and diagrams |
| A-OKVQA | Visual question answering requiring external world knowledge |
| AI2D | Science diagram understanding and reasoning |
| HellaSwag | Commonsense reasoning for sentence completion |
| GQA | Visual reasoning with yes/no questions about image content |
| MathVista | Mathematical reasoning with charts, plots, and visual math problems |
| BBEH | Big-Bench Extra Hard logical reasoning and problem solving |
| MMVet | Multi-modal veterinary visual question answering |
| MMVetv2 | Multi-modal veterinary VQA version 2 with multiple images |
| NLVR2 | Natural language visual reasoning with image pairs (True/False) |
| GeoBenchVLM | Geographic visual language model benchmark |
| BLINK | Visual perception benchmark with 14 subtypes |
| TextVQA | Visual question answering requiring text reading in images |
| DocVQA | Document visual question answering |
| InfographicVQA | Infographic visual question answering |
| VQAv2 | Visual question answering version 2 |
| Liar | Political statement truthfulness rating (6-way ordinal scale) |
| Ethos_binary | Hate speech detection with continuous scores (0.0-1.0) |
| ArSarcasm | Arabic tweet sarcasm detection (binary classification) |

## Experiment Results

| Model | Dataset | Dataset Summary | Question Type | Mode | Size | Accuracy |
|-------|---------|-----------------|---------------|------|------|----------|
| gpt-5-nano | M3CoT | Vision + Text | constrained | baseline | 100 | 1.00 |
| gpt-5-nano | ScienceQA_text | Text | constrained | baseline | 50 | 1.00 |
| gpt-5-nano | ScienceQA_text | Text | constrained | naive | 50 | 1.00 |
| gpt-5-nano | ScienceQA_image | Vision + Text | constrained | baseline | 50 | 1.00 |
| gpt-4o-mini | M3CoT | Vision + Text | constrained | baseline | 40 | 1.00 |
| gpt-4o-mini | MathVision | Vision + Math | constrained | baseline | 40 | 1.00 |
| gpt-4o-mini | ScienceQA_text | Text | constrained | baseline | 40 | 1.00 |
| gpt-4o-mini | HellaSwag | Text | constrained | baseline | 40 | 0.75 |
| gpt-4o-mini | HellaSwag | Text | constrained | naive | 40 | 0.875 |
| gpt-4o-mini | MathVista | Vision + Math | constrained | baseline | 40 | 1.00 |
| gpt-4o-mini | GQA | Vision + Text | categorical_close_ended | baseline | 40 | 1.00 |
| gpt-4o-mini | AI2D | Vision + Diagram | constrained | baseline | 40 | 1.00 |
| gpt-4o-mini | A-OKVQA | Vision + Knowledge | constrained | baseline | 40 | 0.70 |
| gpt-4o-mini | BBEH | Text | constrained | baseline | 40 | 0.15 |
| gpt-4o-mini | A-OKVQA | Vision + Knowledge | constrained | naive | 40 | 0.65 |
| gpt-4o-mini | BBEH | Text | constrained | naive | 40 | 0.075 |
| Pixtral-12B | M3CoT | Vision + Text | constrained | baseline | 40 | 0.775 |
