# PTP

## Experiment Command

```python
python main.py experiment_config/config.json
```

## Datasets Introduction

- **M3CoT** (Vision + Text): Multi-modal chain-of-thought reasoning with images and multiple-choice questions
- **MathVision** (Vision + Math): Mathematical problem solving with visual diagrams and competition-level problems
- **ScienceQA_text** (Text): Science questions without images, covering various scientific concepts
- **ScienceQA_image** (Vision + Text): Science questions with accompanying images and diagrams
- **A-OKVQA** (Vision + Knowledge): Visual question answering requiring external world knowledge
- **AI2D** (Vision + Diagram): Science diagram understanding and reasoning
- **HellaSwag** (Text): Commonsense reasoning for sentence completion
- **GQA** (Vision + Text): Visual reasoning with yes/no questions about image content
- **MathVista** (Vision + Math): Mathematical reasoning with charts, plots, and visual math problems
- **BBEH** (Text): Big-Bench Extra Hard logical reasoning and problem solving

## Experiment Results

| Model | Dataset | Mode | Size | Accuracy |
|-------|---------|------|------|----------|
| gpt-5-nano | M3CoT | baseline | 100 | 1.00 |
| gpt-5-nano | ScienceQA_text | baseline | 50 | 1.00 |
| gpt-5-nano | ScienceQA_text | naive | 50 | 1.00 |
| gpt-5-nano | ScienceQA_image | baseline | 50 | 1.00 |
| gpt-4o-mini | M3CoT | baseline | 40 | 1.00 |
| gpt-4o-mini | MathVision | baseline | 40 | 1.00 |
| gpt-4o-mini | ScienceQA_text | baseline | 40 | 1.00 |
| gpt-4o-mini | HellaSwag | baseline | 40 | 0.75 |
| gpt-4o-mini | HellaSwag | naive | 40 | 0.875 |
| gpt-4o-mini | MathVista | baseline | 40 | 1.00 |
| gpt-4o-mini | GQA | baseline | 40 | 1.00 |
| gpt-4o-mini | AI2D | baseline | 40 | 1.00 |