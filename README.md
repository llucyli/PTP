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
| gpt-4o-mini | A-OKVQA | baseline | 40 | 0.70 |
| gpt-4o-mini | BBEH | baseline | 40 | 0.15 |
| gpt-4o-mini | A-OKVQA | naive | 40 | 0.65 |
| gpt-4o-mini | BBEH | naive | 40 | 0.075 |

## Experiment Analysis

Analysis of intermediate results for the three datasets with non-perfect accuracy:

**HellaSwag (75% baseline → 87.5% naive)**
- All errors are genuine prediction mistakes where the model selects the wrong continuation option
- Naive prompting with step-by-step reasoning improves accuracy by 12.5%

**A-OKVQA (70% baseline → 65% naive)**
- All errors are genuine prediction mistakes on visual knowledge questions
- Tasks require external world knowledge beyond image content
- Naive prompting did not improve performance

**BBEH (15% baseline → 7.5% naive)**
- 2 errors are format mismatches (`"e"` vs `"(e)"`) — fixable with relaxed matching
- Remaining 32/40 are genuine errors on complex logical reasoning
- The hardest dataset; even advanced prompting degrades performance