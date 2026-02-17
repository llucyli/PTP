# PTP

## Experiment Command

```python
python main.py --batch --experiment test

python main.py --batch --experiment experiment
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for recent updates and development progress.

## Experiment Data

See [experiment_data.md](experiment_data.md) for datasets introduction and experiment results.

See [raw_output](outputs) for raw output.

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