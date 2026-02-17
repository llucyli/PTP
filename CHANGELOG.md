# Changelog

## 2/6/2026

1. Added support for up to 27 datasets.
2. Changed dataset loading logic to faciliate weak models.
3. Added support for ranking and open-ended questions.
4. Added experiment routing logic for different tasks with different models and providers.
5. Added cluster llm service.
6. Added ll service caching accross multiple tasks.
7. Did experiments for llava 7b. It cannot follow json response format.
8. Experiments for pixtral 12b is on-going. 
9. Starting to add ptp and protegi.


## 2/13/2026
1. All experiment results live in src/data/experiment/data. Part of them have not been processed and reported.


## 2/16/2026
1. Add experiement results to experiment_results.md.
2. Refactor to use hydra for parameter and experiment management.
