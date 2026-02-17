#!/usr/bin/env python3
"""
Main entry point for PTP experiments.

Single task (Hydra):
    python main.py mode=baseline data_loader.name=BBEH
    python main.py mode=naive llm=pixtral_12b data_loader.name=M3CoT

Batch experiment (preset):
    python main.py --batch --experiment test
    python main.py --batch --experiment cluster
    python main.py --batch --experiment full --overrides llm.temperature=0.7

Batch experiment (CLI cross-product):
    python main.py --batch -m baseline naive -d BBEH M3CoT -t 40 -l pixtral_12b -w 10
"""
import argparse
import sys
import os


import hydra
from omegaconf import DictConfig, OmegaConf
from hydra import compose, initialize_config_dir

from src.experiment import run_task, Experiment, ExperimentConfig, run_experiment
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ======================== Single Task (Hydra) ========================

@hydra.main(config_path="conf", config_name="config", version_base=None)
def run_single(cfg: DictConfig) -> None:
    """Run a single task via Hydra."""
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    task_config = OmegaConf.to_container(cfg, resolve=True)

    try:
        result = run_task(task_config)

        eval_results = result.get("evaluation", {})
        accuracy = eval_results.get("accuracy", "N/A")
        task_name = f"{cfg.mode}_{cfg.data_loader.name}_{cfg.llm.model}"

        if isinstance(accuracy, float):
            logger.info(f"✓ {task_name}: {accuracy:.2%}")
        else:
            logger.info(f"✓ {task_name}: {accuracy}")

    except Exception as e:
        logger.error(f"Task failed: {e}")
        sys.exit(1)


# ======================== Batch Experiment ========================

def run_batch() -> None:
    """Run a batch of tasks with smart parallel scheduling via Experiment class.
    
    Each task can have its own mode, dataset, llm, test_size, etc.
    Supports two YAML formats:
      1. Explicit tasks list (per-task control):
            tasks:
              - dataset: BBEH
                mode: baseline
              - dataset: M3CoT
                mode: naive
                llm: pixtral_12b     # per-task override
      2. Cross-product shorthand (legacy):
            modes: [baseline, naive]
            datasets: [BBEH, M3CoT]
    """
    import yaml

    parser = argparse.ArgumentParser(description="PTP batch experiment")
    parser.add_argument("--experiment", "-e", default=None,
                        help="Experiment preset name from conf/experiment/ (e.g., test, full, cluster)")
    parser.add_argument("--mode", "-m", nargs="+", default=None,
                        help="Modes (e.g., baseline naive). CLI shorthand for cross-product.")
    parser.add_argument("--dataset", "-d", nargs="+", default=None,
                        help="Dataset names (e.g., BBEH M3CoT). CLI shorthand for cross-product.")
    parser.add_argument("--llm", "-l", default=None,
                        help="LLM config preset. Overrides all tasks.")
    parser.add_argument("--test-size", "-t", type=int, default=None,
                        help="Override test_dataset_size_limit for all tasks.")
    parser.add_argument("--workers", "-w", type=int, default=None,
                        help="Max parallel API workers.")
    parser.add_argument("--overrides", nargs="*", default=[],
                        help="Extra Hydra overrides (e.g., llm.temperature=0.7)")
    args = parser.parse_args()

    # Load shared defaults from conf/experiment/default.yaml
    conf_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conf")
    default_path = os.path.join(conf_dir, "experiment", "default.yaml")
    with open(default_path) as f:
        defaults = yaml.safe_load(f) or {}

    # Load preset if specified, merge on top of defaults
    if args.experiment:
        preset_path = os.path.join(conf_dir, "experiment", f"{args.experiment}.yaml")
        if not os.path.exists(preset_path):
            logger.error(f"Experiment preset not found: {preset_path}")
            sys.exit(1)
        with open(preset_path) as f:
            preset = yaml.safe_load(f) or {}
        defaults.update(preset)
        logger.info(f"Loaded experiment preset: {args.experiment}")

    # Resolve worker counts
    api_workers = args.workers or defaults.get("api_workers", 5)
    cluster_workers = defaults.get("cluster_workers", 2)

    # Build task definitions: either explicit list or cross-product
    if "tasks" in defaults:
        # Explicit task list — each entry has its own mode, dataset, optional overrides
        task_defs = defaults["tasks"]
    elif args.mode and args.dataset:
        # CLI cross-product shorthand
        task_defs = [
            {"dataset": d, "mode": m}
            for m in args.mode for d in args.dataset
        ]
    elif "modes" in defaults and "datasets" in defaults:
        # Legacy cross-product from YAML
        task_defs = [
            {"dataset": d, "mode": m}
            for m in defaults["modes"] for d in defaults["datasets"]
        ]
    else:
        logger.error("Must provide tasks list in preset, or --mode and --dataset for cross-product")
        sys.exit(1)

    # Build Hydra configs for each task
    default_llm = args.llm or defaults.get("llm", "gpt_4o_mini")
    default_test_size = args.test_size if args.test_size is not None else defaults.get("test_size")
    tasks = []

    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        for task_def in task_defs:
            mode = task_def["mode"]
            dataset = task_def["dataset"]
            llm = task_def.get("llm", default_llm)
            test_size = task_def.get("test_size", default_test_size)

            overrides = [
                f"mode={mode}",
                f"llm={llm}",
                f"data_loader.name={dataset}",
            ]
            if test_size is not None:
                overrides.append(f"data_loader.test_dataset_size_limit={test_size}")
            overrides.extend(args.overrides)

            cfg = compose(config_name="config", overrides=overrides)
            tasks.append(OmegaConf.to_container(cfg, resolve=True))

    logger.info(f"Batch: {len(tasks)} tasks")

    # Delegate to Experiment class
    exp = Experiment(num_api_workers=api_workers, num_cluster_workers=cluster_workers)

    exp.add_tasks(tasks)
    results = exp.run()

    # Print final status
    success_count = sum(1 for r in results if r.get("status") == "success")
    failed_count = len(results) - success_count
    logger.info(f"Batch complete: {success_count} succeeded, {failed_count} failed")

    if failed_count > 0:
        sys.exit(1)


# ======================== Entry Point ========================

if __name__ == "__main__":
    if "--batch" in sys.argv:
        sys.argv.remove("--batch")
        run_batch()
    elif "--legacy" in sys.argv:
        idx = sys.argv.index("--legacy")
        config_path = sys.argv[idx + 1]
        run_experiment(config_path)
    else:
        run_single()
