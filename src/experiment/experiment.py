"""
Experiment runner for PTP.
Runs multiple tasks from a JSON config file.
"""
import json
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from .experiment_constants import MODE_SEQUENTIAL, MODE_PARALLEL, VALID_EXPERIMENT_MODES, DEFAULT_NUM_WORKERS
from src.task import run_task
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_experiment(config_path: str) -> list[dict[str, Any]]:
    """
    Run an experiment from a JSON config file.
    
    Args:
        config_path: Path to JSON config file containing:
            - mode: "sequential" or "parallel" (default: sequential)
            - num_workers: Max parallel workers (default: 5, only used in parallel mode)
            - tasks: List of task configs (each has mode, llm_config, data_loader_config)
    
    Returns:
        List of results from each task
    """
    logger.info(f"Loading experiment config from: {config_path}")
    
    with open(config_path, "r") as f:
        config = json.load(f)
    
    experiment_mode = config.get("mode", MODE_SEQUENTIAL).lower()
    if experiment_mode not in VALID_EXPERIMENT_MODES:
        raise ValueError(f"Unknown experiment mode: '{experiment_mode}'. Valid modes: {VALID_EXPERIMENT_MODES}")
    
    num_workers = config.get("num_workers", DEFAULT_NUM_WORKERS)
    
    tasks = config.get("tasks", [])
    if not tasks:
        logger.warning("No tasks found in config")
        return []
    
    logger.info(f"Running {len(tasks)} tasks in {experiment_mode} mode")
    
    if experiment_mode == MODE_SEQUENTIAL:
        return _run_sequential(tasks)
    else:
        logger.info(f"Using {num_workers} parallel workers")
        return _run_parallel(tasks, num_workers)


def _run_sequential(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run tasks one by one."""
    results = []
    for i, task_config in enumerate(tasks):
        task_name = _get_task_name(task_config, i)
        logger.info(f"[{i+1}/{len(tasks)}] Starting task: {task_name}")
        try:
            result = run_task(task_config)
            result["task_name"] = task_name
            result["status"] = "success"
            results.append(result)
            logger.info(f"[{i+1}/{len(tasks)}] Completed: {task_name} - Accuracy: {result.get('accuracy', 'N/A')}")
        except Exception as e:
            logger.error(f"[{i+1}/{len(tasks)}] Failed: {task_name} - {e}")
            results.append({
                "task_name": task_name,
                "status": "failed",
                "error": str(e),
            })
    return results


def _run_parallel(tasks: list[dict[str, Any]], num_workers: int) -> list[dict[str, Any]]:
    """Run tasks in parallel using threads with limited concurrency."""
    results = []
    total = len(tasks)
    
    def run_single_task(idx: int, task_config: dict) -> dict:
        task_name = _get_task_name(task_config, idx)
        logger.info(f"[{idx+1}/{total}] Starting task: {task_name}")
        try:
            result = run_task(task_config)
            result["task_name"] = task_name
            result["status"] = "success"
            logger.info(f"[{idx+1}/{total}] Completed: {task_name} - Accuracy: {result.get('accuracy', 'N/A')}")
            return result
        except Exception as e:
            logger.error(f"[{idx+1}/{total}] Failed: {task_name} - {e}")
            return {
                "task_name": task_name,
                "status": "failed",
                "error": str(e),
            }
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(run_single_task, i, task): i
            for i, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            results.append(future.result())
    
    # Sort by original order
    results.sort(key=lambda x: tasks.index(
        next(t for i, t in enumerate(tasks) if _get_task_name(t, i) == x["task_name"])
    ) if "task_name" in x else 0)
    
    return results


def _get_task_name(task_config: dict, index: int) -> str:
    """Generate a descriptive name for a task."""
    mode = task_config.get("mode", "unknown")
    dataset = task_config.get("data_loader_config", {}).get("name", "unknown")
    model = task_config.get("llm_config", {}).get("model", "default")
    return f"{mode}_{dataset}_{model}_{index}"
