"""
Experiment runner for PTP.
Runs multiple tasks from a JSON config file.

Execution strategy by provider type:
- API tasks (OpenAI, Anthropic, Google): Parallel with smart scheduling (num_workers)
- Local tasks: Sequential (GPU can only run one model at a time)
- Cluster tasks: Separate handling (sbatch job submission)
"""
import json
import traceback
from typing import Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .experiment_constants import DEFAULT_NUM_WORKERS
from src.llm_utils.llm_model import LLMModel, Provider
from src.task import run_task
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Provider categories for different execution strategies
API_PROVIDERS = {Provider.OPENAI, Provider.ANTHROPIC, Provider.GOOGLE}
LOCAL_PROVIDERS = {Provider.LOCAL}
CLUSTER_PROVIDERS = {Provider.NU_CLUSTER}


@dataclass
class TaskInfo:
    """Task metadata for scheduling."""
    index: int
    config: dict
    provider: str
    model: str
    name: str


def _get_provider(task_config: dict) -> Optional[Provider]:
    """Extract provider from task config."""
    model_str = task_config.get("llm_config", {}).get("model", "")
    if not model_str:
        return None
    try:
        llm_model = LLMModel.from_string(model_str)
        return llm_model.provider
    except (ValueError, AttributeError):
        return None


def _split_tasks_by_provider_type(tasks: list[dict[str, Any]]) -> tuple[
    list[tuple[int, dict]],  # API tasks with original index
    list[tuple[int, dict]],  # Local tasks with original index
    list[tuple[int, dict]],  # Cluster tasks with original index
]:
    """
    Split tasks into API, local, and cluster categories.
    
    Returns:
        Tuple of (api_tasks, local_tasks, cluster_tasks), each with (original_index, config)
    """
    api_tasks = []
    local_tasks = []
    cluster_tasks = []
    
    for i, task_config in enumerate(tasks):
        provider = _get_provider(task_config)
        if provider in API_PROVIDERS:
            api_tasks.append((i, task_config))
        elif provider in LOCAL_PROVIDERS:
            local_tasks.append((i, task_config))
        elif provider in CLUSTER_PROVIDERS:
            cluster_tasks.append((i, task_config))
        else:
            # Unknown provider, treat as API (will likely fail but let it try)
            logger.warning(f"Task {i}: Unknown provider, treating as API task")
            api_tasks.append((i, task_config))
    
    return api_tasks, local_tasks, cluster_tasks


class TaskScheduler:
    """
    Smart task scheduler for API tasks to maximize parallelism.
    
    Priority order when picking next task:
    1. Different provider from all running tasks
    2. Same provider but different model
    3. Same provider and model (last resort)
    """
    
    def __init__(self, tasks: list[tuple[int, dict]]):
        """
        Initialize scheduler with task configs.
        
        Args:
            tasks: List of (original_index, task_config) tuples
        """
        self.remaining_tasks: list[TaskInfo] = []
        self.running_tasks: list[TaskInfo] = []
        self.total = len(tasks)
        
        for original_idx, task_config in tasks:
            provider, model = self._extract_provider_model(task_config)
            task_info = TaskInfo(
                index=original_idx,
                config=task_config,
                provider=provider,
                model=model,
                name=_get_task_name(task_config, original_idx),
            )
            self.remaining_tasks.append(task_info)
    
    def _extract_provider_model(self, task_config: dict) -> tuple[str, str]:
        """Extract provider and model from task config."""
        model_str = task_config.get("llm_config", {}).get("model", "default")
        
        try:
            llm_model = LLMModel.from_string(model_str)
            provider = llm_model.provider.value
            model = llm_model.model_id
        except (ValueError, AttributeError):
            provider = "unknown"
            model = str(model_str)
        
        return provider, model
    
    def _get_running_providers(self) -> set[str]:
        """Get set of providers currently running."""
        return {t.provider for t in self.running_tasks}
    
    def _get_running_models(self) -> set[str]:
        """Get set of models currently running."""
        return {t.model for t in self.running_tasks}
    
    def _get_running_provider_models(self) -> set[tuple[str, str]]:
        """Get set of (provider, model) pairs currently running."""
        return {(t.provider, t.model) for t in self.running_tasks}
    
    def pop_next_task(self) -> Optional[TaskInfo]:
        """
        Pop the next best task to run based on priority.
        
        Priority:
        1. Different provider from all running tasks
        2. Same provider but different model
        3. Same provider and model (last resort)
        
        Returns:
            TaskInfo or None if no remaining tasks
        """
        if not self.remaining_tasks:
            return None
        
        running_providers = self._get_running_providers()
        running_models = self._get_running_models()
        running_provider_models = self._get_running_provider_models()
        
        # Priority 1: Different provider
        for i, task in enumerate(self.remaining_tasks):
            if task.provider not in running_providers:
                return self.remaining_tasks.pop(i)
        
        # Priority 2: Same provider but different model
        for i, task in enumerate(self.remaining_tasks):
            if task.model not in running_models:
                return self.remaining_tasks.pop(i)
        
        # Priority 3: Same provider and model - try to avoid exact same (provider, model) pair
        for i, task in enumerate(self.remaining_tasks):
            if (task.provider, task.model) not in running_provider_models:
                return self.remaining_tasks.pop(i)
        
        # Fallback: just pop the first one
        return self.remaining_tasks.pop(0)
    
    def mark_started(self, task: TaskInfo):
        """Mark a task as started (add to running)."""
        self.running_tasks.append(task)
        logger.debug(f"Task started: {task.name} (provider={task.provider}, model={task.model})")
        logger.debug(f"Running: {len(self.running_tasks)}, Remaining: {len(self.remaining_tasks)}")
    
    def mark_completed(self, task: TaskInfo):
        """Mark a task as completed (remove from running)."""
        self.running_tasks = [t for t in self.running_tasks if t.index != task.index]
        logger.debug(f"Task completed: {task.name}")
        logger.debug(f"Running: {len(self.running_tasks)}, Remaining: {len(self.remaining_tasks)}")
    
    def has_remaining(self) -> bool:
        """Check if there are remaining tasks."""
        return len(self.remaining_tasks) > 0
    
    def has_running(self) -> bool:
        """Check if there are running tasks."""
        return len(self.running_tasks) > 0


def run_experiment(config_path: str) -> list[dict[str, Any]]:
    """
    Run an experiment from a JSON config file.
    
    Tasks are automatically split by provider type:
    - API tasks (OpenAI, Anthropic, Google): Run in parallel with smart scheduling
    - Local tasks: Run sequentially (GPU constraint)
    - Cluster tasks: Handled separately (sbatch submission)
    
    Args:
        config_path: Path to JSON config file containing:
            - num_workers: Max parallel workers for API tasks (default: 5)
            - tasks: List of task configs (each has mode, llm_config, data_loader_config)
    
    Returns:
        List of results from each task (sorted by original task index)
    """
    logger.info(f"Loading experiment config from: {config_path}")
    
    with open(config_path, "r") as f:
        config = json.load(f)
    
    num_workers = config.get("num_workers", DEFAULT_NUM_WORKERS)
    
    tasks = config.get("tasks", [])
    if not tasks:
        logger.warning("No tasks found in config")
        return []
    
    # Split tasks by provider type
    api_tasks, local_tasks, cluster_tasks = _split_tasks_by_provider_type(tasks)
    
    logger.info(f"Total {len(tasks)} tasks: {len(api_tasks)} API, {len(local_tasks)} local, {len(cluster_tasks)} cluster")
    
    all_results = []
    
    # Run API tasks (parallel with smart scheduling)
    if api_tasks:
        logger.info(f"Running {len(api_tasks)} API tasks in parallel ({num_workers} workers)")
        api_results = _run_api_tasks_parallel(api_tasks, num_workers)
        all_results.extend(api_results)
    
    # Run local tasks (always sequential - GPU constraint)
    if local_tasks:
        logger.info(f"Running {len(local_tasks)} local tasks sequentially (GPU constraint)")
        local_results = _run_local_tasks(local_tasks)
        all_results.extend(local_results)
    
    # Handle cluster tasks (separate sbatch submission)
    if cluster_tasks:
        logger.info(f"Found {len(cluster_tasks)} cluster tasks")
        cluster_results = _run_cluster_tasks(cluster_tasks)
        all_results.extend(cluster_results)
    
    # Sort results by original task index
    all_results.sort(key=lambda x: x.get("original_index", 0))
    
    return all_results


def _run_single_task(original_idx: int, task_config: dict, total: int, label: str = "", llm_service=None) -> dict:
    """
    Run a single task with error handling.
    
    Args:
        original_idx: Original task index in the config
        task_config: Task configuration dict
        total: Total number of tasks (for logging)
        label: Optional label for logging (e.g., "API", "local")
        llm_service: Optional pre-initialized LLM service to reuse
    
    Returns:
        Result dict with status, task_name, original_index
    """
    task_name = _get_task_name(task_config, original_idx)
    prefix = f"[{label}]" if label else ""
    logger.info(f"{prefix}[{original_idx+1}/{total}] Starting: {task_name}")
    
    try:
        result = run_task(task_config, llm_service=llm_service)
        result["task_name"] = task_name
        result["original_index"] = original_idx
        result["status"] = "success"
        eval_results = result.get("evaluation", {})
        accuracy = eval_results.get("accuracy", eval_results.get("binary_accuracy", "N/A"))
        logger.info(f"{prefix}[{original_idx+1}/{total}] Completed: {task_name} - Accuracy: {accuracy}")
        return result
    except Exception as e:
        logger.error(f"{prefix}[{original_idx+1}/{total}] Failed: {task_name} - {e}")
        logger.error(traceback.format_exc())
        return {
            "task_name": task_name,
            "original_index": original_idx,
            "status": "failed",
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


# ==================== API Tasks (Parallel with Smart Scheduling) ====================

def _run_api_tasks_parallel(tasks: list[tuple[int, dict]], num_workers: int) -> list[dict[str, Any]]:
    """
    Run API tasks in parallel with smart scheduling.
    
    Prioritizes tasks to spread load across different providers and models,
    minimizing API rate limit issues.
    """
    results = []
    scheduler = TaskScheduler(tasks)
    total = scheduler.total
    
    def run_task_wrapper(task_info: TaskInfo) -> tuple[TaskInfo, dict]:
        """Run a single task and return (task_info, result)."""
        result = _run_single_task(
            task_info.index, task_info.config, total, 
            label=f"API:{task_info.provider}"
        )
        return task_info, result
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        
        # Initial batch: fill up to num_workers
        while len(futures) < num_workers and scheduler.has_remaining():
            task = scheduler.pop_next_task()
            if task:
                scheduler.mark_started(task)
                future = executor.submit(run_task_wrapper, task)
                futures[future] = task
        
        # Process completions and start new tasks
        while futures:
            # Wait for any task to complete
            done_futures = []
            for future in as_completed(futures):
                done_futures.append(future)
                break  # Process one at a time to make smart scheduling decisions
            
            for future in done_futures:
                task_info, result = future.result()
                results.append(result)
                scheduler.mark_completed(task_info)
                del futures[future]
                
                # Start next task if available
                if scheduler.has_remaining():
                    next_task = scheduler.pop_next_task()
                    if next_task:
                        scheduler.mark_started(next_task)
                        new_future = executor.submit(run_task_wrapper, next_task)
                        futures[new_future] = next_task
    
    return results


# ==================== Local Tasks (Sequential - GPU Constraint) ====================

def _run_local_tasks(tasks: list[tuple[int, dict]]) -> list[dict[str, Any]]:
    """
    Run local tasks sequentially with LLM service caching.
    
    Local models (vLLM, transformers) can only run one at a time on a single GPU.
    LLM services are cached and reused for tasks with the same model configuration.
    """
    from src.llm_utils.llm_service_factory import LLMServiceFactory
    from src.llm_utils.llm_config import LLMConfig
    
    results = []
    total = len(tasks)
    
    # Cache for LLM services keyed by model configuration
    llm_service_cache: dict[str, Any] = {}
    
    for original_idx, task_config in tasks:
        model_key = _get_model_key(task_config)
        
        # Get or create LLM service for this model
        if model_key not in llm_service_cache:
            llm_config_data = task_config.get("llm_config", {})
            llm_config = LLMConfig.from_dict(llm_config_data)
            logger.info(f"Creating new LLM service for model: {model_key}")
            llm_service = LLMServiceFactory.create(
                model=llm_config.model,
                config=llm_config,
                temperature=llm_config.temperature,
                max_tokens=llm_config.max_tokens,
            )
            llm_service_cache[model_key] = llm_service
        else:
            logger.info(f"Reusing cached LLM service for model: {model_key}")
        
        llm_service = llm_service_cache[model_key]
        result = _run_single_task(original_idx, task_config, total, label="LOCAL", llm_service=llm_service)
        results.append(result)
    
    return results


# ==================== Cluster Tasks (Sequential - GPU Constraint) ====================

def _get_model_key(task_config: dict) -> str:
    """Get a unique key for the model configuration to enable service reuse."""
    llm_config = task_config.get("llm_config", {})
    model = llm_config.get("model", "default")
    # Include key config params that affect model initialization
    max_model_len = llm_config.get("max_model_len", "default")
    gpu_util = llm_config.get("gpu_memory_utilization", "default")
    return f"{model}_{max_model_len}_{gpu_util}"


def _run_cluster_tasks(tasks: list[tuple[int, dict]]) -> list[dict[str, Any]]:
    """
    Run cluster tasks sequentially with LLM service caching.
    
    Cluster models (vLLM on HPC) can only run one at a time on a single GPU.
    LLM services are cached and reused for tasks with the same model configuration
    to avoid expensive vLLM re-initialization.
    """
    from src.llm_utils.llm_service_factory import LLMServiceFactory
    from src.llm_utils.llm_config import LLMConfig
    
    results = []
    total = len(tasks)
    
    # Cache for LLM services keyed by model configuration
    llm_service_cache: dict[str, Any] = {}
    
    for original_idx, task_config in tasks:
        model_key = _get_model_key(task_config)
        
        # Get or create LLM service for this model
        if model_key not in llm_service_cache:
            llm_config_data = task_config.get("llm_config", {})
            llm_config = LLMConfig.from_dict(llm_config_data)
            logger.info(f"Creating new LLM service for model: {model_key}")
            llm_service = LLMServiceFactory.create(
                model=llm_config.model,
                config=llm_config,
                temperature=llm_config.temperature,
                max_tokens=llm_config.max_tokens,
            )
            llm_service_cache[model_key] = llm_service
        else:
            logger.info(f"Reusing cached LLM service for model: {model_key}")
        
        llm_service = llm_service_cache[model_key]
        result = _run_single_task(original_idx, task_config, total, label="CLUSTER", llm_service=llm_service)
        results.append(result)
    
    return results


def _get_task_name(task_config: dict, index: int) -> str:
    """Generate a descriptive name for a task."""
    mode = task_config.get("mode", "unknown")
    dataset = task_config.get("data_loader_config", {}).get("name", "unknown")
    model = task_config.get("llm_config", {}).get("model", "default")
    return f"{mode}_{dataset}_{model}_{index}"
