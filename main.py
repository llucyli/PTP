#!/usr/bin/env python3
"""
Main entry point for PTP experiments.

Usage:
    python main.py experiment_config/config.json
    python main.py --config experiment_config/config.json
"""
import argparse
import sys

from src.experiment import run_experiment
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run PTP experiments from a JSON config file.",
        usage="python main.py <config_file> or python main.py --config <config_file>",
    )
    parser.add_argument(
        "config_file",
        nargs="?",
        help="Path to experiment config JSON file",
    )
    parser.add_argument(
        "--config", "-c",
        dest="config_option",
        help="Path to experiment config JSON file (alternative to positional)",
    )
    
    args = parser.parse_args()
    
    # Get config path from either positional or --config argument
    config_path = args.config_file or args.config_option
    
    if not config_path:
        parser.print_help()
        sys.exit(1)
    
    logger.info(f"Starting PTP experiment with config: {config_path}")
    
    try:
        results = run_experiment(config_path)
        
        # Summary
        logger.info("=" * 60)
        logger.info("EXPERIMENT SUMMARY")
        logger.info("=" * 60)
        
        success_count = sum(1 for r in results if r.get("status") == "success")
        failed_count = len(results) - success_count
        
        for result in results:
            status = result.get("status", "unknown")
            task_name = result.get("task_name", "unknown")
            if status == "success":
                accuracy = result.get("accuracy", "N/A")
                if isinstance(accuracy, float):
                    logger.info(f"  ✓ {task_name}: {accuracy:.2%}")
                else:
                    logger.info(f"  ✓ {task_name}: {accuracy}")
            else:
                error = result.get("error", "Unknown error")
                logger.info(f"  ✗ {task_name}: FAILED - {error}")
        
        logger.info("=" * 60)
        logger.info(f"Total: {len(results)} tasks, {success_count} succeeded, {failed_count} failed")
        
        if failed_count > 0:
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
