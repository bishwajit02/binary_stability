"""
Master script to run the full Binary Evolution ML pipeline on large-scale data.
"""

import os
import subprocess
import sys
from pathlib import Path
from utils.logging_utils import get_logger

logger = get_logger(__name__)


def run_command(cmd_list):
    """Run a shell command and log output."""
    logger.info(f"Running: {' '.join(cmd_list)}")
    # Set PYTHONPATH to project root for module imports
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    
    result = subprocess.run(cmd_list, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Command failed with return code {result.returncode}")
        logger.error(result.stderr)
        sys.exit(1)
    logger.info(result.stdout)


def main():
    # 1. Preprocessing
    logger.info("=== Phase 1: Preprocessing Large Dataset ===")
    run_command(["python", "preprocessing/split_binary_types.py", "--input", "data/raw/gaia_nss_large.csv"])
    run_command(["python", "preprocessing/clean_dataset.py"])
    run_command(["python", "preprocessing/feature_engineering.py"])
    run_command(["python", "preprocessing/build_unified_dataset.py"])
    run_command(["python", "preprocessing/add_stability_labels.py"])
    
    # 2. Inference
    logger.info("=== Phase 2: Running Large-Scale Inference ===")
    run_command(["python", "training/large_scale_inference.py"])
    
    logger.info("=== Pipeline Execution Complete ===")
    logger.info("Check outputs/large_scale/ for results and plots.")


if __name__ == "__main__":
    main()
