# -*- coding: utf-8 -*-
"""
Main entry point for the diffusion model training phase using Hugging Face Accelerate.

This script orchestrates the distributed training process by:
1. Initializing an Accelerator for handling device placement and synchronization.
2. Loading a YAML configuration file provided via command-line arguments.
3. Setting up a unique output directory for the run, created by the main process
   and robustly broadcast to all other processes.
4. Initializing MLflow for experiment tracking on the main process.
5. Loading the flow dataset.
6. Instantiating and running the TrainingEngine to execute the distributed training loop.
"""
import logging
import argparse
import yaml
import os
import random
import numpy as np
import torch
import mlflow
from mlflow.tracking import MlflowClient
import setproctitle
import time
from accelerate import Accelerator

from skg_cd.datasets.flow_dataset import FlowDataset
from skg_cd.engine.train_engine import TrainingEngine



def main(args: argparse.Namespace):
    """
    Initializes and runs the entire training pipeline using Accelerate.

    Args:
        args (argparse.Namespace): Command-line arguments, including the path
                                     to the configuration file.
    """
    # === 1. Initialize Accelerator ===
    accelerator = Accelerator()

    # === 2. Load Configuration ===
    with open(args.config, 'r') as config_file:
        config = yaml.safe_load(config_file)

    # === 3. Setup Environment & Output Directory ===
    # The RUN_OUTPUT_DIR is set by the launcher script (train.sh) as an environment variable.
    # All processes read this variable.
    run_output_dir = os.environ.get('RUN_OUTPUT_DIR')
    if run_output_dir is None:
        logging.warning("RUN_OUTPUT_DIR environment variable not set. This might be unexpected in a distributed run.")
        # Fallback for direct python execution without launcher
        current_time = time.strftime("%Y%m%d_%H%M%S")
        dataset_name = config['dataset']['name']
        device_name = "cpu"
        # accelerator object is available here
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(accelerator.device).replace(' ', '_')
        run_output_dir = os.path.join(config['run']['results_dir'], f"{current_time}_{dataset_name}_{device_name}")
    
    # Ensure the directory is created by the main process
    if accelerator.is_main_process:
        os.makedirs(run_output_dir, exist_ok=True)
        logging.info(f"Results will be saved to: {run_output_dir}")
        config['run']['run_output_dir'] = run_output_dir # Update config in main process
    
    # Wait for the main process to create the directory before any other process proceeds
    accelerator.wait_for_everyone()

    # Now, all processes can safely use the run_output_dir.
    # The config dictionary itself is not automatically synchronized across processes,
    # so each process must ensure its local config object has the correct run_output_dir.
    config['run']['run_output_dir'] = run_output_dir
    # self.run_output_dir = run_output_dir # This line is removed as main is not a class method

    if accelerator.is_main_process:
        setproctitle.setproctitle(f"train@{config['dataset']['name']}")
        # Initialize MLflow on main process
        mlflow_uri = config['run']['mlflow_tracking_uri']
        mlflow.set_tracking_uri(mlflow_uri)
        client = MlflowClient()
        experiment_name = config['run']['experiment_name']

    # === 4. Set Seeds for Reproducibility ===
    seed = config['run']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Disable cuDNN to work around potential environment/compatibility issues
    torch.backends.cudnn.enabled = False
    accelerator.print(f"Set random seed to {seed} for all processes.")

    # === 5. Load Data ===
    accelerator.print("Loading data...")
    dataset = FlowDataset(data_dir=config['dataset']['data_dir'])

    # === 6. Initialize and Run Engine ===
    accelerator.print("Initializing training engine...")
    engine = TrainingEngine(
        config=config,
        dataset=dataset,
        accelerator=accelerator
    )

    accelerator.print("Starting training...")
    engine.run()
    
    if accelerator.is_main_process:
        mlflow.end_run()
    
    accelerator.print("Training finished successfully.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run diffusion model training using Accelerate.")
    parser.add_argument('--config', type=str, default='configs/beijing_train.yaml', help='Path to the YAML configuration file.')
    
    cli_args = parser.parse_args()
    main(cli_args)
