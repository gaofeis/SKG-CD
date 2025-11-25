# -*- coding: utf-8 -*-
"""
Main entry point for the Knowledge Graph Embedding pre-training phase.

This script orchestrates the pre-training process by:
1. Loading a YAML configuration file.
2. Setting up a professional logging system.
3. Configuring the environment, including GPU devices and random seeds for reproducibility.
4. Initializing MLflow for experiment tracking.
5. Loading the pre-training dataset.
6. Instantiating and running the PretrainEngine to execute the training loop.
"""
import argparse
import yaml
import os
import random
import numpy as np
import torch
import mlflow
from mlflow.tracking import MlflowClient
import setproctitle
import logging

from skg_cd.datasets.pretrain_dataset import PretrainDataset
from skg_cd.engine.pretrain_engine import PretrainEngine

# Configure professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def main(args: argparse.Namespace):
    """
    Initializes and runs the entire pre-training pipeline.

    Args:
        args (argparse.Namespace): Command-line arguments, including the path
                                     to the configuration file and GPU settings.
    """
    # === 1. Load Configuration ===
    with open(args.config, 'r') as config_file:
        config = yaml.safe_load(config_file)
    logging.info("Configuration loaded successfully.")

    # === 2. Setup Environment ===
    setproctitle.setproctitle(f"pretrain@{config['dataset']['name']}")

    # Configure GPU devices
    if args.gpus:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        gpu_ids = list(range(len(args.gpus.split(','))))
    else:
        gpu_ids = []

    device = torch.device(f'cuda:{gpu_ids[0]}' if torch.cuda.is_available() and gpu_ids else 'cpu')
    logging.info(f"Using device: {device}")
    logging.info(f"Visible GPU IDs: {gpu_ids}")

    # Set seeds for full reproducibility
    seed = config['run']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behavior for cuDNN. Disabling benchmark mode
        # is crucial for reproducible experiments.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    
    # Disabling cuDNN might serve as a fallback if the installed version is incompatible.
    # For performance-critical tasks, this should typically be enabled.
    torch.backends.cudnn.enabled = False
    logging.info(f"Set random seed to {seed} for reproducibility.")

    # === 3. Initialize MLflow Tracking ===
    mlflow_uri = config['run']['mlflow_tracking_uri']
    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient()
    experiment_name = config['run']['experiment_name']
    
    # Get or create the MLflow experiment
    try:
        experiment_id = client.create_experiment(experiment_name)
        logging.info(f"Created new MLflow experiment: {experiment_name}")
    except Exception:
        experiment_id = client.get_experiment_by_name(experiment_name).experiment_id
        logging.info(f"Using existing MLflow experiment: {experiment_name}")

    with mlflow.start_run(experiment_id=experiment_id) as mlflow_run:
        logging.info(f"MLflow Run ID: {mlflow_run.info.run_id}")
        # Log the entire configuration for complete traceability
        mlflow.log_params(config)

        # === 4. Load Dataset ===
        logging.info("Loading pre-training dataset...")
        dataset = PretrainDataset(data_dir=config['dataset']['data_dir'])
        logging.info("Dataset loaded.")

        # === 5. Initialize and Run Training Engine ===
        logging.info("Initializing pre-training engine...")
        engine = PretrainEngine(
            config=config,
            dataset=dataset,
            device=device,
            gpu_ids=gpu_ids
        )

        logging.info("Starting pre-training...")
        engine.run()
        logging.info("Pre-training finished successfully.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run pre-training for Knowledge Graph Embeddings.")
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML configuration file.')
    parser.add_argument('--gpus', type=str, default='0', help='Comma-separated list of GPU IDs to use (e.g., "0,1,2,3").')
    
    cli_args = parser.parse_args()
    main(cli_args)
