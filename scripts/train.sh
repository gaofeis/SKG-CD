#!/bin/bash
# =====================================================================================
# Main training script for the KGFlow model using Accelerate.
#
# This script serves as a simple, reproducible entry point for launching the main
# training process. It specifies the configuration file and uses `accelerate launch`
# to handle single-GPU environments based on the `accelerate_config.yaml` file.
#
# A unique output directory for logging and saving model checkpoints is created
# and exported as an environment variable for the Python script.
# =====================================================================================

# --- Configuration ---

# Specify the configuration file for the training run.
# To run a different experiment, change this path to a different config file.
CONFIG_FILE="configs/beijing_train.yaml"

# --- 1. Setup Output Directory ---
# The Python script will read this environment variable.
RESULTS_DIR="./runs/training_outputs"
CURRENT_TIME=$(date +"%Y%m%d_%H%M%S")
DATASET_NAME="BJ" # Example, can be read from config if needed
GPU_NAME="GPU_Single" # Placeholder, actual name can be retrieved in Python if needed
FOLDER_NAME="${CURRENT_TIME}_${DATASET_NAME}_${GPU_NAME}"
export RUN_OUTPUT_DIR="${RESULTS_DIR}/${FOLDER_NAME}"

mkdir -p $RUN_OUTPUT_DIR
echo "Output directory set to: ${RUN_OUTPUT_DIR}"

echo "================================================="
echo "Starting KGFlow Training"
echo "Using config file: ${CONFIG_FILE}"
echo "================================================="

# Launch the training script using Accelerate.
# Explicitly set --config_file to point to the new location.
# Explicitly set --num_processes=1 for single GPU execution.
accelerate launch --config_file "configs/accelerate_config.yaml" --num_processes=1 train.py --config ${CONFIG_FILE}

echo "Training run finished."
