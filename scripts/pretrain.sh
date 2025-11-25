#!/bin/bash
# =====================================================================================
# Launcher script for the Knowledge Graph Embedding (KGE) pre-training phase.
#
# This script executes the `pretrain.py` entry point, which trains the TuckER
# model to learn entity embeddings from the knowledge graph. The primary output
# of a successful run is the `pretrained_entity_embeddings.npz` file, which is
# required for the main diffusion model training.
# =====================================================================================

# --- Configuration ---

# Specify the configuration file for the pre-training run.
CONFIG_FILE="configs/beijing_pretrain.yaml"

# Specify the GPU devices to use.
# For multi-GPU training, list comma-separated IDs (e.g., "0,1,2,3").
# For single-GPU training, specify one ID (e.g., "0").
GPUS="0"

echo "================================================="
echo "Starting KGE Pre-training"
echo "Using config file: ${CONFIG_FILE}"
echo "Using GPUs: ${GPUS}"
echo "================================================="

# Launch the pre-training script.
python pretrain.py --config ${CONFIG_FILE} --gpus ${GPUS}

echo "Pre-training run finished."
