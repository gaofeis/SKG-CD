#!/bin/bash
# =====================================================================================
# Standalone sampling script launcher.
#
# This script runs the `sampling_engine.py` to generate crowd flow samples from
# a pre-trained model checkpoint.
#
# Before running, ensure the following variables are set correctly.
# =====================================================================================

# --- Configuration ---

# 1. Path to the configuration file used during training.
#    This is needed to reconstruct the model architecture correctly.
CONFIG_FILE="configs/beijing_train.yaml"

# 2. Path to the trained model checkpoint file.
#    This should be the `.pth` file saved during training (e.g., 'best_model.pth').
CHECKPOINT_PATH="./runs/training_outputs/YOUR_RUN_DIRECTORY/best_model.pth" # !!! UPDATE THIS PATH !!!

# 3. Path where the output samples will be saved.
#    The script will create a .npz file at this location.
OUTPUT_PATH="./runs/sampling_outputs/generated_samples.npz"

# 4. Number of samples to generate.
NUM_SAMPLES=64

# 5. The device to use for the sampling process.
DEVICE="cuda:0"

# --- Pre-run Checks ---
if [[ "$CHECKPOINT_PATH" == *"YOUR_RUN_DIRECTORY"* ]]; then
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  echo "!!! ERROR: Please update the CHECKPOINT_PATH variable in this script first. !!!"
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  exit 1
fi

echo "================================================="
echo "Starting Model Sampling"
echo "  - Config: ${CONFIG_FILE}"
echo "  - Checkpoint: ${CHECKPOINT_PATH}"
echo "  - Output: ${OUTPUT_PATH}"
echo "  - Samples: ${NUM_SAMPLES}"
echo "  - Device: ${DEVICE}"
echo "================================================="

# Create the output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_PATH")"

# --- Launch Sampling Engine ---
python skg_cd/engine/sampling_engine.py \
    --config "${CONFIG_FILE}" \
    --checkpoint "${CHECKPOINT_PATH}" \
    --output "${OUTPUT_PATH}" \
    --num_samples ${NUM_SAMPLES} \
    --device "${DEVICE}"

echo "Sampling run finished. Samples saved to ${OUTPUT_PATH}"
