#!/usr/bin/env bash
# Run from any directory. This prepares inputs, then starts NEW training.
# Stop on preparation errors; do not launch training on incomplete inputs.
set -euo pipefail
TASK_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_PYTHON="${HEART_TRAINING_PYTHON:-/home/fabianst/.venv/bin/python}"
TASK_EXPERIMENT="combined_mask_effusion_2014_2019_v1"

"$TASK_PYTHON" -u "$TASK_PROJECT_DIR/Scripts/7f_prepare_effusion_conditioned_inputs.py" \
  --project-dir "$TASK_PROJECT_DIR" --resume

exec "$TASK_PYTHON" -u "$TASK_PROJECT_DIR/Scripts/8c_train_effusion_conditioned_diffusion.py" \
  --latent-dir "$TASK_PROJECT_DIR/data/diffusion_inputs/$TASK_EXPERIMENT" \
  --output-dir "$TASK_PROJECT_DIR/data/diffusion_training/$TASK_EXPERIMENT" \
  --epochs 3000 --patience 30 --max-hours 0 "$@"
