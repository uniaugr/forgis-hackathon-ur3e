#!/usr/bin/env bash
# Launch NVIDIA Isaac GR00T N1.7 fine-tuning on a Brev GPU instance.
#
# Prerequisites on the Brev GPU machine:
#   1. Clone NVIDIA/Isaac-GR00T and install its environment (set ISAAC_GROOT_DIR if not ~/Isaac-GR00T).
#   2. Export your sim + real episodes into a LeRobot v2.1 dataset with scripts/lerobot_export.py.
#
# Usage:
#   ./scripts/train_gr00t_n17.sh datasets/mixed_ur3 checkpoints/ur3_groot_n17
#
# Optional env overrides:
#   BASE_MODEL=nvidia/GR00T-N1.7-3B  BATCH_SIZE=32  MAX_STEPS=10000
#   GROOT_ACTION_HORIZON=16          NUM_GPUS=1     ISAAC_GROOT_DIR=~/Isaac-GR00T
#   SAVE_STEPS=1000  SAVE_TOTAL_LIMIT=2  DATALOADER_WORKERS=4  GROOT_EXTRA_ARGS='--no-tune-diffusion-model'  (extra launch_finetune flags)
# The Hugging Face token (for the gated nvidia/Cosmos-Reason2-2B backbone) is read from ~/.cache/huggingface/token
# or $HF_TOKEN; it is never stored in this repo.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <dataset_dir> [output_dir]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_DIR="$(cd "$1" && pwd)"
OUTPUT_DIR="${2:-${REPO_ROOT}/checkpoints/ur3_groot_n17}"
mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"  # absolute: the script changes directory below

ISAAC_GROOT_DIR="${ISAAC_GROOT_DIR:-$HOME/Isaac-GR00T}"
BASE_MODEL="${BASE_MODEL:-nvidia/GR00T-N1.7-3B}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_STEPS="${MAX_STEPS:-10000}"
NUM_GPUS="${NUM_GPUS:-1}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"  # each checkpoint is ~14 GB
DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
MODALITY_CONFIG="${REPO_ROOT}/config/gr00t_ur3_modality.py"

echo "==> Validating LeRobot v2.1 + GR00T dataset: ${DATASET_DIR}"
if command -v uv >/dev/null 2>&1 && [[ -f "${REPO_ROOT}/pyproject.toml" ]]; then
  (cd "${REPO_ROOT}" && uv run python scripts/lerobot_export.py validate "${DATASET_DIR}")
else
  python3 "${REPO_ROOT}/scripts/lerobot_export.py" validate "${DATASET_DIR}"
fi

FINETUNE_SCRIPT="${ISAAC_GROOT_DIR}/gr00t/experiment/launch_finetune.py"
if [[ ! -f "${FINETUNE_SCRIPT}" ]]; then
  echo "ERROR: ${FINETUNE_SCRIPT} not found. Set ISAAC_GROOT_DIR to your NVIDIA/Isaac-GR00T checkout." >&2
  exit 1
fi

echo "==> Starting GR00T N1.7 fine-tuning"
echo "    model:    ${BASE_MODEL}"
echo "    dataset:  ${DATASET_DIR}"
echo "    modality: ${MODALITY_CONFIG}"
echo "    output:   ${OUTPUT_DIR}"

# Run inside Isaac-GR00T's own uv environment (it pins torch/flash-attn); UV_PROJECT_ENVIRONMENT would point uv at a
# different project's venv (the Isaac Lab one on the Brev box), so it is unset here.
# DeepSpeed/Triton write an autotune cache at import time; a read-only $HOME (Brev container) would crash it.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
mkdir -p "${TRITON_CACHE_DIR}"
# DeepSpeed (imported by transformers/accelerate) wants nvcc at import time. On a machine without a CUDA toolkit:
#   apt-get install -y cuda-nvcc-12-8   (after adding NVIDIA's apt repo, see Isaac-GR00T's install_deps.sh)
if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]]; then export CUDA_HOME=/usr/local/cuda; fi
cd "${ISAAC_GROOT_DIR}"
# One GPU: plain python. Several GPUs: GR00T needs torchrun with WORLD_SIZE == --num-gpus (it uses DeepSpeed ZeRO then).
# --global-batch-size is split across the GPUs, so BATCH_SIZE=256 on 8 GPUs is 32 per GPU.
if [[ "${NUM_GPUS}" -gt 1 ]]; then
  LAUNCH=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
else
  LAUNCH=(python)
fi
env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run "${LAUNCH[@]}" gr00t/experiment/launch_finetune.py \
  --base-model-path "${BASE_MODEL}" \
  --dataset-path "${DATASET_DIR}" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "${MODALITY_CONFIG}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-gpus "${NUM_GPUS}" \
  --global-batch-size "${BATCH_SIZE}" \
  --max-steps "${MAX_STEPS}" \
  --save-steps "${SAVE_STEPS}" \
  --save-total-limit "${SAVE_TOTAL_LIMIT}" \
  --dataloader-num-workers "${DATALOADER_WORKERS}" \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  ${GROOT_EXTRA_ARGS:-}
