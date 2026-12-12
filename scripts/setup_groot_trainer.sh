#!/usr/bin/env bash
# Set up a fresh GPU machine (Ubuntu 22.04/24.04, NVIDIA driver present) as a GR00T N1.7 TRAINING box.
# The Isaac Sim box stays for simulation; this one only fine-tunes. Idempotent: safe to run again.
#
#   bash scripts/setup_groot_trainer.sh            # as the normal user (uses sudo) or as root (e.g. a Brev startup script)
#
# What it installs: ffmpeg + libaio (video decoding / DeepSpeed), git-lfs, the CUDA compiler (nvcc 12.8, DeepSpeed insists
# on it at import time), uv, and NVIDIA/Isaac-GR00T with its pinned Python 3.12 environment.
# It does NOT touch secrets: after setup, log in to Hugging Face yourself (the backbone nvidia/Cosmos-Reason2-2B is gated):
#   huggingface-cli login      # or: printf '%s' "$HF_TOKEN" > ~/.cache/huggingface/token && chmod 600 it
set -euo pipefail

LOG=/var/log/groot_trainer_setup.log
[[ -w /var/log ]] || LOG="${HOME}/groot_trainer_setup.log"
exec > >(tee -a "$LOG") 2>&1
echo "== GR00T trainer setup $(date -u +%FT%TZ)"

SUDO=""
if [[ $(id -u) -ne 0 ]]; then SUDO="sudo"; fi

# Work as a normal user when started as root (startup scripts): files must belong to someone who can ssh in.
if [[ $(id -u) -eq 0 ]]; then
  TARGET_USER="${TARGET_USER:-$(ls /home 2>/dev/null | head -1)}"
  [[ -n "$TARGET_USER" ]] || TARGET_USER=root
else
  TARGET_USER="$(id -un)"
fi
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"
GROOT_DIR="${ISAAC_GROOT_DIR:-$TARGET_HOME/Isaac-GR00T}"
CUDA_VER="${CUDA_VER:-12-8}"
as_user() { if [[ $(id -un) == "$TARGET_USER" ]]; then bash -lc "$*"; else sudo -u "$TARGET_USER" -H bash -lc "$*"; fi; }

echo "== system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y --no-install-recommends ffmpeg libaio-dev git git-lfs curl ca-certificates

if ! command -v /usr/local/cuda/bin/nvcc >/dev/null 2>&1; then
  echo "== CUDA compiler (nvcc ${CUDA_VER})"
  if ! apt-cache show "cuda-nvcc-${CUDA_VER}" >/dev/null 2>&1; then
    UBUNTU_VERSION=$(. /etc/os-release && echo "${VERSION_ID//.}")
    curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBUNTU_VERSION}/x86_64/cuda-keyring_1.1-1_all.deb" -o /tmp/cuda-keyring.deb
    $SUDO dpkg -i /tmp/cuda-keyring.deb
    $SUDO apt-get update -qq
  fi
  $SUDO apt-get install -y --no-install-recommends "cuda-nvcc-${CUDA_VER}"
fi

echo "== uv"
if ! as_user 'command -v uv >/dev/null 2>&1 || test -x "$HOME/.local/bin/uv"'; then
  as_user 'curl -LsSf https://astral.sh/uv/install.sh | sh'
fi

echo "== Isaac-GR00T -> ${GROOT_DIR}"
if [[ ! -d "$GROOT_DIR/.git" ]]; then
  as_user "git lfs install && git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T '$GROOT_DIR'"
fi
# the repo ships a few wheels through git-lfs; without this uv fails with "Invalid zip file structure"
as_user "cd '$GROOT_DIR' && git lfs pull"
as_user "export PATH=\$HOME/.local/bin:\$PATH; cd '$GROOT_DIR' && uv sync --python 3.12"

echo "== done"
as_user "export PATH=\$HOME/.local/bin:\$PATH; cd '$GROOT_DIR' && .venv/bin/python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"gpu\", torch.cuda.get_device_name(0))'" || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Next: log in to Hugging Face, copy this repo + a dataset over, then"
echo "  ISAAC_GROOT_DIR=$GROOT_DIR BATCH_SIZE=32 MAX_STEPS=10000 bash scripts/train_gr00t_n17.sh <dataset> <output_dir>"
