#!/usr/bin/env bash
# Run the GR00T policy server on the inference box (official classes, ZMQ; scripts/groot_serve.py adds a token).
#
#   bash scripts/serve_groot_policy.sh [checkpoint_dir]     # default: newest ~/forgis/checkpoints/*/checkpoint-*
#
# Binds 127.0.0.1 only (the protocol has no TLS and sends the token in clear): reach it from the laptop with
#   ssh -N -L 5555:127.0.0.1:5555 groot-inference
# The API token is created once in ~/.groot_server_token (chmod 600); read it there, never commit it.
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"  # uv, also in non-login shells
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ISAAC_GROOT_DIR="${ISAAC_GROOT_DIR:-$HOME/Isaac-GR00T}"
PORT="${PORT:-5555}"
CKPT="${1:-$(ls -d "$HOME"/forgis/checkpoints/*/checkpoint-* 2>/dev/null | sort -V | tail -1)}"
[ -d "$CKPT" ] || { echo "no checkpoint at '$CKPT'" >&2; exit 1; }

TOKEN_FILE="$HOME/.groot_server_token"
if [ ! -s "$TOKEN_FILE" ]; then
  (umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=\n' > "$TOKEN_FILE")
fi
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

echo "serving $CKPT on 127.0.0.1:$PORT (token in $TOKEN_FILE)"
export GROOT_API_TOKEN="$(cat "$TOKEN_FILE")"
cd "$ISAAC_GROOT_DIR"
exec env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv run python "$SCRIPT_DIR/groot_serve.py" \
  --model-path "$CKPT" --embodiment-tag new_embodiment --host 127.0.0.1 --port "$PORT"
