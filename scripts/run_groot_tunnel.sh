#!/usr/bin/env bash
# Open the SSH tunnel from this laptop to the GR00T inference server on Brev (`groot-inference`).
#
#   bash scripts/run_groot_tunnel.sh [remote_port] [local_port] [ssh_host]
#
# Defaults match the live server on groot-inference (port 5558). Leave this terminal open, then in another terminal:
#   export GROOT_API_TOKEN="$(ssh -F ~/.brev/ssh_config groot-inference cat ~/.groot_server_token)"
#   uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige" --check-only
set -euo pipefail

REMOTE_PORT="${1:-5558}"
LOCAL_PORT="${2:-$REMOTE_PORT}"
SSH_HOST="${3:-groot-inference}"

SSH_ARGS=(-N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
if [ -f "$HOME/.brev/ssh_config" ]; then
  SSH_ARGS=(-F "$HOME/.brev/ssh_config" "${SSH_ARGS[@]}")
fi

echo "Forwarding 127.0.0.1:${LOCAL_PORT} -> ${SSH_HOST}:127.0.0.1:${REMOTE_PORT} (Ctrl-C to stop)..."
exec ssh "${SSH_ARGS[@]}" -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "$SSH_HOST"
