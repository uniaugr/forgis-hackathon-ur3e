#!/usr/bin/env bash
# Open the SSH tunnel from this laptop to the GR00T inference server on Brev (`groot-h100x2`).
#
#   bash scripts/run_groot_tunnel.sh [remote_port] [local_port] [ssh_host]
#
# Defaults match the live droid_mix_3k server on groot-h100x2 (port 5577). Leave this terminal open, then:
#   export GROOT_API_TOKEN="$(ssh -F ~/.brev/ssh_config groot-h100x2 'cat ~/.groot_server_token')"
#   uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige" --check-only
set -euo pipefail

REMOTE_PORT="${1:-5577}"
LOCAL_PORT="${2:-$REMOTE_PORT}"
SSH_HOST="${3:-groot-h100x2}"

SSH_ARGS=(-N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
if [ -f "$HOME/.brev/ssh_config" ]; then
  SSH_ARGS=(-F "$HOME/.brev/ssh_config" "${SSH_ARGS[@]}")
fi

echo "Forwarding 127.0.0.1:${LOCAL_PORT} -> ${SSH_HOST}:127.0.0.1:${REMOTE_PORT} (Ctrl-C to stop)..."
exec ssh "${SSH_ARGS[@]}" -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "$SSH_HOST"
