#!/usr/bin/env bash
# Fetch the OpenArm gripper CAD (Enactic, Apache-2.0) and convert it to USD parts for the Isaac Sim twin.
# The CAD is not vendored in this repo (20 MB); the USD parts go to an assets dir outside git.
#   scripts/fetch_openarm_gripper.sh [assets_dir]      (default: /workspace/assets/openarm, the Brev container's)
set -euo pipefail
OUT="${1:-/workspace/assets/openarm}"
SRC="${OPENARM_DIR:-$HOME/openarm_description}"
[ -d "$SRC/.git" ] || git clone --depth 1 https://github.com/enactic/openarm_description.git "$SRC"
cd "$(dirname "$0")/.."
uv run --with trimesh --with numpy --with pycollada --with usd-core --with networkx --with scipy \
  python scripts/convert_openarm_gripper.py --openarm-dir "$SRC" --out "$OUT"
