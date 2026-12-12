#!/usr/bin/env bash
# Download the cell_api example programs (check_cell.py, first_steps.py, ...) into examples/.
# They are the organisers' (corentinplumet/cell-api), not ours, so they are not committed (examples/ is gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p examples
for f in check_cell first_steps record_freedrive read_episode policy_loop servo_wave; do
  curl -sfL -o "examples/$f.py" "https://raw.githubusercontent.com/corentinplumet/cell-api/main/examples/$f.py"
  echo "examples/$f.py"
done
