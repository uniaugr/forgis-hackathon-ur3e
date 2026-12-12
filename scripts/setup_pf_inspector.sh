#!/usr/bin/env bash
# Deploy & launch llama-server (Qwen3.8-27B-UD-Q4_K_M + mmproj-BF16) and the Stage 3
# defect inspection HTTP wrapper on pf-pc27 (/scratch2/hshang/defect_inspector).
#
# Can be run directly on pf-pc27 from /scratch2/hshang/defect_inspector/setup_pf_inspector.sh
# or from the repo checkout (`scripts/setup_pf_inspector.sh`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-/scratch2/hshang/defect_inspector}"
LLAMA_DIR="${BASE_DIR}/llama"
MODELS_DIR="${BASE_DIR}/models"
REFS_DIR="${BASE_DIR}/refs"
LOGS_DIR="${BASE_DIR}/logs"

LLAMA_PORT="${LLAMA_PORT:-8081}"
INSPECTOR_PORT="${INSPECTOR_PORT:-8090}"
REASONING_BUDGET="${REASONING_BUDGET:-0}"
CTX_SIZE="${CTX_SIZE:-8192}"

LLAMA_TAG="b13171"
LLAMA_TAR_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_TAR_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"

MODEL_FILE="Qwen3.8-27B-UD-Q4_K_M.gguf"
MMPROJ_FILE="mmproj-BF16.gguf"
MODEL_URL="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/${MODEL_FILE}"
MMPROJ_URL="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/${MMPROJ_FILE}"

mkdir -p "${LLAMA_DIR}" "${MODELS_DIR}" "${REFS_DIR}" "${LOGS_DIR}"

download_file() {
  local url="$1"
  local dest="$2"
  if [[ -s "${dest}" ]]; then
    echo "==> Already present: ${dest}"
    return 0
  fi
  local part="${dest}.part"
  echo "==> Downloading ${url} -> ${dest}"
  curl -C - -fL --retry 3 --retry-delay 2 -o "${part}" "${url}"
  mv -f "${part}" "${dest}"
}

find_llama_server() {
  find "${LLAMA_DIR}" -type f -name "llama-server" -perm -u+x 2>/dev/null | head -n 1 || true
}

build_ld_library_path() {
  local dirs
  dirs="$(find "${LLAMA_DIR}" -type f -name "*.so*" -exec dirname {} \; 2>/dev/null | sort -u | tr '\n' ':')"
  echo "${dirs%:}"
}

stop_pid_file() {
  local pidfile="$1"
  local label="$2"
  if [[ -f "${pidfile}" ]]; then
    local pid
    pid="$(cat "${pidfile}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      echo "==> Stopping previous ${label} (PID ${pid})"
      kill "${pid}" 2>/dev/null || true
      for _ in $(seq 1 20); do
        if ! kill -0 "${pid}" 2>/dev/null; then
          break
        fi
        sleep 0.5
      done
      if kill -0 "${pid}" 2>/dev/null; then
        kill -9 "${pid}" 2>/dev/null || true
      fi
    fi
    rm -f "${pidfile}"
  fi
}

# 1. Install llama.cpp CUDA 12.8 binaries if not already unpacked
LLAMA_SERVER="$(find_llama_server)"
if [[ -z "${LLAMA_SERVER}" ]]; then
  download_file "${LLAMA_TAR_URL}" "${LLAMA_DIR}/llama.tar.gz"
  download_file "${CUDART_TAR_URL}" "${LLAMA_DIR}/cudart.tar.gz"
  echo "==> Extracting llama.cpp binaries into ${LLAMA_DIR}"
  tar -xzf "${LLAMA_DIR}/cudart.tar.gz" -C "${LLAMA_DIR}"
  tar -xzf "${LLAMA_DIR}/llama.tar.gz" -C "${LLAMA_DIR}"
  rm -f "${LLAMA_DIR}/llama.tar.gz" "${LLAMA_DIR}/cudart.tar.gz"
  LLAMA_SERVER="$(find_llama_server)"
fi

if [[ -z "${LLAMA_SERVER}" ]]; then
  echo "ERROR: llama-server binary not found under ${LLAMA_DIR} after unpacking" >&2
  exit 1
fi

LLAMA_LD_PATH="$(build_ld_library_path)"
if [[ -n "${LLAMA_LD_PATH}" ]]; then
  export LD_LIBRARY_PATH="${LLAMA_LD_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
echo "==> Using llama-server: ${LLAMA_SERVER}"

# 2. Download Qwen3.8-27B-UD-Q4_K_M + mmproj-BF16
download_file "${MMPROJ_URL}" "${MODELS_DIR}/${MMPROJ_FILE}"
download_file "${MODEL_URL}" "${MODELS_DIR}/${MODEL_FILE}"

# 3. Locate defect_inspector_server.py
if [[ -f "${BASE_DIR}/defect_inspector_server.py" ]]; then
  INSPECTOR_PY="${BASE_DIR}/defect_inspector_server.py"
elif [[ -f "${SCRIPT_DIR}/defect_inspector_server.py" ]]; then
  INSPECTOR_PY="${SCRIPT_DIR}/defect_inspector_server.py"
else
  echo "ERROR: defect_inspector_server.py not found in ${BASE_DIR} or ${SCRIPT_DIR}" >&2
  exit 1
fi

# 4. Stop any previous instances launched by this script
stop_pid_file "${LOGS_DIR}/inspector.pid" "defect_inspector_server"
stop_pid_file "${LOGS_DIR}/llama-server.pid" "llama-server"

# 5. Detect flash-attn flag form supported by this llama-server build
HELP_OUT="$("${LLAMA_SERVER}" --help 2>&1 || true)"
if echo "${HELP_OUT}" | grep -Eq -- '(-fa|--flash-attn).*\[(on\|off|auto|on\|off)\]'; then
  FA_ARGS=(-fa on)
else
  FA_ARGS=(-fa)
fi

echo "==> Launching llama-server on 127.0.0.1:${LLAMA_PORT} (ctx=${CTX_SIZE}, reasoning_budget=${REASONING_BUDGET})"
nohup "${LLAMA_SERVER}" \
  -m "${MODELS_DIR}/${MODEL_FILE}" \
  --mmproj "${MODELS_DIR}/${MMPROJ_FILE}" \
  --host 127.0.0.1 \
  --port "${LLAMA_PORT}" \
  -ngl 99 \
  -c "${CTX_SIZE}" \
  --parallel 1 \
  "${FA_ARGS[@]}" \
  -ctk q8_0 \
  -ctv q8_0 \
  --jinja \
  --reasoning-budget "${REASONING_BUDGET}" \
  --alias qwen3.8-27b \
  >"${LOGS_DIR}/llama-server.log" 2>&1 </dev/null &
LLAMA_PID=$!
echo "${LLAMA_PID}" > "${LOGS_DIR}/llama-server.pid"

echo "==> Waiting for llama-server /health (up to 180s)..."
LLAMA_READY=0
for _ in $(seq 1 90); do
  if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
    echo "ERROR: llama-server exited prematurely. Tail of ${LOGS_DIR}/llama-server.log:" >&2
    tail -n 40 "${LOGS_DIR}/llama-server.log" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    LLAMA_READY=1
    break
  fi
  sleep 2
done

if [[ "${LLAMA_READY}" -ne 1 ]]; then
  echo "ERROR: llama-server did not become healthy within 180s. Tail of ${LOGS_DIR}/llama-server.log:" >&2
  tail -n 40 "${LOGS_DIR}/llama-server.log" >&2 || true
  exit 1
fi
echo "==> llama-server healthy (PID ${LLAMA_PID})"

# 6. Launch Stage 3 FastAPI/stdlib HTTP wrapper
echo "==> Launching defect_inspector_server.py on 127.0.0.1:${INSPECTOR_PORT}"
nohup python3 "${INSPECTOR_PY}" \
  --llama-url "http://127.0.0.1:${LLAMA_PORT}" \
  --host 127.0.0.1 \
  --port "${INSPECTOR_PORT}" \
  --model qwen3.8-27b \
  --ref-dir "${REFS_DIR}" \
  >"${LOGS_DIR}/inspector.log" 2>&1 </dev/null &
INSPECTOR_PID=$!
echo "${INSPECTOR_PID}" > "${LOGS_DIR}/inspector.pid"

INSPECTOR_READY=0
for _ in $(seq 1 15); do
  if ! kill -0 "${INSPECTOR_PID}" 2>/dev/null; then
    echo "ERROR: defect_inspector_server.py exited prematurely. Tail of ${LOGS_DIR}/inspector.log:" >&2
    tail -n 30 "${LOGS_DIR}/inspector.log" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${INSPECTOR_PORT}/health" >/dev/null 2>&1; then
    INSPECTOR_READY=1
    break
  fi
  sleep 1
done

if [[ "${INSPECTOR_READY}" -ne 1 ]]; then
  echo "ERROR: defect_inspector_server.py did not become healthy" >&2
  tail -n 30 "${LOGS_DIR}/inspector.log" >&2 || true
  exit 1
fi

echo "==> Stage 3 defect inspector ready!"
curl -sf "http://127.0.0.1:${INSPECTOR_PORT}/health"
echo
