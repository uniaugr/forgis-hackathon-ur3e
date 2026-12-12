# Stage 3 defect & color inspection service (`pf-pc27`)

This service runs **Qwen3.8-27B** (`unsloth/Qwen3.8-27B-GGUF`, `UD-Q4_K_M` 15.43 GB + `mmproj-BF16.gguf` 0.87 GB) inside `llama.cpp` (`llama-server`) on `pf-pc27`'s RTX 3090 (24 GB VRAM), wrapped by a stdlib HTTP server that returns structured JSON verdicts and deterministic bin-routing decisions.

## Architecture

```text
Laptop client (scripts/defect_inspector_client.py)
   │  HTTP POST http://127.0.0.1:8090/inspect  (via SSH tunnel)
   ▼
defect_inspector_server.py (pf-pc27 127.0.0.1:8090)
   │  attaches known-good refs from /scratch2/hshang/defect_inspector/refs/
   │  enforces strict JSON schema & disable-thinking by default
   ▼
llama-server (pf-pc27 127.0.0.1:8081, RTX 3090, Qwen3.8-27B-UD-Q4_K_M + mmproj-BF16)
```

## 1. Open the SSH tunnel from your laptop

Both `llama-server` (`:8081`) and `defect_inspector_server.py` (`:8090`) bind to `127.0.0.1` on `pf-pc27` (`pf`). Keep a single SSH tunnel running in a terminal on your laptop:

```bash
ssh -N -L 8090:127.0.0.1:8090 pf
```

Verify the service is ready:

```bash
cd /Users/jojo/.t3/projects/forgis-hackathon-ur3e
uv run python scripts/defect_inspector_client.py --health
```

## 2. Add known-good reference photos (optional, recommended for unseen defects)

Copy sharp photos of known-good blocks into `/scratch2/hshang/defect_inspector/refs/` on `pf-pc27` named by color (the server reloads modified files automatically without restart):

```text
/scratch2/hshang/defect_inspector/refs/
├── good_blue.jpg
├── good_black.jpg
└── good_beige.jpg
```

When `expected_color` (or `needed_colors`) is passed in `/inspect`, matching reference photos are automatically attached alongside the inspected camera views so Qwen3.8-27B can compare against intact parts when judges drop in an unseen defect.

## 3. Run inspection from the CLI or Python

Inspect saved snapshots (for example, multiple wrist angles):

```bash
uv run python scripts/defect_inspector_client.py \
  --images captures/cam1_0deg.jpg captures/cam2_0deg.jpg captures/cam2_90deg.jpg \
  --needed blue black \
  --expected blue
```

Or capture read-only frames directly from the cell cameras (moves nothing) and inspect them:

```bash
uv run --env-file .env python scripts/defect_inspector_client.py \
  --live --cameras cam1 cam2 --needed blue black beige
```

### Response format & routing logic

`POST /inspect` returns:

```json
{
  "color": "blue",
  "is_defective": false,
  "confidence": 0.94,
  "defect_type": "none",
  "reason": "clamp screws and rail foot intact across all views",
  "decision": "kit",
  "latency_ms": 1420.5,
  "num_images": 2,
  "used_references": ["good_blue.jpg"]
}
```

`decision` is computed deterministically:
- **`reject`**: `is_defective` is `true`, `confidence < min_confidence` (default `0.70`), or `color == "unknown"`.
- **`kit`**: clean, known color, and present in `needed_colors` (or `needed_colors` omitted).
- **`return_to_source`**: clean, known color, but not currently needed by the kit recipe (autonomous mistake recovery).

## 4. Redeploy or restart on `pf-pc27`

All binaries, weights, and logs live on fast local storage under `/scratch2/hshang/defect_inspector/`. To restart or update from `pf-pc27`:

```bash
/scratch2/hshang/defect_inspector/setup_pf_inspector.sh
```

Logs:
- `/scratch2/hshang/defect_inspector/logs/llama-server.log`
- `/scratch2/hshang/defect_inspector/logs/inspector.log`
