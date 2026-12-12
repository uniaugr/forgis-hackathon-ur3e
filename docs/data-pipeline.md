# Data & GR00T N1.7 training pipeline

This document defines the shared data contract between:
1. **Isaac Sim / Cosmos Transfer rollouts** (on NVIDIA Brev),
2. **Real UR3 cell demonstrations** (recorded via `cell_api`), and
3. **NVIDIA Isaac GR00T N1.7 fine-tuning** (`nvidia/GR00T-N1.7-3B`).

Both sim and real episodes export into the **exact same LeRobot v2.1 + GR00T dataset format** so they can be validated, merged, and co-trained cleanly.

## 1. Shared schema contract (15 Hz)

| Field | Shape / Type | Convention |
|---|---|---|
| `fps` | `15` | Matches `cell_api` dataset camera rate |
| `observation.state` | `(7,) float32` | `[shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 (rad), gripper (0..1)]` |
| `action` | `(7,) float32` | Next-step `[j1..j6 (rad), gripper (0..1)]` (`0.0 = open ~94.6 mm`, `1.0 = closed ~0.7 mm`) |
| `observation.images.cam_overhead` | RGB MP4 (`yuv420p`) | Overhead camera (real cell `cam2`) |
| `observation.images.cam_wrist` | RGB MP4 (`yuv420p`) | Wrist camera (real cell `cam1`) |
| `task` | `str` | Atomic pick prompt (e.g. `"pick a blue terminal block and lift it"`) |

### Important UR3 joint limits to respect in simulation
Keep simulated trajectories inside the gateway's active joint limits on `UR3_1`:
- `shoulder_pan`: `[-185°, +185°]`
- `shoulder_lift`: `[-180°, 0°]`
- `elbow`: `[-160°, 0°]`
- `wrist_1`: `[-180°, 0°]` (keep `< -10°` by pointing the gripper down)
- `wrist_2`: `[0°, +180°]`
- `wrist_3`: continuous

`scripts/lerobot_export.py validate` warns if any episode exceeds these bounds.

### Recommended atomic prompts
Keep GR00T N1.7 episodes short (grasp target color + lift clear of the crate), and handle multi-angle defect inspection + bin placement in the outer state machine:
- `"pick a blue terminal block and lift it"`
- `"pick a black terminal block and lift it"`
- `"pick a beige terminal block and lift it"`

## 2. Generating Isaac Sim rollouts on Brev

Inside the Brev `vscode` container (`/workspace/isaaclab` + `/workspace/forgis-hackathon-ur3e`):

1. **Build CAD block USDs once** (kept outside git in `/workspace/assets/blocks/`):
   ```bash
   cd /workspace/isaaclab
   uv run python /workspace/forgis-hackathon-ur3e/scripts/convert_cad_blocks.py \
     --cad-dir /workspace/assets/cad_raw \
     --out-dir /workspace/assets/blocks
   ```
   Converts `RS PRO 878-7496` (blue/black) and `Wieland WTN 4` (beige) binary STLs (`housing`, `clamps`, `screws`, `busbar`) into centered right-handed Z-up meter USDs with linear-space PBR materials and lightweight `convexHull` colliders (good + `missing_screw` defect variants).

2. **Check calibration pose against the real cell** (optional, renders `cam_overhead` at `640x640` full-sensor or `640x480` dataset crop and `cam_wrist` at `640x360`):
   ```bash
   uv run isaaclab -p /workspace/forgis-hackathon-ur3e/scripts/sim_ur3_kitting.py \
     --pose-check --cam2-full-sensor --out /tmp/sim_pose_check
   ```

3. **Generate headless episodes at 15 Hz** (calibrated `UR3_1` cell geometry, HDRI + ceiling `RectLight` specular glare, procedural tabletop/crate scuff textures cached in `/workspace/assets/textures/`, `cam_wrist` radial barrel distortion, cables/ChArUco/randomized clutter, multi-part Damiao gripper, and 20 CAD blocks):
   ```bash
   cd /workspace/isaaclab
   uv run isaaclab -p /workspace/forgis-hackathon-ur3e/scripts/sim_ur3_kitting.py \
     --num-episodes 100 \
     --out /workspace/forgis-hackathon-ur3e/sim_rollouts
   ```
   Edit cell/camera/lighting/distortion settings in [config/sim_layout.json](../config/sim_layout.json) or pass `--assets-dir` to override `/workspace/assets/blocks`. To watch the simulation live in the Brev web viewer (`/viewer/`), add `--viz kit --livestream 2`.

> **Brev `vscode` container note:** The container exports `UV_PROJECT_ENVIRONMENT=/opt/isaaclab-venv` globally. When running `uv sync` in `/workspace/forgis-hackathon-ur3e`, isolate the repo's `.venv`:
> ```bash
> cd /workspace/forgis-hackathon-ur3e
> unset VIRTUAL_ENV && UV_PROJECT_ENVIRONMENT=/workspace/forgis-hackathon-ur3e/.venv uv sync
> ```
> After that, invoke repo scripts directly with `.venv/bin/python scripts/lerobot_export.py ...`.

## 3. Exporting from Isaac Sim & Cosmos Transfer

You have two equally clean ways to feed Isaac Sim (and Cosmos Transfer) rollouts into `scripts/lerobot_export.py`:

### Option A — Write directly from Python (`LeRobotV2Writer`)
```python
import sys
sys.path.insert(0, "scripts")
from lerobot_export import LeRobotV2Writer

with LeRobotV2Writer("datasets/sim_ur3", fps=15) as writer:
    writer.add_episode(
        states=states,      # (N, 7) float32: [j1..j6 rad, gripper 0..1]
        actions=actions,    # (N, 7) float32: next-step [j1..j6 rad, gripper 0..1]
        task="pick a blue terminal block and lift it",
        videos={
            "cam_overhead": overhead_rgb_frames,  # list of (H, W, 3) uint8 RGB arrays
            "cam_wrist": wrist_rgb_frames,
        },
    )
```

### Option B — Dump simple rollout folders (ideal before/after Cosmos Transfer)
Write one folder per episode:
```text
sim_rollouts/ep_0001/
├── steps.npz           # joints (T, 6) rad + gripper (T,) [0..1]  (or states (N,7) + actions (N,7))
├── meta.json           # {"task": "pick a blue terminal block and lift it", "fps": 15}
├── cam_overhead.mp4    # or cam_overhead/000000.jpg ... (Cosmos Transfer can replace the MP4 directly)
└── cam_wrist.mp4       # or cam_wrist/000000.jpg ...
```
Then convert all rollouts in one command (using `.venv/bin/python` on Brev, or `uv run python` locally):
```bash
cd /workspace/forgis-hackathon-ur3e
.venv/bin/python scripts/lerobot_export.py convert-npz sim_rollouts/ep_* \
  --out datasets/sim_ur3 --image-size 640x480
.venv/bin/python scripts/lerobot_export.py validate datasets/sim_ur3
```

## 4. Exporting real `cell_api` demonstrations

Download recorded episodes from the cell, then run:
```bash
uv run python scripts/lerobot_export.py convert-real ~/episodes/ep_* \
  --out datasets/real_ur3 --image-size 640x480 --only-success
```
Real `cam2` is mapped to `observation.images.cam_overhead`, `cam1` to `observation.images.cam_wrist`, and gripper width is normalized to `[0, 1]` using `episode.json` calibration (fallback: `94.6 mm` open, `0.7 mm` closed).

> Tip: `sim_ur3_kitting.py` renders native `640x480` (4:3, matching `cam2`'s `2240x1680` dataset crop) for `cam_overhead` and `640x360` (16:9, matching `cam1`'s `1280x720`) for `cam_wrist`. Omit `--image-size` in `convert-npz` to keep native per-camera aspect ratios, or pass `--image-size 640x480` across both `convert-npz` and `convert-real` if a uniform resolution is needed.

## 5. Merging and validating before training

Combine sim / Cosmos-augmented episodes with real episodes, then validate before launching a Brev GPU job:
```bash
.venv/bin/python scripts/lerobot_export.py merge datasets/sim_ur3 datasets/real_ur3 --out datasets/mixed_ur3
.venv/bin/python scripts/lerobot_export.py validate datasets/mixed_ur3
```

## 6. Fine-tuning GR00T N1.7 on Brev

The exporter writes `meta/modality.json` matching [config/gr00t_ur3_modality.py](../config/gr00t_ur3_modality.py) 1:1:
- `video`: `overhead`, `wrist`
- `state`: `arm` (`[0:6]`), `gripper` (`[6:7]`)
- `action`: `arm` (`RELATIVE`, `NON_EEF`, `DEFAULT`), `gripper` (`ABSOLUTE`, `NON_EEF`, `DEFAULT`), default 16-step horizon (`GROOT_ACTION_HORIZON=16`)
- `language`: `annotation.human.task_description` → `task_index`

Launch fine-tuning on Brev (with `NVIDIA/Isaac-GR00T` cloned at `~/Isaac-GR00T`, or set `ISAAC_GROOT_DIR`):
```bash
./scripts/train_gr00t_n17.sh datasets/mixed_ur3 checkpoints/ur3_groot_n17
```
Override defaults via environment variables if needed:
```bash
BASE_MODEL=nvidia/GR00T-N1.7-3B BATCH_SIZE=32 MAX_STEPS=10000 GROOT_ACTION_HORIZON=16 \
  ./scripts/train_gr00t_n17.sh datasets/mixed_ur3 checkpoints/ur3_groot_n17
```
