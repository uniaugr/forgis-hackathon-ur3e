# Inference backend: GR00T on Brev, driven from the laptop

```
UR3 cell (192.168.252.40:5560) <--Wi-Fi-- laptop: scripts/groot_policy_client.py --SSH tunnel--> Brev `groot-inference`
   cam1/cam2, joints, servo                 builds obs, clamps + sends servo                    GR00T server (127.0.0.1:5555)
```

The cell gateway is only reachable from the event Wi-Fi, so the laptop is the bridge. GR00T's official deployment guide
(`Isaac-GR00T/getting_started/real_world_deployment.md`, `policy.md`) recommends exactly this split: a ZMQ
`PolicyServer` on the GPU box, a light client at the robot.

## Box
`groot-inference`: RTX 6000 Ada 46 GB, $0.89/h (Brev, massedcompute). GR00T installed by `scripts/setup_groot_trainer.sh`.
Live server on the box: `~/forgis/checkpoints/ur3_strict_2k/checkpoint-2000` on `127.0.0.1:5558` (trained on real UR3 episodes `ur3_strict`; `pairs640_3k/checkpoint-3000` is also staged under `~/forgis/checkpoints/`).

## Run
```bash
# on the box (already running if you did the setup); binds 127.0.0.1 only, token in ~/.groot_server_token
PORT=5558 bash scripts/serve_groot_policy.sh ~/forgis/checkpoints/ur3_strict_2k/checkpoint-2000

# on the laptop (terminal 1: keep tunnel open)
bash scripts/run_groot_tunnel.sh 5558

# on the laptop (terminal 2)
export GROOT_API_TOKEN="$(ssh -F ~/.brev/ssh_config groot-inference cat ~/.groot_server_token)"
# Read-only check against the live cell + live GR00T server (moves nothing):
uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige" --check-only
# Standalone policy client dry run (moves nothing):
uv run python scripts/groot_policy_client.py --task "pick a blue terminal block and lift it"
# Real motion (needs config/workspace_box.json, calibrated stations/homography, atlas, and someone at the e-stop):
uv run python scripts/kitting_pipeline.py --instruction "3 blue, 1 black, 1 beige" --execute
```
The task must be one of the trained prompts (blue / black / beige `"pick a ... terminal block and lift it"`).

## Contract (checked against the live server on `groot-inference:5558` and live `UR3_1`)
- Obs: `video.overhead` + `video.wrist` `(1,1,480,640,3) uint8 RGB`; `state.arm (1,1,6)` rad, `state.gripper (1,1,1)` 0 open..1 closed;
  `language.annotation.human.task_description [[prompt]]`.
- **Camera framing**: `groot_policy_client.format_camera_frame()` matches the cell's dataset recorder (`cam2` full-sensor `2840x2840` is cropped to the centred `2240x1680` ROI before resizing to `640x480`; `cam1` `1280x720` is centre-cropped to `960x720` 4:3 before resizing to `640x480`). Both cameras are fetched in parallel (~0.41 s).
- Action: `arm (1,16,6)` **absolute** joint targets (rad), `gripper (1,16,1)` 0..1 absolute. 15 Hz.
- **Gripper close threshold**: `0.30` (real `ur3_strict` closed-on-block readings span `0.36..0.79`, while open is `0.00..0.004`).
- **Servo timing**: total `observe + get_action` over Wi-Fi + SSH tunnel is ~0.98–1.25 s, which exceeds `cell_api`'s 1 s servo watchdog if batches end bare. Both `GrootPicker` and `groot_policy_client.py` append a 2.0 s stationary hold tail (capped at 2.9 s) to each batch and send a fresh 2.9 s stationary hold right before blocking `gripper_close()`.
- Why a token + tunnel: the protocol has no TLS and sends the token in clear, so the port is never public.
- The stock `run_gr00t_server.py` has no `--api-token`; `scripts/groot_serve.py` adds it (token from env, not argv).

## Measured (random-noise obs)
0.18 s per call on the box (GPU), ~0.65 s through the tunnel from the laptop (2 x 0.9 MB raw frames). Stop-and-go risk:
next steps are JPEG-compress frames / lower resolution, run async with RTC (see the deployment guide section 6).

## Caveats
- This checkpoint is trained on **sim** data (OpenArm gripper, sim cameras): do not expect it to work on the real cell
  without real demonstrations. The client exists to prove the loop and to host the real fine-tune later.
- The client refuses a first action >10 deg from the arm, leaving the workspace box, or an arm that does not follow.
- Stop the box when idle: `brev stop groot-inference`.
