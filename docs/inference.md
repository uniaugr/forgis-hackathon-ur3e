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
Checkpoint: `~/forgis/checkpoints/a100_2k/checkpoint-2000` (2000-step sanity run on sim_snapshot_1; replace with the real one).

## Run
```bash
# on the box (already running if you did the setup); binds 127.0.0.1 only, token in ~/.groot_server_token
bash scripts/serve_groot_policy.sh [checkpoint_dir]        # log: ~/serve.log

# on the laptop
ssh -N -L 5555:127.0.0.1:5555 groot-inference               # leave open
export GROOT_API_TOKEN=$(ssh groot-inference cat ~/.groot_server_token)
uv run --with pyzmq --with msgpack --with msgpack-numpy python scripts/groot_policy_client.py \
    --task "pick a blue terminal block and lift it"          # DRY RUN: reads the cell, asks the policy, moves nothing
# real motion (needs config/workspace_box.json and someone at the emergency stop):
... scripts/groot_policy_client.py --task "..." --execute
```
The task must be one of the trained prompts (blue / black / beige "pick a ... terminal block and lift it").

## Contract (checked against the live server)
- Obs: `video.overhead` + `video.wrist` `(1,1,480,640,3) uint8 RGB`; `state.arm (1,1,6)` rad, `state.gripper (1,1,1)` 0 open..1 closed;
  `language.annotation.human.task_description [[prompt]]`.
- Action: `arm (1,16,6)` **absolute** joint targets (rad), `gripper (1,16,1)` 0..1 absolute. 15 Hz.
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
