# The gripper: OpenArm parallel-link gripper

The gripper on UR3_1 is **Enactic's OpenArm parallel-link gripper**: a motor (the black cylinder), a hand with two
linear rails and a linkage (silver), and two curved black fingers that slide along the opening axis. (The organisers'
setup repo and `cell.yaml` call it a "Damiao gripper", after its motor.)

## CAD
Open source (Apache-2.0): <https://github.com/enactic/openarm_description>, component
`assets/end_effector/parallel_link` (meshes `link7`, `hand`, `finger`; URDF-style configs under `config/`).
It is not vendored here. `scripts/fetch_openarm_gripper.sh` clones it and `scripts/convert_openarm_gripper.py` turns it
into USD parts for the Isaac Sim twin (outside git, `/workspace/assets/openarm` on Brev).

## Numbers from the CAD (hand frame: z = approach axis, y = opening axis)
| | |
|---|---|
| Fingertips (closed) | 100.5 mm from the hand origin |
| Motor top face to fingertips | **151.1 mm** |
| Hand plate | 57 x 168 mm |
| Finger stroke | 0 to 44 mm each (URDF). The cell reports 0.7 to 94.6 mm between the fingers |
| Mass | motor 0.41 kg + hand 0.17 kg + 2 x 0.074 kg = **0.73 kg** (the OpenArm bracket above the motor included) |

## What it means for our cell
- `cells/UR3_1/tool.yaml` has the TCP at **0.176 m** from the flange to the closed fingertips, and a payload of
  **0.6 kg, an estimate that was never weighed**. The CAD says the motor-top-to-fingertips length alone is 0.151 m, so
  our flange-to-motor adapter plate would be about **25 mm**. That is consistent, but please measure it: with a ruler,
  the distance from the UR3 flange face to the top of the black cylinder.
- The CAD mass (0.73 kg, without the adapter plate and the camera bracket) is above the 0.6 kg in `tool.yaml`. A wrong
  payload makes the arm drift in freedrive and trigger false protective stops (the organisers' troubleshooting says so).
  Weigh the whole tool (gripper + adapter + camera) and tell the organisers so both `tool.yaml` and the pendant get the
  right value.
- The CAD has no foam pads on the fingertips; the real fingers have black foam/rubber pads on their inner tips.
