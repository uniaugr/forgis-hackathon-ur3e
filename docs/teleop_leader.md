# Design: SO-101 leader arm → UR3e teleop (prototype)

Status: agreed, not built. Scope: a standalone `teleop.py` that drives the UR3e cell from a LeRobot SO-101 leader
arm through `cell_api` (v0.4.0). Data collection (`collect.py --teleop leader`) comes later and reuses its loop.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Scope | Standalone `teleop.py` first | Proves mapping + latency before adding episodes, poses, CSV |
| Mapping | Joint-to-joint, **wrist for wrist** | No IK; the UR wrist bends and twists like the hand's (a pitch lock was tried: not intuitive) |
| Engage | **Clutch** (relative deltas) | No jump, no alignment step, re-index the leader like lifting a mouse |
| Engage control | **Space** toggles, `q` quits (raw terminal, stdlib `termios`/`tty`) | No extra deps; e-stop person stays at the pendant |
| Gripper | Binary + hysteresis, own thread | `gripper_open/close` block until stopped; `grip_detected` stays usable for auto-success later |
| Leader driver | `feetech-servo-sdk` (`scservo_sdk`) + own conversion | Small dep, no torch; same formula lerobot uses |
| Safety (software) | Joint speed clamp + singularity hold | Cell protective stops + e-stop person cover the rest |
| Knobs | `teleop.json` next to the script | Tune without touching code |
| Link | Laptop USB ← leader; laptop **Wi-Fi** → cell first (`lookahead_s` 0.15) | `cell_api` docs only describe the event's Wi-Fi; Ethernet (steadier, lookahead 0.06) only if the organisers offer a port |

Not doing (add when needed): Cartesian FK→IK, absolute/puppet mode, Z floor via FK, joint window, read watchdog
beyond the cell's own 1 s servo timeout, proportional gripper, hold-to-run.

## Hardware & interfaces

- **Leader**: SO-101 (`so_leader`), 6 Feetech STS3215 on one serial bus, 1 Mbaud, ids 1–6:
  `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`.
  Calibration: the existing lerobot file `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/<leader_id>.json`.
- **Cell** (`cell_api.Cell(host, CELL_TOKEN)`), the only calls used:
  `state()`, `servo_start()`, `servo(times, positions)`, `servo_stop()`, `gripper_open()`, `gripper_close()`,
  `gripper_state()`, `stop()`. Joint order from `capabilities()["joint_names"]` (UR: base, shoulder, elbow,
  wrist1, wrist2, wrist3).
- Servo contract (from `cell_api`): a batch is timed joint targets ≤ 3 s ahead, it replaces the rest of the previous
  batch; first batch within 1 s of `servo_start()`; no batch for 1 s → the cell ends the servo; moves and freedrive
  are refused while servoing; `servo_stop()` answers with the loop's timing stats.

## Leader reading

1. Open the port with `scservo_sdk` (`PortHandler`, `PacketHandler(0)`), 1 000 000 baud.
2. **Startup check**: read `Homing_Offset` (addr 31, 2 bytes, sign-magnitude, sign bit 11) from each motor and compare
   with the JSON's `homing_offset`. Mismatch → refuse to start ("leader calibrated with another file").
3. Each tick: one `GroupSyncRead` of `Present_Position` (addr 56, 2 bytes) for ids 1–6.
4. Convert like lerobot (`DEGREES` / `RANGE_0_100` modes):
   - joints: `deg = (raw − (range_min+range_max)/2) × 360/4095`, negated if `drive_mode == 1`, then → rad.
   - gripper: `g = (clamp(raw) − range_min)/(range_max − range_min)` in 0..1, inverted if `drive_mode == 1`.
5. `wrist_roll` spans the full turn (0..4095): take its per-tick delta wrapped to (−π, π] and accumulate, so the wrap
   point never reads as a 360° jump.

A failed sync-read raises → disengage (servo_stop), print, stay running.

## Mapping (clutch)

On **engage** (space): read UR joints `q0 = state()["position"]` and leader angles `L0`. Then `servo_start()` and send the first batch immediately (target = `q0`).

Each tick, with `d = L − L0` (wrist_roll from the accumulated delta):

| UR joint | target |
|---|---|
| base | `q0.base + s_pan · d.shoulder_pan` |
| shoulder | `q0.shoulder + s_lift · d.shoulder_lift` |
| elbow | `q0.elbow + s_elbow · d.elbow_flex` |
| wrist1 | `q0.wrist1 + s_wflex · d.wrist_flex` |
| wrist2 | `q0.wrist2` (held) |
| wrist3 | `q0.wrist3 + s_roll · d.wrist_roll` |

`s_*` = per-joint sign × scale (knobs, default ±1.0, signs found in the dry run). At engage `d = 0`, so the target is
exactly `q0`: no jump by construction. If home is tool-vertical, the tool stays vertical.

**Disengage** (space again): `servo_stop()`, the arm stops where it is. Re-engaging re-reads `q0`/`L0`.

**Speed clamp**: the per-tick step (new target − previous target, all 6 joints) is **scaled as one vector** by a single
factor so its largest joint step is ≤ `max_speed_rad_s × dt` (default 1.0 rad/s). Not per-joint: a uniform scale keeps
the motion direction unchanged. A slipped hand or bad read can't fling the arm; the arm lags instead.

**Singularity hold**: a UR's |det J| = |a2·a3·sin(elbow)·sin(wrist2)·reach|, reach = a2·cos(shoulder) +
a3·cos(shoulder + elbow) + d5·sin(shoulder + elbow + wrist1), the wrist's horizontal distance from the base axis past
the shoulder offset (checked against a numeric Jacobian). wrist2 is held, so only two are reachable: the elbow straight
(|sin(elbow)| < sin(`singularity_margin.elbow_deg`), default 15°; the cell's elbow limit is 0, i.e. straight) and the
wrist over the base (|reach| < `singularity_margin.shoulder_m`, default 0.1 m). A clamped step that ends deeper inside
either margin, or across the singularity, is dropped: shoulder, elbow and wrist1 hold while base and wrist3, which don't change |det J|, still follow; it keeps
being servoed; moving out of a margin is always allowed. The servo is joint space, so no IK can blow up near a
singularity; the hold keeps the arm and the recorded demos clear of poses a Cartesian controller can't use.

**Floor hold**: pressing the tool into the table trips the UR's protective stop. On engage the TCP's offset in the
flange frame comes from `state()["tcp_pose"]` and forward kinematics (the cell's arm is a **UR3**, `capabilities()["robot"]`:
UR3e DH are ~2 cm off at the wrist; UR3 DH agree with the cell's TCP within ~2 mm). A step whose TCP ends below
`floor_z_m` (default 0.005 m) and lower than the previous one is held like a singularity; moving up is always allowed.

**Shape matching on engage**: the feel depends on the two arms having the same shape far more than on their link
lengths (same shape: tip directions within ~8°, 14° folded; 45° of elbow apart: ~35°). Once per leader, posed by eye
like the UR, `c` saves `leader_offset.<leader_id>` = UR angle − sign·leader angle for pan, lift, elbow, wrist_flex
(wrist1; `sign_scale.wrist_flex` −1, the same URDF axis as lift and elbow). Then every Space, before `servo_start`:
the leader's motors get goal = present, torque on, `Goal_Speed` 400 steps/s, goal = the UR's shape (clamped to the
calibrated range); within 2° or at the deadline, torque off (also on Ctrl-C), and the clutch engages from there.
wrist_roll and the gripper aren't moved. The UR never moves for this. A dry run with the cell reachable does it too.

## Loop & timing

- Main loop at `rate_hz` (default 50): read leader → map → clamp → `servo(times=[lookahead_s], positions=[target])`
  with `lookahead_s` default 0.06 (Ethernet; raise to ~0.15 on Wi-Fi). One REQ round-trip per tick.
- Log a warning when a tick (read + servo call) overruns `1/rate_hz`.
- 50 Hz stays the default. The leader can keep up (6×2-byte sync read at 1 Mbaud is ~1–2 ms + USB latency; lerobot reads
  it at 30–60 Hz). The likely bottleneck is `cell_api` opening a new REQ socket per call (`client.py _ask`), so each tick
  pays connect + round-trip. `--dry` prints the measured leader read time; lower `rate_hz` in `teleop.json` if the
  overrun warnings or `servo_stop()`'s report say so.
- On `q`, Ctrl-C, or any exception: `servo_stop()` if engaged, print its timing answer, close the port. A `CellError`
  from `servo` → disengage, print the reason, keep running (re-engage with space).

## Gripper thread

- Hysteresis on the leader gripper value `g` (0..1): `g > close_above` (0.6) → `gripper_close()`;
  `g < open_below` (0.4) → `gripper_open()`. Only on state change. Direction knob `gripper_invert` in case 0 = open.
- Runs in its own thread fed by the main loop's latest `g`, because the calls block until the gripper stops. It is
  active only while engaged.
- **Sync on engage**: the hysteresis state resets to unknown on each engage, so a leader already past a threshold
  moves the gripper to match right away; afterwards it mirrors the leader while engaged.

## Config: `teleop.json`

```json
{
  "host": "192.168.252.40",
  "port": "/dev/tty.usbmodemXXXX",
  "leader_id": "leader_mosaico_01",
  "rate_hz": 50,
  "lookahead_s": 0.15,
  "max_speed_rad_s": 1.0,
  "sign_scale": {"shoulder_pan": 1.0, "shoulder_lift": 1.0, "elbow_flex": 1.0, "wrist_roll": 1.0},
  "gripper": {"close_above": 0.6, "open_below": 0.4, "invert": false},
  "singularity_margin": {"elbow_deg": 15, "shoulder_m": 0.1},
  "floor_z_m": 0.005
}
```

Host comes from `teleop.json` only (`CELL_HOST` in `.env` is ignored). Token from env `CELL_TOKEN`, loaded from `.env`
with a small copy of `load_dotenv()` from `scripts/camera_view.py` (no new dependency), never printed or stored in the
JSON. `--config`, `--port`, `--leader-id` flags override the file.

## CLI

```
uv run python teleop.py --dry       # no servo: prints leader angles → UR targets at rate_hz (state() read-only if reachable)
uv run python teleop.py             # teleop: space engage/disengage, q quit
uv run python teleop.py selftest    # assert-based checks of the pure logic
```

## Dependencies & files

- Add `feetech-servo-sdk` to `pyproject.toml` (imports as `scservo_sdk`; pulls `pyserial`).
- New: `teleop.py`, `teleop.json` (repo root, so `collect.py` can import it later), a "Leader-arm teleop" section in
  `README.md`.

## Self-check (`selftest`)

Pure functions only, no hardware:
- engage gives zero delta → target == `q0`;
- wrist_flex drives wrist1, wrist2 held, for random deltas;
- speed clamp bounds the per-tick step;
- singularity hold: a step it lets through never ends deeper inside a margin or across; into, deeper, across are held;
- wrist_roll wrap: 4090 → 5 ticks reads as a small positive delta;
- gripper hysteresis: no toggling between 0.4 and 0.6;
- ticks→rad conversion on a known calibration entry (incl. `drive_mode` 1, sign-magnitude decode).

## Acceptance (prototype is done when)

1. **Dry run**, no robot: moving each leader joint moves the right UR target in the right direction (fix
   `sign_scale`).
2. **Engage/disengage 10×**: no visible jump on any engage; the arm holds on disengage.
3. **Grasp + lift**: the operator picks a terminal block from the source bin and lifts it using only the leader, tool
   vertical.
4. **Servo timing**: `servo_stop()`'s timing report shows no underruns over a 2-minute session.

## Safety at the cell

Someone stays at the e-stop for every non-dry run. First live run at `max_speed_rad_s: 0.3`.

## Build session (2026-12-12): instructions and state

Instructions from the user:
- Build this doc on branch **`feat/teleop-leader`**. **Do not commit**: leave everything uncommitted for review.
- Don't assume: ask the user when something is not settled by this doc or the code.
- Decisions taken (already written into the sections above): uniform step scaling for the clamp, 50 Hz default and
  measure, host from `teleop.json` + token from `.env`.

- Later decisions: `drive_mode` 1 negates joints as written above, although lerobot's DEGREES mode doesn't (all
  current `so_leader` files have `drive_mode` 0, so no difference today); no smoothing; gripper syncs on engage;
  the arm holds at a margin from the elbow and shoulder singularities (asked for after the first live runs);
  every engage first moves the leader (not the UR) into the UR's shape, from offsets saved once with `c`.

Done so far:
- Branch `feat/teleop-leader` created.
- `uv add feetech-servo-sdk` ran: `pyproject.toml` + `uv.lock` changed (pulls `pyserial`).
- `teleop.py`, `teleop.json`, README "Leader-arm teleop" section written; `selftest` passes. The main loop was also
  run against a fake leader + fake cell (engage holds `q0`, steps clamped, pitch exact, gripper syncs, a failed read
  disengages, `q` stops the servo and closes the port).
- No leader was plugged in (no `/dev/tty.usbmodem*`), so nothing ran on hardware yet.

Still to do: the acceptance steps at the cell.

Notes from reading the installed packages:
- `scservo_sdk`: `PortHandler(port)`, `.openPort()`, `.setBaudRate(1_000_000)`; `PacketHandler(0)` sets little-endian
  (`SCS_END=0`), as the STS3215 expects. `GroupSyncRead(port, ph, 56, 2)`, `.addParam(id)`, `.txRxPacket()` returns
  `COMM_SUCCESS` (0) on success, then `.isAvailable(id, 56, 2)` / `.getData(id, 56, 2)`. Single reads:
  `ph.read2ByteTxRx(port, id, 31)` → `(value, result, error)`.
- `cell_api`: each call uses its own socket, so gripper calls from the gripper thread run alongside the main loop's
  `servo()` calls.
- Calibration files present for `so_leader`: `leader_mosaico_01/02/03`, `leader_albert`, `leader_frank`, `black`.

## Open points (decide at the cell)

- ~~Which leader (`leader_id`) and its serial port~~: `black` on `/dev/tty.usbmodem5B610343691` (homing offsets 6/6
  match `black.json`, 0/6 for the others); leader reads 1.0 ms median, 0 failures in 121 reads.
- Link: Wi-Fi first (`cell_api` per call: 73 ms median, 112 ms p95 with a new socket each call; 18 ms on one kept
  socket); first try at `rate_hz` 10, `lookahead_s` 0.15, `max_speed_rad_s` 0.3.
- Gripper direction (`invert`) and thresholds: check in the dry run.
- Whether `lookahead_s` 0.06 is smooth enough: tune from the timing report and by eye.
- Scale ≠ 1.0: only if the UR feels too slow/fast relative to the leader.
