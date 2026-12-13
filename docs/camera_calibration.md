# Local ChArUco calibration for UR3_1

Run from the repo root in a desktop terminal. The script uses OpenCV and the standard cell image and state calls. It never calls the gateway calibration service, needs no Jetson workspace file, and does not write settings to the cell. Press **C** in the camera window to toggle the gripper, including without freedrive. Support the board before opening and keep fingers clear. On cam2 the toggle locks after the first sample to preserve the board pose. Adding `--freedrive` requests hand guidance after a separate confirmation. The script sends no automatic trajectories.

## 1. Check the target and camera

The camera flag selects the board automatically. Both use `DICT_4X4_50` and have 24 internal corners.

| Camera | Squares across × down | Square | Marker | Printed pattern without margins |
| --- | --- | --- | --- | --- |
| Wrist (cam1) | 5 × 7 | 30 mm | 22 mm | 150 × 210 mm |
| Fixed (cam2) | 5 × 7 | 13.2 mm | 9.9 mm | 66 × 92.4 mm |

Offline solves use the geometry saved in each session, including older cam2 sessions captured with the large board. Check the print with a ruler. The detector assumes standard OpenCV ChArUco marker placement and IDs starting at zero. Use a rigid backing, avoid glare and leave a light margin.

Keep focus, mounting, camera mode and TCP configuration unchanged. End recording and jogging before using freedrive. Use an assistant at the laptop and someone at the emergency stop. Support the arm before enabling freedrive and until the script confirms it is off. Check clearance through the entire motion, including the board and cables. If communication is lost, check the pendant and confirm freedrive is off before releasing the arm.

## 2. Choose one setup

### Wrist, cam1, eye-in-hand

1. Secure the board flat to the table, face up. Do not move it relative to the robot base.
2. Point the wrist camera at the board. Move the wrist between views, keeping the gripper clear of the pattern.
3. Launch the wrist session.

```bash
.venv/bin/python scripts/calibrate_camera.py --camera wrist --freedrive
```

### Fixed overhead, cam2, eye-to-hand

1. Secure the board rigidly to the gripper facing the overhead camera. Keep the jaws and fingers clear of the markers. The attachment must not slip or flex.
2. Keep the camera fixed. Move the arm and attached board together between views.
3. Launch the fixed session.

```bash
.venv/bin/python scripts/calibrate_camera.py --camera fixed --freedrive
```

Both commands also work with `.venv-calibration/bin/python`. The aliases `cam1` and `cam2` are accepted. Replace `--freedrive` with `--guide` to read instructions offline. Omit both for capture with the arm positioned separately. Use the existing CELL_HOST and CELL_TOKEN settings or workspace key.txt.

## 3. Capture one camera at a time

1. For hand guidance, support the arm and type `go` at the terminal. The arm can go slack. Focus the camera window for the remaining keys.
2. Start with the whole board visible near the image centre. Confirm that the overlay aligns with the internal corners. Coordinates refer to the original unrotated camera feed. Only the preview is scaled.
3. Stop moving and hold still for at least a second. Press **Space** once, then hold the pose until the saved count increments. The script fetches a fresh frame between two TCP readings. This is a stationary approximation, not hardware synchronization. Leave extra settling time if frames lag.
4. Capture **20–30 distinct views** if possible. Cover the centre, edges and corners at several distances. Vary tilt around at least two nonparallel axes. Include both directions of tilt. Avoid collecting only translations or only yaw. At least 12 of 24 corners must be detected in each frame.
5. **U** removes the latest sample. If the board slips, a mount moves or resolution changes, quit and start a new session. Do not mix different sensor crops.
6. Keep the last **three** samples for validation. Choose different poses across the image. **S** ends capture and solves after at least 15 samples. **Q** or **Esc** ends capture without solving. Watch the terminal for freedrive exit confirmation. Camera requests can delay key handling.

## 4. Review the candidate

Each run creates a separate folder in `captures/calibration/<camera>/<timestamp>/`. These files are local and ignored by Git.

- `session.json` stores image dimensions, board parameters, detected IDs, original pixel coordinates and TCP poses after each accepted sample. No raw images are retained.
- `calibration.json` stores the camera matrix, OpenCV distortion coefficients in k1, k2, p1, p2, k3 order, per-view errors and a 4×4 transform in metres. The wrist result is `tcp_from_camera`. The fixed result is `base_from_camera`. Both map camera-frame column vectors into the named parent frame.
- The solver fits intrinsics and hand-eye geometry with the training samples. For each held-out view it estimates the board pose from corners and reports reprojection RMS in pixels plus board consistency in mm and degrees. The stationary reference is the base for cam1 and the TCP for cam2. These consistency checks do not independently measure absolute placement accuracy.

Compare the three validation errors with the precision your grasp requires. High pixel errors suggest poor corners or a lens fit issue. Low pixel errors with poor pose consistency warrant checking mount rigidity, TCP stability, orientation diversity and frame delay. Verify on independent known points before using a transform for robot motion. No calibration is automatically applied to inference or the viewer. A different resolution or crop requires an appropriate camera matrix.

To rerun offline, replace the example path with the printed session path.

```bash
.venv/bin/python scripts/calibrate_camera.py --camera wrist --solve captures/calibration/cam1/TIMESTAMP/session.json
```


## Troubleshooting cam2 detection

Yellow outlines indicate decoded ArUco markers. The corner count tracks the corresponding internal chessboard intersections. Capture requires at least 12 of 24 corners. The fixed camera detector retries weak views with local contrast enhancement or an enlarged crop and returns coordinates in the original image.

- **Few markers:** Start facing the camera squarely. Check focus, reduce reflections and keep shadows off the target. Make the board larger in the actual camera image if possible. Enlarging the preview window does not add detail.
- **Many markers but few corners:** Confirm the printed ID layout is OpenCV 5 across by 7 down, starting at ID 0. A rotated 7 by 5 print has different ID placement. Check the full white margin and keep the gripper off the pattern.
- **Unstable overlay:** Hold the board still, reduce tilt, and wait for stable corners before pressing Space. Inspect validation errors before using the result.

## Recovering after a timeout

Camera reads use a 15-second timeout and one retry. A capture retry starts with a fresh TCP reading. Motion and gripper commands are never retried by this logic. A persistent failure ends capture. Check that freedrive is off before releasing the arm.

If the board attachment, TCP, camera mount, focus and crop are unchanged, append `--resume path/to/session.json` to the capture command. The script checks the camera, board profile and image size and copies the earlier observations into a new session on the next save. The source file stays unchanged. Start fresh if the board slipped or was removed and reattached.
