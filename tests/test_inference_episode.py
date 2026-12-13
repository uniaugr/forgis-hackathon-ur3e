"""Offline regression tests. No cell, credentials, SSH or GPU required."""
from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

if not __package__:  # Support direct invocation from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import inference_episode as episode
from utils import groot_picker as picker
from scripts import measure_workspace
from utils.motion_primitives import GRASP_HOME_POSE


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.cell = cell = Mock()
        cell.capabilities.return_value = dict(joint_names=episode.JOINTS, commands=["servo"],
                                              joint_min=[-6] * 6, joint_max=[6] * 6)
        cell.jog_status.return_value = {"on": False}
        self.state = dict(mode="ready", moving=False, position=[0.] * 6,
                          age_s=0.01, tcp_pose=GRASP_HOME_POSE)
        cell.state.side_effect = lambda: dict(self.state)
        cell.move_l.side_effect = lambda *a, **kw: self.state.update(tcp_pose=GRASP_HOME_POSE)
        self.state["tcp_pose"] = [0.34, -0.26, 0.19, *GRASP_HOME_POSE[3:]]
        cell.gripper_state.return_value = {"width": episode.OPEN, "busy": False, "grip_detected": False}
        cell.gripper_close.side_effect = lambda: cell.gripper_state.return_value.update(
            width=0.058, grip_detected=True)
        cell.image.return_value = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
        cell.record_start.return_value = "id"
        cell.record_status.side_effect = lambda: {
            "recorder": {"recording": cell.record_start.called, "episode": "id"}}

        def servo(times, positions):
            if len(times) > 1:
                self.state["position"] = positions[-1]
                z = 0.16 if cell.gripper_close.called else 0.12
                self.state["tcp_pose"] = [0.36, -0.26, z, *GRASP_HOME_POSE[3:]]

        cell.servo.side_effect = servo
        self.policy = Mock(return_value={"arm": np.zeros((1, 16, 6)), "gripper": np.full((1, 16, 1), 0.38)})

    def run_cli(self, *, execute=True, answer="go", stop=None, box=True):
        args = ["inference_episode.py", "--color", "brown"]
        if execute:
            args.append("--execute")
            if box:
                args.extend(["--box", "0.15", "-0.4", "0.05", "0.5", "-0.1", "0.4"])

        def poll(read, write, error, timeout):
            finished = stop is not None and stop()
            if finished:
                return read, [], []
            time.sleep(timeout)
            return [], [], []

        with (patch.object(episode, "Cell", return_value=self.cell),
              patch.object(episode, "read_cell_token", return_value="dummy"),
              patch.object(episode, "connect", return_value=nullcontext(self.policy)),
              patch.object(episode.sys, "argv", args),
              patch.object(episode.sys, "stdin", Mock()),
              patch.object(episode.select, "select", side_effect=poll),
              patch("builtins.input", side_effect=[answer, "", "1"] if stop else [answer, "1"]),
              redirect_stdout(io.StringIO())):
            episode.main()

    def test_preview_and_cancel_only_read(self):
        self.run_cli(execute=False)
        self.run_cli(answer="cancel")
        self.assertEqual(self.policy.call_count, 4)
        reads = {"capabilities", "jog_status", "record_status", "state", "gripper_state", "image"}
        self.assertTrue(all(call[0] in reads for call in self.cell.method_calls))

    def test_recording_cycle(self):
        self.run_cli()
        self.assertEqual(self.policy.call_args.args[0]["prompt"], "pick a beige terminal block and lift it")
        self.cell.record_start.assert_called_once_with("brown")
        self.cell.record_stop.assert_called_once_with(keep=True, outcome="success", score=None)
        commands = [c[0] for c in self.cell.method_calls if c[0] in {
            "move_l", "gripper_open", "record_start", "servo_start", "servo_stop", "record_stop"}]
        self.assertEqual(commands, ["move_l", "gripper_open", "record_start", "servo_start",
                                    "servo_stop", "record_stop", "move_l", "gripper_open"])
        self.cell.gripper_close.assert_called_once()
        self.cell.gripper_move.assert_not_called()
        batches = [c.args for c in self.cell.servo.call_args_list]
        self.assertEqual(len(batches), 4)
        self.assertEqual(len(batches[1][0]), 2)  # stop at close on first target, plus hold
        self.assertEqual(batches[2][0], [2.9])
        self.assertEqual(len(batches[3][0]), 9)  # eight lift steps and hold
        for times, positions in (batches[1], batches[3]):
            self.assertEqual(positions[-1], positions[-2])
            self.assertAlmostEqual(times[-1] - times[-2], 2)

    def test_deadlines_and_gripper_use_same_step(self):
        grip = np.array([0.38, 0, 0, 0, 0.3] + [0] * 11)
        args = (np.zeros(6), np.ones((16, 6)), grip, -0.1, 0.1)
        options = dict(horizon=8, threshold=0.3, closed=False, first=False)
        with patch.object(episode.time, "monotonic", return_value=10.12):
            batch = picker.timed_batch(10, *args, **options)
            self.assertEqual(batch.dropped, 2)
            self.assertTrue(batch.close)
            self.assertEqual(len(batch.times), 3)
            self.assertAlmostEqual(batch.times[0], 0.08)
            self.assertLessEqual(np.max(batch.points), 0.1)
            self.assertAlmostEqual(batch.points[0][0], 0.35 * batch.times[0])
            with self.assertRaisesRegex(RuntimeError, "expired"):
                picker.timed_batch(9, *args, **options)

    def test_bad_first_live_output_after_valid_warmup(self):
        def predict(payload):
            if self.cell.servo_start.called:
                self.policy.return_value["arm"].fill(np.radians(30))
            return self.policy.return_value

        self.policy.side_effect = predict
        with self.assertRaisesRegex(RuntimeError, "First live"):
            self.run_cli()
        self.cell.servo.assert_called_once_with([2.0], [[0.] * 6])
        self.cell.gripper_close.assert_not_called()
        self.cell.servo_stop.assert_called_once()

    def test_missing_bounds_blocks_execution(self):
        with patch.object(picker, "BOX_FILE") as file:
            file.is_file.return_value = False
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.run_cli(box=False)
        self.cell.state.assert_not_called()

    def test_outside_box_before_homing(self):
        self.state["tcp_pose"][0] = 1.
        with self.assertRaisesRegex(RuntimeError, "outside workspace"):
            self.run_cli()
        self.cell.move_l.assert_not_called()
        self.cell.record_start.assert_not_called()

    def test_policy_path_outside_workspace(self):
        with patch.object(picker.kin, "tcp", return_value=np.eye(4)):
            with self.assertRaisesRegex(RuntimeError, "outside workspace"):
                self.run_cli()
        self.cell.servo.assert_called_once_with([2.0], [[0.] * 6])
        self.cell.servo_stop.assert_called_once()

    def test_follow_error_prevents_close(self):
        def diverge(times, positions):
            if len(times) > 1:
                self.state["position"] = [0.2] * 6
        self.cell.servo.side_effect = diverge
        with self.assertRaisesRegex(RuntimeError, "did not follow"):
            self.run_cli()
        self.cell.gripper_close.assert_not_called()
        self.cell.servo_stop.assert_called_once()

    def test_stop_before_confirmed_lift_does_not_home(self):
        with self.assertRaisesRegex(RuntimeError, "without a verified lift"):
            self.run_cli(stop=lambda: self.cell.servo.call_count == 4)
        self.cell.servo_stop.assert_called_once()
        self.cell.move_l.assert_called_once()
        self.cell.gripper_open.assert_called_once()

    def test_interrupt_during_gripper_close(self):
        closing, stopped = threading.Event(), threading.Event()

        def close():
            closing.set()
            stopped.wait(2)

        self.cell.gripper_close.side_effect = close
        self.cell.gripper_stop.side_effect = stopped.set
        with self.assertRaisesRegex(RuntimeError, "closure interrupted"):
            self.run_cli(stop=closing.is_set)
        self.cell.gripper_stop.assert_called_once()
        self.cell.servo_stop.assert_called_once()
        self.cell.move_l.assert_called_once()

    def test_workspace_measurement_and_cancel(self):
        def point(x, y, z):
            return dict(self.state, tcp_pose=[x, y, z, *GRASP_HOME_POSE[3:]])

        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(measure_workspace, "OUT_DIR", Path(tmp)),
              patch.object(measure_workspace, "Cell", return_value=self.cell),
              patch.object(measure_workspace, "read_cell_token", return_value="dummy"),
              patch.object(measure_workspace.sys, "argv", ["measure_workspace.py"]),
              patch.object(measure_workspace.sys, "stdin", Mock()),
              patch.object(measure_workspace.time, "sleep"),
              redirect_stdout(io.StringIO())):
            with patch("builtins.input", side_effect=["go", KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    measure_workspace.main()
            self.cell.freedrive.assert_called_with(False)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.cell.state.side_effect = [self.state, point(0.251, -0.399, 0.029), point(0.499, -0.171, 0.301)]
            with patch("builtins.input", side_effect=["go", "", "", "q", "y"]):
                self.assertEqual(measure_workspace.main(), 0)
            with patch.object(picker, "BOX_FILE", Path(tmp, "workspace_box.json")):
                box = picker.Workspace.load(None)
                np.testing.assert_allclose(box.low, [0.26, -0.39, 0.03])
                np.testing.assert_allclose(box.high, [0.49, -0.18, 0.30])
                box.check_home_path(self.state)

    def test_empty_grasp_ends_before_lift(self):
        self.cell.gripper_close.side_effect = None
        self.run_cli()
        self.assertEqual(self.cell.servo.call_count, 3)
        self.cell.servo_stop.assert_called_once()

    def test_bad_live_output_stops_without_homing(self):
        def predict(payload):
            if self.cell.servo_start.called:
                raise RuntimeError("policy failed")
            return self.policy.return_value

        self.policy.side_effect = predict
        with self.assertRaisesRegex(RuntimeError, "policy failed"):
            self.run_cli()
        self.cell.servo_stop.assert_called_once()
        self.cell.record_stop.assert_called_once_with(keep=True, outcome=None, score=None)
        self.cell.move_l.assert_called_once()

    def test_enter_stops_before_policy_returns(self):
        started, stopped = threading.Event(), threading.Event()
        self.cell.servo_stop.side_effect = stopped.set

        def predict(payload):
            if self.cell.servo_start.called:
                started.set()
                if not stopped.wait(2):
                    raise RuntimeError("did not interrupt policy")
            return self.policy.return_value

        self.policy.side_effect = predict
        self.run_cli(stop=started.is_set)
        self.cell.servo.assert_called_once_with([2.0], [[0.] * 6])
        self.cell.servo_stop.assert_called_once()
        self.cell.gripper_move.assert_not_called()

    def test_late_policy_never_drives_arm_or_gripper(self):
        stopped = threading.Event()
        self.cell.servo_stop.side_effect = stopped.set

        def slow_reply(payload):
            if self.cell.servo_start.called:
                stopped.wait(2)
            return self.policy.return_value

        self.policy.side_effect = slow_reply
        with self.assertRaisesRegex(TimeoutError, "action window"):
            self.run_cli()
        self.cell.servo.assert_called_once_with([2.0], [[0.] * 6])
        self.cell.servo_stop.assert_called_once()
        self.cell.move_l.assert_called_once()
        self.cell.gripper_move.assert_not_called()

    def test_camera_passthrough_and_center_crop(self):
        jpeg = episode.camera_frame(self.cell, "cam1")
        self.assertEqual(episode.base64.b64decode(jpeg), self.cell.image.return_value)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[:360, 160:-160, 2] = 255
        self.cell.image.return_value = cv2.imencode(".jpg", image)[1].tobytes()
        jpeg = episode.base64.b64decode(episode.camera_frame(self.cell, "cam2"))
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (480, 640, 3))
        self.assertGreater(decoded[10, 10, 2], 240)
        self.assertLess(decoded[-10, -10, 2], 10)

    def test_full_sensor_overhead_matches_training_roi(self):
        image = np.zeros((2840, 2840, 3), np.uint8)
        image[580:2260, 300:2540, 1] = 255
        self.cell.image.return_value = cv2.imencode(".jpg", image)[1].tobytes()
        jpeg = episode.base64.b64decode(episode.camera_frame(self.cell, "cam2"))
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (480, 640, 3))
        self.assertGreater(decoded[4:-4, 4:-4, 1].min(), 240)

    def test_malformed_policy(self):
        for invalid in (np.full((1, 16, 6), np.nan), np.zeros((16, 6))):
            self.policy.return_value["arm"] = invalid
            with self.assertRaises(ValueError):
                self.run_cli()
        self.cell.move_l.assert_not_called()

    def test_active_jog_blocks_home(self):
        self.cell.jog_status.return_value = {"on": True}
        with self.assertRaisesRegex(ValueError, "active jog"):
            self.run_cli()
        self.cell.move_l.assert_not_called()


if __name__ == "__main__":
    unittest.main()
