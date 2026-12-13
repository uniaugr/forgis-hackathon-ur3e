"""Offline ChArUco image, transform, and capture tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from scripts import calibrate_camera as app
from utils import charuco as cal


def pose(T):
    rv = cv2.Rodrigues(T[:3, :3])[0].ravel()
    angle = np.linalg.norm(rv)
    return [*T[:3, 3], *(rv * np.sin(angle/2) / angle), np.cos(angle/2)]


def synthetic(camera, board_camera=None):
    spec = cal.BOARDS[board_camera or camera]
    rng = np.random.default_rng(42)
    K = np.array([[900., 0., 640.], [0., 910., 480.], [0., 0., 1.]])
    board = cal.make_board(spec).getChessboardCorners().reshape(-1, 3)
    X = cal.transform(cv2.Rodrigues(np.array([0.2, 0.1, -0.15]))[0], [.07, .03, .1])
    anchor = cal.transform(np.eye(3), [.25, -.2, .12])
    samples = []
    for _ in range(18):
        rv = rng.uniform(-.45, .45, 3)
        t = np.array([-.075, -.105, .52]) + rng.uniform(-.045, .045, 3)
        board_in_cam = cal.transform(cv2.Rodrigues(rv)[0], t)
        robot = anchor @ np.linalg.inv(X @ board_in_cam)
        if camera == "cam2":
            robot = np.linalg.inv(robot)
        img = cv2.projectPoints(board, rv, t, K, np.array([-.08, .01, .001, 0., 0.]))[0]
        samples.append(dict(tcp_pose=pose(robot), ids=list(range(24)), corners=img.reshape(-1, 2).tolist()))
    return dict(camera=camera, board=spec, image_size=[1280, 960], samples=samples), K, X


class CalibrationTests(unittest.TestCase):
    def test_both_frames_and_offline_replay(self):
        for camera, frame in (("cam1", "tcp"), ("cam2", "base")):
            with self.subTest(camera=camera), tempfile.TemporaryDirectory() as folder, patch.object(app, "Cell") as cell:
                session, K, X = synthetic(camera)
                path = Path(folder, "session.json")
                app.write_json(path, session)
                self.assertEqual(app.main(["--camera", camera, "--solve", str(path)]), 0)
                cell.assert_not_called()
                result = json.loads(path.with_name("calibration.json").read_text())
                np.testing.assert_allclose(result["camera_matrix"], K, atol=.02)
                np.testing.assert_allclose(result[f"{frame}_from_camera"], X, atol=.0001)
                self.assertLess(max(v["translation_mm"] for v in result["validation"]), .1)

    def test_held_out_shift(self):
        session, _, _ = synthetic("cam1")
        session["samples"][-1]["tcp_pose"][0] += .02
        result = cal.solve(session)
        self.assertAlmostEqual(result["validation"][-1]["translation_mm"], 20, places=1)

    def test_fixed_board(self):
        board = cal.make_board(cal.BOARDS["cam2"])
        self.assertEqual(board.getChessboardSize(), (5, 7))
        self.assertAlmostEqual(board.getSquareLength(), .0132)
        self.assertAlmostEqual(board.getMarkerLength(), .0099)
        image = cv2.cvtColor(board.generateImage((500, 700)), cv2.COLOR_GRAY2BGR)
        _, ids = cal.detect(cv2.aruco.CharucoDetector(board), image)
        self.assertEqual(len(ids), 24)

    def test_small_tilted_overhead_board_in_sensor_coordinates(self):
        board = cal.make_board(cal.BOARDS["cam2"])
        source = np.float32([[0, 0], [1000, 0], [1000, 1400], [0, 1400]])
        destination = np.float32([[804, 305], [890, 300], [898, 418], [800, 426]])
        warp = cv2.getPerspectiveTransform(source, destination)
        gray = cv2.warpPerspective(board.generateImage((1000, 1400)), warp, (2240, 1680), borderValue=190)
        gray = cv2.GaussianBlur(gray, (5, 5), .8)
        image = cv2.imdecode(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)
        detector = cal.make_detector("cam2")
        pts, ids, markers = cal.detect_details(detector, image)
        self.assertGreaterEqual(len(ids), cal.MIN_CORNERS)
        self.assertGreater(len(markers), 0)
        grid = np.float32([[x * 200, y * 200] for y in range(1, 7) for x in range(1, 5)])
        expected = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), warp).reshape(-1, 2)
        self.assertLess(np.linalg.norm(expected[ids] - pts, axis=1).max(), 1.5)
        cell = Mock()
        cell.image_array.return_value = image
        size, message, _ = app.preview(cell, "cam2", detector)
        self.assertEqual(size, (2240, 1680))
        self.assertIn("markers", message)

    def test_empty_overhead_frame(self):
        image = np.zeros((480, 640, 3), np.uint8)
        pts, ids, markers = cal.detect_details(cal.make_detector("cam2"), image)
        self.assertEqual((len(pts), len(ids), len(markers)), (0, 0, 0))

    def test_old_fixed_session_preserves_original_board(self):
        session, _, X = synthetic("cam2", board_camera="cam1")
        result = cal.solve(session)
        self.assertEqual(result["board"], cal.BOARDS["cam1"])
        np.testing.assert_allclose(result["base_from_camera"], X, atol=.0001)

    def test_board_and_duplicate(self):
        board = cal.make_board(cal.BOARDS["cam1"])
        np.testing.assert_allclose(board.getChessboardCorners().reshape(-1, 3)[-1], [.12, .18, 0], atol=1e-6)
        self.assertAlmostEqual(board.getMarkerLength(), .022)
        image = cv2.cvtColor(board.generateImage((500, 700)), cv2.COLOR_GRAY2BGR)
        detector = cv2.aruco.CharucoDetector(board)
        cell = Mock()
        cell.state.return_value = dict(moving=False, tcp_pose=[0,0,0,0,0,0,1])
        cell.image_array.return_value = image
        sample = app.sample(cell, "cam1", detector, (500, 700), [])
        self.assertEqual(len(sample["ids"]), 24)
        with self.assertRaisesRegex(ValueError, "similar"):
            app.sample(cell, "cam1", detector, (500, 700), [sample])
        with self.assertRaisesRegex(ValueError, "resolution"):
            app.sample(cell, "cam1", detector, (640, 480), [])

    def test_degenerate(self):
        session, _, _ = synthetic("cam2")
        for s in session["samples"]:
            s["tcp_pose"] = [0, 0, 0, 0, 0, 0, 1]
        with self.assertRaisesRegex(ValueError, "rotation"):
            cal.solve(session)

    def test_guidance_cleanup(self):
        cell = Mock()
        with app.guidance(cell, False):
            pass
        self.assertFalse(cell.mock_calls)
        cell.jog_status.return_value = {"on":False}
        cell.record_status.return_value = {"recorder":{"recording":False}}
        cell.state.return_value = dict(mode="ready", moving=False)
        with self.assertRaises(KeyboardInterrupt):
            with app.guidance(cell, True):
                raise KeyboardInterrupt()
        self.assertEqual(cell.freedrive.call_args_list, [call(True), call(False)])

    def test_cancel_before_window_or_cell(self):
        cell = Mock()
        with (patch.object(app.sys.stdin, "isatty", return_value=True),
              patch("builtins.input", return_value="cancel"),
              patch.object(cv2, "namedWindow") as window,
              self.assertRaisesRegex(RuntimeError, "cancelled")):
            app.capture(cell, "cam1", True, None)
        window.assert_not_called()
        self.assertFalse(cell.mock_calls)

    def test_window_before_freedrive_and_cleanup(self):
        cell = Mock()
        cell.image_array.return_value = np.zeros((480, 640, 3), np.uint8)
        cell.jog_status.return_value = {"on": False}
        cell.record_status.return_value = {"recorder": {"recording": False}}
        cell.state.return_value = dict(mode="ready", moving=False)
        def key(delay):
            if delay == 100:
                cell.freedrive.assert_not_called()
                return -1
            return ord("q")
        with (patch.object(app.sys.stdin, "isatty", return_value=True),
              patch("builtins.input", return_value="go"),
              patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"),
              patch.object(cv2, "imshow"), patch.object(cv2, "destroyAllWindows"),
              patch.object(cv2, "getWindowProperty", return_value=1),
              patch.object(cv2, "waitKey", side_effect=key)):
            self.assertIsNone(app.capture(cell, "cam1", True, None))
        self.assertEqual(cell.freedrive.call_args_list, [call(True), call(False)])

    def test_gripper_setup(self):
        cell = Mock()
        cell.gripper_state.return_value = dict(width=.094, grip_detected=False)
        app.toggle_gripper(cell, "cam2", [])
        cell.gripper_close.assert_called_once()
        cell.gripper_state.return_value = dict(width=.01, grip_detected=True)
        app.toggle_gripper(cell, "cam2", [{}])
        cell.gripper_open.assert_not_called()
        app.toggle_gripper(cell, "cam2", [])
        cell.gripper_open.assert_called_once()

    def test_image_retry_restarts_pose_bracket(self):
        cell, images = Mock(), Mock()
        cell.state.side_effect = ["old", "new", "after"]
        images.image_array.side_effect = [app.NoAnswer("timeout"), "fresh"]
        self.assertEqual(app.read_frame(images, "cam2", cell), ("fresh", "new", "after"))
        self.assertEqual(images.image_array.call_count, 2)
        images.reset_mock()
        images.image_array.side_effect = app.NoAnswer("timeout")
        with self.assertRaisesRegex(RuntimeError, "cam2 image failed twice"):
            app.read_frame(images, "cam2")
        self.assertEqual(images.image_array.call_count, 2)

    def test_resume_checks_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "session.json")
            session, _, _ = synthetic("cam2")
            app.write_json(path, session)
            self.assertEqual(len(app.load_samples(path, "cam2", (1280, 960))), 18)
            with self.assertRaises(ValueError):
                app.load_samples(path, "cam1", (1280, 960))
            with self.assertRaises(ValueError):
                app.load_samples(path, "cam2", (640, 480))

    def test_reject_motion(self):
        state = dict(moving=False, tcp_pose=[0, 0, 0, 0, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "changed"):
            app.check_still(state, dict(state, tcp_pose=[.003, 0, 0, 0, 0, 0, 1]))
