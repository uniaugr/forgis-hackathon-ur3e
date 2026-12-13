"""Offline projection tests using the last observed UR3 joint state."""
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from scripts import move_home, motion_test
from utils import ur_ik as ik

LOW = [-3.2289, -3.1416, -2.7925, -3.1416, 0, -np.inf]
HIGH = [3.2289, 0, 0, 0, 3.1416, np.inf]
START = [-0.07336933, -1.46467525, -1.42011244, -1.90439922, 1.54497564, -3.81028015]


class ProjectionTests(unittest.TestCase):
    def test_manual_home_start(self):
        start = np.array(move_home.HOME_JOINTS)
        offset = motion_test.tool_model()
        stations = json.loads(motion_test.STATIONS.read_text())
        route = motion_test.plan(stations, start, offset, LOW, HIGH)
        self.assertEqual([name for name, _, _ in route], ["grasp_clear", "grasp_home", "inspect_pose", "grasp_home", "grasp_clear"])
        self.assertAlmostEqual(np.degrees(route[0][1][4] - start[4]), 1.62, places=2)
        with redirect_stdout(io.StringIO()):
            motion_test.report(route, start, offset)

    def test_live_sample(self):
        home = ik.taught_target("home", move_home.HOME_JOINTS, START, LOW, HIGH)
        np.testing.assert_allclose(home[:5], move_home.HOME_JOINTS[:5])
        self.assertAlmostEqual(np.degrees(home[5] - START[5]), -145.927, places=3)
        np.testing.assert_allclose(ik.kin.flange(home), ik.kin.flange(move_home.HOME_JOINTS), atol=1e-12)

    def test_multiple_turns_in_route(self):
        offset = ik.kin.tool_offset(motion_test.GRASP_CLEAR_JOINTS, motion_test.GRASP_CLEAR_POSE)
        for turns in [-12, 0, 15]:
            start = np.array(START)
            start[5] += turns * ik.TWO_PI
            route = motion_test.plan({}, start, offset, np.array(LOW), np.array(HIGH), bin_only=True)
            previous = start
            for _, q, _ in route:
                self.assertLessEqual(abs(q[5] - previous[5]), np.pi)
                self.assertTrue(np.all(q >= LOW) and np.all(q <= HIGH))
                previous = q

    def test_bounded_elbow(self):
        target = list(move_home.HOME_JOINTS)
        target[2] = 0.4
        with self.assertRaisesRegex(ValueError, "elbow_joint"):
            ik.taught_target("home", target, START, LOW, HIGH)

    def test_inspection_a_preview(self):
        offset = motion_test.tool_model()
        start = np.array(move_home.HOME_JOINTS)
        option = json.loads(motion_test.STATIONS.read_text())
        route = motion_test.plan(option, start, offset, LOW, HIGH)
        self.assertEqual([r[0] for r in route],
                         ["grasp_clear", "grasp_home", "inspect_pose", "grasp_home", "grasp_clear"])
        for outbound, returning in zip(route[:2], route[-1:-3:-1]):
            np.testing.assert_array_equal(outbound[1], returning[1])
            self.assertEqual(outbound[2], returning[2])
        expected = ik.kin.pose_to_T(option["inspect_xyz"] + option["inspect_quat"])
        np.testing.assert_allclose(ik.kin.tcp(route[2][1], offset), expected, atol=1e-7)
        with redirect_stdout(io.StringIO()):
            motion_test.report(route, start, offset)
        with patch.object(motion_test, "Cell") as cell, patch("sys.argv", ["motion_test"]), redirect_stdout(io.StringIO()) as output:
            motion_test.main()
            cell.assert_not_called()
            self.assertNotIn("inspect_via", output.getvalue())
            self.assertIn("inspect_pose", output.getvalue())
            self.assertIn("5. MoveJ grasp_clear", output.getvalue())

    def test_camera_proximity_rejected(self):
        offset = motion_test.tool_model()
        route = motion_test.plan({}, np.array(move_home.HOME_JOINTS), offset, LOW, HIGH, bin_only=True)
        risky = np.deg2rad([-42, -146, -6, -6, 143, 110])
        with self.assertRaisesRegex(RuntimeError, "Wrist camera"):
            motion_test.check_segment(route[1][1], risky, offset)

    def test_inspection_is_optional_only_when_requested(self):
        # The original inspection capture exceeds Wrist 1's upper limit.
        stations = {'inspect_xyz': [0.44537520130205566, -0.2493179421107305, 0.4953605010276665],
                    'inspect_quat': [0.021433232931932653, 0.33866346904758315, -0.029055928536851745, 0.9402145628927493],
                    'inspect_joints': [-0.3821519056903284, -2.5680626074420374, -0.7604859511004847, 1.084872841835022, 1.7593584060668945, -4.463704649602072]}
        offset = ik.kin.tool_offset(motion_test.GRASP_CLEAR_JOINTS, motion_test.GRASP_CLEAR_POSE)
        args = (stations, np.array(move_home.HOME_JOINTS), offset, LOW, HIGH)
        with self.assertRaisesRegex(ValueError, "inspect_pose.*wrist_1_joint.*no equivalent"):
            motion_test.plan(*args)
        tcp_only = dict(stations)
        tcp_only.pop("inspect_joints")
        with self.assertRaisesRegex(ik.IKError, "Inspection blocked.*wrist_1_joint"):
            motion_test.plan(tcp_only, *args[1:])
        route = motion_test.plan(*args, skip_inspection=True)
        self.assertEqual([step[0] for step in route], ["grasp_clear", "grasp_home"])
        with redirect_stdout(io.StringIO()):
            motion_test.report(route, np.array(move_home.HOME_JOINTS), offset)

    def test_fixed_tool_from_recorded_state(self):
        q = np.array([-.07345325, -1.46460325, -1.42020828, -1.90435201, 1.54498756, -3.81031615])
        pose = [.23709991, -.13390631, .18380055, -.46414466, -.88485547, .02539442, .03091375]
        with redirect_stdout(io.StringIO()):
            offset = motion_test.checked_offset(q, pose)
            route = motion_test.plan({}, q, offset, LOW, HIGH, skip_inspection=True)
            with self.assertRaisesRegex(RuntimeError, "Wrist camera"):
                motion_test.report(route, q, offset)
            clear = route[0][1]
            expected = ik.kin.pose_to_T(motion_test.GRASP_CLEAR_POSE)
            motion_test.verify_tcp("grasp_clear", expected, ik.kin.tcp(clear, offset))
            with self.assertRaisesRegex(RuntimeError, "grasp_clear: TCP mismatch"):
                motion_test.verify_tcp("grasp_clear", expected, ik.kin.tcp(clear, ik.kin.tool_offset(q, pose)))
        pose[2] += .012
        with self.assertRaisesRegex(RuntimeError, "Start: TCP mismatch"):
            motion_test.checked_offset(q, pose)

    def test_home_script(self):
        for check in (True, False):
            cell = Mock()
            cell.capabilities.return_value = dict(joint_names=ik.JOINT_NAMES, commands=["move_j"],
                                                  joint_min=LOW, joint_max=HIGH)
            final = list(move_home.HOME_JOINTS)
            final[5] -= ik.TWO_PI
            cell.state.side_effect = [dict(position=q, moving=False, mode="ready") for q in (START, final)]
            argv = ["move_home.py"] + (["--check"] if check else [])
            with patch.object(move_home, "Cell", return_value=cell), patch("sys.argv", argv), \
                    patch.dict(os.environ, CELL_TOKEN="mock"), redirect_stdout(io.StringIO()):
                self.assertEqual(move_home.main(), 0)
            if check:
                cell.move_j.assert_not_called()
            else:
                cell.move_j.assert_called_once()
                np.testing.assert_allclose(cell.move_j.call_args.args[0], final)
