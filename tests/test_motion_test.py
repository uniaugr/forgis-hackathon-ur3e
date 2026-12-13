"""Offline tests of the MoveJ route with a simulated cell."""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scripts import motion_test as motion


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array(motion.GRASP_CLEAR_JOINTS)
        self.offset = motion.kin.tool_offset(self.start, motion.GRASP_CLEAR_POSE)
        self.stations = json.loads(motion.STATIONS.read_text())

    def plan(self, bin_only=False):
        return motion.plan(self.stations, self.start, self.offset, motion.ik.UR3_JOINT_MIN,
                           motion.ik.UR3_JOINT_MAX, bin_only)

    def test_tool_height(self):
        with self.assertRaises(RuntimeError):
            motion.check_tool_height([0, 0, -0.1])
        with self.assertRaises(ValueError):
            motion.check_tool_height([0, 0, np.nan])

    def test_clear_joint_range_error(self):
        high = motion.ik.UR3_JOINT_MAX.copy()
        high[0] = 0.2
        low = motion.ik.UR3_JOINT_MIN.copy()
        low[0] = -0.2
        with self.assertRaisesRegex(ValueError, "start -> grasp_clear.*shoulder_pan_joint.*no equivalent"):
            motion.plan(self.stations, self.start, self.offset, low, high)

    def test_clear_half_turn_error(self):
        self.start[5] = 4.9
        high = motion.ik.UR3_JOINT_MAX.copy()
        high[5] = 5.0
        with self.assertRaisesRegex(ValueError, "start -> grasp_clear.*wrist_3_joint.*180 degree"):
            motion.plan(self.stations, self.start, self.offset, motion.ik.UR3_JOINT_MIN, high)

    def test_check_only(self):
        with patch.object(motion, "Cell") as factory, patch.object(motion, "read_cell_token"), \
                patch.object(motion, "stationary", return_value=(self.start, motion.GRASP_CLEAR_POSE)), \
                patch("sys.argv", ["motion_test", "--check"]), redirect_stdout(io.StringIO()):
            cell = factory.return_value
            cell.capabilities.return_value = dict(joint_names=motion.JOINT_NAMES, commands=["move_j"],
                                                  joint_min=motion.ik.UR3_JOINT_MIN, joint_max=motion.ik.UR3_JOINT_MAX)
            cell.jog_status.return_value = {"on": False}
            cell.record_status.return_value = {"recorder": {"recording": False}}
            motion.main()
            cell.move_j.assert_not_called()

    def test_bin(self):
        route = self.plan(bin_only=True)
        with redirect_stdout(io.StringIO()):
            motion.report(route, self.start, self.offset)
        np.testing.assert_allclose(route[0][1], self.start)
        self.assertEqual(len(route), 2)
        np.testing.assert_allclose(motion.kin.tcp(route[1][1], self.offset),
                                   motion.kin.pose_to_T(motion.GRASP_HOME_POSE), atol=1e-6)

    def test_reject_before_start(self):
        cell = Mock()
        route = self.plan()
        route[0][1][0] += 2 * np.pi
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "Preflight blocked"):
            motion.execute(cell, route, self.start, self.offset)
        cell.move_j.assert_not_called()

    def test_sequence(self):
        route = self.plan()
        self.assertEqual([name for name, _, _ in route],
                         ["grasp_clear", "grasp_home", "inspect_pose", "grasp_home", "grasp_clear"])
        cell = Mock()
        q = self.start.copy()
        cell.move_j.side_effect = lambda target, speed: np.copyto(q, target)
        def state():
            T = motion.kin.tcp(q, self.offset)
            rv = cv2.Rodrigues(T[:3, :3])[0].ravel()
            theta = np.linalg.norm(rv)
            pose = [*T[:3, 3], *(rv * np.sin(theta/2)/theta), np.cos(theta/2)]
            return dict(mode="ready", moving=False, position=q.tolist(), tcp_pose=pose)
        cell.state.side_effect = state
        with redirect_stdout(io.StringIO()), patch("builtins.input", return_value="go"):
            motion.execute(cell, route, self.start, self.offset)
        self.assertEqual(cell.move_j.call_count, 5)
        self.assertEqual([call.kwargs["speed"] for call in cell.move_j.call_args_list], [0.2] * 5)
