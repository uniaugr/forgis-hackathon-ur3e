"""Exercise both jog modes without a gamepad or robot."""
from contextlib import redirect_stdout, redirect_stderr
import io
import sys
import unittest
from unittest.mock import Mock, patch

from scripts import record_episode as recorder


class JogTests(unittest.TestCase):
    def setUp(self):
        self.cell = Mock()
        self.cell.jog_status.return_value = {"on": False, "device": None}
        self.cell.capabilities.return_value = {"commands": ["servo"]}
        self.cell.record_start.return_value = "id"
        self.cell.record_status.side_effect = lambda: {
            "recorder": {"recording": self.cell.record_start.called, "episode": "id"}}
        self.pad = Mock()
        self.home = Mock()

    def run_jog(self, custom):
        with (patch.object(recorder, "Cell", return_value=self.cell),
              patch.object(recorder, "read_cell_token", return_value="dummy"),
              patch.object(recorder, "move_to_grasp_home", self.home),
              patch.dict(sys.modules, {"scripts.gamepad_teleop": self.pad}),
              patch("builtins.input", side_effect=["2", "1"] if custom else ["2", "", "1"]),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            return recorder.main(["--host", "fake", "jog"] + (["--custom"] if custom else []))

    def check_cycle(self):
        self.assertEqual(self.home.call_count, 2)
        self.assertEqual(self.cell.gripper_open.call_count, 2)
        self.cell.record_start.assert_called_once_with("black")
        self.cell.record_stop.assert_called_once_with(keep=True, outcome="success", score=None)

    def test_native_default(self):
        self.cell.jog_status.return_value["device"] = "pad"
        self.assertEqual(self.run_jog(False), 0)
        self.cell.jog_start.assert_called_once()
        self.cell.jog_stop.assert_called_once()
        self.pad.open_pad.assert_not_called()
        self.check_cycle()

    def test_custom_uses_laptop_only(self):
        def drive(pad, host, token, *, recording, controls):
            self.assertIs(pad, self.pad.open_pad.return_value)
            self.assertEqual((host, token), ("fake", "dummy"))
            with recording:
                self.cell.record_start.assert_called_once()
        self.pad.teleop.side_effect = drive
        self.assertEqual(self.run_jog(True), 0)
        self.cell.jog_start.assert_not_called()
        self.cell.jog_stop.assert_not_called()
        self.check_cycle()

    def test_no_controller_before_home(self):
        self.assertEqual(self.run_jog(False), 1)
        self.pad.open_pad.side_effect = SystemExit("No gamepad")
        with self.assertRaises(SystemExit):
            self.run_jog(True)
        self.home.assert_not_called()
        self.cell.record_start.assert_not_called()

    def test_active_jog_blocks_custom(self):
        self.cell.jog_status.return_value["on"] = True
        self.assertEqual(self.run_jog(True), 1)
        self.home.assert_not_called()
        self.pad.open_pad.assert_not_called()
