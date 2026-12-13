"""Offline controller tests for the pygame environment."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    import pygame as pg
except ModuleNotFoundError:
    pg = None


@unittest.skipIf(pg is None, "Use venv/bin/python for the pygame tests")
class JogControlsTests(unittest.TestCase):
    def setUp(self):
        from scripts.gamepad_teleop import JogControls
        self.controls = JogControls()
        self.pad = Mock()
        self.axes = {}
        self.buttons = set()
        self.pad.get_button.side_effect = self.buttons.__contains__
        self.pad.get_axis.side_effect = lambda axis: self.axes.get(axis, 0)
        pump = patch.object(pg.event, "pump")
        pump.start()
        self.addCleanup(pump.stop)

    def read(self):
        return self.controls.read(self.pad)

    def test_neutral_start_and_simultaneous_xyz(self):
        self.axes[pg.CONTROLLER_AXIS_LEFTY] = -32767
        self.assertFalse(self.read()["twist"].any())
        self.axes.clear()
        self.read()
        self.axes.update({pg.CONTROLLER_AXIS_LEFTY: -32767, pg.CONTROLLER_AXIS_LEFTX: -32767,
                          pg.CONTROLLER_AXIS_TRIGGERRIGHT: 32767})
        np.testing.assert_allclose(self.read()["twist"], [.03, .03, .03, 0, 0, 0])
        self.axes.clear()
        self.axes[pg.CONTROLLER_AXIS_TRIGGERLEFT] = 32767
        self.assertAlmostEqual(self.read()["twist"][2], -.03)

    def test_speed_and_gripper_toggle_once_per_press(self):
        self.read()
        self.buttons.update([pg.CONTROLLER_BUTTON_A, pg.CONTROLLER_BUTTON_B])
        self.axes[pg.CONTROLLER_AXIS_TRIGGERRIGHT] = 32767
        self.assertTrue(self.read()["close"])
        held = self.read()
        self.assertFalse(held["close"] or held["open"])
        self.assertAlmostEqual(held["twist"][2], .1)
        self.buttons.clear()
        self.read()
        self.buttons.update([pg.CONTROLLER_BUTTON_A, pg.CONTROLLER_BUTTON_B])
        self.assertTrue(self.read()["open"])
        self.assertAlmostEqual(self.read()["twist"][2], .03)

    def test_yaw_modifier(self):
        self.read()
        self.buttons.add(pg.CONTROLLER_BUTTON_RIGHTSTICK)
        self.assertAlmostEqual(self.read()["twist"][5], np.deg2rad(10))
        self.buttons.add(pg.CONTROLLER_BUTTON_LEFTSHOULDER)
        self.assertAlmostEqual(self.read()["twist"][5], -np.deg2rad(10))

    def test_start_and_select_are_ignored(self):
        self.read()
        for button in (pg.CONTROLLER_BUTTON_START, pg.CONTROLLER_BUTTON_BACK):
            self.buttons.add(button)
            state = self.read()
            self.assertFalse(state["quit"] or state["open"] or state["close"])
            self.assertFalse(state["twist"].any())
            self.buttons.clear()
            self.read()

    def test_laptop_enter_stops_servo(self):
        from scripts import gamepad_teleop as teleop
        cell = Mock()
        with (patch.object(teleop, "ArmWatcher"), patch.object(teleop, "Gripper"),
              patch.object(teleop.select, "select", return_value=([object()], [], [])),
              patch("builtins.input", return_value="") as enter):
            teleop.run_servo(self.pad, cell, "fake", "dummy", {"position": [0.] * 6},
                             recording=True, controls=self.controls)
        enter.assert_called_once()
        cell.servo_stop.assert_called_once()
        cell.servo.assert_not_called()

    def test_disconnect(self):
        from cell_api import CellError
        self.pad.attached.return_value = False
        with self.assertRaises(CellError):
            self.read()
