"""Offline checks of the kitting pipeline shell on a virtual cell (no robot, no network): python -m pytest tests"""

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import kitting_pipeline as kp  # noqa: E402
import ur_ik as ik  # noqa: E402
import ur_kinematics as kin  # noqa: E402
from fake_cell import FakeCell  # noqa: E402

HOME = (-1.4977582136737269, -1.6436947027789515, -1.190376106892721, -1.8033879438983362, 1.577185034751892, -0.07400256792177373)


def make(grasp_results=None, box=None, picker="scripted", crate=True, **cfg):
    st = kp.Stations(home_joints=HOME)
    cell = FakeCell(HOME, crate_xy=st.source_xy if crate else None, grasp_results=grasp_results)
    lim = kp.SafetyLimits(None if box is None else np.array(box[:3]), None if box is None else np.array(box[3:]))
    arm = kp.Arm(cell, st, lim)
    return st, cell, arm


class ScriptInspector:
    """Returns the colour asked for, defective on the listed (0-based) calls."""

    def __init__(self, defective_on=(), color_override=None):
        self.n, self.defective_on, self.color_override = 0, set(defective_on), color_override

    def inspect(self, expected, needed):
        bad = self.n in self.defective_on
        self.n += 1
        color = self.color_override or expected
        if bad:
            return kp.Verdict(color, True, 0.95, "reject", "scripted defect")
        return kp.Verdict(color, False, 0.95, "kit" if color in needed else "return_to_source", "ok")


def near(xyz, xy, tol=0.06):
    return np.linalg.norm(np.asarray(xyz[:2]) - np.asarray(xy)) < tol


# ----------------------------------------------------------------------------- instruction
def test_parse_instruction():
    assert kp.parse_instruction("2 blue, 2 black, 1 beige") == {"blue": 2, "black": 2, "beige": 1}
    assert kp.parse_instruction("Two blue and a beige") == {"blue": 2, "beige": 1}
    with pytest.raises(ValueError):
        kp.parse_instruction("some red ones")
    with pytest.raises(ValueError):
        kp.parse_instruction("3 beige")  # only 2 in the bin


def test_stations_load_from_sim_layout():
    st = kp.Stations.load(taught=Path("/nonexistent"))
    assert st.source_xy == (0.36, -0.245) and abs(st.start_z - 0.19) < 1e-9 and not st.calibrated
    assert st.kit_top_z == pytest.approx(0.077) and st.source_top_z == pytest.approx(0.127)


# ----------------------------------------------------------------------------- the run
def test_full_kit_all_good():
    st, cell, arm = make()
    need = {"blue": 2, "black": 2, "beige": 1}
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), need)
    res = run.run()
    assert res.success, res.reason
    assert res.kit == need and res.rejected == {} and res.picks == 5
    assert len(cell.releases) == 5 and all(near(r["xyz"], st.kit_xy) for r in cell.releases)
    assert not cell.holding and not cell.servo_on


def test_defective_blocks_go_to_reject_bin_and_are_replaced():
    st, cell, arm = make()
    need = {"blue": 2, "black": 1}
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), ScriptInspector(defective_on={0, 3}), need)
    res = run.run()
    assert res.success and res.kit == need
    assert sum(res.rejected.values()) == 2 and res.picks == 5
    where = ["reject" if near(r["xyz"], st.reject_xy) else "kit" if near(r["xyz"], st.kit_xy) else "?" for r in cell.releases]
    assert where.count("reject") == 2 and where.count("kit") == 3 and "?" not in where


def test_wrong_colour_is_counted_by_what_it_is_not_what_was_asked():
    # the policy was asked for beige first (scarce) but the inspector says blue: it counts as blue
    st, cell, arm = make()
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), ScriptInspector(color_override="blue"), {"blue": 1, "beige": 1})
    res = run.run()
    # blue goes in the kit once, the second 'blue' is not needed any more -> back to the source, and so on until stock runs out
    assert res.kit.get("blue") == 1 and not res.success


def test_unneeded_colour_returns_to_source():
    st, cell, arm = make()
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), ScriptInspector(color_override="black"), {"blue": 1})
    res = run.run()
    assert not res.success and res.kit == {}
    assert cell.releases and all(near(r["xyz"], st.source_xy) for r in cell.releases)


def test_missed_grasp_is_retried_then_gives_up():
    st, cell, arm = make(grasp_results=[False, True, True])
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 2}).run()
    assert res.success and res.picks == 3
    st, cell, arm = make(grasp_results=[False] * 10)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and "failed picks" in res.reason and res.picks == 3


def test_stock_exhaustion_is_reported():
    st, cell, arm = make()
    # every beige is defective: both beige blocks end up rejected, the kit can never get its beige
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), ScriptInspector(defective_on={0, 1}), {"beige": 1}).run()
    assert not res.success and "cannot provide" in res.reason and res.rejected == {"beige": 2}


def test_inspector_failure_rejects_the_block():
    class Boom:
        def inspect(self, *_):
            raise RuntimeError("server down")

    st, cell, arm = make()
    insp = kp.HttpInspector(cell)  # no defect client / server reachable here: fails safe
    v = insp.inspect("blue", ["blue"])
    assert v.decision == "reject" and v.is_defective
    assert Boom  # (the class above documents the contract; HttpInspector is the one that must catch)


def test_stop_request_and_time_limit():
    st, cell, arm = make()
    stop = threading.Event()
    stop.set()
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, stop=stop).run()
    assert res.reason == "stop requested" and not cell.log[:0]
    t = iter(range(0, 10_000, 100))  # the clock jumps 100 s per call
    st, cell, arm = make()
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, cfg=kp.RunConfig(time_limit_s=50),
                          clock=lambda: float(next(t))).run()
    assert res.reason == "time limit"


# ----------------------------------------------------------------------------- safety
def test_workspace_box_violation_aborts_before_moving_and_stops_the_arm():
    st, cell, arm = make(box=(0.0, -0.5, 0.02, 0.25, 0.0, 0.40))  # the source crate (x = 0.36) is outside this box
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and res.reason.startswith("safety")
    assert ("stop", None) in cell.log
    assert not any(c[0] == "move_l" for c in cell.log)


def test_unreachable_target_is_caught_by_preflight_and_by_the_planner():
    st, cell, arm = make()
    st.source_xy = (1.5, 0.0)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and "preflight" in res.reason and not any(c[0].startswith("move") for c in cell.log)
    with pytest.raises(ik.IKError):  # without the preflight, the planner itself still refuses
        arm.line_to((1.5, 0.0, 0.19))


def test_path_below_the_table_is_refused():
    st, cell, arm = make()
    arm.joint_to_pose((*st.source_xy, st.start_z))
    with pytest.raises(kp.SafetyError):
        arm.line_to((*st.source_xy, 0.0))  # below min_tool_z


def test_robot_not_ready_is_refused():
    st, cell, arm = make()
    cell.mode = "protective_stop"
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and "not ready" in res.reason


def test_every_planned_move_stays_above_the_table_and_in_reach():
    st, cell, arm = make()
    kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1, "beige": 1}).run()
    for kind, detail in cell.log:
        if kind == "move_l":
            assert detail[2] >= st.min_tool_z - 1e-6


# ----------------------------------------------------------------------------- the learned picker (fake policy)
class FakeHelpers:
    MAX_FIRST_STEP_RAD = np.radians(10)

    @staticmethod
    def gripper_01(cell):
        return 0.0 if cell.gripper_state()["width"] > 0.05 else 1.0

    @staticmethod
    def build_obs(cell, q, grip, task):
        return {"q": q, "task": task}

    @staticmethod
    def to_servo(q_now, chunk, dt, jmin, jmax, box, offset):
        return [dt * (i + 1) for i in range(len(chunk))], [np.asarray(c).tolist() for c in chunk]


class FakePolicy:
    """Descends (gripper open) to 9 cm, then closes and rises: the shape of the sim demos. 3 mm per chunk step."""

    def __init__(self, offset, close=True):
        self.offset, self.close, self.tasks, self.rising = offset, close, [], False

    def get_action(self, obs):
        self.tasks.append(obs["task"])
        q = np.asarray(obs["q"])
        T = kin.tcp(q, self.offset)
        z0 = float(T[2, 3])
        if z0 <= 0.09 + 1e-3:
            self.rising = True
        step = 0.003 if self.rising else -0.003
        chunk = []
        for k in range(1, 17):
            Tk = T.copy()
            Tk[2, 3] = min(0.19, max(0.06, z0 + step * k))
            chunk.append(ik.solve(Tk, self.offset, q))
        grip = 1.0 if (self.rising and self.close) else 0.0
        return {"arm": np.array(chunk)[None], "gripper": np.full((1, 16, 1), grip)}, {}


def test_groot_picker_lifts_and_reports_holding():
    st, cell, arm = make(crate=False)
    arm.joint_to_pose((*st.source_xy, st.start_z))
    pol = FakePolicy(arm.offset)
    picker = kp.GrootPicker(arm, pol, helpers=FakeHelpers, sleep=lambda s: None, max_steps=400)
    res = picker.pick("beige")
    assert res.ok, res.reason
    assert pol.tasks[0] == "pick a beige terminal block and lift it"
    assert not cell.servo_on


def test_groot_picker_reports_a_miss_when_nothing_is_held():
    st, cell, arm = make(crate=True)
    cell.crate_xy = np.array([-0.4, 0.3])  # the crate is somewhere else: the gripper closes on air
    arm.joint_to_pose((*st.source_xy, st.start_z))
    res = kp.GrootPicker(arm, FakePolicy(arm.offset), helpers=FakeHelpers, sleep=lambda s: None, max_steps=400).pick("blue")
    assert not res.ok and "nothing" in res.reason


def test_groot_picker_that_never_closes_fails_cleanly():
    class NeverCloses(FakePolicy):
        def __init__(self, offset):
            super().__init__(offset, close=False)

    st, cell, arm = make(crate=False)
    arm.joint_to_pose((*st.source_xy, st.start_z))
    res = kp.GrootPicker(arm, NeverCloses(arm.offset), max_steps=48, helpers=FakeHelpers, sleep=lambda s: None).pick("blue")
    assert not res.ok and "never closed" in res.reason and not cell.servo_on


def test_run_with_groot_picker_end_to_end():
    st, cell, arm = make(crate=False)
    pol = FakePolicy(arm.offset)
    picker = kp.GrootPicker(arm, pol, helpers=FakeHelpers, sleep=lambda s: None, max_steps=400)
    res = kp.KittingRun(arm, picker, kp.NullInspector(), {"blue": 1, "black": 1}).run()
    assert res.success, res.reason
    assert pol.tasks[0].split()[2] in ("blue", "black") and {t.split()[2] for t in pol.tasks} == {"blue", "black"}


def test_preflight_passes_for_the_default_stations_and_catches_an_unreachable_one():
    st, cell, arm = make()
    assert arm.preflight() == []
    st.kit_xy = (0.9, 0.0)
    problems = arm.preflight()
    assert problems and all(p.startswith("kit") for p in problems)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and res.reason.startswith("safety: preflight") and not any(c[0] in ("move_l", "move_j") for c in cell.log)


def test_travel_height_is_reachable_above_every_station():
    st, cell, arm = make()
    for xy in (st.source_xy, st.kit_xy, st.reject_xy):
        ik.solve(ik.tool_down_T([*xy, st.travel_z], st.yaw), arm.offset, arm.q())
