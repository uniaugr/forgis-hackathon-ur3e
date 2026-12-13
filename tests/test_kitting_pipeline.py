"""Offline checks of the kitting pipeline shell on a virtual cell (no robot, no network): python -m pytest tests"""

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import kitting_pipeline as kp  # noqa: E402
import scene_perception as sp  # noqa: E402
import ur_ik as ik  # noqa: E402
import ur_kinematics as kin  # noqa: E402
from fake_cell import CellError, FakeCell  # noqa: E402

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
    assert not res.success and res.reason.startswith("needs reset") and res.rejected == {"beige": 2}


def test_inspector_failure_is_distinct_from_a_defect(monkeypatch):
    import defect_inspector_client

    def offline(*args, **kwargs):
        raise TimeoutError("offline")

    monkeypatch.setattr(defect_inspector_client, "inspect_images", offline)
    _, cell, _ = make()
    v = kp.HttpInspector(cell).inspect("blue", ["blue"])
    assert v.unavailable and v.decision == "reject"


def test_stop_request_and_time_limit():
    st, cell, arm = make()
    stop = threading.Event()
    stop.set()
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, stop=stop).run()
    assert res.reason == "stop requested" and cell.log == [("stop", None)]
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
        if self.tasks and obs["task"] != self.tasks[-1]:
            self.rising = False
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


# ----------------------------------------------------------------------------- colour choice (the recipe logic)
def C(**kw):
    from collections import Counter

    return Counter(kw)


def test_choose_requested_most_first():
    # recipe 3 blue 1 black 1 beige, everything in the box: blue is the most requested
    c, why = kp.choose_color(C(blue=3, black=1, beige=1), C(blue=10, black=8, beige=2))
    assert c == "blue" and "most requested" in why


def test_choose_falls_back_to_most_visible_needed_colour():
    # blue is wanted most but none is visible: the needed colour seen the most (black 6 > beige 2)
    c, why = kp.choose_color(C(blue=3, black=1, beige=1), C(blue=0, black=6, beige=2))
    assert c == "black" and "most visible" in why


def test_choose_never_picks_an_unneeded_colour_and_asks_for_reset():
    assert kp.choose_color(C(blue=2), C(blue=0, black=9, beige=2)) is None
    assert kp.choose_color(C(), C(blue=5)) is None
    assert kp.choose_color(C(blue=0, black=1), C(black=0, blue=7)) is None


def test_choose_tie_goes_to_the_more_visible_colour():
    c, _ = kp.choose_color(C(blue=2, black=2), C(blue=3, black=7))
    assert c == "black"


def test_choose_deprioritises_a_colour_that_keeps_failing():
    c, _ = kp.choose_color(C(blue=3, black=1), C(blue=5, black=5), failures=C(blue=2), max_failures=2)
    assert c == "black"
    c, _ = kp.choose_color(C(blue=3), C(blue=5), failures=C(blue=2), max_failures=2)
    assert c == "blue"  # nothing else usable: keep trying rather than give up


# ----------------------------------------------------------------------------- the flow around the VLA
class RecordingPicker:
    """Scripted pick that records where the arm is when the VLA would be called."""

    def __init__(self, arm, results=None):
        self.arm, self.inner, self.at_pick, self.colors = arm, kp.ScriptedPicker(arm), [], []
        self.results = iter(results) if results is not None else None

    def pick(self, color):
        self.at_pick.append(self.arm.tcp_xyz().copy())
        self.colors.append(color)
        res = self.inner.pick(color)
        if self.results is not None and not next(self.results):
            self.arm.cell.holding = False  # the grasp slipped
            return kp.PickResult(False, "slipped")
        return res


def test_vla_is_called_from_the_hover_pose_17cm_above_the_box_floor_and_arm_returns_there():
    st, cell, arm = make()
    picker = RecordingPicker(arm)
    res = kp.KittingRun(arm, picker, kp.NullInspector(), {"blue": 3, "black": 1, "beige": 1}).run()
    assert res.success, res.reason
    assert picker.colors[0] == "blue"
    for p in picker.at_pick:
        assert np.allclose(p[:2], st.source_xy, atol=1e-4) and p[2] == pytest.approx(0.012 + 0.17, abs=1e-4)
    end = arm.tcp_xyz()
    assert np.allclose(end[:2], st.source_xy, atol=1e-4) and end[2] == pytest.approx(st.hover_z, abs=1e-4)


def test_failed_grasp_returns_to_hover_and_retries():
    st, cell, arm = make()
    picker = RecordingPicker(arm, results=[False, True])
    run = kp.KittingRun(arm, picker, kp.NullInspector(), {"blue": 1})
    res = run.run()
    assert res.success and res.picks == 2 and res.kit == {"blue": 1}
    assert not cell.releases or len(cell.releases) == 1  # only the successful piece was dropped (in the kit)


def test_hover_height_is_17cm_above_the_floor_and_reachable():
    st, cell, arm = make()
    assert st.hover_z == pytest.approx(0.182)
    ik.solve(ik.tool_down_T([*st.source_xy, st.hover_z], st.yaw), arm.offset, arm.q())
    assert arm.preflight() == []


def test_check_position_is_always_reached_by_ik_between_pick_and_place():
    st, cell, arm = make()
    st.inspect_xyz = (0.30, -0.12, 0.19)
    st.observe_joints = HOME
    target = ik.tool_down_T(st.inspect_xyz, st.yaw)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert res.success
    visits = []  # tool pose after each joint move
    for k, d in cell.log:
        if k == "move_j":
            visits.append(kin.tcp(np.array(d), cell.offset))
    assert any(np.allclose(T, target, atol=1e-5) for T in visits), "the arm reached the check pose"
    first_close = [k for k, _ in cell.log].index("gripper_close")
    idx = next(i for i, (k, d) in enumerate(cell.log) if k == "move_j" and np.allclose(kin.tcp(np.array(d), cell.offset), target, atol=1e-5))
    assert idx > first_close, "the check comes after the grasp"


def test_check_position_can_have_a_tilted_orientation():
    st, cell, arm = make()
    R = ik.tool_down_R(st.yaw) @ ik.rotvec_to_R([0.4, 0.0, 0.0])  # tool tilted 23 deg
    st.inspect_xyz, st.inspect_quat = (0.30, -0.12, 0.19), tuple(ik.R_to_quat_xyzw(R))
    assert np.allclose(st.inspect_T()[:3, :3], R, atol=1e-9)
    arm.go_T(st.inspect_T(), "check")
    assert np.allclose(arm.tcp_T()[:3, :3], R, atol=1e-5)


def test_unreachable_check_position_is_caught_by_preflight():
    st, cell, arm = make()
    st.inspect_xyz = (1.2, 0.0, 0.2)
    assert any(p.startswith("check position") for p in arm.preflight())
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and "preflight" in res.reason and not any(c[0].startswith("move") for c in cell.log)


def test_real_run_requires_an_inspect_pose():
    st, cell, arm = make()
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, cfg=kp.RunConfig(require_inspect_pose=True)).run()
    assert not res.success and "check position is not decided" in res.reason and not any(c[0].startswith("move") for c in cell.log)


class StubScenes:
    def __init__(self, st, **override):
        self.st, self.override, self.n = st, override, 0

    def observe(self):
        self.n += 1
        kw = dict(source_xy=self.st.source_xy, kit_xy=self.st.kit_xy, reject_xy=self.st.reject_xy,
                  counts=C(blue=10, black=8, beige=2), notes=[], reliable=True)
        kw.update(self.override)
        return sp.Scene(**kw)


def test_detected_box_centre_is_used_for_the_drop():
    st, cell, arm = make()
    kit = (st.kit_xy[0] + 0.03, st.kit_xy[1] - 0.02)  # the box is a bit off its nominal place
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, scenes=StubScenes(st, kit_xy=kit))
    assert run.run().success
    assert near(cell.releases[0]["xyz"], kit, tol=0.005)


def test_box_detected_too_far_from_its_nominal_place_is_refused_without_moving_to_it():
    st, cell, arm = make()
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1},
                        scenes=StubScenes(st, kit_xy=(st.kit_xy[0] + 0.15, st.kit_xy[1])))
    res = run.run()
    assert not res.success and "not believing" in res.reason and not any(k in ("gripper_close",) for k, _ in cell.log)


def test_unreliable_perception_stops_the_run():
    st, cell, arm = make()
    scenes = StubScenes(st, reliable=False, notes=["arm in view?"], counts=C())
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, scenes=scenes).run()
    assert not res.success and res.reason.startswith("perception unreliable") and scenes.n == 2 and "gripper_close" not in [k for k, _ in cell.log]


def test_needs_reset_hook_is_called_and_can_continue_the_run():
    st, cell, arm = make()
    seen = []

    class Reset:
        def __init__(self):
            self.done = False

        def reset(self, scene):
            seen.append(dict(scene.counts))
            self.done = True
            return True

    class Scenes(StubScenes):
        def observe(self):
            sc = super().observe()
            sc.counts = C(blue=0, black=4) if not reset.done else C(blue=5, black=4)  # no blue until the reset happened
            return sc

    reset = Reset()
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, scenes=Scenes(st), resetter=reset).run()
    assert seen and res.success


def test_no_reset_logic_means_stop_with_a_clear_reason():
    st, cell, arm = make()
    scenes = StubScenes(st, counts=C(black=4))
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, scenes=scenes).run()
    assert not res.success and res.reason.startswith("needs reset") and cell.log.count(("gripper_close", True)) == 0


# ----------------------------------------------------------------------------- perception
def test_homography_roundtrip_and_degenerate_input():
    true = np.array([[0.6, 0.05, -0.1], [-0.04, -0.55, 0.2], [0.02, 0.01, 1.0]])
    pix = [(0.1, 0.1), (0.9, 0.15), (0.85, 0.9), (0.12, 0.8), (0.5, 0.5), (0.3, 0.6)]

    def apply(u, v):
        p = true @ np.array([u, v, 1.0])
        return p[:2] / p[2]

    xy = [apply(*p) for p in pix]
    p2t = sp.PixelToTable.from_pairs(pix, xy)
    assert p2t.residual_m(pix, xy) < 1e-9
    assert np.allclose(p2t.to_xy(0.4, 0.4), apply(0.4, 0.4), atol=1e-9)
    assert np.allclose(p2t.to_norm_px(*p2t.to_xy(0.7, 0.2)), (0.7, 0.2), atol=1e-9)
    with pytest.raises(ValueError):
        sp.PixelToTable.from_pairs([(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (1, 1), (2, 2), (3, 3)])  # collinear


def _synthetic_overhead(w=960, h=960):
    """A flat top-down fake: white table, grey crate with a few coloured rectangles, a green box. Returns the image and truth."""
    import cv2

    img = np.full((h, w, 3), 245, np.uint8)
    cv2.rectangle(img, (300, 300), (700, 590), (130, 130, 130), -1)  # crate (grey): 400x290 px
    for (x, y), bgr in {(380, 380): (160, 60, 20), (480, 420): (160, 60, 20), (560, 500): (160, 60, 20),  # 3 blue
                        (400, 500): (60, 100, 150)}.items():  # 1 beige-ish (BGR of H~20)
        cv2.rectangle(img, (x, y), (x + 38, y + 30), bgr, -1)
    cv2.rectangle(img, (100, 300), (240, 460), (40, 140, 40), -1)  # kit bin (green)
    return img


def test_piece_counter_on_a_synthetic_frame():
    cv2 = pytest.importorskip("cv2")
    img = _synthetic_overhead()
    cfg = sp.VisionConfig()
    px_per_m = 400 / 0.384
    cfg.piece_area_m2 = {"blue": 38 * 30 / px_per_m**2, "black": 0.0012, "beige": 38 * 30 / px_per_m**2}
    counts = sp.count_pieces(img, ((500.0, 445.0), (400.0, 290.0), 0.0), cfg)
    assert counts["blue"] == 3 and counts["beige"] == 1 and counts["black"] == 0
    green = sp.detect_box(img, cfg.green)
    assert green is not None and abs(green[0] - 170) < 3 and abs(green[1] - 380) < 3


REAL = Path("/Users/jojo/.t3/projects/forgis-hackathon-ur3e/captures/real_ref/cam2_live.jpg")


@pytest.mark.skipif(not REAL.exists(), reason="local real cam2 reference frame not available")
def test_piece_counter_on_the_real_cam2_frame():
    cv2 = pytest.importorskip("cv2")
    img = cv2.imread(str(REAL))
    # the crate rectangle read off this frame (the arm is over the crate in it, so the automatic crate finder is not used)
    counts = sp.count_pieces(img, ((1478.0, 1500.0), (1573.0, 1103.0), 0.0), sp.VisionConfig())
    assert counts["blue"] == 3 and counts["beige"] == 2 and counts["black"] >= 1  # black is inflated by the arm's dark gripper here
    assert sp.detect_box(img, sp.VisionConfig().green) is not None
    # with the arm in view the grey blob is arm + crate: the scene must say "not reliable", not guess
    k = 1 / 1.442  # metres per normalised pixel at 4096 px/m on a 2840 px frame
    to_xy = lambda u, v: (0.36 - (v - 0.528) * k, -0.245 + (u - 0.520) * k)  # noqa: E731 - crate centre at (0.36, -0.245)
    corners = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    p2t = sp.PixelToTable.from_pairs(corners, [to_xy(*c) for c in corners])
    stations = kp.Stations()
    scene = sp.CameraScene(None, stations, p2t).observe_image(img)
    assert scene.reliable is False and scene.notes


def test_camera_scene_finds_box_centres_and_counts_on_a_clean_frame():
    pytest.importorskip("cv2")
    img = _synthetic_overhead()
    k = 1 / 1.085  # 400 px = 0.384 m on a 960 px frame
    to_xy = lambda u, v: (0.36 - (v - 0.4635) * k, -0.245 + (u - 0.5208) * k)  # noqa: E731
    corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    p2t = sp.PixelToTable.from_pairs(corners, [to_xy(*c) for c in corners])
    st = kp.Stations(kit_xy=to_xy(170 / 960, 380 / 960), reject_xy=(0.162, -0.145))
    scene = sp.CameraScene(None, st, p2t).observe_image(img)
    assert not scene.reliable and "reject box not found" in scene.notes
    assert np.allclose(scene.source_xy, (0.36, -0.245), atol=0.005)
    assert np.allclose(scene.kit_xy, st.kit_xy, atol=0.005)
    img[600:700, 550:650] = (200, 60, 10)
    st.reject_xy = to_xy(600 / 960, 650 / 960)
    scene = sp.CameraScene(None, st, p2t).observe_image(img)
    assert scene.reliable, scene.notes
    assert np.allclose(scene.reject_xy, st.reject_xy, atol=0.005)
    assert scene.counts["blue"] == 3


@pytest.mark.parametrize("recipe", ["0 blue", "-1 black", "1.5 blue", "2 blue, 1 red", "1 blue and beige", "1 blueberry"])
def test_invalid_or_partial_recipe_is_refused(recipe):
    with pytest.raises(ValueError):
        kp.parse_instruction(recipe)


def test_live_configuration_cannot_silently_use_sim_positions(tmp_path):
    taught = tmp_path / "stations.json"
    taught.write_text('{"inspect_xyz": [0.3, -0.12, 0.19]}')
    assert not kp.Stations.load(taught=taught).calibrated
    st = kp.Stations()
    data = {key: getattr(st, key) for key in ("source_xy", "kit_xy", "reject_xy", "source_floor_z",
                                               "source_top_z", "kit_top_z", "reject_top_z")}
    taught.write_text(json.dumps(data))
    assert kp.Stations.load(taught=taught).calibrated
    taught.write_text(json.dumps(dict(data, travel_z=float("nan"))))
    with pytest.raises(ValueError):
        kp.Stations.load(taught=taught)
    with pytest.raises(ValueError):
        kp.load_box([0, 0, 0, 1, float("nan"), 1])


def test_cell_error_stops_and_persists_terminal_state(tmp_path):
    _, cell, arm = make()

    def refuse(*args, **kwargs):
        raise CellError("protective stop")

    cell.move_l = refuse
    log = kp.EventLog(tmp_path, echo=False)
    try:
        result = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, log=log).run()
    finally:
        log.close()
    assert not result.success and "protective stop" in result.reason
    assert cell.log[-1] == ("stop", None)
    assert json.loads((tmp_path / "status.json").read_text())["phase"] == "failed"
    assert json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])["event"] == "end"


@pytest.mark.parametrize("timeout", [True, False])
def test_blocking_move_can_be_interrupted(timeout):
    _, cell, arm = make()
    stop, halted = threading.Event(), threading.Event()
    now = [0.0]

    def block(*args, **kwargs):
        if timeout:
            now[0] = 601
        else:
            stop.set()
        if halted.wait(2):
            raise CellError("move stopped")

    cell.move_j = block
    cell.stop = halted.set
    run = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, stop=stop, clock=lambda: now[0])
    result = run.run()
    assert halted.is_set() and not result.success and not cell.log
    assert result.reason == ("time limit" if timeout else "stop requested")


@pytest.mark.parametrize("fault", ["slip", "stuck", "stop", "retreat"])
def test_release_accounting_and_no_automatic_recovery(fault):
    _, cell, arm = make()
    stop = threading.Event()

    class FaultInspector:
        def inspect(self, color, needed):
            if fault == "slip":
                cell.holding = False
            elif fault == "stuck":
                cell.gripper_open = lambda: None
            elif fault == "stop":
                stop.set()
            else:
                original = cell.gripper_open

                def release():
                    original()
                    cell.move_l = lambda *a, **kw: (_ for _ in ()).throw(CellError("retreat refused"))

                cell.gripper_open = release
            return kp.Verdict(color, False, 1, "kit")

    result = kp.KittingRun(arm, kp.ScriptedPicker(arm), FaultInspector(), {"blue": 1}, stop=stop).run()
    assert not result.success and cell.log[-1] == ("stop", None)
    assert result.kit == ({"blue": 1} if fault == "retreat" else {})
    assert len(cell.releases) == int(fault == "retreat")


def test_bad_policy_never_reaches_servo():
    _, cell, arm = make()

    class BadPolicy:
        def get_action(self, obs):
            return {"arm": np.full((1, 8, 6), np.nan), "gripper": np.zeros((1, 8, 1))}, {}

    picker = kp.GrootPicker(arm, BadPolicy(), helpers=FakeHelpers)
    result = kp.KittingRun(arm, picker, kp.NullInspector(), {"blue": 1}).run()
    assert not result.success and "invalid policy action" in result.reason
    assert not any(k.startswith("servo") for k, _ in cell.log)


def test_persistent_inspection_outage_stops_with_piece(monkeypatch):
    import defect_inspector_client

    calls = []

    def offline(*args, **kwargs):
        calls.append(1)
        raise TimeoutError("offline")

    monkeypatch.setattr(defect_inspector_client, "inspect_images", offline)
    _, cell, arm = make()
    result = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.HttpInspector(cell), {"blue": 1}).run()
    assert not result.success and result.picks == 1 and not result.rejected
    assert cell.holding and not cell.releases and len(calls) == 2


def test_repeated_misses_call_reset_and_reobserve():
    _, cell, arm = make(grasp_results=[False, False, False, True])

    class Reset:
        def reset(self, scene):
            return True

    result = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}, resetter=Reset()).run()
    assert result.success and result.picks == 4


def test_closed_gripper_without_lift_is_not_a_success():
    st, cell, arm = make(crate=False)
    arm.joint_to_pose((*st.source_xy, st.start_z))
    policy = FakePolicy(arm.offset)
    policy.rising = True
    picker = kp.GrootPicker(arm, policy, max_steps=16, helpers=FakeHelpers, sleep=lambda s: None)
    with pytest.raises(kp.SafetyError, match="without confirming lift"):
        picker.pick("blue")
    assert not cell.servo_on and cell.holding


def test_low_confidence_kit_decision_requires_second_look():
    _, cell, arm = make()

    class Uncertain:
        calls = 0

        def inspect(self, color, needed):
            self.calls += 1
            return kp.Verdict(color, False, 0.4 if self.calls == 1 else 0.98, "kit")

    inspector = Uncertain()
    result = kp.KittingRun(arm, kp.ScriptedPicker(arm), inspector, {"beige": 1}).run()
    assert result.success and result.picks == 1 and inspector.calls == 2


def test_joint_transfer_checks_rim_clearance_between_endpoints(monkeypatch):
    st, cell, arm = make()
    start = arm.tcp_xyz()
    midpoint = [*st.source_xy, st.source_top_z]
    monkeypatch.setattr(ik, "sample_path_cartesian", lambda *args: np.array([start, midpoint, start]))
    with pytest.raises(kp.SafetyError, match="rim clearance"):
        arm.joint_to(HOME)
    assert not cell.log


def test_stop_error_is_reported_without_retrying_motion():
    _, cell, arm = make()

    def offline():
        raise TimeoutError("no stop acknowledgement")

    cell.stop = offline
    cell.holding = True
    result = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert not result.success and "stop unconfirmed" in result.reason
    assert cell.holding and not cell.log


# ----------------------------------------------------------------------------- real VLA + real robot integration
REAL_UR3_JMIN = [-3.2289, -3.1416, -2.7925, -3.1416, 0.0, -float("inf")]
REAL_UR3_JMAX = [3.2289, 0.0, 0.0, 0.0, 3.1416, float("inf")]


def test_camera_framing_matches_cell_dataset_crop():
    pytest.importorskip("cv2")
    import groot_policy_client as gpc

    # Full-sensor Basler cam2 (2840x2840): paint border red (BGR 0,0,255) outside 2240x1680 ROI, green inside.
    cam2_full = np.zeros((2840, 2840, 3), dtype=np.uint8)
    cam2_full[:, :] = (0, 0, 255)  # red in BGR
    cam2_full[580 : 580 + 1680, 300 : 300 + 2240] = (0, 255, 0)  # green in BGR
    out2 = gpc.format_camera_frame(cam2_full, "cam2")
    assert out2.shape == (480, 640, 3) and out2.dtype == np.uint8
    assert out2[:, :, 1].min() > 240 and out2[:, :, 0].max() < 15  # pure RGB green, border cropped away

    # Already dataset-mode cam2 (1680x2240): blue in BGR -> RGB (0, 0, 255), no over-cropping.
    cam2_ds = np.full((1680, 2240, 3), (255, 0, 0), dtype=np.uint8)
    out2_ds = gpc.format_camera_frame(cam2_ds, "cam2")
    assert out2_ds.shape == (480, 640, 3) and tuple(out2_ds[0, 0]) == (0, 0, 255)

    # Wrist cam1 (1280x720 16:9): paint side margins red outside centred 960x720 4:3 crop, blue inside.
    cam1 = np.zeros((720, 1280, 3), dtype=np.uint8)
    cam1[:, :] = (0, 0, 255)
    cam1[:, 160 : 160 + 960] = (255, 0, 0)
    out1 = gpc.format_camera_frame(cam1, "cam1")
    assert out1.shape == (480, 640, 3) and out1[:, :, 2].min() > 240 and out1[:, :, 0].max() < 15


def test_groot_picker_closes_at_real_ur3_strict_level_and_uses_hold_tail():
    st, cell, arm = make(crate=False)
    arm.joint_to_pose((*st.source_xy, st.start_z))
    servos = []
    orig_servo = cell.servo

    def record_servo(times, positions):
        servos.append((list(times), [list(p) for p in positions]))
        return orig_servo(times, positions)

    cell.servo = record_servo

    class RealGripPolicy(FakePolicy):
        def get_action(self, obs):
            act, info = super().get_action(obs)
            # Real ur3_strict holds wide blocks at gripper 0.38 (below the old 0.60 threshold).
            act["gripper"] = np.where(act["gripper"] > 0.5, 0.38, 0.0)
            return act, info

    picker = kp.GrootPicker(arm, RealGripPolicy(arm.offset), helpers=FakeHelpers, sleep=lambda s: None, max_steps=400)
    res = picker.pick("blue")
    assert res.ok, res.reason
    assert not cell.servo_on
    # Every active batch ends with a stationary hold tail <= 2.9s, and a 2.9s hold precedes gripper_close().
    assert any(len(t) == 1 and t[0] == pytest.approx(2.9) for t, _ in servos)
    for t, p in servos:
        assert t[-1] <= 2.9 and all(b > a for a, b in zip(t[:-1], t[1:]))
        if len(t) > 1:
            assert p[-1] == p[-2]


def test_groot_picker_real_ur3_inf_limits_mode_and_follow_error():
    import groot_policy_client as gpc

    st, cell, arm = make(crate=False)
    cell._jmin = np.array(REAL_UR3_JMIN, dtype=float)
    cell._jmax = np.array(REAL_UR3_JMAX, dtype=float)
    arm.jmin, arm.jmax = cell._jmin.copy(), cell._jmax.copy()
    q0 = np.array([-0.3742, -2.2225, -0.5418, -1.9478, 1.5623, -0.0787])
    cell.q = q0.copy()
    chunk = np.tile(q0, (8, 1)) + np.linspace(0.005, 0.04, 8)[:, None] * np.array([0, 0, 0, 0, 0, 1.0])
    times, pts = gpc.to_servo(q0, chunk, 1 / 15, arm.jmin, arm.jmax, None, arm.offset)
    assert len(times) == 8 and np.all(np.isfinite(pts))

    # Protective stop during pick must abort with SafetyError and stop servo.
    class ModeFlipPolicy(FakePolicy):
        def get_action(self, obs):
            act, info = super().get_action(obs)
            cell.mode = "protective_stop"
            return act, info

    picker = kp.GrootPicker(arm, ModeFlipPolicy(arm.offset), helpers=FakeHelpers, sleep=lambda s: None)
    with pytest.raises(kp.SafetyError, match="protective_stop"):
        picker.pick("blue")
    assert not cell.servo_on

    # Follow error when the arm does not move to commanded endpoint.
    cell.mode = "ready"
    cell.servo = lambda times, positions: "ok"  # swallows motion without updating cell.q
    class BigMovePolicy:
        def get_action(self, obs):
            q = np.asarray(obs["q"])
            c = np.tile(q, (16, 1))
            c[:, 5] += np.linspace(0.05, 0.5, 16)
            return {"arm": c[None], "gripper": np.zeros((1, 16, 1))}, {}

    picker2 = kp.GrootPicker(arm, BigMovePolicy(), helpers=FakeHelpers, sleep=lambda s: None)
    with pytest.raises(kp.SafetyError, match="did not follow"):
        picker2.pick("blue")
    assert not cell.servo_on


def test_ur_ik_and_preflight_diagnose_real_ur3_joint_limits_and_observe_box():
    st, cell, arm = make(box=(-0.02, -0.59, 0.0, 0.48, 0.06, 0.44))
    arm.jmin = np.array(REAL_UR3_JMIN, dtype=float)
    arm.jmax = np.array(REAL_UR3_JMAX, dtype=float)
    st.inspect_xyz = (0.4485679386139934, -0.26484004322228516, 0.5251909007138301)
    st.inspect_quat = (0.38635313271831406, 0.01966230069434972, 0.9210082215670332, 0.045700181357192456)
    with pytest.raises(ik.IKError, match="kinematic solutions.*violates"):
        ik.solve(st.inspect_T(), arm.offset, np.array([-0.33, -2.08, -1.11, -1.40, 1.44, -1.95]), arm.jmin, arm.jmax)
    problems = arm.preflight()
    assert any(p.startswith("check position") and "violates" in p for p in problems)
    assert any(p.startswith("observe pose") for p in problems)


def test_load_dotenv_preserves_exported_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('FOO_TEST_VAR="from_file"\nBAR_TEST_VAR=keep_me\n')
    monkeypatch.setenv("BAR_TEST_VAR", "already_set")
    monkeypatch.delenv("FOO_TEST_VAR", raising=False)
    kp.load_dotenv(env_file)
    assert kp.os.environ["FOO_TEST_VAR"] == "from_file"
    assert kp.os.environ["BAR_TEST_VAR"] == "already_set"


def test_locate_pieces_populates_scene_targets():
    pytest.importorskip("cv2")
    img = _synthetic_overhead()
    img[600:700, 550:650] = (200, 60, 10)  # reject bin
    k = 1 / 1.085
    to_xy = lambda u, v: (0.36 - (v - 0.4635) * k, -0.245 + (u - 0.5208) * k)  # noqa: E731
    corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    p2t = sp.PixelToTable.from_pairs(corners, [to_xy(*c) for c in corners])
    st = kp.Stations(kit_xy=to_xy(170 / 960, 380 / 960), reject_xy=to_xy(600 / 960, 650 / 960))
    cfg = sp.VisionConfig()
    px_per_m = 400 / 0.384
    cfg.piece_area_m2 = {"blue": 38 * 30 / px_per_m**2, "black": 0.0012, "beige": 38 * 30 / px_per_m**2}
    scene = sp.CameraScene(None, st, p2t, cfg=cfg).observe_image(img)
    assert scene.reliable
    blues = [p for p in scene.pieces if p.color == "blue"]
    beiges = [p for p in scene.pieces if p.color == "beige"]
    assert len(blues) == 3 and len(beiges) == 1
    expected_beige = to_xy(419 / 960, 515 / 960)
    assert np.allclose(beiges[0].xy, expected_beige, atol=0.01)


def test_vision_ik_picker_selects_reachable_isolated_piece_and_skips_failed_spot():
    st, cell, arm = make(grasp_results=[False, True])
    p_far = sp.PieceTarget("blue", (1.2, 0.0), 0.0, 1000.0, estimated_count=1)  # unreachable
    p_lift_oob = sp.PieceTarget("blue", (st.source_xy[0] + 0.01, st.source_xy[1] - 0.01), 0.3, 1000.0, estimated_count=1)  # reachable at hover but not at travel_z=0.19
    p_clump = sp.PieceTarget("blue", (st.source_xy[0], st.source_xy[1]), 0.0, 2200.0, estimated_count=2)
    p_good_a = sp.PieceTarget("blue", (st.source_xy[0] - 0.02, st.source_xy[1] + 0.02), 0.2, 1000.0, estimated_count=1)
    p_good_b = sp.PieceTarget("blue", (st.source_xy[0] - 0.03, st.source_xy[1] - 0.01), -0.4, 1000.0, estimated_count=1)
    scene = sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(blue=5), [], True, (p_far, p_lift_oob, p_clump, p_good_a, p_good_b))

    events = []
    picker = kp.VisionIKPicker(arm, on_event=lambda k, **d: events.append((k, d)))
    picker.set_scene(scene)
    arm.go((*st.source_xy, st.hover_z), "hover")

    r1 = picker.pick("blue")
    assert not r1.ok and len(events) == 1
    first_xy = tuple(events[0][1]["xy"])
    r2 = picker.pick("blue")
    assert r2.ok and len(events) == 2
    second_xy = tuple(events[1][1]["xy"])
    assert first_xy != second_xy  # retried a different blue piece instead of the failed one
    assert cell.holding


def test_fallback_picker_handles_vla_failure_and_outage_then_becomes_sticky():
    st, cell, arm = make()
    vla_calls = []

    class FlakyVLA:
        def pick(self, color):
            vla_calls.append(color)
            if len(vla_calls) == 1:
                return kp.PickResult(False, "pick timeout", 312)
            raise RuntimeError("ZMQ server timeout")

    pieces = (
        sp.PieceTarget("blue", (st.source_xy[0] - 0.01, st.source_xy[1] + 0.01), 0.0, 1000.0, 1),
        sp.PieceTarget("black", (st.source_xy[0] - 0.015, st.source_xy[1] + 0.005), 0.3, 1000.0, 1),
        sp.PieceTarget("beige", (st.source_xy[0], st.source_xy[1]), -0.2, 1000.0, 1),
    )
    scenes = StubScenes(st, pieces=pieces)
    fallbacks = []
    fb_picker = kp.FallbackPicker(
        arm,
        FlakyVLA(),
        kp.VisionIKPicker(arm),
        sticky_after=2,
        on_fallback=lambda **d: fallbacks.append(d),
    )
    res = kp.KittingRun(arm, fb_picker, kp.NullInspector(), {"blue": 1, "black": 1, "beige": 1}, scenes=scenes).run()
    assert res.success, res.reason
    assert res.kit == {"blue": 1, "black": 1, "beige": 1}
    assert len(vla_calls) == 2  # third pick went straight to sticky vision fallback without calling VLA
    assert len(fallbacks) == 2 and not fallbacks[0]["sticky"] and fallbacks[1]["sticky"]


@pytest.mark.parametrize("exc", [kp.SafetyError("workspace box"), CellError("protective stop")])
def test_fallback_picker_never_swallows_safety_or_cell_faults(exc):
    st, cell, arm = make()
    fb_called = []

    class FaultVLA:
        def pick(self, color):
            raise exc

    class SpyFallback:
        def pick(self, color):
            fb_called.append(color)
            return kp.PickResult(True, "should not run", 0)

    picker = kp.FallbackPicker(arm, FaultVLA(), SpyFallback())
    res = kp.KittingRun(arm, picker, kp.NullInspector(), {"blue": 1}).run()
    assert not res.success and not fb_called


def test_pixel_to_table_from_cam_overhead():
    for dataset_crop in (False, True):
        p2t = sp.PixelToTable.from_cam_overhead(dataset_crop=dataset_crop)
        st = kp.Stations()
        for xy in (st.source_xy, st.kit_xy, st.reject_xy):
            u, v = p2t.to_norm_px(*xy)
            assert 0.05 < u < 0.95 and 0.05 < v < 0.95
            assert np.allclose(p2t.to_xy(u, v), xy, atol=1e-6)


def test_detect_bins_global_finds_moved_bins_and_ignores_off_table_clutter():
    pytest.importorskip("cv2")
    img = _synthetic_overhead()
    # Blue reject bin inside the workspace
    img[600:700, 550:650] = (200, 60, 10)
    # Huge blue chair outside workspace (larger than the real reject bin!)
    img[760:940, 20:260] = (200, 60, 10)
    k = 1 / 1.085
    to_xy = lambda u, v: (0.36 - (v - 0.4635) * k, -0.245 + (u - 0.5208) * k)  # noqa: E731
    corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    p2t = sp.PixelToTable.from_pairs(corners, [to_xy(*c) for c in corners])
    # Workspace box covers the table + 3 bins, excluding the chair at bottom-left (v > 0.78)
    ws_xy = ((0.06, -0.65), (0.65, 0.15))
    cfg = sp.VisionConfig()
    px_per_m = 400 / 0.384
    cfg.piece_area_m2 = {"blue": 38 * 30 / px_per_m**2, "black": 0.0012, "beige": 38 * 30 / px_per_m**2}
    # Pass deliberately wrong nominal stations to prove global search does not depend on them
    wrong_st = kp.Stations(source_xy=(0.20, -0.10), kit_xy=(0.45, -0.45), reject_xy=(0.45, -0.05))
    scene = sp.detect_bins_global(img, p2t, cfg=cfg, workspace_xy=ws_xy, nominal_stations=wrong_st)
    assert scene.reliable, scene.notes
    assert np.allclose(scene.source_xy, to_xy(500 / 960, 445 / 960), atol=0.01)
    assert np.allclose(scene.kit_xy, to_xy(170 / 960, 380 / 960), atol=0.01)
    assert np.allclose(scene.reject_xy, to_xy(600 / 960, 650 / 960), atol=0.01)
    assert scene.counts["blue"] == 3 and scene.counts["beige"] == 1


def test_startup_bin_detection_updates_stations_and_supports_wrist_observe():
    st, cell, arm = make()
    discovered_src = (st.source_xy[0] - 0.025, st.source_xy[1] + 0.02)
    discovered_kit = (st.kit_xy[0] + 0.02, st.kit_xy[1] + 0.02)
    discovered_rej = (st.reject_xy[0] + 0.015, st.reject_xy[1] - 0.015)

    detect_calls = []

    def fake_detect_bins(ws_xy):
        detect_calls.append(ws_xy)
        return sp.Scene(discovered_src, discovered_kit, discovered_rej, C(blue=3, black=1), [], True)

    class StubWristScenes:
        def __init__(self, stations):
            self.st = stations
            self.obs_xy = []

        def observe(self):
            self.obs_xy.append(tuple(arm.tcp_xyz()[:2]))
            return sp.Scene(tuple(self.st.source_xy), tuple(self.st.kit_xy), tuple(self.st.reject_xy),
                            C(blue=2, black=1), [], True)

    wrist = StubWristScenes(st)
    cfg = kp.RunConfig(detect_bins_at_start=True, observe_at_hover=True)
    res = kp.KittingRun(
        arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1, "black": 1},
        cfg=cfg, scenes=wrist, bin_detector=fake_detect_bins,
    ).run()
    assert res.success, res.reason
    assert len(detect_calls) == 1
    assert np.allclose(st.source_xy, discovered_src)
    assert np.allclose(st.kit_xy, discovered_kit)
    assert np.allclose(st.reject_xy, discovered_rej)
    # Every per-cycle observe happened while hovering over the discovered source crate centre
    assert len(wrist.obs_xy) == 2
    for xy in wrist.obs_xy:
        assert np.allclose(xy, discovered_src, atol=0.01)


def test_startup_bin_detection_rejects_unreliable_or_unreachable_bins():
    st, cell, arm = make()
    cfg = kp.RunConfig(detect_bins_at_start=True)
    res_unrel = kp.KittingRun(
        arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1},
        cfg=cfg, bin_detector=lambda ws: sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(), ["arm in view?"], False),
    ).run()
    assert not res_unrel.success and "unreliable" in res_unrel.reason

    res_oob = kp.KittingRun(
        arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1},
        cfg=cfg, bin_detector=lambda ws: sp.Scene((1.5, 1.5), st.kit_xy, st.reject_xy, C(blue=3), [], True),
    ).run()
    assert not res_oob.success and "preflight" in res_oob.reason


def test_count_pieces_wrist_on_real_cam1_frame():
    cv2 = pytest.importorskip("cv2")
    frame_path = kp.REPO / "runs" / "live-pick-20261213-055638" / "before_cam1.jpg"
    if not frame_path.exists():
        pytest.skip("captured real cam1 frame not present locally")
    img = cv2.imread(str(frame_path))
    counts, reliable, notes = sp.count_pieces_wrist(img)
    assert reliable, notes
    assert counts["blue"] >= 4 and counts["beige"] == 2 and counts["black"] >= 3


def test_calibrated_overhead_homography_roundtrip_and_multiplane():
    pytest.importorskip("cv2")
    p2t = sp.PixelToTable.load(sp.HOMOGRAPHY_FILE)
    assert p2t.K is not None and p2t.base_from_camera is not None and p2t.image_size == (2240, 1680)
    for z in (0.0, 0.030, 0.095, 0.127):
        for shape in ((1680, 2240), (2840, 2840)):
            u, v = p2t.to_norm_px(0.36, -0.245, z=z, img_shape=shape)
            x, y = p2t.to_xy(u, v, z=z, img_shape=shape)
            assert float(np.hypot(x - 0.36, y + 0.245)) < 1e-4
    # Same pixel mapped at crate rim vs crate floor shows expected camera-tilt parallax (~2.5 cm)
    xy_floor = p2t.to_xy(0.5, 0.5, z=0.012, img_shape=(1680, 2240))
    xy_rim = p2t.to_xy(0.5, 0.5, z=0.127, img_shape=(1680, 2240))
    assert 0.015 < float(np.hypot(xy_rim[0] - xy_floor[0], xy_rim[1] - xy_floor[1])) < 0.040
    # Pure 3x3 homography matches pinhole projection closely at z=0.030
    H030 = p2t.homography_at_z(0.030)
    assert np.allclose(H030, p2t.H, atol=1e-9)


def test_droid_frame_map_roundtrip():
    import droid_frame_const as dfc

    dmap = dfc.frame_map()
    T = ik.tool_down_T((0.36, -0.245, 0.16), dfc.YAW_HOME)
    eef = dmap.to_droid(T)
    assert eef.shape == (9,)
    p, R = dmap.from_droid(eef)
    assert np.allclose(p, T[:3, 3], atol=1e-9)
    assert np.allclose(R, T[:3, :3], atol=1e-9)


def test_droid_groot_picker_descends_gates_close_debounces_and_lifts():
    import droid_frame_const as dfc
    import ur_kinematics as uk

    st, cell, arm = make(crate=False)
    arm.offset = dfc.tool_offset()
    arm.go((*st.source_xy, st.hover_z), "hover", yaw=dfc.YAW_HOME)
    dmap = dfc.frame_map()
    target_xy = st.source_xy
    R_down = dfc.tool_down_R(dfc.YAW_HOME)

    class FakeDroidPolicy:
        def __init__(self):
            self.calls = 0

        def get_action(self, obs):
            self.calls += 1
            assert obs["language"]["annotation.language.language_instruction"] == [["pick up the blue terminal block"]]
            assert obs["state"]["eef_9d"].shape == (1, 1, 9)
            assert obs["state"]["joint_position"].shape == (1, 1, 7)
            p_now, _ = dmap.from_droid(obs["state"]["eef_9d"][0, 0])
            # Always steer toward (target_xy, z=0.025) and ask to close early (z-gate must hold it until low!)
            zs = np.linspace(p_now[2], 0.025, 40)
            eefs = []
            for z in zs:
                T = np.eye(4)
                T[:3, :3] = R_down
                T[:3, 3] = [target_xy[0], target_xy[1], float(z)]
                eefs.append(dmap.to_droid(T))
            return {
                "eef_9d": np.asarray(eefs, dtype=np.float32)[None],
                "gripper_position": np.full((1, 40, 1), 0.65, dtype=np.float32),
            }, {}

    def stub_obs(c, q, grip, task, dm, off, hist, at):
        T_now = uk.tcp(q, off)
        return {
            "state": {
                "eef_9d": dm.to_droid(T_now).astype(np.float32)[None, None],
                "gripper_position": np.array([[[grip]]], dtype=np.float32),
                "joint_position": np.zeros((1, 1, 7), dtype=np.float32),
            },
            "language": {"annotation.language.language_instruction": [[task]]},
        }

    step_events = []
    picker = kp.DroidGrootPicker(
        arm,
        FakeDroidPolicy(),
        execution_horizon=8,
        max_steps=400,
        max_step_deg=5.0,
        close_threshold=0.40,
        close_z_gate=0.035,
        sleep=lambda s: None,
        helpers=FakeHelpers,
        obs_builder=stub_obs,
        on_step=lambda **d: step_events.append(d),
    )
    res = picker.pick("blue")
    assert res.ok, res.reason
    assert cell.holding
    assert not cell.servo_on
    # Early high turns must have been z-gated before closing near z <= 0.039 m
    assert any(ev["veto"] and "gated" in ev["veto"] for ev in step_events)
    assert arm.tcp_xyz()[2] >= 0.055


def test_droid_groot_picker_falls_back_to_vision_ik_on_miss_and_outage():
    st, cell, arm = make()

    class OutagePolicy:
        def get_action(self, obs):
            raise RuntimeError("ZMQ timeout on groot-h100x2:5577")

    def stub_obs(c, q, grip, task, dm, off, hist, at):
        return {}

    droid = kp.DroidGrootPicker(arm, OutagePolicy(), helpers=FakeHelpers, obs_builder=stub_obs, sleep=lambda s: None)
    pieces = (
        sp.PieceTarget("blue", (st.source_xy[0] - 0.01, st.source_xy[1] + 0.01), 0.0, 1000.0, 1),
        sp.PieceTarget("black", (st.source_xy[0] - 0.015, st.source_xy[1] + 0.005), 0.3, 1000.0, 1),
    )
    scenes = StubScenes(st, pieces=pieces)
    fallbacks = []
    picker = kp.FallbackPicker(
        arm,
        droid,
        kp.VisionIKPicker(arm),
        sticky_after=1,
        primary_name="groot-droid",
        on_fallback=lambda **d: fallbacks.append(d),
    )
    res = kp.KittingRun(arm, picker, kp.NullInspector(), {"blue": 1, "black": 1}, scenes=scenes).run()
    assert res.success, res.reason
    assert res.kit == {"blue": 1, "black": 1}
    assert len(fallbacks) == 1 and fallbacks[0]["primary"] == "groot-droid" and fallbacks[0]["sticky"]


def test_reset_on_error_returns_held_piece_to_crate_and_parks_home():
    st, cell, arm = make()

    class DeadCam1Inspector:
        def inspect(self, color, needed):
            raise CellError("image: no answer from cam1's camera node")

    cfg = kp.RunConfig(reset_on_error=True)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), DeadCam1Inspector(), {"blue": 1}, cfg=cfg).run()
    assert not res.success and "cam1" in res.reason
    # Held piece was released back over the source crate, gripper is open, and arm is back at home pose.
    assert not cell.holding and cell.width > 0.08
    assert len(cell.releases) == 1
    assert np.allclose(cell.releases[0]["xyz"][:2], st.source_xy, atol=0.01)
    assert np.allclose(cell.q, HOME, atol=1e-3)


def test_reset_on_error_never_moves_when_robot_not_ready():
    st, cell, arm = make()

    class ProtectiveStopInspector:
        def inspect(self, color, needed):
            cell.mode = "protective_stop"
            raise CellError("protective stop")

    cfg = kp.RunConfig(reset_on_error=True)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), ProtectiveStopInspector(), {"blue": 1}, cfg=cfg).run()
    assert not res.success
    # Must NOT open gripper or move arm when mode != "ready" (when recover_protective_stop is False)
    assert cell.holding and len(cell.releases) == 0


def test_reset_on_error_recovers_protective_stop_when_enabled():
    st, cell, arm = make()

    class ProtectiveStopInspector:
        def inspect(self, color, needed):
            cell.mode = "protective_stop"
            raise CellError("protective stop")

    cfg = kp.RunConfig(reset_on_error=True, recover_protective_stop=True)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), ProtectiveStopInspector(), {"blue": 1}, cfg=cfg).run()
    assert not res.success
    assert cell.mode == "ready"
    assert not cell.holding and cell.width > 0.08
    assert np.allclose(cell.q, HOME, atol=1e-3)


def test_vision_scrambler_closes_jaws_drags_inward_and_retries():
    st, cell, arm = make(grasp_results=[False, False, True])
    # First pick misses; scrambler closes empty jaws (2nd close -> False/empty), drags edge piece inward,
    # then 2nd pick succeeds (3rd close -> True).
    edge_piece = sp.PieceTarget("beige", (st.source_xy[0] + 0.05, st.source_xy[1] - 0.05), 0.0, 900.0, 1)
    center_piece = sp.PieceTarget("beige", (st.source_xy[0], st.source_xy[1]), 0.0, 900.0, 1)

    class ShiftingScenes:
        def __init__(self):
            self.scrambled = False

        def observe(self):
            p = center_piece if self.scrambled else edge_piece
            return sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(beige=1), [], True, (p,))

    scenes = ShiftingScenes()
    log = kp.EventLog(None)
    scrambler = kp.VisionScrambler(arm, log)
    orig_scramble = scrambler.scramble

    def spy_scramble(scene, color):
        ok = orig_scramble(scene, color)
        if ok:
            scenes.scrambled = True
        return ok

    scrambler.scramble = spy_scramble
    res = kp.KittingRun(
        arm, kp.VisionIKPicker(arm), kp.NullInspector(), {"beige": 1},
        log=log, scenes=scenes, scrambler=scrambler,
    ).run()
    assert res.success, res.reason
    assert scenes.scrambled and res.kit == {"beige": 1}
    # Gripper must have been closed empty during scramble and reopened afterwards.
    assert any(k == "gripper_close" and d is False for k, d in cell.log)
    assert not cell.holding and cell.width > 0.08


def test_grasp_lost_returning_to_hover_retries_instead_of_aborting():
    st, cell, arm = make(grasp_results=[True, True])
    orig_go = arm.go
    dropped_once = {"done": False}

    def drop_on_first_post_pick_hover(xyz, what="", **kw):
        orig_go(xyz, what, **kw)
        if what == "hover above the grey box" and cell.holding and not dropped_once["done"]:
            dropped_once["done"] = True
            cell.holding = False

    arm.go = drop_on_first_post_pick_hover
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), kp.NullInspector(), {"blue": 1}).run()
    assert res.success, res.reason
    assert dropped_once["done"] and res.picks == 2 and res.kit == {"blue": 1}


def test_safe_reset_retries_recover_after_ur_cooldown():
    st, cell, arm = make()
    attempts = {"n": 0}
    orig_recover = cell.recover

    def delayed_recover():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise CellError("refused: protective stop 1.6 s ago: UR unlocks it only after 5 s")
        return orig_recover()

    cell.recover = delayed_recover

    class ProtectiveStopInspector:
        def inspect(self, color, needed):
            cell.mode = "protective_stop"
            raise CellError("protective stop")

    cfg = kp.RunConfig(reset_on_error=True, recover_protective_stop=True, recover_retry_delay_s=0.01)
    res = kp.KittingRun(arm, kp.ScriptedPicker(arm), ProtectiveStopInspector(), {"blue": 1}, cfg=cfg).run()
    assert not res.success
    assert attempts["n"] == 3
    assert cell.mode == "ready"
    assert not cell.holding and cell.width > 0.08
    assert np.allclose(cell.q, HOME, atol=1e-3)


def test_vision_picker_rotates_yaw_to_avoid_neighbor_under_open_finger():
    st, cell, arm = make(grasp_results=[True])
    # Blue piece at crate centre with narrow-axis yaw = -pi/2 (jaws open along +-X).
    # Beige neighbor sits +5.2 cm in +X — right under the +X open finger pad (4.7 cm)!
    sx, sy = st.source_xy
    blue = sp.PieceTarget("blue", (sx, sy), -float(np.pi) / 2, 1000.0, 1)
    beige = sp.PieceTarget("beige", (sx + 0.052, sy), 0.0, 1000.0, 1)
    scene = sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(blue=1, beige=1), [], True, (blue, beige))
    events = []
    picker = kp.VisionIKPicker(arm, reject_blocked=True, on_event=lambda k, **d: events.append((k, d)))
    picker.set_scene(scene)
    arm.go((*st.source_xy, st.hover_z), "hover")
    res = picker.pick("blue")
    assert res.ok, res.reason
    chosen_yaw = float(np.radians(events[0][1]["yaw_deg"]))
    # Must have rotated ~90 deg away from -pi/2 so open jaws clear the beige neighbor along +-Y.
    ux, uy = float(np.sin(chosen_yaw)), -float(np.cos(chosen_yaw))
    for sign in (1.0, -1.0):
        fx, fy = sx + sign * 0.047 * ux, sy + sign * 0.047 * uy
        assert float(np.hypot(beige.xy[0] - fx, beige.xy[1] - fy)) >= 0.046


def test_vision_picker_backs_off_gracefully_on_soft_wrench_contact():
    st, cell, arm = make(grasp_results=[True])
    arm.lim.min_tool_z = 0.001
    orig_state = cell.state

    def state_with_wrench():
        s = orig_state()
        z = float(s["tcp_pose"][2])
        # Simulate touching an undetected block at z <= 12 mm (+26 N upward force, well below protective_stop).
        fz = 26.0 if z <= 0.012 else 0.0
        s["wrench"] = [0.0, 0.0, fz, 0.0, 0.0, 0.0]
        return s

    cell.state = state_with_wrench
    blue = sp.PieceTarget("blue", st.source_xy, 0.0, 1000.0, 1)
    scene = sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(blue=1), [], True, (blue,))
    events = []
    picker = kp.VisionIKPicker(arm, grasp_z=0.002, soft_contact_n=18.0, on_event=lambda k, **d: events.append((k, d)))
    picker.set_scene(scene)
    arm.go((*st.source_xy, st.hover_z), "hover")
    res = picker.pick("blue")
    assert not res.ok and "soft contact" in res.reason
    assert any(k == "vision_soft_contact" for k, _ in events)
    # Never descended to grasp_z=2 mm and lifted cleanly back up to hover_z.
    zs = [pose[2] for cmd, pose in cell.log if cmd == "move_l"]
    assert min(zs) >= 0.010
    assert arm.tcp_xyz()[2] == pytest.approx(st.hover_z, abs=1e-3)


def test_vision_picker_rejects_wall_hugging_piece_to_prevent_finger_wall_hits():
    st, cell, arm = make(grasp_results=[True])
    sx, sy = st.source_xy
    # Piece at (+7.5 cm X, +11.0 cm Y): open finger outer housing (±62 mm) would hit crate walls at any yaw.
    wall_blue = sp.PieceTarget("blue", (sx + 0.075, sy + 0.110), 0.0, 1000.0, 1)
    scene = sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(blue=1), [], True, (wall_blue,))
    picker = kp.VisionIKPicker(arm, reject_blocked=True)
    picker.set_scene(scene)
    arm.go((*st.source_xy, st.hover_z), "hover")
    res = picker.pick("blue")
    assert not res.ok
    # Must refuse before any descent move_l.
    assert not any(cmd == "move_l" and pose[2] < st.hover_z - 0.01 for cmd, pose in cell.log)


def test_vision_scrambler_aligns_closing_axis_parallel_to_nearest_wall():
    st, cell, arm = make()
    sx, sy = st.source_xy
    scrambler = kp.VisionScrambler(arm, kp.EventLog(None))

    # Piece near -Y wall (wall runs along X) -> closing axis tool +Y=(sin, -cos) must run along X (yaw=+-pi/2).
    p_ywall = sp.PieceTarget("blue", (sx, sy - 0.115), 0.0, 1000.0, 1)
    plan_y = scrambler._plan(sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(blue=1), [], True, (p_ywall,)), "blue")
    assert plan_y is not None
    yaw_y, wall_y = plan_y[4], plan_y[5]
    assert wall_y == "y"
    assert abs(float(np.cos(yaw_y))) < 1e-6  # tool +Y = (+-1, 0), parallel to X wall

    # Piece near -X wall (wall runs along Y) -> closing axis tool +Y=(sin, -cos) must run along Y (yaw=0 or pi).
    p_xwall = sp.PieceTarget("blue", (sx - 0.075, sy), 0.0, 1000.0, 1)
    plan_x = scrambler._plan(sp.Scene(st.source_xy, st.kit_xy, st.reject_xy, C(blue=1), [], True, (p_xwall,)), "blue")
    assert plan_x is not None
    yaw_x, wall_x = plan_x[4], plan_x[5]
    assert wall_x == "x"
    assert abs(float(np.sin(yaw_x))) < 1e-6  # tool +Y = (0, +-1), parallel to Y wall





