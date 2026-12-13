"""Offline oracle-world regression checks for targeted scrambling."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from demo_scramble import SimScramble, scenario


def test_scramble_recovers_an_unreachable_beige_without_grasping_blue():
    run, world = scenario(echo=False)
    beige, blue = world.pieces
    original = blue.xy.copy()
    assert not world.reachable(beige, run.arm)
    result = run.run()
    assert result.success and result.picks == 2 and result.kit == {"beige": 1}
    assert len(run.scrambler.moves) == 1
    piece_id, start, end = run.scrambler.moves[0]
    assert piece_id == beige.id and beige.state == "kit"
    assert np.linalg.norm(start - end) == pytest.approx(0.05)
    assert np.linalg.norm(end - world.crate) < np.linalg.norm(start - world.crate)
    assert blue.state == "pile" and np.array_equal(blue.xy, original)
    assert [held for k, held in run.arm.cell.log if k == "gripper_close"] == [False, True]


@pytest.mark.parametrize("problem", ["hidden", "unreliable", "blocked", "wall", "centred", "out_of_reach"])
def test_scramble_declines_without_motion(problem):
    run, world = scenario(echo=False)
    scene = run.scenes.observe()
    beige, blue = world.pieces
    if problem == "hidden":
        scene.counts["beige"] = 0
    elif problem == "unreliable":
        scene.reliable = False
    elif problem == "blocked":
        blue.xy = world.crate.copy()
    elif problem == "wall":
        beige.xy = world.crate + [0.105, 0]
    elif problem == "centred":
        beige.xy = world.crate.copy()
    else:
        beige.xy = world.crate + [0.09, -0.14]
    assert not run.scrambler.scramble(scene, "beige")
    assert not run.scrambler.moves and not run.arm.cell.log


def test_no_live_scrambling():
    from types import SimpleNamespace
    with pytest.raises(TypeError, match="virtual"):
        SimScramble(SimpleNamespace(cell=object()), {}, None)


def test_inspection_uses_supplied_base_frame_tcp_after_first_miss(monkeypatch):
    import ur_kinematics as kin

    run, _ = scenario(echo=False)
    pose = [0.4485679386139934, -0.26484004322228516, 0.5251909007138301,
            0.38635313271831406, 0.01966230069434972, 0.9210082215670332, 0.045700181357192456]
    expected = kin.pose_to_T(pose)
    events = []
    observed = []
    inspect = run.inspector.inspect

    def check(color, needed):
        observed.append(run.arm.tcp_T())
        return inspect(color, needed)

    monkeypatch.setattr(run.inspector, "inspect", check)
    monkeypatch.setattr(run.log, "event", lambda name, **data: events.append(name))
    assert run.run().success
    assert events[events.index("pick"):events.index("inspect")] == [
        "pick", "observe", "scramble_closed", "scramble", "observe", "choose", "pick"]
    assert len(observed) == 1
    np.testing.assert_allclose(observed[0], expected, atol=1e-7)


def test_scramble_only_targets_missed_colour():
    run, world = scenario(echo=False)
    run.remaining["blue"] = 2
    scene = run.scenes.observe()
    target, _ = run.scrambler.plan(scene, "beige")
    assert target.color == "beige"
    scene.counts["beige"] = 0
    assert run.scrambler.plan(scene, "beige") is None
