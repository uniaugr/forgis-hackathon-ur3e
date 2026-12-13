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
    assert result.success and result.picks == 4 and result.kit == {"beige": 1}
    assert len(run.resetter.moves) == 1
    piece_id, start, end = run.resetter.moves[0]
    assert piece_id == beige.id and beige.state == "kit"
    assert np.linalg.norm(start - end) == pytest.approx(0.05)
    assert np.linalg.norm(end - world.crate) < np.linalg.norm(start - world.crate)
    assert blue.state == "pile" and np.array_equal(blue.xy, original)
    assert sum(k == "gripper_close" for k, _ in run.arm.cell.log) == 1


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
    assert not run.resetter.reset(scene)
    assert not run.resetter.moves and not run.arm.cell.log


def test_no_live_scrambling():
    from types import SimpleNamespace
    with pytest.raises(TypeError, match="virtual"):
        SimScramble(SimpleNamespace(cell=object()), {}, None)
