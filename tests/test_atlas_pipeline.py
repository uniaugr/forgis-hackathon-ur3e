"""Offline pipeline tests using the same JPEG input path as the cell."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import demo_atlas as demo
import demo_scramble
from atlas_inspector import AtlasInspector


def test_full_atlas_recovery(tmp_path):
    _, world, rec, atlas, result = demo.run_demo(tmp_path)
    assert rec.phases[-1][1] == "done"
    assert [phase for _, phase, _ in rec.phases].count("scramble") == 1
    assert result.picks == 8 and len(atlas.records) == 7
    assert result.kit == {"blue": 3, "black": 1, "beige": 1}
    assert result.rejected == {"blue": 1, "black": 1}
    assert [v for _, pair in atlas.records for v, data in pair["views"].items()
            if data["decision"] == "broken"] == ["front", "back"]
    _, start, end, _, _ = rec.drags[0]
    jaws = [s for s in rec.segments if s.label.startswith("grip")]
    assert [s for s in jaws if s.t0 < start][-1].label == "grip close"
    assert [s for s in jaws if s.t0 > end][0].label == "grip open"
    assert not any(start <= s.t0 <= end for s in jaws)
    assert world.held is None


def test_color_from_images_not_request(tmp_path):
    demo.fixtures(tmp_path)
    piece = SimpleNamespace(color="black", defective=False, id=7)
    atlas = AtlasInspector(demo.PairedCamera(SimpleNamespace(held=piece)), tmp_path, tmp_path / "pairs")
    verdict = atlas.inspect("blue", ["blue"])
    assert verdict.color == "black" and verdict.decision == "return_to_source"
    assert atlas.inspect("blue", ["blue", "black"]).decision == "kit"


def test_unreadable_pair_never_accepted(tmp_path):
    demo.fixtures(tmp_path)
    atlas = AtlasInspector(SimpleNamespace(image=lambda camera: b"bad"), tmp_path, tmp_path / "pairs")
    verdict = atlas.inspect("blue", ["blue"])
    assert verdict.unavailable and verdict.decision != "kit"


def test_invalid_reference_fails_preflight(tmp_path):
    demo.fixtures(tmp_path)
    (tmp_path / "blue" / "front.png").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid blue atlas"):
        AtlasInspector(None, tmp_path, tmp_path / "pairs")


def test_scramble_cancelled_if_jaws_stay_open(monkeypatch):
    run, world = demo_scramble.scenario(False)
    before = world.pieces[0].xy.copy()
    monkeypatch.setattr(run.arm.cell, "gripper_close", lambda: None)
    result = run.run()
    assert not result.success and "closed empty jaws" in result.reason
    assert not run.scrambler.moves
    np.testing.assert_array_equal(world.pieces[0].xy, before)
