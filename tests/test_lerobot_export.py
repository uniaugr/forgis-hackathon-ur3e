"""Offline tests for the shared LeRobot v2.1 + GR00T N1.7 exporter and modality config.

Run with:
    uv run python tests/test_lerobot_export.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import lerobot_export as le  # noqa: E402


def _make_trajectory(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Generate a physically valid UR3 trajectory inside the gateway's joint limits."""
    rng = np.random.default_rng(seed)
    base_deg = np.array([-89.0, -85.0, -90.0, -85.0, 90.0, -45.0], dtype=np.float32)
    t = np.linspace(0.0, 1.0, n + 1, dtype=np.float32)[:, None]
    delta_deg = np.array([10.0, -15.0, -10.0, -10.0, 5.0, 20.0], dtype=np.float32)[None, :]
    joints = np.radians(base_deg[None, :] + t * delta_deg)
    grip = np.clip(np.linspace(0.0, 1.0, n + 1, dtype=np.float32), 0.0, 1.0)[:, None]
    full = np.hstack([joints, grip]).astype(np.float32)
    states = full[:-1]
    actions = full[1:]

    overhead = []
    wrist = []
    for i in range(n):
        ov = np.zeros((64, 80, 3), dtype=np.uint8)
        ov[:, :, 0] = (i * 15) % 256
        ov[:, :, 1] = int(rng.integers(20, 200))
        wr = np.zeros((48, 64, 3), dtype=np.uint8)
        wr[:, :, 2] = (i * 25) % 256
        overhead.append(ov)
        wrist.append(wr)
    return states, actions, overhead, wrist


def test_writer_roundtrip_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        ds = Path(tmp) / "ur3_ds"
        s0, a0, ov0, wr0 = _make_trajectory(10, seed=1)
        s1, a1, ov1, wr1 = _make_trajectory(12, seed=2)

        with le.LeRobotV2Writer(ds, fps=15) as w:
            idx0 = w.add_episode(
                s0,
                a0,
                "pick a blue terminal block and lift it",
                {"cam_overhead": ov0, "cam_wrist": wr0},
            )
            assert idx0 == 0

        # Resume the same dataset and append a second episode with a different task
        with le.LeRobotV2Writer(ds, fps=15) as w:
            idx1 = w.add_episode(
                s1,
                a1,
                "pick a black terminal block and lift it",
                {"observation.images.cam_overhead": ov1, "observation.images.cam_wrist": wr1},
            )
            assert idx1 == 1

        errors, warnings = le.validate_dataset(ds)
        assert not errors, f"Unexpected errors: {errors}"
        assert not warnings, f"Unexpected warnings: {warnings}"

        info = json.loads((ds / "meta" / "info.json").read_text())
        assert info["total_episodes"] == 2
        assert info["total_frames"] == 22
        assert info["total_tasks"] == 2
        assert info["fps"] == 15

        # Verify MP4 videos decode to exact frame counts
        f0 = le.decode_mp4_frames(ds / "videos/chunk-000/observation.images.cam_overhead/episode_000000.mp4")
        f1 = le.decode_mp4_frames(ds / "videos/chunk-000/observation.images.cam_wrist/episode_000001.mp4")
        assert len(f0) == 10 and f0[0].shape == (64, 80, 3)
        assert len(f1) == 12 and f1[0].shape == (48, 64, 3)


def test_convert_npz_images_and_mp4_and_merge():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 1. NPZ rollout with JPG frame folders and derived actions (T+1 states, no actions array)
        ep_img = root / "sim_ep_0"
        (ep_img / "cam_overhead").mkdir(parents=True)
        (ep_img / "cam_wrist").mkdir(parents=True)
        s0, a0, ov0, wr0 = _make_trajectory(8, seed=3)
        full_states = np.vstack([s0, a0[-1:]])
        np.savez(ep_img / "steps.npz", joints=full_states[:, :6], gripper=full_states[:, 6])
        (ep_img / "meta.json").write_text(json.dumps({"task": "pick a blue terminal block and lift it", "fps": 15}))
        for i in range(len(ov0)):
            cv2.imwrite(str(ep_img / "cam_overhead" / f"{i:06d}.jpg"), cv2.cvtColor(ov0[i], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(ep_img / "cam_wrist" / f"{i:06d}.jpg"), cv2.cvtColor(wr0[i], cv2.COLOR_RGB2BGR))

        # 2. NPZ rollout with pre-encoded MP4s (e.g. Cosmos Transfer output)
        ep_mp4 = root / "cosmos_ep_0"
        ep_mp4.mkdir(parents=True)
        s1, a1, ov1, wr1 = _make_trajectory(9, seed=4)
        np.savez(ep_mp4 / "steps.npz", states=s1, actions=a1)
        (ep_mp4 / "meta.json").write_text(json.dumps({"task": "pick a beige terminal block and lift it", "fps": 15}))
        le.encode_mp4(ov1, ep_mp4 / "cam_overhead.mp4", fps=15)
        le.encode_mp4(wr1, ep_mp4 / "cam_wrist.mp4", fps=15)

        ds_a = root / "ds_sim"
        ds_b = root / "ds_cosmos"
        assert le.main(["convert-npz", str(ep_img), "--out", str(ds_a)]) == 0
        assert le.main(["convert-npz", str(ep_mp4), "--out", str(ds_b)]) == 0

        # Merge ds_a + ds_b into one unified dataset
        ds_merged = root / "ds_merged"
        assert le.main(["merge", str(ds_a), str(ds_b), "--out", str(ds_merged)]) == 0
        assert le.main(["validate", str(ds_merged)]) == 0

        info = json.loads((ds_merged / "meta" / "info.json").read_text())
        assert info["total_episodes"] == 2
        assert info["total_frames"] == 17
        assert info["total_tasks"] == 2


def test_validator_catches_errors_and_joint_warnings():
    with tempfile.TemporaryDirectory() as tmp:
        ds = Path(tmp) / "bad_ds"
        s0, a0, ov0, wr0 = _make_trajectory(6, seed=5)
        # Push j4 past 0 deg to trigger gateway joint-limit warning
        s0[:, 3] = np.radians(5.0)
        with le.LeRobotV2Writer(ds, fps=15) as w:
            w.add_episode(s0, a0, "pick a blue terminal block and lift it", {"overhead": ov0, "wrist": wr0})

        errors, warnings = le.validate_dataset(ds)
        assert not errors
        assert any("wrist_1_joint" in w for w in warnings), warnings

        # Corrupt parquet with a NaN -> must fail validation
        pq_path = ds / "data/chunk-000/episode_000000.parquet"
        tbl = pq.read_table(pq_path)
        bad_states = np.asarray(tbl.column("observation.state").to_pylist(), dtype=np.float32)
        bad_states[2, 0] = np.nan
        le._write_episode_parquet(
            pq_path,
            bad_states,
            np.asarray(tbl.column("action").to_pylist(), dtype=np.float32),
            tbl.column("timestamp").to_numpy(),
            0,
            0,
            0,
        )
        errors2, _ = le.validate_dataset(ds)
        assert any("NaN" in e for e in errors2), errors2


def test_groot_modality_config_matches_modality_json():
    """Stub Isaac-GR00T classes and confirm config/gr00t_ur3_modality.py matches meta/modality.json 1:1."""
    registered = {}

    class _Enum:
        NEW_EMBODIMENT = "NEW_EMBODIMENT"
        RELATIVE = "RELATIVE"
        ABSOLUTE = "ABSOLUTE"
        NON_EEF = "NON_EEF"
        DEFAULT = "DEFAULT"

    class _ModalityConfig:
        def __init__(self, delta_indices, modality_keys, action_configs=None):
            self.delta_indices = delta_indices
            self.modality_keys = modality_keys
            self.action_configs = action_configs

    class _ActionConfig:
        def __init__(self, rep, type, format):
            self.rep = rep
            self.type = type
            self.format = format

    def _register(cfg, embodiment_tag):
        registered[embodiment_tag] = cfg

    # Inject temporary stub package hierarchy
    stubs = {
        "gr00t": types.ModuleType("gr00t"),
        "gr00t.configs": types.ModuleType("gr00t.configs"),
        "gr00t.configs.data": types.ModuleType("gr00t.configs.data"),
        "gr00t.configs.data.embodiment_configs": types.ModuleType("gr00t.configs.data.embodiment_configs"),
        "gr00t.data": types.ModuleType("gr00t.data"),
        "gr00t.data.embodiment_tags": types.ModuleType("gr00t.data.embodiment_tags"),
        "gr00t.data.types": types.ModuleType("gr00t.data.types"),
    }
    stubs["gr00t.configs.data.embodiment_configs"].register_modality_config = _register
    stubs["gr00t.data.embodiment_tags"].EmbodimentTag = _Enum
    stubs["gr00t.data.types"].ModalityConfig = _ModalityConfig
    stubs["gr00t.data.types"].ActionConfig = _ActionConfig
    stubs["gr00t.data.types"].ActionRepresentation = _Enum
    stubs["gr00t.data.types"].ActionType = _Enum
    stubs["gr00t.data.types"].ActionFormat = _Enum

    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location(
            "gr00t_ur3_modality", REPO_ROOT / "config" / "gr00t_ur3_modality.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    assert "NEW_EMBODIMENT" in registered
    cfg = registered["NEW_EMBODIMENT"]
    mjson = le.groot_modality_json()

    assert cfg["video"].modality_keys == list(mjson["video"].keys())
    assert cfg["state"].modality_keys == list(mjson["state"].keys())
    assert cfg["action"].modality_keys == list(mjson["action"].keys())
    assert len(cfg["action"].action_configs) == len(cfg["action"].modality_keys)
    assert cfg["language"].modality_keys == [f"annotation.{k}" for k in mjson["annotation"].keys()]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
