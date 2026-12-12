#!/usr/bin/env python3
"""Shared LeRobot v2.1 + NVIDIA Isaac GR00T N1.7 dataset exporter, merger, and validator.

Produces one unified 15 Hz dataset format for BOTH:
  - real UR3 episodes recorded via cell_api (`convert-real`), and
  - simulated / Cosmos-augmented rollouts from Isaac Sim (`convert-npz` or `LeRobotV2Writer`).

Observation & action contract (matches our UR3 + Damiao gripper + 2-camera cell):
  - observation.state: (7,) float32 = [j1..j6 (rad), gripper (0.0 open .. 1.0 closed)]
  - action:            (7,) float32 = next-step [j1..j6 (rad), gripper (0.0 .. 1.0)]
  - videos:
      observation.images.cam_overhead  (real cell cam2)
      observation.images.cam_wrist     (real cell cam1)
  - task: natural language prompt (mapped via meta/modality.json -> annotation.human.task_description)

Usage examples:
  uv run python scripts/lerobot_export.py convert-real ~/episodes/ep_* --out datasets/real_ur3
  uv run python scripts/lerobot_export.py convert-npz  sim_rollouts/ep_* --out datasets/sim_ur3
  uv run python scripts/lerobot_export.py merge datasets/sim_ur3 datasets/real_ur3 --out datasets/mixed_ur3
  uv run python scripts/lerobot_export.py validate datasets/mixed_ur3
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Iterable, Sequence

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_FPS = 15
CHUNKS_SIZE = 1000
ROBOT_TYPE = "ur3_damiao"

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
STATE_NAMES = JOINT_NAMES + ["gripper"]

# Real cell gripper range measured during bring-up (m)
DEFAULT_GRIPPER_OPEN_M = 0.0946
DEFAULT_GRIPPER_CLOSED_M = 0.0007

# Gateway joint bounds on UR3_1 (deg), used as sanity warnings in `validate`
UR3_JOINT_MIN_DEG = [-185.0, -180.0, -160.0, -180.0, 0.0, -math.inf]
UR3_JOINT_MAX_DEG = [185.0, 0.0, 0.0, 0.0, 180.0, math.inf]

# Camera naming: real cell names -> canonical LeRobot video feature keys
REAL_CAM_MAP = {
    "cam2": "observation.images.cam_overhead",
    "cam1": "observation.images.cam_wrist",
}
VIDEO_KEYS = (
    "observation.images.cam_overhead",
    "observation.images.cam_wrist",
)

DATA_PATH_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH_TEMPLATE = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def groot_modality_json() -> dict:
    """Return the meta/modality.json schema expected by NVIDIA Isaac-GR00T (N1.6 / N1.7)."""
    return {
        "state": {
            "arm": {"start": 0, "end": 6},
            "gripper": {"start": 6, "end": 7},
        },
        "action": {
            "arm": {"start": 0, "end": 6},
            "gripper": {"start": 6, "end": 7},
        },
        "video": {
            "overhead": {"original_key": "observation.images.cam_overhead"},
            "wrist": {"original_key": "observation.images.cam_wrist"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def _ensure_even_rgb(frame: np.ndarray, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """Convert to contiguous uint8 RGB with even width & height (required for yuv420p H.264)."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {frame.shape}")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if target_size is not None:
        w, h = target_size
        if w % 2 != 0 or h % 2 != 0:
            raise ValueError(f"target_size (W, H) must have even dimensions, got {target_size}")
        if (frame.shape[1], frame.shape[0]) != (w, h):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    else:
        h, w = frame.shape[:2]
        eh, ew = h - (h % 2), w - (w % 2)
        if eh != h or ew != w:
            frame = frame[:eh, :ew]
    return np.ascontiguousarray(frame)


def _decode_frame(item: np.ndarray | bytes | Path | str) -> np.ndarray:
    """Decode JPEG bytes, image file path, or passthrough RGB numpy array."""
    if isinstance(item, np.ndarray):
        return item
    if isinstance(item, (str, Path)):
        raw = Path(item).read_bytes()
    elif isinstance(item, (bytes, bytearray, memoryview)):
        raw = bytes(item)
    else:
        raise TypeError(f"Unsupported frame type: {type(item)}")
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode image frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_mp4(
    frames: Sequence[np.ndarray | bytes | Path | str],
    out_path: Path,
    fps: int = DEFAULT_FPS,
    target_size: tuple[int, int] | None = None,
) -> tuple[int, int, str]:
    """Encode RGB frames (or JPEG bytes / image paths) to a yuv420p MP4 via PyAV.

    Returns (height, width, codec_name).
    """
    if not frames:
        raise ValueError(f"No frames provided for {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first = _ensure_even_rgb(_decode_frame(frames[0]), target_size)
    height, width = int(first.shape[0]), int(first.shape[1])

    codec = "libx264"
    options = {"crf": "23", "preset": "fast"}
    try:
        av.Codec(codec, "w")
    except Exception:
        codec = "mpeg4"
        options = {"qscale:v": "3"}

    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream(codec, rate=int(fps))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = options

        for idx, item in enumerate(frames):
            rgb = first if idx == 0 else _ensure_even_rgb(_decode_frame(item), (width, height))
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    return height, width, codec


def decode_mp4_frames(video_path: Path) -> list[np.ndarray]:
    """Decode all RGB frames from an MP4 video via PyAV."""
    frames: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames


def _array_stats(arr: np.ndarray) -> dict:
    """Compute LeRobot-style per-dimension statistics for a (N, D) float array."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }


def _merge_stats(stats_list: list[dict]) -> dict:
    """Combine per-episode statistics into global dataset statistics."""
    if not stats_list:
        return {}
    merged: dict[str, dict] = {}
    for key in ("observation.state", "action"):
        entries = [s[key] for s in stats_list if key in s]
        if not entries:
            continue
        counts = np.array([e["count"][0] for e in entries], dtype=np.float64)
        total = float(counts.sum())
        means = np.array([e["mean"] for e in entries], dtype=np.float64)
        stds = np.array([e["std"] for e in entries], dtype=np.float64)
        mins = np.array([e["min"] for e in entries], dtype=np.float64)
        maxs = np.array([e["max"] for e in entries], dtype=np.float64)
        global_mean = (means * counts[:, None]).sum(axis=0) / total
        # Parallel variance aggregation: E[X^2] - (E[X])^2
        e_x2 = ((stds**2 + means**2) * counts[:, None]).sum(axis=0) / total
        global_std = np.sqrt(np.maximum(e_x2 - global_mean**2, 0.0))
        merged[key] = {
            "min": mins.min(axis=0).tolist(),
            "max": maxs.max(axis=0).tolist(),
            "mean": global_mean.tolist(),
            "std": global_std.tolist(),
            "count": [int(total)],
        }
    return merged


def _parquet_schema() -> pa.Schema:
    return pa.schema(
        [
            ("observation.state", pa.list_(pa.float32(), 7)),
            ("action", pa.list_(pa.float32(), 7)),
            ("timestamp", pa.float32()),
            ("frame_index", pa.int64()),
            ("episode_index", pa.int64()),
            ("index", pa.int64()),
            ("task_index", pa.int64()),
            ("next.done", pa.bool_()),
        ]
    )


def _write_episode_parquet(
    path: Path,
    states: np.ndarray,
    actions: np.ndarray,
    timestamps: np.ndarray,
    episode_index: int,
    start_global_index: int,
    task_index: int,
) -> None:
    n = int(states.shape[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    next_done = np.zeros(n, dtype=bool)
    next_done[-1] = True
    table = pa.table(
        {
            "observation.state": pa.FixedSizeListArray.from_arrays(
                pa.array(states.astype(np.float32).reshape(-1), type=pa.float32()), 7
            ),
            "action": pa.FixedSizeListArray.from_arrays(
                pa.array(actions.astype(np.float32).reshape(-1), type=pa.float32()), 7
            ),
            "timestamp": pa.array(timestamps.astype(np.float32), type=pa.float32()),
            "frame_index": pa.array(np.arange(n, dtype=np.int64), type=pa.int64()),
            "episode_index": pa.array(np.full(n, episode_index, dtype=np.int64), type=pa.int64()),
            "index": pa.array(np.arange(start_global_index, start_global_index + n, dtype=np.int64), type=pa.int64()),
            "task_index": pa.array(np.full(n, task_index, dtype=np.int64), type=pa.int64()),
            "next.done": pa.array(next_done, type=pa.bool_()),
        },
        schema=_parquet_schema(),
    )
    pq.write_table(table, path)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")
    path.write_text(text)


class LeRobotV2Writer:
    """Incrementally writes a LeRobot v2.1 + GR00T N1.7 dataset directory.

    Can be imported directly inside Isaac Sim scripts on Brev:

        with LeRobotV2Writer("datasets/sim_ur3", fps=15) as writer:
            writer.add_episode(
                states=states,      # (N, 7) float32: [j1..j6 rad, gripper 0..1]
                actions=actions,    # (N, 7) float32: next-step [j1..j6 rad, gripper 0..1]
                task="pick a blue terminal block and lift it",
                videos={
                    "observation.images.cam_overhead": overhead_rgb_frames,
                    "observation.images.cam_wrist": wrist_rgb_frames,
                },
            )
    """

    def __init__(
        self,
        root: str | Path,
        fps: int = DEFAULT_FPS,
        image_size: tuple[int, int] | None = None,
        robot_type: str = ROBOT_TYPE,
    ) -> None:
        self.root = Path(root)
        self.meta_dir = self.root / "meta"
        self.fps = int(fps)
        self.image_size = image_size
        self.robot_type = robot_type

        self.tasks: list[dict] = []
        self.task_to_index: dict[str, int] = {}
        self.episodes: list[dict] = []
        self.episodes_stats: list[dict] = []
        self.video_shapes: dict[str, tuple[int, int, str]] = {}
        self.total_frames = 0

        if (self.meta_dir / "info.json").exists():
            self._load_existing()

    def _load_existing(self) -> None:
        info = json.loads((self.meta_dir / "info.json").read_text())
        if int(info["fps"]) != self.fps:
            raise ValueError(f"Existing dataset fps={info['fps']} does not match requested fps={self.fps}")
        self.robot_type = info.get("robot_type", self.robot_type)
        self.total_frames = int(info["total_frames"])
        self.tasks = _read_jsonl(self.meta_dir / "tasks.jsonl")
        self.task_to_index = {t["task"]: int(t["task_index"]) for t in self.tasks}
        self.episodes = _read_jsonl(self.meta_dir / "episodes.jsonl")
        self.episodes_stats = _read_jsonl(self.meta_dir / "episodes_stats.jsonl")
        for key in VIDEO_KEYS:
            feat = info.get("features", {}).get(key)
            if feat:
                h, w = int(feat["shape"][0]), int(feat["shape"][1])
                codec = feat.get("video_info", {}).get("video.codec", "libx264")
                self.video_shapes[key] = (h, w, codec)

    def __enter__(self) -> "LeRobotV2Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finalize()

    def _get_task_index(self, task: str) -> int:
        task = task.strip()
        if not task:
            raise ValueError("Episode task prompt must not be empty")
        if task not in self.task_to_index:
            idx = len(self.tasks)
            self.task_to_index[task] = idx
            self.tasks.append({"task_index": idx, "task": task})
        return self.task_to_index[task]

    def add_episode(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        task: str,
        videos: dict[str, Sequence[np.ndarray | bytes | Path | str]],
        timestamps: np.ndarray | None = None,
    ) -> int:
        """Validate and write one episode (parquet + MP4s), returning its episode_index."""
        states = np.asarray(states, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 7:
            raise ValueError(f"states must have shape (N, 7), got {states.shape}")
        if actions.shape != states.shape:
            raise ValueError(f"actions shape {actions.shape} must match states shape {states.shape}")
        n = int(states.shape[0])
        if n < 2:
            raise ValueError(f"Episode too short: {n} frames (need >= 2)")
        if not (np.isfinite(states).all() and np.isfinite(actions).all()):
            raise ValueError("states and actions must be finite (no NaN or Inf)")

        if timestamps is None:
            timestamps = np.arange(n, dtype=np.float32) / float(self.fps)
        else:
            timestamps = np.asarray(timestamps, dtype=np.float32)
            if timestamps.shape != (n,):
                raise ValueError(f"timestamps shape {timestamps.shape} must be ({n},)")

        # Normalize short camera aliases if passed by callers
        norm_videos: dict[str, Sequence[np.ndarray | bytes | Path | str]] = {}
        aliases = {
            "cam_overhead": "observation.images.cam_overhead",
            "overhead": "observation.images.cam_overhead",
            "cam2": "observation.images.cam_overhead",
            "cam_wrist": "observation.images.cam_wrist",
            "wrist": "observation.images.cam_wrist",
            "cam1": "observation.images.cam_wrist",
        }
        for k, v in videos.items():
            norm_videos[aliases.get(k, k)] = v

        missing = [k for k in VIDEO_KEYS if k not in norm_videos]
        if missing:
            raise ValueError(f"Missing required camera streams: {missing}")
        for k in VIDEO_KEYS:
            if len(norm_videos[k]) != n:
                raise ValueError(f"Video {k} has {len(norm_videos[k])} frames, expected {n}")

        ep_idx = len(self.episodes)
        ep_chunk = ep_idx // CHUNKS_SIZE
        task_idx = self._get_task_index(task)

        parquet_path = self.root / DATA_PATH_TEMPLATE.format(episode_chunk=ep_chunk, episode_index=ep_idx)
        _write_episode_parquet(parquet_path, states, actions, timestamps, ep_idx, self.total_frames, task_idx)

        for key in VIDEO_KEYS:
            vid_path = self.root / VIDEO_PATH_TEMPLATE.format(
                episode_chunk=ep_chunk, video_key=key, episode_index=ep_idx
            )
            target = self.image_size
            if target is None and key in self.video_shapes:
                h_prev, w_prev, _ = self.video_shapes[key]
                target = (w_prev, h_prev)
            h, w, codec = encode_mp4(norm_videos[key], vid_path, fps=self.fps, target_size=target)
            self.video_shapes[key] = (h, w, codec)

        self.episodes.append({"episode_index": ep_idx, "tasks": [task.strip()], "length": n})
        self.episodes_stats.append(
            {
                "episode_index": ep_idx,
                "stats": {
                    "observation.state": _array_stats(states),
                    "action": _array_stats(actions),
                },
            }
        )
        self.total_frames += n
        self.finalize()
        return ep_idx

    def finalize(self) -> None:
        """Write all LeRobot v2.1 + GR00T metadata files."""
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        total_episodes = len(self.episodes)
        total_chunks = math.ceil(total_episodes / CHUNKS_SIZE) if total_episodes else 0

        features: dict[str, dict] = {
            "observation.state": {"dtype": "float32", "shape": [7], "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": [7], "names": STATE_NAMES},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        }
        for key in VIDEO_KEYS:
            h, w, codec = self.video_shapes.get(key, (480, 640, "libx264"))
            features[key] = {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": float(self.fps),
                    "video.codec": codec,
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }

        info = {
            "codebase_version": "v2.1",
            "robot_type": self.robot_type,
            "total_episodes": total_episodes,
            "total_frames": self.total_frames,
            "total_tasks": len(self.tasks),
            "total_videos": total_episodes * len(VIDEO_KEYS),
            "total_chunks": total_chunks,
            "chunks_size": CHUNKS_SIZE,
            "fps": self.fps,
            "splits": {"train": f"0:{total_episodes}"},
            "data_path": DATA_PATH_TEMPLATE,
            "video_path": VIDEO_PATH_TEMPLATE,
            "features": features,
        }

        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        (self.meta_dir / "modality.json").write_text(json.dumps(groot_modality_json(), indent=2) + "\n")
        _write_jsonl(self.meta_dir / "tasks.jsonl", self.tasks)
        _write_jsonl(self.meta_dir / "episodes.jsonl", self.episodes)
        _write_jsonl(self.meta_dir / "episodes_stats.jsonl", self.episodes_stats)
        global_stats = _merge_stats([row["stats"] for row in self.episodes_stats])
        (self.meta_dir / "stats.json").write_text(json.dumps(global_stats, indent=2) + "\n")


def _nearest(stamps: np.ndarray, times: np.ndarray) -> np.ndarray:
    after = np.clip(np.searchsorted(stamps, times), 1, len(stamps) - 1) if len(stamps) > 1 else np.zeros(len(times), int)
    before = np.maximum(after - 1, 0)
    return np.where(times - stamps[before] <= stamps[after] - times, before, after)


def read_real_episode(
    episode_dir: Path,
    fps: float = DEFAULT_FPS,
    gripper_open_m: float = DEFAULT_GRIPPER_OPEN_M,
    gripper_closed_m: float = DEFAULT_GRIPPER_CLOSED_M,
    task_override: str | None = None,
) -> dict:
    """Read one downloaded cell_api episode folder (episode.json + bag/bag_0.mcap) at `fps`."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    episode_dir = Path(episode_dir)
    info = json.loads((episode_dir / "episode.json").read_text())
    task = task_override or info.get("task", "")
    outcome = info.get("outcome", "")

    # Prefer calibrated gripper widths from episode.json if present
    g_info = info.get("gripper") or {}
    if g_info.get("open_m") is not None and g_info.get("closed_m") is not None:
        gripper_open_m = float(g_info["open_m"])
        gripper_closed_m = float(g_info["closed_m"])

    state_t: list[float] = []
    joints: list[list[float]] = []
    grip_t: list[float] = []
    widths: list[float] = []
    seen_cams: dict[str, list[tuple[float, bytes]]] = {}

    bag_path = episode_dir / "bag" / "bag_0.mcap"
    with open(bag_path, "rb") as f:
        for _, channel, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            topic = channel.topic
            if topic == "/robot/state":
                state_t.append(t)
                joints.append(list(msg.position))
            elif topic == "/gripper/state":
                grip_t.append(t)
                widths.append(float(msg.width))
            elif topic.startswith("/cameras/") and topic.endswith("/image"):
                cam_name = topic.split("/")[2]
                seen_cams.setdefault(cam_name, []).append((t, bytes(msg.data)))

    if len(state_t) < 2:
        raise ValueError(f"{episode_dir.name}: not enough /robot/state messages")
    if not grip_t:
        raise ValueError(f"{episode_dir.name}: no /gripper/state messages")
    for real_cam in REAL_CAM_MAP:
        if real_cam not in seen_cams or len(seen_cams[real_cam]) < 2:
            raise ValueError(f"{episode_dir.name}: missing camera stream {real_cam!r} (found {sorted(seen_cams)})")

    order = np.argsort(state_t)
    state_t_arr = np.asarray(state_t, dtype=np.float64)[order]
    joints_arr = np.asarray(joints, dtype=np.float64)[order]

    g_order = np.argsort(grip_t)
    grip_t_arr = np.asarray(grip_t, dtype=np.float64)[g_order]
    widths_arr = np.asarray(widths, dtype=np.float64)[g_order]
    # Replace idle NaN gripper readings at start with first valid reading (or open)
    valid = np.isfinite(widths_arr)
    if not valid.any():
        widths_arr[:] = gripper_open_m
    elif not valid.all():
        first_valid = widths_arr[valid][0]
        widths_arr = np.where(valid, widths_arr, first_valid)

    cams = {name: sorted(seen_cams[name], key=lambda x: x[0]) for name in REAL_CAM_MAP}
    start = max(state_t_arr[0], grip_t_arr[0], *(frames[0][0] for frames in cams.values()))
    end = min(state_t_arr[-1], grip_t_arr[-1], *(frames[-1][0] for frames in cams.values()))
    count = int((end - start) * fps) + 1  # N steps + 1 extra sample for the last step's action
    if count < 3:
        raise ValueError(f"{episode_dir.name}: overlapping duration too short ({end - start:.2f}s)")

    times = start + np.arange(count) / float(fps)
    interp_joints = np.column_stack([np.interp(times, state_t_arr, joints_arr[:, i]) for i in range(6)])
    sampled_widths = widths_arr[_nearest(grip_t_arr, times)]
    span = gripper_open_m - gripper_closed_m
    if abs(span) < 1e-6:
        raise ValueError("Invalid gripper open/closed calibration span")
    norm_grip = np.clip((gripper_open_m - sampled_widths) / span, 0.0, 1.0)

    full_state = np.column_stack([interp_joints, norm_grip]).astype(np.float32)
    states = full_state[:-1]
    actions = full_state[1:]
    step_times = (times[:-1] - times[0]).astype(np.float32)

    videos: dict[str, list[bytes]] = {}
    for real_cam, video_key in REAL_CAM_MAP.items():
        cam_stamps = np.array([ts for ts, _ in cams[real_cam]], dtype=np.float64)
        idxs = _nearest(cam_stamps, times[:-1])
        videos[video_key] = [cams[real_cam][int(i)][1] for i in idxs]

    return {
        "states": states,
        "actions": actions,
        "timestamps": step_times,
        "task": task,
        "outcome": outcome,
        "videos": videos,
    }


def _load_video_source(ep_dir: Path, candidates: Sequence[str]) -> list[np.ndarray | Path]:
    """Load frames from either an MP4 file or a directory of sorted JPG/PNG frames."""
    for name in candidates:
        mp4 = ep_dir / f"{name}.mp4"
        if mp4.exists():
            return decode_mp4_frames(mp4)
        folder = ep_dir / name
        if folder.is_dir():
            imgs = sorted(
                p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
            if imgs:
                return imgs
    raise FileNotFoundError(f"No video (.mp4 or image folder) found in {ep_dir} for any of {candidates}")


def read_npz_episode(ep_dir: Path, task_override: str | None = None) -> dict:
    """Read a lightweight sim / Cosmos rollout folder:
      ep_dir/
        steps.npz       -> joints (T, 6) rad, gripper (T,) [0..1], optional actions (T, 7), timestamps (T,)
        meta.json       -> {"task": "...", "fps": 15}
        cam_overhead/   (or cam_overhead.mp4 / cam2/ / cam2.mp4)
        cam_wrist/      (or cam_wrist.mp4    / cam1/ / cam1.mp4)
    """
    ep_dir = Path(ep_dir)
    meta = json.loads((ep_dir / "meta.json").read_text()) if (ep_dir / "meta.json").exists() else {}
    task = task_override or meta.get("task", "")
    fps = int(meta.get("fps", DEFAULT_FPS))

    data = np.load(ep_dir / "steps.npz")
    if "states" in data:
        states = np.asarray(data["states"], dtype=np.float32)
    else:
        joints = np.asarray(data["joints"], dtype=np.float32)
        gripper = np.asarray(data["gripper"], dtype=np.float32).reshape(-1, 1)
        states = np.hstack([joints, gripper])

    overhead = _load_video_source(ep_dir, ("cam_overhead", "observation.images.cam_overhead", "overhead", "cam2"))
    wrist = _load_video_source(ep_dir, ("cam_wrist", "observation.images.cam_wrist", "wrist", "cam1"))

    if "actions" in data:
        actions = np.asarray(data["actions"], dtype=np.float32)
        timestamps = (
            np.asarray(data["timestamps"], dtype=np.float32)
            if "timestamps" in data
            else np.arange(len(states), dtype=np.float32) / float(fps)
        )
    else:
        # Derive next-step actions; trim videos by 1 if they matched raw T samples
        if len(states) < 3:
            raise ValueError(f"{ep_dir.name}: need >= 3 states when deriving next-step actions")
        actions = states[1:].copy()
        states = states[:-1].copy()
        if len(overhead) == len(states) + 1:
            overhead = overhead[:-1]
        if len(wrist) == len(states) + 1:
            wrist = wrist[:-1]
        timestamps = (
            np.asarray(data["timestamps"][:-1], dtype=np.float32)
            if "timestamps" in data
            else np.arange(len(states), dtype=np.float32) / float(fps)
        )

    return {
        "states": states,
        "actions": actions,
        "timestamps": timestamps,
        "task": task,
        "fps": fps,
        "videos": {
            "observation.images.cam_overhead": overhead,
            "observation.images.cam_wrist": wrist,
        },
    }


def merge_datasets(input_dirs: Sequence[Path], output_dir: Path) -> None:
    """Merge multiple LeRobot v2.1 + GR00T datasets (e.g., sim + Cosmos + real) into one."""
    if not input_dirs:
        raise ValueError("Provide at least one input dataset directory")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {output_dir}")

    first_info = json.loads((Path(input_dirs[0]) / "meta" / "info.json").read_text())
    fps = int(first_info["fps"])
    robot_type = first_info.get("robot_type", ROBOT_TYPE)

    tasks: list[dict] = []
    task_to_index: dict[str, int] = {}
    episodes: list[dict] = []
    episodes_stats: list[dict] = []
    total_frames = 0

    for ds_dir in input_dirs:
        ds_dir = Path(ds_dir)
        info = json.loads((ds_dir / "meta" / "info.json").read_text())
        if int(info["fps"]) != fps:
            raise ValueError(f"FPS mismatch: {ds_dir} has fps={info['fps']}, expected {fps}")
        src_tasks = {int(r["task_index"]): r["task"] for r in _read_jsonl(ds_dir / "meta" / "tasks.jsonl")}
        src_eps = _read_jsonl(ds_dir / "meta" / "episodes.jsonl")

        for ep in src_eps:
            src_ep_idx = int(ep["episode_index"])
            src_chunk = src_ep_idx // int(info.get("chunks_size", CHUNKS_SIZE))
            src_pq = ds_dir / DATA_PATH_TEMPLATE.format(episode_chunk=src_chunk, episode_index=src_ep_idx)
            tbl = pq.read_table(src_pq)
            n = tbl.num_rows

            # Map task string -> merged task_index
            old_tidx = int(tbl.column("task_index")[0].as_py())
            task_str = src_tasks[old_tidx]
            if task_str not in task_to_index:
                task_to_index[task_str] = len(tasks)
                tasks.append({"task_index": task_to_index[task_str], "task": task_str})
            new_tidx = task_to_index[task_str]

            new_ep_idx = len(episodes)
            new_chunk = new_ep_idx // CHUNKS_SIZE

            states = np.asarray(tbl.column("observation.state").to_pylist(), dtype=np.float32)
            actions = np.asarray(tbl.column("action").to_pylist(), dtype=np.float32)
            timestamps = np.asarray(tbl.column("timestamp").to_numpy(), dtype=np.float32)

            dst_pq = output_dir / DATA_PATH_TEMPLATE.format(episode_chunk=new_chunk, episode_index=new_ep_idx)
            _write_episode_parquet(dst_pq, states, actions, timestamps, new_ep_idx, total_frames, new_tidx)

            for key in VIDEO_KEYS:
                src_vid = ds_dir / VIDEO_PATH_TEMPLATE.format(
                    episode_chunk=src_chunk, video_key=key, episode_index=src_ep_idx
                )
                dst_vid = output_dir / VIDEO_PATH_TEMPLATE.format(
                    episode_chunk=new_chunk, video_key=key, episode_index=new_ep_idx
                )
                dst_vid.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_vid, dst_vid)

            episodes.append({"episode_index": new_ep_idx, "tasks": [task_str], "length": n})
            episodes_stats.append(
                {
                    "episode_index": new_ep_idx,
                    "stats": {
                        "observation.state": _array_stats(states),
                        "action": _array_stats(actions),
                    },
                }
            )
            total_frames += n

    # Write merged metadata using features from first dataset
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    merged_info = dict(first_info)
    merged_info.update(
        {
            "codebase_version": "v2.1",
            "robot_type": robot_type,
            "total_episodes": len(episodes),
            "total_frames": total_frames,
            "total_tasks": len(tasks),
            "total_videos": len(episodes) * len(VIDEO_KEYS),
            "total_chunks": math.ceil(len(episodes) / CHUNKS_SIZE) if episodes else 0,
            "chunks_size": CHUNKS_SIZE,
            "fps": fps,
            "splits": {"train": f"0:{len(episodes)}"},
            "data_path": DATA_PATH_TEMPLATE,
            "video_path": VIDEO_PATH_TEMPLATE,
        }
    )
    (meta_dir / "info.json").write_text(json.dumps(merged_info, indent=2) + "\n")
    (meta_dir / "modality.json").write_text(json.dumps(groot_modality_json(), indent=2) + "\n")
    _write_jsonl(meta_dir / "tasks.jsonl", tasks)
    _write_jsonl(meta_dir / "episodes.jsonl", episodes)
    _write_jsonl(meta_dir / "episodes_stats.jsonl", episodes_stats)
    (meta_dir / "stats.json").write_text(
        json.dumps(_merge_stats([r["stats"] for r in episodes_stats]), indent=2) + "\n"
    )


def validate_dataset(dataset_dir: Path) -> tuple[list[str], list[str]]:
    """Validate a LeRobot v2.1 + GR00T N1.7 dataset directory.

    Returns (errors, warnings). Empty errors means ready for GR00T N1.7 fine-tuning.
    """
    dataset_dir = Path(dataset_dir)
    meta_dir = dataset_dir / "meta"
    errors: list[str] = []
    warnings: list[str] = []

    for fname in ("info.json", "modality.json", "episodes.jsonl", "tasks.jsonl"):
        if not (meta_dir / fname).exists():
            errors.append(f"Missing required metadata file: meta/{fname}")
    if errors:
        return errors, warnings

    info = json.loads((meta_dir / "info.json").read_text())
    modality = json.loads((meta_dir / "modality.json").read_text())
    episodes = _read_jsonl(meta_dir / "episodes.jsonl")
    tasks = _read_jsonl(meta_dir / "tasks.jsonl")
    task_ids = {int(t["task_index"]) for t in tasks}

    features = info.get("features", {})
    for group in ("state", "action"):
        feat_key = "observation.state" if group == "state" else "action"
        dim = int(features[feat_key]["shape"][0]) if feat_key in features else 0
        for subkey, spec in modality.get(group, {}).items():
            s, e = int(spec["start"]), int(spec["end"])
            if s < 0 or e > dim or s >= e:
                errors.append(f"modality.json {group}.{subkey} slice [{s}:{e}] invalid for {feat_key} dim {dim}")

    for vname, spec in modality.get("video", {}).items():
        orig = spec.get("original_key")
        if orig not in features:
            errors.append(f"modality.json video.{vname} original_key {orig!r} missing from meta/info.json features")

    if len(episodes) != int(info.get("total_episodes", -1)):
        errors.append(f"episodes.jsonl count ({len(episodes)}) != info.json total_episodes ({info.get('total_episodes')})")

    expected_global_idx = 0
    chunks_size = int(info.get("chunks_size", CHUNKS_SIZE))
    for ep_pos, ep in enumerate(episodes):
        ep_idx = int(ep["episode_index"])
        if ep_idx != ep_pos:
            errors.append(f"Non-contiguous episode_index at row {ep_pos}: got {ep_idx}")
        ep_len = int(ep["length"])
        ep_chunk = ep_idx // chunks_size

        pq_path = dataset_dir / DATA_PATH_TEMPLATE.format(episode_chunk=ep_chunk, episode_index=ep_idx)
        if not pq_path.exists():
            errors.append(f"Missing parquet file: {pq_path}")
            continue
        tbl = pq.read_table(pq_path)
        if tbl.num_rows != ep_len:
            errors.append(f"Episode {ep_idx}: parquet rows ({tbl.num_rows}) != episodes.jsonl length ({ep_len})")

        req_cols = {"observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"}
        missing_cols = req_cols - set(tbl.column_names)
        if missing_cols:
            errors.append(f"Episode {ep_idx}: missing parquet columns {sorted(missing_cols)}")
            continue

        states = np.asarray(tbl.column("observation.state").to_pylist(), dtype=np.float32)
        actions = np.asarray(tbl.column("action").to_pylist(), dtype=np.float32)
        if not (np.isfinite(states).all() and np.isfinite(actions).all()):
            errors.append(f"Episode {ep_idx}: NaN or Inf in observation.state/action")
        if states.shape != (ep_len, 7) or actions.shape != (ep_len, 7):
            errors.append(f"Episode {ep_idx}: expected (N, 7) state/action, got {states.shape} / {actions.shape}")
        else:
            if float(states[:, 6].min()) < -0.05 or float(states[:, 6].max()) > 1.05:
                warnings.append(f"Episode {ep_idx}: gripper state outside [0, 1] ({states[:, 6].min():.3f}..{states[:, 6].max():.3f})")
            deg = np.degrees(states[:, :6])
            for j in range(6):
                if deg[:, j].min() < UR3_JOINT_MIN_DEG[j] or deg[:, j].max() > UR3_JOINT_MAX_DEG[j]:
                    warnings.append(
                        f"Episode {ep_idx}: j{j + 1} ({JOINT_NAMES[j]}) reaches [{deg[:, j].min():.1f}, {deg[:, j].max():.1f}] deg "
                        f"(gateway limits [{UR3_JOINT_MIN_DEG[j]}, {UR3_JOINT_MAX_DEG[j]}])"
                    )

        idx_col = tbl.column("index").to_numpy()
        if len(idx_col) != ep_len or int(idx_col[0]) != expected_global_idx or int(idx_col[-1]) != expected_global_idx + ep_len - 1:
            errors.append(f"Episode {ep_idx}: global index column not contiguous starting at {expected_global_idx}")
        expected_global_idx += ep_len

        t_col = set(int(x) for x in tbl.column("task_index").to_numpy())
        if not t_col.issubset(task_ids):
            errors.append(f"Episode {ep_idx}: unknown task_index values {sorted(t_col - task_ids)}")

        for vname, spec in modality.get("video", {}).items():
            vkey = spec["original_key"]
            vid_path = dataset_dir / VIDEO_PATH_TEMPLATE.format(
                episode_chunk=ep_chunk, video_key=vkey, episode_index=ep_idx
            )
            if not vid_path.exists():
                errors.append(f"Episode {ep_idx}: missing video {vid_path}")
                continue
            try:
                frames = decode_mp4_frames(vid_path)
            except Exception as exc:
                errors.append(f"Episode {ep_idx}: failed to decode {vid_path}: {exc}")
                continue
            if len(frames) != ep_len:
                errors.append(f"Episode {ep_idx}: video {vkey} has {len(frames)} frames, expected {ep_len}")
            exp_shape = features[vkey]["shape"]
            if frames and list(frames[0].shape) != exp_shape:
                errors.append(f"Episode {ep_idx}: video {vkey} frame shape {list(frames[0].shape)} != info.json {exp_shape}")

    if expected_global_idx != int(info.get("total_frames", -1)):
        errors.append(f"Summed episode frames ({expected_global_idx}) != info.json total_frames ({info.get('total_frames')})")

    return errors, warnings


def _parse_size(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected WxH, e.g. 640x480")
    return (int(parts[0]), int(parts[1]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export, merge, and validate LeRobot v2.1 + GR00T N1.7 datasets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_real = sub.add_parser("convert-real", help="Convert downloaded cell_api episodes (MCAP) to LeRobot v2.1")
    p_real.add_argument("episodes", nargs="+", type=Path, help="Episode directories containing episode.json & bag/")
    p_real.add_argument("--out", required=True, type=Path, help="Output LeRobot dataset directory")
    p_real.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p_real.add_argument("--image-size", type=_parse_size, default=None, help="Optional resize WxH (e.g. 640x480)")
    p_real.add_argument("--only-success", action="store_true", help="Skip episodes whose outcome != 'success'")
    p_real.add_argument("--task", default=None, help="Override task prompt for all converted episodes")

    p_npz = sub.add_parser("convert-npz", help="Convert sim / Cosmos rollout folders (steps.npz + videos) to LeRobot v2.1")
    p_npz.add_argument("episodes", nargs="+", type=Path, help="Rollout directories containing steps.npz & camera frames/mp4s")
    p_npz.add_argument("--out", required=True, type=Path, help="Output LeRobot dataset directory")
    p_npz.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p_npz.add_argument("--image-size", type=_parse_size, default=None, help="Optional resize WxH (e.g. 640x480)")
    p_npz.add_argument("--task", default=None, help="Override task prompt for all converted episodes")

    p_merge = sub.add_parser("merge", help="Merge multiple LeRobot v2.1 datasets (e.g. sim + real)")
    p_merge.add_argument("inputs", nargs="+", type=Path, help="Input LeRobot dataset directories")
    p_merge.add_argument("--out", required=True, type=Path, help="Output merged LeRobot dataset directory")

    p_val = sub.add_parser("validate", help="Validate a LeRobot v2.1 + GR00T N1.7 dataset directory")
    p_val.add_argument("dataset", type=Path, help="Dataset directory to validate")

    args = parser.parse_args(argv)

    if args.cmd == "convert-real":
        written = 0
        with LeRobotV2Writer(args.out, fps=args.fps, image_size=args.image_size) as writer:
            for ep_dir in args.episodes:
                ep = read_real_episode(ep_dir, fps=args.fps, task_override=args.task)
                if args.only_success and ep["outcome"] != "success":
                    print(f"skip {ep_dir.name} (outcome={ep['outcome']!r})")
                    continue
                idx = writer.add_episode(ep["states"], ep["actions"], ep["task"], ep["videos"], ep["timestamps"])
                print(f"wrote episode {idx:06d} <- {ep_dir.name} ({len(ep['states'])} steps, task={ep['task']!r})")
                written += 1
        print(f"Done: {written} real episodes written to {args.out}")
        return 0

    if args.cmd == "convert-npz":
        written = 0
        with LeRobotV2Writer(args.out, fps=args.fps, image_size=args.image_size) as writer:
            for ep_dir in args.episodes:
                ep = read_npz_episode(ep_dir, task_override=args.task)
                idx = writer.add_episode(ep["states"], ep["actions"], ep["task"], ep["videos"], ep["timestamps"])
                print(f"wrote episode {idx:06d} <- {ep_dir.name} ({len(ep['states'])} steps, task={ep['task']!r})")
                written += 1
        print(f"Done: {written} sim/npz episodes written to {args.out}")
        return 0

    if args.cmd == "merge":
        merge_datasets(args.inputs, args.out)
        info = json.loads((args.out / "meta" / "info.json").read_text())
        print(
            f"Merged {len(args.inputs)} datasets -> {args.out} "
            f"({info['total_episodes']} episodes, {info['total_frames']} frames, {info['total_tasks']} tasks)"
        )
        return 0

    if args.cmd == "validate":
        errors, warnings = validate_dataset(args.dataset)
        for w in warnings:
            print(f"WARN: {w}")
        for e in errors:
            print(f"ERROR: {e}")
        if errors:
            print(f"FAILED: {len(errors)} error(s), {len(warnings)} warning(s)")
            return 1
        info = json.loads((args.dataset / "meta" / "info.json").read_text())
        print(
            f"OK: {args.dataset} ({info['total_episodes']} episodes, {info['total_frames']} frames, "
            f"{info['total_tasks']} tasks, {len(warnings)} warning(s))"
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
