#!/usr/bin/env python3
"""Client & CLI for the Stage 3 defect & color inspection service running on pf-pc27.

Use as a Python library from the robot orchestrator, or directly from the CLI against
local image files or live read-only frames from the UR3 cell (`--live`).

Examples (with SSH tunnel `ssh -N -L 8090:127.0.0.1:8090 pf` active):
    uv run python scripts/defect_inspector_client.py --health
    uv run python scripts/defect_inspector_client.py --images /Users/jojo/.t3/projects/forgis/cell/cam1.jpg
    uv run --env-file .env python scripts/defect_inspector_client.py --live --cameras cam1 cam2 --needed blue black
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence


def _downscale_image_bytes(raw: bytes, max_dim: int | None) -> tuple[bytes, str]:
    """Optionally downscale large images (e.g. 2840x2840 cam2) to bound vision token latency."""
    mime = "image/png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
    if not max_dim or max_dim <= 0:
        return raw, mime

    try:
        import cv2
        import numpy as np
    except ImportError:
        return raw, mime

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return raw, mime

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return raw, mime

    scale = float(max_dim) / float(longest)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return raw, mime
    return bytes(encoded), "image/jpeg"


def _encode_image_source(source: Path | str | bytes | bytearray, max_dim: int | None) -> tuple[str, str]:
    """Accept a file Path, path string, raw bytes, or base64 string; return (image_b64, mime)."""
    if isinstance(source, Path):
        raw = source.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    elif isinstance(source, str):
        p = Path(source)
        if p.exists() and p.is_file():
            raw = p.read_bytes()
        elif source.startswith("data:") and "," in source:
            header, b64_part = source.split(",", 1)
            raw = base64.b64decode(b64_part)
        elif p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
            raise FileNotFoundError(f"Image file not found: {source}")
        else:
            raw = base64.b64decode(source)
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    processed, mime = _downscale_image_bytes(raw, max_dim)
    return base64.b64encode(processed).decode("ascii"), mime


def check_health(url: str = "http://127.0.0.1:8090", timeout_s: float = 5.0) -> dict[str, Any]:
    """Query GET /health on the defect inspector service."""
    req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return json.loads(body)
        except ValueError:
            raise RuntimeError(f"Health check failed HTTP {exc.code}: {body}") from exc


def inspect_images(
    url: str,
    labeled_images: Mapping[str, Path | str | bytes] | Sequence[tuple[str, Path | str | bytes] | Path | str | bytes],
    needed_colors: Sequence[str] | None = None,
    expected_color: str | None = None,
    min_confidence: float = 0.70,
    use_references: bool = True,
    max_dim: int | None = 1024,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Send one or more labeled views to POST /inspect and return the structured verdict."""
    if isinstance(labeled_images, Mapping):
        pairs = list(labeled_images.items())
    else:
        pairs = []
        for idx, item in enumerate(labeled_images):
            if isinstance(item, tuple) and len(item) == 2:
                pairs.append((str(item[0]), item[1]))
            else:
                label = item.name if isinstance(item, Path) else f"view_{idx}"
                pairs.append((label, item))

    if not pairs:
        raise ValueError("At least one image must be provided")

    encoded_images = []
    for label, src in pairs:
        b64, mime = _encode_image_source(src, max_dim=max_dim)
        encoded_images.append({"label": label, "image_b64": b64, "mime": mime})

    payload: dict[str, Any] = {
        "images": encoded_images,
        "min_confidence": float(min_confidence),
        "use_references": bool(use_references),
    }
    if needed_colors is not None:
        payload["needed_colors"] = list(needed_colors)
    if expected_color is not None:
        payload["expected_color"] = expected_color

    req = urllib.request.Request(
        f"{url.rstrip('/')}/inspect",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Inspector error HTTP {exc.code}: {body}") from exc


def _capture_live_frames(cameras: Sequence[str]) -> list[tuple[str, bytes]]:
    """Read-only camera capture from the UR3 cell via cell_api (moves nothing)."""
    host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
    if not host or not token:
        raise RuntimeError("Set CELL_HOST and CELL_TOKEN (e.g. `uv run --env-file .env ...`) for --live")
    from cell_api import Cell

    cell = Cell(host, token, timeout_s=10.0)
    return [(cam, cell.image(cam)) for cam in cameras]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Client for the Stage 3 defect & color inspection service.")
    parser.add_argument("--url", default="http://127.0.0.1:8090", help="Defect inspector service URL")
    parser.add_argument("--health", action="store_true", help="Only query GET /health and exit")
    parser.add_argument("--images", nargs="+", type=Path, default=None, help="Image paths to inspect")
    parser.add_argument("--live", action="store_true", help="Grab read-only snapshots from cell_api cameras")
    parser.add_argument("--cameras", nargs="+", default=["cam1", "cam2"], help="Camera names for --live")
    parser.add_argument("--needed", nargs="*", default=None, help="Colors still needed in kit (e.g. blue black beige)")
    parser.add_argument("--expected", default=None, help="Expected target color hint")
    parser.add_argument("--min-confidence", type=float, default=0.70, help="Confidence threshold below which to reject")
    parser.add_argument("--max-dim", type=int, default=1024, help="Downscale longest edge to N px (0 disables)")
    parser.add_argument("--no-references", action="store_true", help="Do not attach known-good reference images")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP request timeout (s)")
    args = parser.parse_args(argv)

    if args.health:
        res = check_health(args.url, timeout_s=args.timeout)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    labeled: list[tuple[str, Any]] = []
    if args.live:
        labeled.extend(_capture_live_frames(args.cameras))
    if args.images:
        for p in args.images:
            labeled.append((p.stem, p))
    if not labeled:
        parser.error("Provide --health, --images <paths>, or --live")

    res = inspect_images(
        url=args.url,
        labeled_images=labeled,
        needed_colors=args.needed,
        expected_color=args.expected,
        min_confidence=args.min_confidence,
        use_references=not args.no_references,
        max_dim=args.max_dim,
        timeout_s=args.timeout,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
