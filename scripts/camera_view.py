#!/usr/bin/env python3
"""Live viewer for the UR3 cell's cameras (read-only: moves nothing).

Polls each camera in a background thread via ``cell.image_array(name)`` and displays them
side by side in a single window with optional 1:1 focus zoom, sharpness meter, and
over/under-exposure warnings.

Quick start:
    export CELL_TOKEN="<your-team-token>"   # or put CELL_TOKEN=... in .env
    uv run python scripts/camera_view.py
    uv run python scripts/camera_view.py --cameras cam2 --zoom
    uv run python scripts/camera_view.py --no-window

Controls:
    Click image   Move the yellow focus/zoom box onto the blocks
    z             Toggle 1:1 native-pixel zoom strip
    h             Toggle sharpness/exposure overlay
    s             Save full-resolution snapshot(s) to captures/
    r             Reset peak sharpness counter
    q / Esc       Quit
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from cell_api import Cell, CellError

REPO_ROOT = Path(__file__).resolve().parent.parent
CAPTURES_DIR = REPO_ROOT / "captures"
DEFAULT_HOST = "192.168.252.40"
DEFAULT_CAMERAS = ["cam1", "cam2"]
BOX_FRAC = 0.25  # fraction of native width & height used for sharpness & 1:1 zoom
GAP_PX = 8
FOOTER_H = 30
PLACEHOLDER_W = 480


def load_dotenv(path: Path) -> None:
    """Populate os.environ from a .env file without overriding already-set variables."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def roi_box(img: np.ndarray, center: tuple[float, float]) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) in native pixels around normalized (cx, cy), clamped inside the image."""
    h, w = img.shape[:2]
    bh = max(16, int(h * BOX_FRAC))
    bw = max(16, int(w * BOX_FRAC))
    y0 = int(np.clip(center[1] * h - bh / 2, 0, max(0, h - bh)))
    x0 = int(np.clip(center[0] * w - bw / 2, 0, max(0, w - bw)))
    return y0, min(h, y0 + bh), x0, min(w, x0 + bw)


def sharpness(img: np.ndarray, center: tuple[float, float] = (0.5, 0.5)) -> float:
    """Variance of the Laplacian inside the ROI box (higher = sharper for the same view)."""
    y0, y1, x0, x1 = roi_box(img, center)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def clipping(img: np.ndarray) -> tuple[float, float]:
    """Return (% near-white pixels >=250, % near-black pixels <=5)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float((gray >= 250).mean() * 100.0), float((gray <= 5).mean() * 100.0)


class Feed(threading.Thread):
    """Continuously fetches the latest frame from one camera in a background thread."""

    def __init__(self, cell: Cell, name: str):
        super().__init__(daemon=True)
        self.cell = cell
        self.name = name
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self.fps = 0.0
        self.error = ""
        self.stop_event = threading.Event()
        self.peak = 0.0
        self.center = (0.5, 0.5)
        self.last_score = 0.0
        self.last_clip = (0.0, 0.0)

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame

    def run(self) -> None:
        last = time.monotonic()
        while not self.stop_event.is_set():
            try:
                img = self.cell.image_array(self.name)
                if img is None:
                    raise CellError(f"{self.name}: failed to decode JPEG frame")
                if self.name == "cam1":
                    # The wrist camera is mounted upside down.
                    img = cv2.rotate(img, cv2.ROTATE_180)
                now = time.monotonic()
                dt = max(now - last, 1e-3)
                last = now
                with self._lock:
                    self._frame = img
                    self.error = ""
                    self.fps = (0.75 * self.fps + 0.25 / dt) if self.fps > 0 else (1.0 / dt)
            except CellError as e:
                with self._lock:
                    self.error = str(e)
                self.stop_event.wait(0.5)


def render_placeholder(feed: Feed, panel_h: int) -> np.ndarray:
    """Placeholder tile shown while connecting or if a camera errors before its first frame."""
    panel = np.full((panel_h, PLACEHOLDER_W, 3), 28, dtype=np.uint8)
    cv2.putText(panel, f"{feed.name}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    msg = feed.error if feed.error else "Waiting for first frame..."
    color = (80, 80, 255) if feed.error else (200, 200, 200)
    # Wrap long error messages cleanly onto multiple lines
    y = 76
    while msg and y < panel_h - 16:
        chunk, msg = msg[:44], msg[44:]
        cv2.putText(panel, chunk, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        y += 24
    return panel


def render_panel(feed: Feed, panel_h: int, show_zoom: bool, show_hud: bool) -> tuple[np.ndarray, int]:
    """Render one camera tile (main view + optional 1:1 zoom strip). Returns (image, main_height)."""
    img = feed.get_frame()
    if img is None:
        return render_placeholder(feed, panel_h), panel_h

    h, w = img.shape[:2]
    panel_w = max(240, int(round(w * panel_h / h)))
    main = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    score = sharpness(img, feed.center)
    feed.last_score = score
    feed.peak = max(feed.peak, score)
    white, black = clipping(img)
    feed.last_clip = (white, black)

    y0, y1, x0, x1 = roi_box(img, feed.center)
    if show_hud or show_zoom:
        sx, sy = panel_w / w, panel_h / h
        cv2.rectangle(main, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (0, 255, 255), 2)

    if show_hud:
        sharp_color = (80, 255, 80) if feed.peak > 0 and score >= 0.9 * feed.peak else (0, 220, 255)
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (f"{feed.name}  {w}x{h}  {feed.fps:.1f} fps", (255, 255, 255)),
            (f"sharp {score:7.1f}  peak {feed.peak:7.1f}", sharp_color),
        ]
        if white > 2.0 or black > 2.0:
            lines.append((f"clip: {white:.0f}% white, {black:.0f}% black", (80, 80, 255)))
        if feed.error:
            lines.append((f"err: {feed.error[:42]}", (80, 80, 255)))
        strip_h = 10 + 22 * len(lines)
        overlay = main.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, strip_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, main, 0.35, 0, main)
        for i, (text, color) in enumerate(lines):
            cv2.putText(main, text, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    if not show_zoom:
        return main, panel_h

    crop = img[y0:y1, x0:x1]
    zoom_h = max(180, int(panel_h * 0.6))
    ch, cw = crop.shape[:2]
    scale = min(panel_w / max(cw, 1), zoom_h / max(ch, 1))
    zw, zh = max(1, int(cw * scale)), max(1, int(ch * scale))
    zoom_resized = cv2.resize(crop, (zw, zh), interpolation=cv2.INTER_NEAREST)
    zoom_box = np.full((zoom_h, panel_w, 3), 20, dtype=np.uint8)
    ox, oy = (panel_w - zw) // 2, (zoom_h - zh) // 2
    zoom_box[oy : oy + zh, ox : ox + zw] = zoom_resized
    cv2.putText(zoom_box, "1:1 focus zoom (click above to move)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([main, zoom_box]), panel_h


def build_canvas(
    feeds: list[Feed],
    panel_h: int,
    show_zoom: bool,
    show_hud: bool,
    toast: str,
) -> tuple[np.ndarray, list[tuple[int, int, int, Feed]]]:
    """Compose all camera panels side by side with a bottom hotkey bar.

    Returns (canvas_bgr, hitboxes) where each hitbox is (x_start, x_end, main_h, feed).
    """
    rendered = [render_panel(f, panel_h, show_zoom, show_hud) for f in feeds]
    max_h = max(p.shape[0] for p, _ in rendered)
    total_w = sum(p.shape[1] for p, _ in rendered) + GAP_PX * (len(rendered) - 1)
    canvas = np.full((max_h + FOOTER_H, total_w, 3), 18, dtype=np.uint8)

    hitboxes: list[tuple[int, int, int, Feed]] = []
    x = 0
    for feed, (panel, main_h) in zip(feeds, rendered):
        ph, pw = panel.shape[:2]
        canvas[:ph, x : x + pw] = panel
        hitboxes.append((x, x + pw, main_h, feed))
        x += pw + GAP_PX

    footer = (
        toast
        if toast
        else "[Click] move focus box   [z] zoom   [h] HUD   [s] save snapshot   [r] reset peak   [q] quit"
    )
    footer_color = (80, 255, 140) if toast else (200, 200, 200)
    cv2.putText(canvas, footer, (10, max_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, footer_color, 1, cv2.LINE_AA)
    return canvas, hitboxes


def save_snapshots(feeds: list[Feed]) -> list[Path]:
    """Save current full-resolution frames to captures/ and return written paths."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    saved: list[Path] = []
    for feed in feeds:
        frame = feed.get_frame()
        if frame is not None:
            out_path = CAPTURES_DIR / f"{feed.name}-{stamp}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved.append(out_path)
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Live read-only camera viewer for the UR3 cell.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--host", default=os.environ.get("CELL_HOST", DEFAULT_HOST), help="Cell gateway IP/hostname")
    ap.add_argument("--token", help="Team token (or set CELL_TOKEN / .env)")
    ap.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS, help="Camera names to view")
    ap.add_argument("--height", type=int, default=420, help="Display height (px) per camera panel")
    ap.add_argument("--zoom", action="store_true", help="Start with 1:1 focus zoom panel enabled")
    ap.add_argument("--no-hud", action="store_true", help="Start with sharpness/exposure overlay hidden")
    ap.add_argument("--no-window", action="store_true", help="Headless mode: print live camera stats to terminal")
    ap.add_argument("--seconds", type=float, default=0.0, help="With --no-window: stop after N seconds (0 = Ctrl-C)")
    args = ap.parse_args(argv)
    if args.token is None:
        args.token = os.environ.get("CELL_TOKEN")
    return args


def main(argv: list[str] | None = None) -> int:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    if not args.token:
        print(
            "Missing CELL_TOKEN.\n"
            "Set it once before running:\n"
            '  export CELL_TOKEN="<your-team-token>"\n'
            "  uv run python scripts/camera_view.py\n"
            "Or copy .env.example to .env and fill in CELL_TOKEN (never commit .env!).",
            file=sys.stderr,
        )
        return 2

    cell = Cell(args.host, args.token, timeout_s=10.0)
    feeds = [Feed(cell, name) for name in args.cameras]
    print(f"Connecting to {args.host} ({', '.join(args.cameras)})... (read-only: arm will not move)")
    for feed in feeds:
        feed.start()

    began = time.monotonic()
    if args.no_window:
        try:
            while True:
                parts: list[str] = []
                for feed in feeds:
                    frame = feed.get_frame()
                    if frame is not None:
                        s = sharpness(frame, feed.center)
                        feed.peak = max(feed.peak, s)
                        w_pct, b_pct = clipping(frame)
                        h, w = frame.shape[:2]
                        parts.append(
                            f"{feed.name} ({w}x{h} {feed.fps:.1f} fps): "
                            f"sharp {s:.1f} (peak {feed.peak:.1f}) clip W:{w_pct:.0f}%/B:{b_pct:.0f}%"
                        )
                    elif feed.error:
                        parts.append(f"{feed.name}: ERROR ({feed.error})")
                    else:
                        parts.append(f"{feed.name}: waiting...")
                print(" | ".join(parts), flush=True)
                if args.seconds > 0 and (time.monotonic() - began) >= args.seconds:
                    break
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            for feed in feeds:
                feed.stop_event.set()
        return 0

    win_name = f"UR3 Cell Cameras ({args.host})"
    show_zoom = args.zoom
    show_hud = not args.no_hud
    hitboxes: list[tuple[int, int, int, Feed]] = []
    toast_text = ""
    toast_until = 0.0

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for x0, x1, main_h, feed in hitboxes:
            if x0 <= x < x1 and 0 <= y < main_h:
                feed.center = ((x - x0) / max(1, x1 - x0), y / max(1, main_h))
                feed.peak = 0.0
                break

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, on_mouse)
    print("Controls: [Click] move focus box | [z] zoom | [h] HUD | [s] save | [r] reset peak | [q/Esc] quit")

    try:
        while True:
            toast = toast_text if time.monotonic() < toast_until else ""
            canvas, hitboxes = build_canvas(feeds, args.height, show_zoom, show_hud, toast)
            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), 27):
                break
            try:
                visible = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE)
            except cv2.error as exc:
                # Qt can destroy its receiver before the visibility check on close.
                if "NULL guiReceiver" not in str(exc):
                    raise
                break
            if visible < 1:
                break
            if key == ord("z"):
                show_zoom = not show_zoom
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("r"):
                for feed in feeds:
                    feed.peak = 0.0
                toast_text = "Peak sharpness reset"
                toast_until = time.monotonic() + 1.5
            elif key == ord("s"):
                saved = save_snapshots(feeds)
                if saved:
                    names = ", ".join(p.name for p in saved)
                    toast_text = f"Saved to captures/: {names}"
                    toast_until = time.monotonic() + 2.5
                    print(f"Saved snapshots to {CAPTURES_DIR}: {names}")
    except KeyboardInterrupt:
        pass
    finally:
        for feed in feeds:
            feed.stop_event.set()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
