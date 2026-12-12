#!/usr/bin/env python3
"""Collect labeled front/back images through a loopback-only camera UI."""

from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

ROOT = Path(__file__).resolve().parent.parent
ASSETS = Path(__file__).resolve().with_name("defect_capture_ui")
VIEW_CAMERAS = {"front": "cam2", "back": "cam1"}
MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = 24 * 1024 * 1024
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/capture.css": ("capture.css", "text/css; charset=utf-8"),
    "/capture.js": ("capture.js", "text/javascript; charset=utf-8"),
}
LABELS = {
    "geometry": ("rs_pro_878_7496", "wieland_wtn_4"),
    "color": ("blue", "black", "beige"),
    "condition": ("good", "defective", "uncertain"),
    "split": ("unassigned", "train", "validation", "test"),
}
DEFECTS = ("missing_clamp_screw", "cracked_side", "snapped_rail_foot", "other")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def require_jpeg(image: bytes) -> None:
    if not image.startswith(b"\xff\xd8\xff") or len(image) > MAX_FRAME_BYTES:
        raise ValueError("Expected a JPEG frame of at most 8 MiB.")


def label_text(labels: dict, key: str) -> str:
    text = labels.get(key)
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 80:
        raise ValueError(f"Enter a {key.replace('_', ' ')} between 1 and 80 characters.")
    return text.strip()


class PairCollector:
    def __init__(self, output: Path, demo: list[Path] | None):
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.save_lock = threading.Lock()
        self.camera_lock = threading.Lock()
        self.demo_frames = {view: path.read_bytes() for view, path in zip(VIEW_CAMERAS, demo or [])}
        for image in self.demo_frames.values():
            require_jpeg(image)
        self.cell = None
        if not demo:
            host, token = os.environ.get("CELL_HOST"), os.environ.get("CELL_TOKEN")
            if not host or not token:
                raise ValueError("Set CELL_HOST and CELL_TOKEN or launch with --demo FRONT_JPEG BACK_JPEG.")
            from cell_api import Cell

            self.cell = Cell(host, token, timeout_s=5.0)

    @property
    def source(self) -> str:
        return "demo" if self.demo_frames else "robot"

    def count(self) -> int:
        return sum(1 for p in self.output.glob("*/metadata.json") if not p.parent.name.startswith("."))

    def read_view(self, view: str) -> dict:
        camera = VIEW_CAMERAS[view]
        if self.cell is None:
            image = self.demo_frames[view]
        else:
            from cell_api import CellError

            try:
                image = self.cell.image(camera)
            except CellError as exc:
                raise RuntimeError(f"Could not read {camera}. Check the cell connection and try again.") from exc
        captured_at = utc_now()
        try:
            require_jpeg(image)
        except ValueError as exc:
            raise RuntimeError(f"{camera} did not return a usable JPEG.") from exc
        return {
            "camera": camera,
            "captured_at": captured_at,
            "jpeg": base64.b64encode(image).decode("ascii"),
        }

    def capture_pair(self) -> dict:
        # Each Cell.image call uses its own socket. Keep the two reads together
        # even if another browser tab is previewing.
        with self.camera_lock, ThreadPoolExecutor(max_workers=len(VIEW_CAMERAS)) as pool:
            return dict(zip(VIEW_CAMERAS, pool.map(self.read_view, VIEW_CAMERAS)))

    def save(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ValueError("Expected a pair with labels and both views.")
        pair_id = body.get("pair_id")
        try:
            parsed_id = UUID(pair_id) if isinstance(pair_id, str) else None
        except ValueError:
            parsed_id = None
        if parsed_id is None or parsed_id.version != 4 or str(parsed_id) != pair_id:
            raise ValueError("Invalid capture ID.")

        labels = body.get("labels")
        if not isinstance(labels, dict):
            raise ValueError("Pair labels are required.")
        metadata = {
            "schema_version": 1,
            "pair_id": pair_id,
            "source": self.source,
            "piece_id": label_text(labels, "piece_id"),
            "session": label_text(labels, "session"),
        }
        for field, choices in LABELS.items():
            value = labels.get(field)
            if value not in choices:
                raise ValueError(f"Choose a valid {field}.")
            metadata[field] = value
        defect = labels.get("defect_type")
        if metadata["condition"] == "defective" and defect not in DEFECTS:
            raise ValueError("Choose the defect type for a defective piece.")
        metadata["defect_type"] = defect if metadata["condition"] == "defective" else None

        views = body.get("views")
        if not isinstance(views, dict) or views.keys() != VIEW_CAMERAS.keys():
            raise ValueError("Capture both the front and the back before saving.")
        images, view_metadata = {}, {}
        for name, camera in VIEW_CAMERAS.items():
            view = views[name]
            if not isinstance(view, dict) or view.get("camera") != camera:
                raise ValueError(f"The {name} view requires {camera}. Capture both views again.")
            try:
                stamp = datetime.fromisoformat(view["captured_at"])
                if stamp.tzinfo is None:
                    raise ValueError
                encoded = view["jpeg"]
                if not isinstance(encoded, str):
                    raise ValueError
                image = base64.b64decode(encoded, validate=True)
                require_jpeg(image)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"The {name} capture is invalid. Retake the pair.") from exc
            images[name] = image
            view_metadata[name] = {
                "file": f"{name}.jpg",
                "camera": camera,
                "captured_at": stamp.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
            }
        if images["front"] == images["back"]:
            raise ValueError("The cameras returned identical frames. Check the feeds and retake the pair.")
        metadata["views"] = view_metadata

        destination = self.output / pair_id
        with self.save_lock:
            if destination.exists():
                stored = json.loads((destination / "metadata.json").read_text())
                stored.pop("saved_at")
                if stored != metadata or any(
                    (destination / f"{name}.jpg").read_bytes() != image for name, image in images.items()
                ):
                    raise FileExistsError("This pair ID was saved with different data. Capture a new pair.")
            else:
                metadata["saved_at"] = utc_now()
                with tempfile.TemporaryDirectory(prefix=".pair-", dir=self.output) as temp_dir:
                    stage = Path(temp_dir)
                    for name, image in images.items():
                        (stage / f"{name}.jpg").write_bytes(image)
                    (stage / "metadata.json").write_text(
                        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                    )
                    stage.rename(destination)
            return {"pair_id": pair_id, "path": str(destination), "count": self.count()}


class CollectorHandler(BaseHTTPRequestHandler):
    def respond(self, status: HTTPStatus, kind: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        try:
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser can cancel an in-flight preview.

    def json_response(self, status: HTTPStatus, payload: dict) -> None:
        self.respond(status, "application/json", json.dumps(payload).encode("utf-8"))

    def local_request(self) -> bool:
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in hosts and origin in (None, f"http://{host}"):
            return True
        self.json_response(HTTPStatus.FORBIDDEN, {"error": "Open this app at its local URL."})
        return False

    def do_GET(self) -> None:
        if not self.local_request():
            return
        url = urlsplit(self.path)
        collector = self.server.collector
        if url.path in STATIC:
            filename, kind = STATIC[url.path]
            self.respond(HTTPStatus.OK, kind, (ASSETS / filename).read_bytes())
        elif url.path == "/api/status":
            try:
                count = collector.count()
            except OSError:
                self.json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not read the capture folder."})
                return
            self.json_response(HTTPStatus.OK, {
                "source": collector.source, "output": str(collector.output), "count": count,
                "cameras": VIEW_CAMERAS,
            })
        elif url.path == "/api/frames":
            try:
                views = collector.capture_pair()
            except RuntimeError as exc:
                self.json_response(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return
            self.json_response(HTTPStatus.OK, {"views": views})
        else:
            self.json_response(HTTPStatus.NOT_FOUND, {"error": "Page not found."})

    def do_POST(self) -> None:
        if not self.local_request():
            return
        if self.path != "/api/pairs":
            self.json_response(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.json_response(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected a JSON capture."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_REQUEST_BYTES:
            self.json_response(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Pair payload is empty or too large."})
            return
        try:
            body = json.loads(self.rfile.read(length))
            saved = self.server.collector.save(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.json_response(HTTPStatus.BAD_REQUEST, {"error": "The capture payload could not be read."})
        except ValueError as exc:
            self.json_response(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except FileExistsError as exc:
            self.json_response(HTTPStatus.CONFLICT, {"error": str(exc)})
        except OSError:
            self.json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not save the pair. Check the output folder."})
        else:
            self.json_response(HTTPStatus.OK, saved)

    def log_message(self, format: str, *args) -> None:
        # The page polls while previewing, so avoid logging each frame.
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8095, help="Local HTTP port (default 8095)")
    parser.add_argument("--output", type=Path, help="Directory for image pairs and metadata")
    parser.add_argument("--demo", type=Path, nargs=2, metavar=("FRONT_JPEG", "BACK_JPEG"),
                        help="Preview or save a pair using two local JPEGs")
    args = parser.parse_args()

    output = args.output or ROOT / "captures" / ("defect-pairs-demo" if args.demo else "defect-pairs")
    try:
        collector = PairCollector(output, args.demo)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), CollectorHandler)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    server.collector = collector
    with server:
        print(f"Pair collector ({collector.source}) at http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Saving pairs to {collector.output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
