"""Offline tests for the Stage 3 defect & color inspection server and client.

Run with:
    uv run python tests/test_defect_inspector.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import defect_inspector_client as dic  # noqa: E402
import defect_inspector_server as dis  # noqa: E402


def _make_jpeg_bytes(color_bgr: tuple[int, int, int] = (200, 80, 20), width: int = 160, height: int = 120) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return bytes(buf)


def test_decide_routing():
    clean_blue = {"color": "blue", "is_defective": False, "confidence": 0.92}
    assert dis.decide_routing(clean_blue, ["blue", "black"]) == "kit"
    assert dis.decide_routing(clean_blue, None) == "kit"
    assert dis.decide_routing(clean_blue, []) == "kit"
    assert dis.decide_routing(clean_blue, ["black", "beige"]) == "return_to_source"

    defective_blue = {"color": "blue", "is_defective": True, "confidence": 0.95}
    assert dis.decide_routing(defective_blue, ["blue"]) == "reject"

    low_conf_blue = {"color": "blue", "is_defective": False, "confidence": 0.55}
    assert dis.decide_routing(low_conf_blue, ["blue"], min_confidence=0.70) == "reject"

    unknown_color = {"color": "unknown", "is_defective": False, "confidence": 0.99}
    assert dis.decide_routing(unknown_color, ["blue"]) == "reject"


def test_extract_json_verdict_formats():
    clean = '{"color": "BLUE", "is_defective": false, "confidence": 0.91, "defect_type": "none", "reason": "intact"}'
    v1 = dis.extract_json_verdict(clean)
    assert v1 == {
        "color": "blue",
        "is_defective": False,
        "confidence": 0.91,
        "defect_type": "none",
        "reason": "intact",
    }

    fenced = '```json\n{"color": "black", "is_defective": true, "confidence": 0.88, "defect_type": "cracked_side", "reason": "hairline crack"}\n```'
    v2 = dis.extract_json_verdict(fenced)
    assert v2["color"] == "black" and v2["is_defective"] is True and v2["defect_type"] == "cracked_side"

    with_think = '<think>checking clamp screw and rail foot</think>\n{"color": "beige", "is_defective": true, "confidence": 0.83, "defect_type": "missing_clamp_screw", "reason": "top screw missing"}'
    v3 = dis.extract_json_verdict(with_think)
    assert v3["color"] == "beige" and v3["defect_type"] == "missing_clamp_screw"


class _FakeLlamaServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, reply_verdict: dict):
        self.reply_verdict = reply_verdict
        self.captured_requests: list[dict] = []
        super().__init__(("127.0.0.1", 0), _FakeLlamaHandler)


class _FakeLlamaHandler(BaseHTTPRequestHandler):
    server: _FakeLlamaServer

    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req_body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.captured_requests.append(req_body)
        resp = {
            "id": "chatcmpl-test",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(self.server.reply_verdict),
                    },
                }
            ],
        }
        body = json.dumps(resp).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_end_to_end_http_inspect_with_references_and_downscale():
    verdict = {
        "color": "blue",
        "is_defective": False,
        "confidence": 0.94,
        "defect_type": "none",
        "reason": "clamp screws and rail foot intact",
    }
    fake_llama = _FakeLlamaServer(verdict)
    llama_port = fake_llama.server_address[1]
    t_llama = threading.Thread(target=fake_llama.serve_forever, daemon=True)
    t_llama.start()

    with tempfile.TemporaryDirectory() as tmp:
        ref_dir = Path(tmp) / "refs"
        ref_dir.mkdir()
        (ref_dir / "good_blue.jpg").write_bytes(_make_jpeg_bytes((220, 60, 20), 100, 80))
        (ref_dir / "good_black.jpg").write_bytes(_make_jpeg_bytes((30, 30, 30), 100, 80))

        # Test oversized image downscaling in client
        big_cam2_path = Path(tmp) / "cam2_0deg.jpg"
        big_cam2_path.write_bytes(_make_jpeg_bytes((190, 70, 30), width=1600, height=1200))
        cam1_bytes = _make_jpeg_bytes((210, 65, 25), width=320, height=240)

        inspector_srv = dis.start_server(
            llama_url=f"http://127.0.0.1:{llama_port}",
            host="127.0.0.1",
            port=0,
            model="qwen3.8-27b",
            ref_dir=ref_dir,
        )
        insp_port = inspector_srv.server_address[1]
        t_insp = threading.Thread(target=inspector_srv.serve_forever, daemon=True)
        t_insp.start()

        try:
            base_url = f"http://127.0.0.1:{insp_port}"
            health = dic.check_health(base_url)
            assert health["ok"] is True
            assert health["model"] == "qwen3.8-27b"
            assert sorted(health["references"]) == ["good_black.jpg", "good_blue.jpg"]

            res = dic.inspect_images(
                url=base_url,
                labeled_images=[("cam1_0deg", cam1_bytes), ("cam2_0deg", big_cam2_path)],
                needed_colors=["blue", "black"],
                expected_color="blue",
                max_dim=512,
            )
            assert res["color"] == "blue"
            assert res["is_defective"] is False
            assert res["decision"] == "kit"
            assert res["num_images"] == 2
            assert res["used_references"] == ["good_blue.jpg"]

            # Verify upstream llama-server request structure
            assert len(fake_llama.captured_requests) == 1
            sent = fake_llama.captured_requests[0]
            assert sent["response_format"]["type"] == "json_schema"
            assert sent["response_format"]["json_schema"]["strict"] is True
            assert sent["chat_template_kwargs"] == {"enable_thinking": False}

            user_content = sent["messages"][1]["content"]
            image_parts = [p for p in user_content if p.get("type") == "image_url"]
            # 1 reference (good_blue.jpg) + 2 inspected views = 3 images
            assert len(image_parts) == 3
            for p in image_parts:
                assert p["image_url"]["url"].startswith("data:image/jpeg;base64,")

            # Verify big_cam2_path was resized down to longest edge 512 before upload
            import base64

            cam2_b64 = image_parts[2]["image_url"]["url"].split(",", 1)[1]
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(cam2_b64), np.uint8), cv2.IMREAD_COLOR)
            assert decoded.shape[1] == 512 and decoded.shape[0] == 384

            # Also test routing when color is unneeded
            res_unneeded = dic.inspect_images(
                url=base_url,
                labeled_images={"cam1": cam1_bytes},
                needed_colors=["beige"],
                expected_color="blue",
            )
            assert res_unneeded["decision"] == "return_to_source"
        finally:
            inspector_srv.shutdown()
            inspector_srv.server_close()
            fake_llama.shutdown()
            fake_llama.server_close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
