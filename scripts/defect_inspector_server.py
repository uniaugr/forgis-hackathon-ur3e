#!/usr/bin/env python3
"""Stage 3 defect & color inspection HTTP service backed by Qwen3.8-27B in llama-server.

Pure Python stdlib so it runs with zero extra packages on both pf-pc27 and local dev machines.
Wraps llama-server's OpenAI-compatible `/v1/chat/completions` API with structured JSON output,
optional known-good reference image comparison (for catching unseen defects), and deterministic
bin-routing logic (`kit`, `reject`, `return_to_source`).

Example on pf-pc27:
    python3 scripts/defect_inspector_server.py \
        --llama-url http://127.0.0.1:8081 \
        --host 127.0.0.1 --port 8090 \
        --ref-dir /scratch2/hshang/defect_inspector/refs
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

VALID_COLORS = ("blue", "black", "beige")
ALL_COLORS = VALID_COLORS + ("unknown",)
DEFECT_TYPES = ("none", "missing_clamp_screw", "cracked_side", "snapped_rail_foot", "other")
DEFAULT_MIN_CONFIDENCE = 0.70

INSPECTION_JSON_SCHEMA = {
    "name": "defect_inspection",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "color": {"type": "string", "enum": list(ALL_COLORS)},
            "is_defective": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "defect_type": {"type": "string", "enum": list(DEFECT_TYPES)},
            "reason": {"type": "string"},
        },
        "required": ["color", "is_defective", "confidence", "defect_type", "reason"],
    },
}

SYSTEM_PROMPT = """You are a precision industrial quality-control inspector for DIN-rail terminal blocks held by a UR3 robot gripper.

You will receive one or more camera views of a single terminal block (e.g., wrist camera and overhead camera views), and optionally known-good reference photos clearly labeled as references.

Your job:
1. Identify the color of the inspected terminal block as one of: "blue", "black", "beige", or "unknown" (ignore background bins, table, or robot gripper).
2. Carefully inspect ALL views of the held block for ANY physical defect:
   - "missing_clamp_screw": missing, backed-out, or absent metal screw/clamp hardware where one belongs.
   - "cracked_side": cracked, split, or fractured plastic housing wall.
   - "snapped_rail_foot": broken, snapped, or missing bottom DIN-rail mounting foot/clip.
   - "other": ANY unseen or unusual damage compared to normal DIN-rail blocks or the known-good reference (chipped plastic, bent/missing metal contact, broken tab, melted/deformed body, foreign damage).
   - "none": completely intact with no visible defect.
3. Safety bias: In this kitting task, sending one defective block to the kit bin fails the run, whereas rejecting an ambiguous block is safe. If you observe clear damage or an obvious missing part across the visible views, set is_defective=true. Do NOT flag a defect just because one side is occluded by the gripper fingers; judge based on visible evidence and lower confidence if views are blurry or heavily occluded.

Respond ONLY with a valid JSON object matching the required schema."""


def decide_routing(
    verdict: dict[str, Any],
    needed_colors: Sequence[str] | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> str:
    """Map a parsed inspection verdict to a deterministic bin action:
    - "reject": defective, low confidence, or unknown color
    - "kit": clean and matches needed_colors (or needed_colors omitted/empty)
    - "return_to_source": clean, known color, but not currently needed in kit
    """
    color = str(verdict.get("color", "unknown")).strip().lower()
    is_defective = bool(verdict.get("is_defective", True))
    try:
        confidence = float(verdict.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    if is_defective or confidence < float(min_confidence) or color not in VALID_COLORS:
        return "reject"

    if not needed_colors:
        return "kit"
    normalized = {str(c).strip().lower() for c in needed_colors if str(c).strip()}
    if not normalized or color in normalized:
        return "kit"
    return "return_to_source"


def extract_json_verdict(raw_text: str) -> dict[str, Any]:
    """Parse structured verdict JSON, tolerating `<think>...</think>` blocks and markdown fences."""
    text = raw_text.strip()
    # Strip complete or unclosed reasoning tags if the model emits any
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in text and "{" in text:
        text = text[text.find("{") :]

    # Strip ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1)
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from VLM, got {type(data).__name__}")

    color = str(data.get("color", "unknown")).strip().lower()
    if color not in ALL_COLORS:
        color = "unknown"

    raw_def = data.get("is_defective", True)
    if isinstance(raw_def, str):
        is_defective = raw_def.strip().lower() in ("true", "1", "yes")
    else:
        is_defective = bool(raw_def)

    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    defect_type = str(data.get("defect_type", "other" if is_defective else "none")).strip().lower()
    if defect_type not in DEFECT_TYPES:
        defect_type = "other" if is_defective else "none"
    if not is_defective and defect_type != "none":
        defect_type = "none"

    reason = str(data.get("reason", "")).strip() or "no reason provided"
    return {
        "color": color,
        "is_defective": is_defective,
        "confidence": confidence,
        "defect_type": defect_type,
        "reason": reason,
    }


def _mime_for_path(path: Path) -> str:
    return "image/png" if path.suffix.lower() == ".png" else "image/jpeg"


class ReferenceCatalog:
    """Loads known-good reference images from disk, refreshing automatically when files change."""

    def __init__(self, ref_dir: Path | None) -> None:
        self.ref_dir = ref_dir
        self._cache: dict[Path, tuple[int, int, str, str, str]] = {}

    def _refresh(self) -> list[tuple[str, str, str]]:
        if self.ref_dir is None or not self.ref_dir.is_dir():
            self._cache.clear()
            return []
        present = sorted(
            p for p in self.ref_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        present_set = set(present)
        for stale in list(self._cache):
            if stale not in present_set:
                del self._cache[stale]

        items: list[tuple[str, str, str]] = []
        for path in present:
            st = path.stat()
            cached = self._cache.get(path)
            if cached is None or cached[0] != st.st_mtime_ns or cached[1] != st.st_size:
                b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                mime = _mime_for_path(path)
                self._cache[path] = (st.st_mtime_ns, st.st_size, path.name, mime, b64)
            _, _, name, mime, b64 = self._cache[path]
            items.append((name, mime, b64))
        return items

    def list_names(self) -> list[str]:
        return [name for name, _, _ in self._refresh()]

    def select(self, expected_color: str | None = None, needed_colors: Sequence[str] | None = None) -> list[tuple[str, str, str]]:
        all_refs = self._refresh()
        if not all_refs:
            return []

        if expected_color:
            exp = expected_color.strip().lower()
            matched = [r for r in all_refs if exp in r[0].lower()]
            if matched:
                return matched

        if needed_colors:
            need = {str(c).strip().lower() for c in needed_colors if str(c).strip()}
            matched = [r for r in all_refs if any(c in r[0].lower() for c in need)]
            if matched:
                return matched

        return all_refs


def _build_chat_messages(
    images: Sequence[dict[str, str]],
    references: Sequence[tuple[str, str, str]],
    expected_color: str | None,
    needed_colors: Sequence[str] | None,
) -> list[dict[str, Any]]:
    user_parts: list[dict[str, Any]] = []
    intro = ["Inspect the terminal block held in the inspected view(s)."]
    if expected_color:
        intro.append(f"Expected target color hint (verify visually, do not trust blindly): {expected_color}.")
    if needed_colors:
        intro.append(f"Colors currently needed in kit: {', '.join(needed_colors)}.")
    if references:
        intro.append("First, here are known-good reference block image(s) for comparison (NOT the inspected block):")
    user_parts.append({"type": "text", "text": " ".join(intro)})

    for ref_name, mime, b64 in references:
        user_parts.append({"type": "text", "text": f"Known-good reference ({ref_name}):"})
        user_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    for idx, img in enumerate(images):
        label = img.get("label") or f"view_{idx}"
        mime = img.get("mime") or "image/jpeg"
        b64 = img["image_b64"]
        user_parts.append({"type": "text", "text": f"Inspected view '{label}':"})
        user_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]


def _extract_content_text(chat_response: dict[str, Any]) -> str:
    choices = chat_response.get("choices") or []
    if not choices:
        raise ValueError(f"llama-server returned no choices: {chat_response}")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


class DefectInspectorApp:
    """Core HTTP application logic shared with the request handler."""

    def __init__(
        self,
        llama_url: str,
        model: str,
        ref_dir: Path | None = None,
        enable_thinking: bool = False,
        timeout_s: float = 60.0,
    ) -> None:
        self.llama_url = llama_url.rstrip("/")
        self.model = model
        self.references = ReferenceCatalog(ref_dir)
        self.enable_thinking = enable_thinking
        self.timeout_s = timeout_s

    def check_llama_health(self) -> tuple[bool, Any]:
        req = urllib.request.Request(f"{self.llama_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(5.0, self.timeout_s)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = raw
                status_val = data.get("status") if isinstance(data, dict) else data
                ok = resp.status == 200 and status_val in ("ok", "no slot available", None, True)
                if isinstance(data, dict) and "error" in data:
                    ok = False
                return ok, data
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                return False, json.loads(body)
            except ValueError:
                return False, body or f"HTTP {exc.code}"
        except Exception as exc:
            return False, str(exc)

    def inspect(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_images = payload.get("images")
        if not isinstance(raw_images, list) or not raw_images:
            raise ValueError("'images' must be a non-empty list of {label, image_b64, mime}")

        images: list[dict[str, str]] = []
        for idx, item in enumerate(raw_images):
            if not isinstance(item, dict) or not item.get("image_b64"):
                raise ValueError(f"images[{idx}] must be an object with non-empty 'image_b64'")
            b64 = str(item["image_b64"]).strip()
            # Strip accidental data-URI prefix if caller passed one
            if b64.startswith("data:") and "," in b64:
                header, b64 = b64.split(",", 1)
                mime = header.split(";")[0].split(":", 1)[1] or "image/jpeg"
            else:
                mime = str(item.get("mime") or "image/jpeg").strip()
            images.append(
                {
                    "label": str(item.get("label") or f"view_{idx}"),
                    "image_b64": b64,
                    "mime": mime,
                }
            )

        needed_colors = payload.get("needed_colors")
        if needed_colors is not None:
            if not isinstance(needed_colors, list):
                raise ValueError("'needed_colors' must be a list of color strings")
            needed_colors = [str(c).strip().lower() for c in needed_colors if str(c).strip()]

        expected_color = payload.get("expected_color")
        if expected_color is not None:
            expected_color = str(expected_color).strip().lower() or None

        min_confidence = float(payload.get("min_confidence", DEFAULT_MIN_CONFIDENCE))
        use_references = bool(payload.get("use_references", True))
        refs = self.references.select(expected_color, needed_colors) if use_references else []

        messages = _build_chat_messages(images, refs, expected_color, needed_colors)
        llama_req = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": INSPECTION_JSON_SCHEMA,
            },
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }

        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.llama_url}/v1/chat/completions",
            data=json.dumps(llama_req).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                chat_resp = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server error HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"Failed calling llama-server at {self.llama_url}: {exc}") from exc

        verdict = extract_json_verdict(_extract_content_text(chat_resp))
        decision = decide_routing(verdict, needed_colors=needed_colors, min_confidence=min_confidence)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            **verdict,
            "decision": decision,
            "latency_ms": latency_ms,
            "num_images": len(images),
            "used_references": [name for name, _, _ in refs],
        }


class _InspectorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], app: DefectInspectorApp) -> None:
        self.app = app
        super().__init__(server_address, _InspectorHandler)


class _InspectorHandler(BaseHTTPRequestHandler):
    server: _InspectorHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[inspector] {self.address_string()} - {format % args}\n")

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] != "/health":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
            return
        ok, llama_status = self.server.app.check_llama_health()
        status = HTTPStatus.OK if ok else HTTPStatus.SERVICE_UNAVAILABLE
        self._send_json(
            status,
            {
                "ok": ok,
                "llama_status": llama_status,
                "model": self.server.app.model,
                "references": self.server.app.references.list_names(),
            },
        )

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/inspect":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return
        if length <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty request body"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return
        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return

        try:
            result = self.server.app.inspect(payload)
            self._send_json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})


def start_server(
    llama_url: str = "http://127.0.0.1:8081",
    host: str = "127.0.0.1",
    port: int = 8090,
    model: str = "qwen3.8-27b",
    ref_dir: Path | None = None,
    enable_thinking: bool = False,
    timeout_s: float = 60.0,
) -> _InspectorHTTPServer:
    """Create and bind the HTTP server (useful both for CLI and tests with port=0)."""
    app = DefectInspectorApp(
        llama_url=llama_url,
        model=model,
        ref_dir=ref_dir,
        enable_thinking=enable_thinking,
        timeout_s=timeout_s,
    )
    return _InspectorHTTPServer((host, port), app)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3 defect & color inspection HTTP server.")
    parser.add_argument("--llama-url", default="http://127.0.0.1:8081", help="Upstream llama-server base URL")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (keep 127.0.0.1, tunnel via SSH)")
    parser.add_argument("--port", type=int, default=8090, help="HTTP listen port")
    parser.add_argument("--model", default="qwen3.8-27b", help="Model alias passed to llama-server")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Optional folder of known-good reference images")
    parser.add_argument("--enable-thinking", action="store_true", help="Allow <think> reasoning tokens (slower)")
    parser.add_argument("--timeout", type=float, default=60.0, help="Timeout (s) for upstream llama-server calls")
    args = parser.parse_args(argv)

    srv = start_server(
        llama_url=args.llama_url,
        host=args.host,
        port=args.port,
        model=args.model,
        ref_dir=args.ref_dir,
        enable_thinking=args.enable_thinking,
        timeout_s=args.timeout,
    )
    actual_port = srv.server_address[1]
    print(
        f"defect_inspector_server listening on http://{args.host}:{actual_port} "
        f"(llama={args.llama_url}, model={args.model}, refs={args.ref_dir})"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down defect_inspector_server")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
