"""Dependency-free local web server for the KG multi-hop reasoning demo."""

from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

from kgrag.pipeline import MODE_LABELS, ReasoningPipeline


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_json(path: Path, fallback: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def build_state() -> Dict[str, Any]:
    graph = load_json(DATA_DIR / "kg.json", {})
    benchmark = load_json(DATA_DIR / "benchmark.json", {"items": []})
    model = load_json(RESULTS_DIR / "model.json", {})

    def closure() -> ReasoningPipeline:
        model_path = RESULTS_DIR / "model.json"
        return ReasoningPipeline.from_files(
            DATA_DIR / "kg.json",
            str(model_path) if model_path.exists() else None,
        )

    pipeline = closure()
    samples = []
    seen_patterns = set()
    for item in benchmark.get("items", []):
        if item.get("answerable") and item.get("pattern") not in seen_patterns:
            samples.append(item["query"])
            seen_patterns.add(item["pattern"])
        if len(samples) >= 8:
            break
    return {
        "pipeline": pipeline,
        "stats": pipeline.graph.stats(),
        "model": model,
        "samples": samples,
        "modes": [{"id": key, "label": value} for key, value in MODE_LABELS.items()],
        "benchmark": load_json(RESULTS_DIR / "metrics.json", {}),
        "meta": benchmark.get("meta", {}),
        "graph_payload": graph,
    }


class DemoHandler(BaseHTTPRequestHandler):
    state: Dict[str, Any] = {}
    server_version = "KGReasoningDemo/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("KG_QUIET") != "1":
            super().log_message(format, *args)

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/stats":
            self._send_json(
                {
                    "stats": self.state["stats"],
                    "samples": self.state["samples"],
                    "modes": self.state["modes"],
                    "model": {
                        "ga_weights": self.state["model"].get("ga_weights", []),
                        "calibration": self.state["model"].get("calibration", {}),
                        "ga_history": self.state["model"].get("ga_history", []),
                    },
                    "meta": self.state["meta"],
                }
            )
            return
        if parsed.path == "/api/benchmark":
            self._send_json({"benchmark": self.state["benchmark"], "meta": self.state["meta"]})
            return
        if parsed.path == "/api/graph":
            self._send_json(self.state["graph_payload"])
            return
        if parsed.path in ("/", "/index.html"):
            self._serve_file(WEB_DIR / "index.html")
            return
        requested = parsed.path.lstrip("/")
        candidate = (WEB_DIR / requested).resolve()
        if WEB_DIR.resolve() in candidate.parents and candidate.is_file():
            self._serve_file(candidate)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _serve_file(self, path: Path) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8" if mime and mime.startswith("text/") or path.suffix in (".js", ".css", ".html") else (mime or "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/search":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > 20_000:
            self._send_json({"error": "请求内容过大"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "请求不是合法 JSON"}, HTTPStatus.BAD_REQUEST)
            return
        query = str(payload.get("query", "")).strip()
        mode = str(payload.get("mode", "hybrid"))
        if not query:
            self._send_json({"error": "请输入问题"}, HTTPStatus.BAD_REQUEST)
            return
        if len(query) > 300:
            self._send_json({"error": "问题过长（上限 300 字符）"}, HTTPStatus.BAD_REQUEST)
            return
        if mode not in MODE_LABELS:
            self._send_json({"error": "未知的推理模式"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            result = self.state["pipeline"].answer(query, mode)
        except Exception as exc:  # pragma: no cover - defensive API boundary
            self._send_json({"error": f"推理失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"result": result})


def main() -> None:
    state = build_state()
    DemoHandler.state = state
    host = os.environ.get("KG_HOST", "127.0.0.1")
    port = int(os.environ.get("KG_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f"KG multi-hop reasoning demo: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

