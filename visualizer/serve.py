"""Serve the viewer and the saved bundles on this machine.

    uv run python -m visualizer.serve [--profiles DIR] [--port 8765]
    then open http://127.0.0.1:8765

Routes:
    GET  /                          the viewer (visualizer/viewer/)
    GET  /api/bundles               every bundle under --profiles: meta, frame summary, notes
    GET  /api/bundles/<id>          that bundle's bundle.json
    GET  /api/compare?a=<id>&b=<id>[&deadline_ms=D]   visualizer.compare of two bundles (B - A)
    PUT  /api/bundles/<id>/notes    replace that bundle's notes.md (plain text)

Listens on 127.0.0.1 only. Notes live next to the raw files, so a bundle and
what we concluded from it stay together.
"""

import argparse
import json
import re
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from visualizer import compare
from visualizer.capture import PROFILES_DIR

VIEWER_DIR = Path(__file__).parent / "viewer"
# Letters, digits, "_", "-", "."; no leading dot, so "." and ".." are not bundle ids.
BUNDLE_ID = re.compile(r"^(?!\.)[\w.-]+$")
WHOLE_NUMBER = re.compile(r"[0-9]+")
MAX_NOTES_BYTES = 200_000

# bundle.json holds every kernel, so the library listing must not re-read it on each request.
# An entry is valid while the file's size and modification time are the ones it was read with.
_summaries: dict[Path, tuple[tuple[int, int], dict]] = {}
_summaries_lock = threading.Lock()


def _bundle_summary(bundle_dir: Path) -> dict:
    """The library entry for one bundle, without its notes (those are read on every request)."""
    stat = (bundle_dir / "bundle.json").stat()
    key = (stat.st_mtime_ns, stat.st_size)  # taken before the read: a rewrite in between re-reads
    with _summaries_lock:
        cached = _summaries.get(bundle_dir)
    if cached is not None and cached[0] == key:
        return cached[1]

    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    frames = bundle["frames"][1:] or bundle["frames"]  # the first traced frame can be warmer

    def median(name: str) -> float | None:
        values = sorted(f[name] for f in frames if f.get(name) is not None)
        return values[len(values) // 2] if values else None

    summary = {
        "id": bundle_dir.name,
        "meta": bundle["meta"],
        "gpu": bundle["gpu"]["name"],
        "sms_assigned": bundle.get("sms_assigned"),
        "frames": len(bundle["frames"]),
        "client_latency_ms": median("client_latency_ms"),
        "gpu_span_ms": median("gpu_span_ms"),
        "idle_ms": median("idle_ms"),
        "has_ncu": bool(bundle.get("ncu")),
        "has_gpu_metrics": bool(bundle.get("gpu_metrics")),
        "warnings": bundle.get("warnings", []),
    }
    with _summaries_lock:
        _summaries[bundle_dir] = (key, summary)
    return summary


def summarize(bundle_dir: Path) -> dict:
    """What the library list shows for one bundle, without sending the whole bundle."""
    notes = bundle_dir / "notes.md"
    return _bundle_summary(bundle_dir) | {"notes": notes.read_text() if notes.exists() else ""}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, profiles: Path, **kwargs):
        self.profiles = profiles
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def _json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bundle_dir(self, bundle_id: str) -> Path | None:
        if not BUNDLE_ID.match(bundle_id):
            return None
        path = self.profiles / bundle_id
        return path if (path / "bundle.json").exists() else None

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/api/compare":
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            dirs = [self._bundle_dir(query.get(side, "")) for side in ("a", "b")]
            if None in dirs:
                return self._json({"error": "no such bundle"}, 404)
            try:
                deadline = float(query["deadline_ms"]) if query.get("deadline_ms") else None
            except ValueError:
                return self._json({"error": "deadline_ms must be a number"}, 400)
            return self._json(compare.compare(*map(compare.load, dirs), deadline))
        if self.path == "/api/bundles":
            dirs = sorted(self.profiles.glob("*/bundle.json"), reverse=True)
            return self._json([summarize(p.parent) for p in dirs])
        if self.path.startswith("/api/bundles/"):
            bundle_dir = self._bundle_dir(self.path.removeprefix("/api/bundles/"))
            if bundle_dir is None:
                return self._json({"error": "no such bundle"}, 404)
            body = (bundle_dir / "bundle.json").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return None
        return super().do_GET()

    def do_PUT(self) -> None:
        match = re.fullmatch(r"/api/bundles/([\w.-]+)/notes", self.path)
        bundle_dir = self._bundle_dir(match.group(1)) if match else None
        if bundle_dir is None:
            return self._json({"error": "no such bundle"}, 404)
        # Every refusal below answers before reading the body. The connection closes after
        # each reply (HTTP/1.0), so an unread body cannot be mistaken for the next request.
        raw = self.headers.get("Content-Length")
        if raw is None:
            return self._json({"error": "Content-Length required"}, 411)
        if not WHOLE_NUMBER.fullmatch(raw):
            return self._json({"error": "Content-Length must be a whole number of bytes"}, 400)
        length = int(raw)
        if length > MAX_NOTES_BYTES:
            return self._json({"error": "notes too long"}, 413)
        body = self.rfile.read(length)
        if len(body) != length:
            return self._json({"error": "body is shorter than Content-Length"}, 400)
        (bundle_dir / "notes.md").write_bytes(body)
        return self._json({"saved": True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profiles", type=Path, default=PROFILES_DIR)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, profiles=args.profiles))
    print(f"viewer: http://127.0.0.1:{args.port}  (bundles from {args.profiles})")
    server.serve_forever()


if __name__ == "__main__":
    main()
