import http.client
import json
import socket
import threading
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from visualizer.serve import MAX_NOTES_BYTES, Handler

FRAME = {"gpu_span_ms": 500.0, "idle_ms": 1.0, "kernels": 10}
BUNDLE = {
    "meta": {"name": "alone"},
    "gpu": {"name": "Thor"},
    "warnings": [],
    "frames": [
        FRAME | {"index": 0, "client_latency_ms": 900.0},
        FRAME | {"index": 1, "client_latency_ms": 880.0},
    ],
}
BUNDLE_ID = "20261219-090000-alone"


@pytest.fixture
def profiles(tmp_path):
    folder = tmp_path / BUNDLE_ID
    folder.mkdir()
    (folder / "bundle.json").write_text(json.dumps(BUNDLE))
    return tmp_path


@pytest.fixture
def port(profiles):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, profiles=profiles))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, body: bytes | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data


def put_raw(port, path, headers: dict[str, str], body: bytes = b"", close_write: bool = False):
    """A PUT with exactly these headers: http.client would otherwise add Content-Length itself."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("PUT", path, skip_accept_encoding=True)
    for name, value in headers.items():
        conn.putheader(name, value)
    conn.endheaders()
    if body:
        conn.send(body)
    if close_write:  # the server reads a body that is shorter than it declared, up to end of file
        conn.sock.shutdown(socket.SHUT_WR)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, json.loads(data)


def listing(port):
    status, data = call(port, "GET", "/api/bundles")
    assert status == 200
    return json.loads(data)


def test_the_library_lists_each_bundle_with_its_summary_and_notes(port):
    [entry] = listing(port)
    assert entry["id"] == BUNDLE_ID
    assert entry["client_latency_ms"] == 880.0  # the median of the steady frames (not the first)
    assert entry["notes"] == ""


def test_saved_notes_show_on_the_next_listing(port, profiles):
    status, data = call(port, "PUT", f"/api/bundles/{BUNDLE_ID}/notes", body=b"found it")
    assert status == 200 and json.loads(data) == {"saved": True}
    assert (profiles / BUNDLE_ID / "notes.md").read_text() == "found it"
    assert listing(port)[0]["notes"] == "found it"


def test_a_bundle_rewritten_on_disk_is_summarised_again(port, profiles):
    assert listing(port)[0]["client_latency_ms"] == 880.0
    rewritten = BUNDLE | {"frames": [FRAME | {"index": 0, "client_latency_ms": 123.0}]}
    (profiles / BUNDLE_ID / "bundle.json").write_text(json.dumps(rewritten))
    assert listing(port)[0]["client_latency_ms"] == 123.0


@pytest.mark.parametrize(
    "headers, body, status, error",
    [
        ({}, b"x", 411, "Content-Length required"),
        ({"Content-Length": "abc"}, b"", 400, "whole number"),
        ({"Content-Length": "-5"}, b"", 400, "whole number"),
        ({"Content-Length": "\u00b2"}, b"", 400, "whole number"),  # superscript two: not ASCII
        ({"Content-Length": str(MAX_NOTES_BYTES + 1)}, b"", 413, "too long"),
        ({"Content-Length": "10"}, b"abc", 400, "shorter"),
    ],
)
def test_a_notes_save_with_a_bad_length_is_refused_and_writes_nothing(
    port, profiles, headers, body, status, error
):
    got, payload = put_raw(
        port, f"/api/bundles/{BUNDLE_ID}/notes", headers, body, close_write=bool(body)
    )
    assert got == status
    assert error in payload["error"]
    assert not (profiles / BUNDLE_ID / "notes.md").exists()


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/api/bundles/.."),
        ("GET", "/api/bundles/."),
        ("GET", "/api/bundles/does-not-exist"),
        ("PUT", "/api/bundles/../notes"),
        ("PUT", "/api/bundles/does-not-exist/notes"),
    ],
)
def test_names_that_are_not_bundles_are_not_found(port, profiles, method, path):
    (profiles / "bundle.json").write_text("{}")  # a file the traversal would reach if allowed
    status, _ = call(port, method, path, body=b"x" if method == "PUT" else None)
    assert status == 404
    assert not (profiles / "notes.md").exists()
