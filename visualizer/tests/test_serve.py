import http.client
import json
import socket
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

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


def test_viewer_serves_the_saved_partition_bundle_and_preserves_it_when_saving_notes(tmp_path):
    fixture = (
        Path(__file__).resolve().parents[2]
        / "results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm"
    )
    original = (fixture / "bundle.json").read_bytes()
    saved = tmp_path / fixture.name
    saved.mkdir()
    (saved / "bundle.json").write_bytes(original)

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, profiles=tmp_path)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        bundle_url = f"{base}/api/bundles/{fixture.name}"
        try:
            with urlopen(base, timeout=5) as page:
                assert page.headers.get_content_type() == "text/html"
                assert b"app.js" in page.read()
            with urlopen(f"{base}/api/bundles", timeout=5) as library:
                [entry] = json.load(library)
            assert entry["id"] == fixture.name
            assert entry["frames"] == 5
            assert entry["sms_assigned"]["sms"] == 6
            assert entry["sms_assigned"]["source"] == "MPS partition, read back by lspart"
            assert entry["meta"]["tenancy"]["sms_verified"] == [6]

            note = "Six SMs verified in this capture."
            save_note = Request(f"{bundle_url}/notes", data=note.encode(), method="PUT")
            with urlopen(save_note, timeout=5) as response:
                assert json.load(response) == {"saved": True}
            with urlopen(f"{base}/api/bundles", timeout=5) as library:
                assert json.load(library)[0]["notes"] == note
            with urlopen(bundle_url, timeout=5) as bundle:
                assert bundle.read() == original
        finally:
            server.shutdown()
            thread.join()


def test_compare_route_and_static_export_give_the_same_answer(tmp_path):
    from visualizer.export import export

    fixture = (
        Path(__file__).resolve().parents[2]
        / "results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm"
    )
    profiles = tmp_path / "profiles"
    for name in ("a", "b"):
        (profiles / name).mkdir(parents=True)
        (profiles / name / "bundle.json").write_bytes((fixture / "bundle.json").read_bytes())

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, profiles=profiles)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(f"{base}/api/compare?a=a&b=b&deadline_ms=6000", timeout=5) as response:
                served = json.load(response)
            try:
                urlopen(f"{base}/api/compare?a=a&b=nope", timeout=5)
                raise AssertionError("an unknown bundle must be a 404")
            except HTTPError as error:
                assert error.code == 404
        finally:
            server.shutdown()
            thread.join()
    assert served["a"]["deadline"] == {"ms": 6000.0, "origin": "request send"}
    assert served["a"]["misses"] == 3  # frames 1-4: 8492, 7514, 5739, 6068 ms; only 5739 is in time

    page = export([profiles / "a", profiles / "b"], tmp_path / "report")
    html = page.read_text()
    assert html.index('src="data.js"') < html.index('src="app.js"')
    data = json.loads(
        (tmp_path / "report/data.js").read_text().removeprefix("window.FRAMEGLASS_DATA = ")[:-2]
    )
    assert set(data["compares"]) == {"a|b", "b|a"}
    assert data["compares"]["a|b"]["frame"] == json.loads(json.dumps(served["frame"]))
    sources = json.loads((tmp_path / "report/sources.json").read_text())
    assert len(sources["a"]["bundle.json"]) == 64  # sha256 of the bundle the report shows
