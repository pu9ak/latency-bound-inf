import json
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from visualizer.serve import Handler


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
