"""visualizer.telemetry: one series per measurement; no overlay without run identity and clock."""

import json

from visualizer import telemetry


def write_cell(d, cell_id="c1", wall="2026-12-19T06:00:00"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "power.csv").write_text("t,gpu_w,board_w,gpu_mhz,memory_mhz\n10.0,4.5,27,1386,4266\n"
                                 "10.01,4.6,27.1,1386,\n")  # fmt: skip
    (d / "gpu_util.csv").write_text("t,gpu_util_pct\n10.0,55\n")
    (d / "manifest.json").write_text(json.dumps({"cell_id": cell_id, "wall_start": wall}))
    return d


def test_importing_twice_keeps_one_series_per_measurement(tmp_path):
    bundle = tmp_path / "20261219-080000-cap"
    bundle.mkdir()
    cell = write_cell(tmp_path / "cell")
    telemetry.import_cell(bundle, cell)
    entries = telemetry.import_cell(bundle, cell)  # the same cell again
    assert len(entries) == 1
    out = telemetry.for_bundle(bundle, {}, [{"index": 0, "t0_ns": 0}], [10**12], base_ns=0)
    keys = list(out["overlaid"]) + list(out["separate"])
    assert len(keys) == len(set(keys)) == 5  # gpu_w, board_w, gpu_mhz, memory_mhz, gpu_util_pct


def test_another_run_or_clock_is_shown_separately_not_overlaid(tmp_path):
    bundle = tmp_path / "20261219-080000-cap"
    bundle.mkdir()
    telemetry.import_cell(bundle, write_cell(tmp_path / "cell"))  # a harness cell: another run
    out = telemetry.for_bundle(bundle, {}, [{"index": 0, "t0_ns": 0}], [10**12], base_ns=0)
    assert not out["overlaid"] and all("another run" in s["why"] for s in out["separate"].values())
    # the capture's own samples overlay only with the session start known and the same clock
    write_cell(bundle)
    own = {"device_samples": {"run_id": bundle.name, "producer": "harness.device",
                              "clock": "CLOCK_MONOTONIC"}}  # fmt: skip
    aligned = telemetry.for_bundle(bundle, own, [{"index": 0, "t0_ns": 0}], [20 * 10**9], base_ns=0)
    assert len(aligned["overlaid"]) == 5
    frame = aligned["overlaid"][f"{bundle.name}|harness.device|gpu_w"]["frames"]["0"]
    assert frame == [[10_000_000.0, 4.5], [10_010_000.0, 4.6]]  # us from the frame start
    no_start = telemetry.for_bundle(bundle, own, [{"index": 0, "t0_ns": 0}], [10**12], base_ns=None)
    assert not no_start["overlaid"]
    other_clock = {"device_samples": own["device_samples"] | {"clock": "CLOCK_REALTIME"}}
    assert not telemetry.for_bundle(bundle, other_clock, [{"index": 0, "t0_ns": 0}], [10**12],
                                    base_ns=0)["overlaid"]  # fmt: skip
