import json

import pytest

from harness import results
from harness.collect import collect
from harness.device import DeviceSample, read_device_samples
from harness.records import RequestRecord, read_records, write_records

STATIC = {"engine": "llama.cpp@abc1234", "model": "m", "quant": "q", "power_mode": "120W"}


def make_cell(cell_dir, n_background_lines=2):
    """A raw cell directory as the controller writes it, with awkward values on purpose."""
    cell_dir.mkdir()
    records = [
        RequestRecord(
            req_id=0,
            t_arrival=100.000000001,
            t_send=100.1,
            t_first_token=101.23456789012345,
            t_last_token=101.23456789012345,
            deadline=106.0,
            n_prompt_tokens=301,
            n_output_tokens=1,
            output_text='keep, "maybe"\nno',  # commas, quotes and a newline survive CSV
            engine_prompt_ms=1392.28,
            engine_decode_ms=0.001,
            co_tenants=[{"pid": 7, "name": "/bin/x", "used_mib": "100"}],
            tile_id="00007",
            t_scheduled=99.9999,
            timing="scheduled",
            t_usable=101.235,
            t_process_sample=99.8,
            control_tick=25,
            t_engine_submit=100.1,
            t_engine_start=100.2,
            t_engine_ready=101.23,
            **STATIC,
        ),
        RequestRecord.overwritten(1, t_arrival=106.0, deadline=112.0, tile_id="00008", **STATIC),
        RequestRecord(
            req_id=2,
            t_arrival=112.0,
            t_send=112.0,
            t_first_token=None,
            t_last_token=113.0,
            deadline=118.0,
            n_prompt_tokens=None,
            n_output_tokens=None,
            output_text="",
            engine_prompt_ms=None,
            engine_decode_ms=None,
            engine_stages_ms={"inference": 12.5},
            n_actions=50,
            **STATIC,
        ),
    ]
    write_records(cell_dir / "records.jsonl", records)
    (cell_dir / "power.csv").write_text(
        "t,gpu_w,board_w,gpu_mhz\n100.0,2.5,22.0,315\n100.01,nan,nan,\n"
    )
    (cell_dir / "gpu_util.csv").write_text("t,gpu_util_pct\n100.0,0\n100.1,[N/A]\n")
    lines = [
        {
            "i": i,
            "t_due": None if i else 99.0,
            "t_send": 99.0 + i,
            "t_done": 99.5 + i,
            "engine_prompt_ms": 400.0,
            "error": None,
        }
        for i in range(n_background_lines)
    ]
    (cell_dir / "background-1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    manifest = {
        "cell_id": "n2-bursty",
        "cadence_s": 6.0,
        "tenancy": {"tenants": 2, "load": "bursty", "sharing": "timeslice"},
    }
    (cell_dir / "manifest.json").write_text(json.dumps(manifest))
    return records


def test_collect_then_load_gives_back_exactly_what_was_recorded(tmp_path):
    cell_dir = tmp_path / "n2-bursty-20261119-120000"
    original = make_cell(cell_dir)
    out = tmp_path / "results" / "2026-11-19-test"
    collect([cell_dir], out)

    loaded = results.load(out)
    name = cell_dir.name
    assert loaded.records(name) == read_records(cell_dir / "records.jsonl") == original
    samples = loaded.power(name)
    assert samples[0] == DeviceSample(t=100.0, gpu_w=2.5, board_w=22.0, gpu_mhz=315.0)
    assert len(samples) == len(read_device_samples(cell_dir)) == 2
    assert loaded.gpu_util(name) == [(100.0, 0.0)]  # unreadable samples are skipped on load
    (neighbour,) = loaded.neighbour_requests(name).values()
    assert [r["t_send"] for r in neighbour] == [99.0, 100.0]
    assert neighbour[0]["t_scheduled"] == 99.0 and neighbour[1]["t_scheduled"] is None
    cell = loaded.cell(name)
    assert (cell["tenants"], cell["load"], cell["cadence_s"]) == (2, "bursty", 6.0)
    assert loaded.manifest(name)["cell_id"] == "n2-bursty"


def test_records_file_stores_no_derived_values(tmp_path):
    cell_dir = tmp_path / "cell"
    make_cell(cell_dir)
    first = json.loads((cell_dir / "records.jsonl").read_text().splitlines()[0])
    assert not {"latency_s", "missed", "feeder_late_s"} & set(first)


def test_collect_refuses_unknown_background_fields(tmp_path):
    cell_dir = tmp_path / "cell"
    make_cell(cell_dir)
    with (cell_dir / "background-1.jsonl").open("a") as f:
        f.write(json.dumps({"i": 9, "t_send": 1.0, "t_done": 2.0, "new_field": 1}) + "\n")
    with pytest.raises(ValueError, match="new_field"):
        collect([cell_dir], tmp_path / "out")


def test_collect_checks_every_input_before_writing(tmp_path):
    cell_dir = tmp_path / "cell"
    make_cell(cell_dir)
    stray = tmp_path / "run.log"
    stray.write_text("")
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="run.log"):
        collect([cell_dir, stray], out)
    assert not out.exists()


def test_a_skipped_cell_is_kept_as_evidence_not_counted_as_empty(tmp_path):
    measured = tmp_path / "n2-bursty-20261119-120000"
    make_cell(measured)
    (measured / "preflight.csv").write_text("attempt,t,gpu_util_pct\n1,99.0,2\n")
    skipped = tmp_path / "alone-20261119-130000"
    skipped.mkdir()
    manifest = {"cell_id": "alone", "cadence_s": 6.0, "skipped": "gpu_busy", "frames_emitted": 0}
    (skipped / "manifest.json").write_text(json.dumps(manifest))
    (skipped / "records.jsonl").write_text("")
    (skipped / "power.csv").write_text("t,gpu_w,board_w,gpu_mhz\n")
    (skipped / "preflight.csv").write_text("attempt,t,gpu_util_pct\n1,5.0,97\n2,25.0,[N/A]\n")
    out = tmp_path / "out"

    assert collect([measured, skipped], out) == {skipped: "gpu_busy"}
    loaded = results.load(out)
    # No row in cells.csv: a skipped cell is not a cell with no frames.
    assert [c["cell"] for c in loaded.cells] == [measured.name]
    assert skipped.name not in loaded.requests
    # Its manifest and preflight samples are the record of why it did not run.
    assert loaded.skipped() == {skipped.name: "gpu_busy"}
    assert loaded.manifest(skipped.name)["skipped"] == "gpu_busy"
    assert loaded.preflight_rows[skipped.name] == [
        {"cell": skipped.name, "attempt": "1", "t": "5.0", "gpu_util_pct": "97"},
        {"cell": skipped.name, "attempt": "2", "t": "25.0", "gpu_util_pct": "[N/A]"},
    ]
    assert len(loaded.preflight_rows[measured.name]) == 1


def test_a_functional_cell_is_left_out_entirely(tmp_path):
    measured = tmp_path / "n2-bursty-20261119-120000"
    make_cell(measured)
    functional = tmp_path / "functional-20261219-090000"
    make_cell(functional)
    manifest = json.loads((functional / "manifest.json").read_text())
    manifest["performance_eligible"] = False
    (functional / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"

    assert collect([measured, functional], out) == {
        functional: "functional check, not a performance cell"
    }
    loaded = results.load(out)
    assert [c["cell"] for c in loaded.cells] == [measured.name]
    assert functional.name not in loaded.requests
    assert not (
        out / results.MANIFESTS / f"{functional.name}.json"
    ).exists()  # not even the manifest


def test_manifests_without_the_field_are_performance_cells(tmp_path):
    cell_dir = tmp_path / "old-20261119-120000"
    make_cell(cell_dir)
    assert "performance_eligible" not in json.loads((cell_dir / "manifest.json").read_text())
    out = tmp_path / "out"
    assert collect([cell_dir], out) == {}
    assert [c["cell"] for c in results.load(out).cells] == [cell_dir.name]


def test_collect_refuses_a_folder_with_nothing_performance_eligible(tmp_path):
    cell_dir = tmp_path / "functional-20261219-090000"
    make_cell(cell_dir)
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    manifest["performance_eligible"] = False
    (cell_dir / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="nothing performance-eligible"):
        collect([cell_dir], out)
    assert not out.exists()  # checked before anything in out is touched


def test_the_memory_clock_column_is_collected(tmp_path):
    cell_dir = tmp_path / "alone-20261203-120000"
    make_cell(cell_dir)
    (cell_dir / "power.csv").write_text(
        "t,gpu_w,board_w,gpu_mhz,memory_mhz\n100.0,2.5,22.0,1575.0,3200.0\n100.01,2.5,22.0,1575.0,\n"
    )
    out = tmp_path / "out"
    collect([cell_dir], out)

    first, second = results.load(out).power(cell_dir.name)
    assert (first.gpu_mhz, first.memory_mhz) == (1575.0, 3200.0)
    assert second.memory_mhz is None


def test_cells_csv_parses_deadline_s_as_a_number(tmp_path):
    cell_dir = tmp_path / "deadline-cell"
    make_cell(cell_dir)
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    manifest["deadline_s"] = 1.5
    (cell_dir / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"
    collect([cell_dir], out)

    cell = results.load(out).cell(cell_dir.name)
    assert cell["deadline_s"] == 1.5 and isinstance(cell["deadline_s"], float)


@pytest.mark.parametrize("scope", ["observed-contention", "screened", None])
def test_collection_preserves_measurement_scope_without_inventing_old_provenance(tmp_path, scope):
    cell_dir = tmp_path / "scope-cell"
    make_cell(cell_dir)
    path = cell_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    if scope is not None:
        manifest["measurement_scope"] = scope
    path.write_text(json.dumps(manifest))
    out = tmp_path / "out"
    collect([cell_dir], out)
    assert results.load(out).cell(cell_dir.name)["measurement_scope"] == scope
