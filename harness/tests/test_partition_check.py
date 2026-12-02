"""The dry run of MPS partition sizes: `check_partition_sizes` and the controller's use of it."""

import sys
from pathlib import Path

import pytest

from harness import controller
from harness.config import CellConfig
from harness.mps import Mps, check_partition_sizes
from harness.tests.test_tenancy import BASE, FakeMpsControl


def config_text(tmp_path: Path, cells: dict[str, str]) -> str:
    """BASE with mps_dir in tmp_path and one container cell per (id, extra settings)."""
    text = BASE.replace('"~/.lbi-mps"', f'"{tmp_path / "mps"}"')
    for cell_id, extra in cells.items():
        text += (
            f'[[cells]]\nid = "{cell_id}"\ncadence_s = 3\nframes = 5\nplacement = "container"\n'
            + extra
        )
    return text


@pytest.fixture
def fake_mps(monkeypatch):
    """A private daemon that only pretends to start; records every control command."""
    control = FakeMpsControl()
    log = {"started": 0, "commands": []}

    def start(self):
        log["started"] += 1

    def command(self, text):
        log["commands"].append(text)
        return control(text)

    monkeypatch.setattr(Mps, "_start_daemon", start)
    monkeypatch.setattr(Mps, "_control", command)
    monkeypatch.setattr("harness.mps.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("harness.mps.time.sleep", lambda s: None)
    return log


@pytest.fixture
def run_controller(monkeypatch, tmp_path):
    """Runs controller.main() on a config; returns the ids of the cells it ran.

    They are also left in `run.ran`, for a run that ends in SystemExit.
    """

    def run(cells: dict[str, str], *flags: str) -> list[str]:
        path = tmp_path / "c.toml"
        path.write_text(config_text(tmp_path, cells))
        ran = run.ran = []
        monkeypatch.setattr(controller, "run_cell", lambda c, cell, *a: ran.append(cell.id))
        monkeypatch.setattr(sys, "argv", ["controller", str(path), *flags])
        controller.main()
        return ran

    return run


PARTITIONED = 'sharing = "mps-partitioned"\nsms_per_tenant = {}\n'


def test_when_every_size_fits_the_cells_run(fake_mps, run_controller, capsys):
    cells = {"s4-6": PARTITIONED.format(6), "s4-20": PARTITIONED.format(20), "plain": ""}
    assert run_controller(cells) == ["s4-6", "s4-20", "plain"]
    out = capsys.readouterr().out  # the sizes each cell will get on this GPU
    assert "check: s4-6: partitions of [6] SMs on a 20-SM GPU" in out
    assert "check: s4-20: partitions of [20] SMs on a 20-SM GPU" in out
    assert fake_mps["started"] == 1  # one short-lived daemon for the whole check
    assert fake_mps["commands"] == ["lspart", "quit"]  # no partition was created


def test_a_config_error_stops_everything_and_is_named(fake_mps, run_controller, capsys):
    cells = {"good": PARTITIONED.format(6), "bad": PARTITIONED.format(7), "big": ""}
    cells["big"] = PARTITIONED.format(22)
    with pytest.raises(SystemExit, match="1 problem"):
        run_controller(cells)
    captured = capsys.readouterr()
    assert "cell bad: sms_per_tenant [7] is not a whole number of chunks" in captured.err
    assert "cell good" not in captured.err
    # Too big for this GPU is not a config error, but it is still reported.
    assert "big: will be skipped, does not fit this GPU: sms_per_tenant [22] needs 22 SMs" in (
        captured.out
    )
    assert fake_mps["commands"][-1] == "quit"


def test_a_cell_too_big_for_this_gpu_is_skipped_and_the_rest_run(fake_mps, run_controller, capsys):
    # 22 SMs fits no 20-SM GPU, but it may fit another boot: skip it, like a busy GPU.
    cells = {"s4-6": PARTITIONED.format(6), "s4-22": PARTITIONED.format(22), "plain": ""}
    with pytest.raises(SystemExit) as exit_info:
        run_controller(cells)
    assert exit_info.value.code == controller.EXIT_SKIPPED
    assert run_controller.ran == ["s4-6", "plain"]
    err = capsys.readouterr().err
    assert "1 cell(s) skipped:" in err
    assert "s4-22: does not fit this GPU: sms_per_tenant [22] needs 22 SMs, 20 are free" in err


def test_an_equal_split_with_too_many_tenants_is_skipped(fake_mps, monkeypatch, tmp_path):
    # 3 tenants on a GPU of 2 chunks: no chunk each, on this boot.
    monkeypatch.setattr(Mps, "_control", lambda self, text: FakeMpsControl(chunks=2)(text))
    cells = [CellConfig("q-n3", 3.0, 5, tenants=3, load="idle", sharing="mps-partitioned")]
    result = check_partition_sizes(cells, tmp_path)
    assert result.problems == [] and result.plans == {}
    assert result.does_not_fit == {"q-n3": "3 tenants do not fit in 2 chunks"}


def test_check_flag_exits_with_the_status_a_run_would(fake_mps, run_controller, capsys):
    with pytest.raises(SystemExit) as ok:
        run_controller({"a": PARTITIONED.format(6)}, "--check")
    assert ok.value.code == 0 and "1 of 1 cell(s) would run" in capsys.readouterr().out
    with pytest.raises(SystemExit) as too_big:
        run_controller({"a": PARTITIONED.format(6), "c": PARTITIONED.format(22)}, "--check")
    assert too_big.value.code == controller.EXIT_SKIPPED
    assert "1 of 2 cell(s) would run" in capsys.readouterr().out
    a_good_and_a_bad_cell = {"a": PARTITIONED.format(6), "b": PARTITIONED.format(7)}
    with pytest.raises(SystemExit) as bad:
        run_controller(a_good_and_a_bad_cell, "--check")
    assert bad.value.code not in (0, None, controller.EXIT_SKIPPED)  # a message: status 1
    # --cells applies: leaving out the bad cell passes.
    with pytest.raises(SystemExit) as selected:
        run_controller(a_good_and_a_bad_cell, "--cells", "a", "--check")
    assert selected.value.code == 0


def test_the_daemon_is_stopped_when_lspart_cannot_be_read(fake_mps, monkeypatch, tmp_path):
    def unreadable(self, text):
        fake_mps["commands"].append(text)
        return "MPS says something unexpected\n"

    monkeypatch.setattr(Mps, "_control", unreadable)
    cells = [CellConfig("a", 3.0, 5, sharing="mps-partitioned", sms_per_tenant=(6,))]
    result = check_partition_sizes(cells, tmp_path)
    assert result.problems and "could not read lspart" in result.problems[0]
    assert fake_mps["commands"] == ["lspart", "quit"]
    assert list(tmp_path.iterdir()) == []  # the temporary pipe directory is removed


def test_no_partitioned_cells_start_no_daemon(fake_mps, run_controller):
    cells = {"alone": "", "mps": 'sharing = "mps"\n'}
    assert run_controller(cells) == ["alone", "mps"]
    assert fake_mps["started"] == 0 and fake_mps["commands"] == []


def test_the_dummy_engine_skips_the_device_checks(fake_mps, run_controller, capsys):
    # The dummy engine (gate 1) does not touch MPS, even with a partitioned cell.
    with pytest.raises(SystemExit) as dummy:
        run_controller({"a": PARTITIONED.format(7)}, "--engine", "dummy", "--check")
    out = capsys.readouterr().out
    assert dummy.value.code == 0 and "skipped: dummy engine" in out
    assert "(device checks skipped)" in out and fake_mps["started"] == 0


def test_without_mps_control_a_real_engine_refuses_partitioned_cells(
    fake_mps, monkeypatch, run_controller, capsys
):
    # A Mac: no nvidia-cuda-mps-control on the PATH. The cells would fail at start.
    monkeypatch.setattr("harness.mps.shutil.which", lambda name: None)
    with pytest.raises(SystemExit) as mac:
        run_controller({"a": PARTITIONED.format(6), "b": PARTITIONED.format(4)}, "--check")
    assert mac.value.code not in (0, None)
    assert "cells a, b: mps-partitioned, but no nvidia-cuda-mps-control" in capsys.readouterr().err
    assert fake_mps["started"] == 0
    # Cells that need no MPS partitions still run without it.
    assert run_controller({"alone": ""}) == ["alone"]


def test_device_independent_checks_run_at_config_load(fake_mps, run_controller):
    with pytest.raises(ValueError, match="not a positive whole number"):
        run_controller({"a": PARTITIONED.format(0)}, "--check")


def test_the_check_shows_an_equal_split_shrinking_with_the_gpu(fake_mps, monkeypatch, tmp_path):
    # A 12-SM boot (6 chunks): 3 tenants get 4 SMs each, not the 6 of a 20-SM boot.
    monkeypatch.setattr(Mps, "_control", lambda self, text: FakeMpsControl(chunks=6)(text))
    cells = [CellConfig("q-n3", 3.0, 5, tenants=3, load="idle", sharing="mps-partitioned")]
    result = check_partition_sizes(cells, tmp_path)
    assert result.problems == [] and result.gpu_sms == 12
    assert result.plans == {"q-n3": (4, 4, 4)}
