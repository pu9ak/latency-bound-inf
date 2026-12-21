"""The dry run of MPS partition sizes: `check_partition_sizes` and the controller's use of it."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import config as config_module
from harness import controller, tenancy
from harness.config import CellConfig
from harness.engines import llama_server
from harness.mps import DoesNotFit, Mps, check_partition_sizes
from harness.serving import Selection
from harness.tests.test_preflight import (  # noqa: F401 - fixtures
    events,
    manifest_of,
    no_nvidia_smi,
    run_main,
    write_config,
)
from harness.tests.test_tenancy import BASE, LLAMA_SERVER, FakeMpsControl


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

    def command(self, text, check=True):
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

        def run_cell(
            config,
            cell,
            engine,
            stop_at,
            model_hash,
            does_not_fit=None,
            functional=False,
            observed_contention=False,
        ):
            if does_not_fit is not None:  # as the real run_cell does, after its manifest
                raise DoesNotFit(does_not_fit["why"])
            ran.append(cell.id)

        monkeypatch.setattr(controller, "run_cell", run_cell)
        monkeypatch.setattr(sys, "argv", ["controller", str(path), *flags])
        controller.main()
        return ran

    return run


DUMMY = Selection(engine="dummy", client="dummy", protocol="in-process-sleep")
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
    cells = {"good": PARTITIONED.format(6), "bad": PARTITIONED.format(7)}
    cells["big"] = PARTITIONED.format(22)
    with pytest.raises(SystemExit) as stopped:
        run_controller(cells)
    assert stopped.value.code == "check: 1 problem(s); no cell was run"  # a message: status 1
    assert run_controller.ran == []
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
    monkeypatch.setattr(Mps, "_control", lambda self, text, check=True: FakeMpsControl(2)(text))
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
    assert bad.value.code == "check: 1 problem(s); no cell was run"  # a message: status 1
    # --cells applies: leaving out the bad cell passes.
    with pytest.raises(SystemExit) as selected:
        run_controller(a_good_and_a_bad_cell, "--cells", "a", "--check")
    assert selected.value.code == 0


def test_the_daemon_is_stopped_when_lspart_cannot_be_read(fake_mps, monkeypatch, tmp_path):
    def unreadable(self, text, check=True):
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
    assert mac.value.code == "check: 1 problem(s); no cell was run"  # a message: status 1
    assert "cells a, b: mps-partitioned, but no nvidia-cuda-mps-control" in capsys.readouterr().err
    assert fake_mps["started"] == 0
    # Cells that need no MPS partitions still run without it.
    assert run_controller({"alone": ""}) == ["alone"]


def test_device_independent_checks_run_at_config_load(fake_mps, run_controller):
    with pytest.raises(ValueError, match="not a positive whole number"):
        run_controller({"a": PARTITIONED.format(0)}, "--check")


def test_the_check_shows_an_equal_split_shrinking_with_the_gpu(fake_mps, monkeypatch, tmp_path):
    # A 12-SM boot (6 chunks): 3 tenants get 4 SMs each, not the 6 of a 20-SM boot.
    monkeypatch.setattr(Mps, "_control", lambda self, text, check=True: FakeMpsControl(6)(text))
    cells = [CellConfig("q-n3", 3.0, 5, tenants=3, load="idle", sharing="mps-partitioned")]
    result = check_partition_sizes(cells, tmp_path)
    assert result.problems == [] and result.gpu_sms == 12
    assert result.plans == {"q-n3": (4, 4, 4)}


def test_the_check_keeps_the_gpu_it_read_for_a_skipped_cell(fake_mps, tmp_path):
    cells = [CellConfig("big", 3.0, 5, sharing="mps-partitioned", sms_per_tenant=(22,))]
    result = check_partition_sizes(cells, tmp_path)
    assert (result.gpu_sms, result.sms_per_chunk) == (20, 2)
    assert "GPU-a7" in result.lspart  # the raw text, for the skipped cell's manifest


NOT_FIT = {"why": "needs 20 SMs, 12 are free", "gpu_sms": 12, "sms_per_chunk": 2, "lspart": "raw"}


def test_a_cell_that_does_not_fit_writes_a_skipped_manifest(tmp_path, events):  # noqa: F811
    config = config_module.load(write_config(tmp_path))
    with pytest.raises(DoesNotFit):
        controller.run_cell(config, config.cell("c"), DUMMY, None, None, NOT_FIT)
    manifest = manifest_of(tmp_path, "c")
    assert manifest["skipped"] == "does_not_fit" and "aborted" not in manifest
    assert manifest["does_not_fit"] == NOT_FIT  # the GPU as the check saw it
    assert manifest["frames_emitted"] == 0 and manifest["device"] is not None
    assert events == []  # no preflight, no tenant


@pytest.mark.usefixtures("no_nvidia_smi")  # the dummy engine then runs unmeasured
def test_a_cell_that_turns_out_not_to_fit_at_its_start_is_skipped_too(
    tmp_path, monkeypatch, capsys
):
    # The check and the cell's own daemon disagree (or the check was skipped): skip, exit 3.
    class TooFewSms:  # stands in for harness.tenancy.Tenants on a 12-SM boot
        def __init__(self, config, cell, cell_dir):
            self.cell = cell
            self.mps = SimpleNamespace(gpu_sms=12, sms_per_chunk=2, lspart="raw lspart")

        def __enter__(self):
            if self.cell.id == "first":
                raise DoesNotFit("needs 20 SMs, 12 are free")
            return self

        def __exit__(self, *exc):
            pass

        def describe(self):
            return {}

        def tenant0_env(self):
            return {}

    monkeypatch.setattr(controller, "Tenants", TooFewSms)
    with pytest.raises(SystemExit) as exit_info:
        run_main(tmp_path, monkeypatch, "--engine", "dummy", cells=("first", "second"))
    assert exit_info.value.code == controller.EXIT_SKIPPED
    assert "first: does not fit this GPU: needs 20 SMs" in capsys.readouterr().err
    first = manifest_of(tmp_path, "first")
    assert first["skipped"] == "does_not_fit" and "aborted" not in first
    assert first["does_not_fit"]["gpu_sms"] == 12 and first["does_not_fit"]["lspart"]
    assert manifest_of(tmp_path, "second")["frames_served"] == 3


def test_a_skipped_manifest_says_what_the_cell_asked_for(tmp_path):
    # The real Tenants, never entered: describe() gives the cell's sharing and sizes.
    from harness.tests.test_preflight import CELL, CONFIG

    path = tmp_path / "c.toml"
    path.write_text(
        CONFIG.format(runs=tmp_path / "runs", wait=0)
        + f'[tenancy]\nmps_dir = "{tmp_path / "mps"}"\n'
        + CELL.format(id="big")
        + 'sharing = "mps-partitioned"\nsms_per_tenant = 20\n'
    )
    config = config_module.load(path)
    with pytest.raises(DoesNotFit):
        controller.run_cell(config, config.cell("big"), DUMMY, None, None, NOT_FIT)
    tenancy = manifest_of(tmp_path, "big")["tenancy"]
    assert tenancy["sharing"] == "mps-partitioned" and tenancy["sms_requested"] == [20]
    assert tenancy["tenants"] == 1 and tenancy["sms_verified"] is None  # nothing was made


def test_check_builds_each_cells_server_settings_and_stops_on_a_failure(
    fake_mps, monkeypatch, tmp_path, capsys
):
    # Issue #35: --check passed a config whose server settings could not be built,
    # and the run stopped at its first server start. Now --check builds them, starts nothing.
    text = BASE.replace('[tenancy]\nmps_dir = "~/.lbi-mps"\n', "") + LLAMA_SERVER
    text += '[[cells]]\nid = "alone"\ncadence_s = 3\nframes = 5\nplacement = "container"\n'
    path = tmp_path / "c.toml"
    path.write_text(text)
    monkeypatch.setattr(sys, "argv", ["controller", str(path), "--check"])
    started = []
    monkeypatch.setattr(llama_server.LlamaServer, "__enter__", started.append)
    with pytest.raises(SystemExit) as ok:
        controller.main()
    assert ok.value.code == 0 and "1 of 1 cell(s) would run" in capsys.readouterr().out

    def as_before_the_fix(config, port, container_name, env):  # read a missing [tenancy]
        return config.tenancy.mps_dir

    monkeypatch.setattr(tenancy, "server_config", as_before_the_fix)
    with pytest.raises(SystemExit) as bad:
        controller.main()
    assert bad.value.code == "check: 1 problem(s); no cell was run"  # a message: status 1
    err = capsys.readouterr().err
    assert "cell alone: tenant 0: no server settings: AttributeError(" in err
    assert started == []  # no server was started
