from types import SimpleNamespace

import pytest

from harness import power


def machine():
    current = {"id": 1, "name": "120W"}
    calls = []

    def query():
        return dict(current, raw=f"NV Power Mode: {current['name']}\n{current['id']}\n")

    def apply(ident):
        calls.append(ident)
        current.update(id=ident, name={1: "120W", 2: "90W"}[ident])
        return {"returncode": 0}

    return current, calls, query, apply


@pytest.mark.parametrize("failure", [None, RuntimeError("model failed"), KeyboardInterrupt()])
def test_restore_after_success_failure_and_interrupt(failure):
    current, calls, query, apply = machine()
    record = {}
    try:
        with power.transition("90W", record, query=query, apply=apply, available={"90W": 2}):
            assert current["id"] == 2
            if failure is not None:
                raise failure
    except BaseException as caught:
        assert caught is failure
    assert current["id"] == 1 and calls == [2, 1]
    assert record["restored"] and record["during"]["name"] == "90W"


def test_partial_apply_failure_also_restores():
    current, calls, query, change = machine()
    record = {}

    def apply(ident):
        change(ident)
        if ident == 2:
            raise power.PowerModeError("partial application")
        return {"returncode": 0}

    with pytest.raises(power.PowerModeError, match="partial application"):
        with power.transition("90W", record, query=query, apply=apply, available={"90W": 2}):
            pytest.fail("must not start model after apply failure")
    assert calls == [2, 1] and current["id"] == 1 and record["restored"]


def test_restore_failure_does_not_hide_original_interrupt():
    current, calls, query, change = machine()
    record = {}

    def apply(ident):
        if ident == 1:
            raise power.PowerModeError("restore denied")
        return change(ident)

    with pytest.raises(KeyboardInterrupt) as caught:
        with power.transition("90W", record, query=query, apply=apply, available={"90W": 2}):
            raise KeyboardInterrupt("user stop")
    assert record["restore_error"] and not record["restored"]
    assert "restoration also failed" in caught.value.__notes__[0]


def test_apply_verification_rejects_wrong_active_mode():
    _, _, query, _ = machine()
    record = {}
    with pytest.raises(power.PowerModeError, match="active mode"):
        with power.transition("90W", record, query=query, apply=lambda _: {}, available={"90W": 2}):
            pytest.fail("unapplied mode must not count as success")
    assert record["restored"]


def test_no_root_change_when_requested_mode_already_active():
    _, calls, query, apply = machine()
    record = {}
    with power.transition("120W", record, query=query, apply=apply, available={"120W": 1}):
        pass
    assert calls == [] and record["restored"] and not record["attempted"]


def test_profile_ids_come_from_device_configuration(tmp_path):
    path = tmp_path / "nvpmodel.conf"
    path.write_text("< POWER_MODEL ID=7 NAME=120W >\n< POWER_MODEL ID=9 NAME=90W >\n")
    assert power.profiles(path) == {"120W": 7, "90W": 9}
    path.write_text("< POWER_MODEL ID=7 NAME=90W >\n< POWER_MODEL ID=9 NAME=90W >\n")
    with pytest.raises(power.PowerModeError, match="ambiguous"):
        power.profiles(path)


def test_read_state_requires_mode_id_and_name(monkeypatch):
    monkeypatch.setattr(
        power.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="NV Power Mode: 120W\n1\n", stderr=""),
    )
    assert power.read_state()["id"] == 1
    monkeypatch.setattr(
        power.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="unknown\n", stderr=""),
    )
    with pytest.raises(power.PowerModeError, match="unrecognized"):
        power.read_state()


def test_reboot_request_is_declined_and_recorded(monkeypatch):
    def execute(command, **kwargs):
        assert kwargs["input"] == "n\n" and command == ["sudo", "-n", "nvpmodel", "-m", "2"]
        return SimpleNamespace(returncode=0, stdout="Reboot required", stderr="")

    monkeypatch.setattr(power.subprocess, "run", execute)
    with pytest.raises(power.PowerModeError, match="requires a reboot"):
        power.set_mode(2)


@pytest.mark.parametrize("failure", [None, RuntimeError("model failed"), KeyboardInterrupt()])
def test_controller_persists_restoration_on_all_exit_paths(tmp_path, monkeypatch, failure):
    import json

    from harness import config, controller, serving

    current, calls, query, apply = machine()
    path = tmp_path / "power.toml"
    path.write_text(f'''[harness]
runs_dir = "{tmp_path / "runs"}"
monitors = []
warmup_frames = 0
start_delay_s = 0
[model]
name = "dummy"
quant = "none"
prompt = "unused"
max_tokens = 1
labels = ["keep"]
[tiles]
synthetic_count = 1
image_size = 8
[dummy]
low_s = 0.001
high_s = 0.001
[[cells]]
id = "power"
cadence_s = 0.01
frames = 1
power_mode = "90W"
''')
    loaded = config.load(path)
    monkeypatch.setattr(controller, "device_snapshot", lambda: {})
    monkeypatch.setattr(controller, "power_mode", lambda: current["name"])
    monkeypatch.setattr(
        controller,
        "power_transition",
        lambda target, record: power.transition(
            target, record, query=query, apply=apply, available={"90W": 2}
        ),
    )
    if failure is not None:

        async def fail(*args, **kwargs):
            raise failure

        monkeypatch.setattr(controller, "measure", fail)
    try:
        controller.run_cell(
            loaded,
            loaded.cell("power"),
            serving.select(loaded, "dummy"),
            None,
            None,
            functional=True,
        )
    except BaseException as caught:
        assert caught is failure
    (directory,) = (tmp_path / "runs").iterdir()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert calls == [2, 1] and current["id"] == 1
    assert manifest["power_mode_before"] == "120W"
    assert manifest["power_mode_during"] == "90W"
    assert manifest["power_mode_after"] == "120W"
    assert manifest["power_transition"]["restored"]
    assert manifest["complete"] is (failure is None)


def test_workload_energy_counts_failed_work_and_zero_answer_case():
    from harness.analysis import DeviceTrace, workload_energy
    from harness.device import DeviceSample
    from harness.tests.test_report import make_record

    trace = DeviceTrace([DeviceSample(t=t, gpu_w=5, board_w=20) for t in [0.0, 0.5, 1.0, 1.5, 2.0]])
    records = [make_record(0, 0.1, 0.2, 1), make_record(1, 0.8, 0, 1.8, error="failed")]
    value = workload_energy({"measurement_end_monotonic": 1.9}, records, trace)
    assert value["inputs_emitted"] == 2 and value["answers"] == 1
    assert value["rails"]["gpu"]["energy_j"] == pytest.approx(9.0)
    assert value["rails"]["board"]["energy_j"] == pytest.approx(36.0)
    assert value["rails"]["gpu"]["energy_per_answer_j"] == pytest.approx(9.0)
    records[0] = make_record(0, 0.1, 0, 1, error="failed")
    value = workload_energy({"measurement_end_monotonic": 1.9}, records, trace)
    assert value["answers"] == 0 and value["rails"]["gpu"]["energy_j"] == pytest.approx(9.0)
    assert value["rails"]["gpu"]["energy_per_answer_j"] is None


def test_workload_energy_integrates_irregular_samples_and_rejects_missing_coverage():
    from harness.analysis import DeviceTrace, workload_energy
    from harness.device import DeviceSample
    from harness.tests.test_report import make_record

    record = make_record(0, 0.25, 0.5, 2)
    trace = DeviceTrace([DeviceSample(t=t, gpu_w=t * 2, board_w=10) for t in [0.0, 0.1, 1.2, 2.0]])
    value = workload_energy({"measurement_end_monotonic": 1.75}, [record], trace)
    assert value["rails"]["gpu"]["energy_j"] == pytest.approx(3.0)
    assert value["rails"]["board"]["mean_w"] == pytest.approx(10.0)
    invalid = DeviceTrace([DeviceSample(t=t, gpu_w=float("nan"), board_w=10) for t in [0.0, 2.0]])
    value = workload_energy({"measurement_end_monotonic": 1.75}, [record], invalid)
    assert value["rails"]["gpu"]["energy_j"] is None
    assert value["rails"]["board"]["energy_j"] == pytest.approx(15.0)
    value = workload_energy({}, [record], trace)
    assert "unavailable" in value
