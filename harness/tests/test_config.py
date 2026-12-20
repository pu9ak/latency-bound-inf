from pathlib import Path

import pytest

from harness import config

CONFIGS = Path(__file__).parents[2] / "configs"

MINIMAL = """
[harness]
runs_dir = "runs"
[model]
name = "m"
quant = "q"
prompt = "p"
max_tokens = 1
[[cells]]
id = "c"
cadence_s = 2
frames = 10
"""


def test_shipped_configs_load():
    for name in ("stack_a.toml", "gate1.toml"):
        loaded = config.load(CONFIGS / name)
        assert loaded.cells and len(loaded.sha256) == 64
        assert loaded.model.max_tokens == 1


def test_minimal_config_gets_defaults(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(MINIMAL)
    loaded = config.load(path)
    assert loaded.harness.warmup_frames == 20
    assert loaded.llama_server is None
    assert loaded.cell("c").co_runner == "none"
    with pytest.raises(KeyError):
        loaded.cell("missing")


@pytest.mark.parametrize("setting", ['"device"', '["missing"]', '["device", "device"]', "[1]"])
def test_invalid_observer_selection_is_refused(tmp_path, setting):
    path = tmp_path / "bad.toml"
    path.write_text(MINIMAL.replace("[harness]", f"[harness]\nmonitors = {setting}"))
    with pytest.raises(ValueError, match="monitors"):
        config.load(path)


def test_empty_observer_selection_is_preserved(tmp_path):
    path = tmp_path / "off.toml"
    path.write_text(MINIMAL.replace("[harness]", "[harness]\nmonitors = []"))
    assert config.load(path).harness.monitors == ()


@pytest.mark.parametrize("field,value", [("co_runner", "light"), ("power_mode", "unavailable")])
def test_unimplemented_axes_are_refused_up_front(tmp_path, field, value):
    path = tmp_path / "c.toml"
    path.write_text(MINIMAL + f'{field} = "{value}"\n')
    with pytest.raises(NotImplementedError, match=field):
        config.load(path)


def test_duplicate_cell_ids_are_refused(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(MINIMAL + '[[cells]]\nid = "c"\ncadence_s = 1\nframes = 1\n')
    with pytest.raises(ValueError, match="duplicate"):
        config.load(path)


def test_closed_loop_cell_loads_with_duration_or_frames(tmp_path):
    base = MINIMAL.split("[[cells]]")[0]
    path = tmp_path / "cl.toml"
    path.write_text(
        base
        + '[[cells]]\nid = "by-time"\nschedule = "closed-loop"\nduration_s = 30.0\n'
        + '[[cells]]\nid = "by-count"\nschedule = "closed-loop"\nframes = 10\n'
    )
    loaded = config.load(path)
    by_time = loaded.cell("by-time")
    assert by_time.schedule == "closed-loop" and by_time.duration_s == 30.0
    assert by_time.cadence_s is None and by_time.frames is None and by_time.deadline_after_s is None
    by_count = loaded.cell("by-count")
    assert by_count.schedule == "closed-loop" and by_count.frames == 10
    assert by_count.duration_s is None and by_count.cadence_s is None


@pytest.mark.parametrize(
    "cell_toml,match",
    [
        ('id = "x"\nschedule = "unknown"\ncadence_s = 1\nframes = 1\n', "schedule must"),
        ('id = "x"\nschedule = "closed-loop"\n', "duration_s or frames"),
        ('id = "x"\nschedule = "closed-loop"\nduration_s = 5\ncadence_s = 1\n', "no cadence_s"),
        ('id = "x"\nschedule = "closed-loop"\nduration_s = 0\n', "duration_s must be positive"),
        ('id = "x"\ncadence_s = 1\nframes = 5\nduration_s = 10\n', "only for schedule"),
    ],
)
def test_bad_closed_loop_configs_are_refused(tmp_path, cell_toml, match):
    base = MINIMAL.split("[[cells]]")[0]
    path = tmp_path / "bad.toml"
    path.write_text(base + "[[cells]]\n" + cell_toml)
    with pytest.raises(ValueError, match=match):
        config.load(path)


@pytest.mark.parametrize("mode", ["MAXN", "120W", "90W", "70W"])
def test_explicit_power_profiles_are_verified_at_runtime(tmp_path, mode):
    path = tmp_path / "mode.toml"
    path.write_text(MINIMAL + f'power_mode = "{mode}"\n')
    assert config.load(path).cell("c").power_mode == mode
