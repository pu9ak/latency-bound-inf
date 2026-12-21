import json
import uuid

from harness import config, controller, serving
from harness.records import RequestRecord


def test_same_named_cells_in_distinct_roots_get_distinct_shared_identities(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "device_snapshot", lambda: {})
    monkeypatch.setattr(controller, "power_mode", lambda: "120W")
    identities = []
    for index in range(2):
        path = tmp_path / f"run-{index}.toml"
        path.write_text(f'''[harness]
runs_dir = "{tmp_path / str(index)}"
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
id = "same-name"
cadence_s = 0.001
frames = 1
''')
        cfg = config.load(path)
        result = controller.run_cell(
            cfg, cfg.cells[0], serving.select(cfg, "dummy"), None, None, functional=True
        )
        manifest = json.loads((result / "manifest.json").read_text())
        assert uuid.UUID(manifest["run_id"]).version == 4
        assert manifest["record_schema"] == "harness.request"
        assert manifest["record_schema_version"] == 1
        assert manifest["record_clock"] == "CLOCK_MONOTONIC"
        assert manifest["record_time_unit"] == "seconds"
        assert manifest["record_fields"] == sorted(RequestRecord.__dataclass_fields__)
        assert manifest["schedule"] == "mailbox"
        identities.append(manifest["run_id"])
    assert len(set(identities)) == 2
