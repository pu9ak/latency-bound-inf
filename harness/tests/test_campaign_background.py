import importlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

campaign_common = importlib.import_module("campaign_common")
campaign_dispatch = importlib.import_module("campaign_dispatch")
report = importlib.import_module("campaign_background_report").report


def test_background_permission_requires_explicit_protocol():
    assert not campaign_common.background_allowed({})
    assert campaign_common.background_allowed({"protocol": {"external_activity": "observe"}})
    with pytest.raises(ValueError):
        campaign_common.background_allowed({"protocol": {"external_activity": "anything"}})


def test_strict_admission_still_rejects_background(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign_dispatch, "holders", lambda: {123: "123, python, 100"})
    with pytest.raises(RuntimeError, match="No quiet device"):
        campaign_dispatch.wait_empty(tmp_path, timeout=-1)


def test_background_dispatch_completes_with_busy_gpu_and_records_owner(tmp_path, monkeypatch):
    foreign = os.getppid()
    description = f"{foreign}, python, 1234"
    now = time.monotonic()

    class References:
        def __init__(self, directory):
            self.holders = {foreign: (now, description, campaign_common.identity(foreign))}
            self.last = {"processes": now, "gpu": now}

        def start(self):
            pass

        def check(self):
            pass

        def close(self):
            pass

    class Worker:
        pid, returncode = 99999999, 0

        def __init__(self, command, **kwargs):
            self.polls = 0
            path = Path(command[-1]).parent / "manifest.json"
            path.write_text(json.dumps(dict(complete=True, owned=[], tenants=[])))

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

    @dataclass
    class Preflight:
        verdict: str = "busy"

    import harness.preflight

    monkeypatch.setattr(harness.preflight, "check_gpu_load", lambda *a: Preflight())
    monkeypatch.setattr(campaign_dispatch, "References", References)
    monkeypatch.setattr(campaign_dispatch, "holders", lambda: {foreign: description})
    monkeypatch.setattr(campaign_dispatch.subprocess, "Popen", Worker)
    monkeypatch.setattr(
        campaign_dispatch.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""),
    )
    monkeypatch.setattr(campaign_dispatch, "command", lambda *a, **k: "pinned")
    monkeypatch.setattr(campaign_dispatch.time, "sleep", lambda *a: None)
    monkeypatch.setattr(
        campaign_dispatch,
        "settings",
        lambda: {
            "/sys/class/devfreq/gpu-gpc-0/min_freq": "100",
            "/sys/class/devfreq/gpu-gpc-0/max_freq": "100",
        },
    )
    backup = tmp_path / "backup"
    backup.write_text("initial")
    monkeypatch.setattr(campaign_dispatch, "BACKUP", backup)
    config = tmp_path / "config.toml"
    config.write_text("warmup_frames = 1\nframes = 1\ncadence_s = 20\n")
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            dict(condition="A0", config=str(config), config_sha256=campaign_common.sha(config))
        )
    )
    queue = dict(
        protocol=dict(id="observational-test", external_activity="observe"),
        validation={"A0:timing": "functional-smoke"},
        rows=[
            dict(
                order="1",
                experiment="1",
                block="00",
                condition="A0",
                mode="timing",
                status="queued",
                attempts=[],
                job=str(job),
                job_sha256=campaign_common.sha(job),
            )
        ],
    )
    (tmp_path / "queue.json").write_text(json.dumps(queue))
    monkeypatch.setattr(sys, "argv", ["campaign_dispatch", "--root", str(tmp_path)])
    campaign_dispatch.main()
    result = json.loads((tmp_path / "queue.json").read_text())
    assert result["rows"][0]["status"] == "complete"
    attempt = Path(result["rows"][0]["attempts"][-1]["directory"])
    assert json.loads((attempt / "preflight.json").read_text())["verdict"] == "busy"
    sample = json.loads((attempt / "background-activity.jsonl").read_text())
    assert sample["holders"][str(foreign)]["owner"]
    assert result["rows"][0]["attempts"][-1]["protocol_id"] == "observational-test"
    assert json.loads((tmp_path / "recovery.json").read_text())["clock_restore"]["verified"]
    summary = report(tmp_path)
    assert summary["attempts_with_background"] == summary["completed_measured_rows"] == 1
    assert "does not establish active computation" in " ".join(summary["limitations"])
