"""Real policy replay on a shared host. Produces functional evidence only.

    python -m harness.functional --out DIR

The separate entry point deliberately bypasses idle-only performance preflight.
Use a shell timeout to bound stalled driver calls. Progress is flushed to disk.
"""

import argparse
import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from harness import config, controller
from harness.engines.lerobot import LeRobotClient, LeRobotEngine
from harness.feeder import MailboxRun
from harness.records import write_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "shared-host functional validation",
        "performance_eligible": False,
        "python": sys.version,
        "started": datetime.now(UTC).isoformat(),
        "progress": [],
    }

    def save(event):
        manifest["progress"].append(event)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(event, flush=True)

    save("starting")
    manifest["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (args.out / "working-tree.patch").write_text(
        subprocess.check_output(["git", "diff"], text=True)
    )
    cfg = config.load(Path("configs/stack_b_replay.toml"))
    cfg = replace(cfg, harness=replace(cfg.harness, warmup_frames=1))
    manifest["config_text"] = cfg.text
    manifest["effective_warmup_frames"] = cfg.harness.warmup_frames
    run = MailboxRun()
    try:
        save("loading policy on GPU")
        with LeRobotEngine(cfg.policies["smolvla"]) as engine:
            manifest["engine"] = engine.describe()
            save("preparing real observations")
            client = LeRobotClient()
            inputs = controller.stack_b_inputs(engine, client, cfg, cfg.cells[0])
            manifest["inputs"] = inputs.manifest
            save("running action replay")
            asyncio.run(controller.measure(engine, client, cfg, cfg.cells[0], inputs, run, None))
        assert len(run.control_ticks) == cfg.cells[0].frames
        assert run.records and run.records[0].outcome == "ok"
        assert [r.req_id for r in run.records] == list(range(run.frames_emitted))
        assert all(r.n_actions == 50 for r in run.records if r.outcome == "ok")
        assert all(len(t["command"]) == 6 for t in run.control_ticks if t["command"] is not None)
        assert any(r.control_tick and r.outcome == "ok" for r in run.records)
        assert any(t["request"] not in (None, 0) for t in run.control_ticks)
        manifest["checks_passed"] = True
        save("functional checks passed")
    except BaseException as exc:
        manifest["error"] = repr(exc)
        save("functional validation failed")
        raise
    finally:
        write_records(args.out / "records.jsonl", run.records)
        manifest["records"] = len(run.records)
        manifest["refills_delivered"] = sum(
            r.control_tick not in (None, 0) and r.outcome == "ok" for r in run.records
        )
        manifest["errors"] = [r.error for r in run.records if r.error]
        manifest["control_ticks"] = run.control_ticks
        save("records saved")


if __name__ == "__main__":
    main()
