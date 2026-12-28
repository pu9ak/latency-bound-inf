import asyncio
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from harness.config import load
from harness.controller import MailboxRun, measure, stack_b_inputs
from harness.engines.worker import Worker, WorkerClient, WorkerEngine, argv_of
from harness.records import write_records

root = Path(__file__).parent
cfg = load(Path("configs/memory_isolation.toml"))


class Solo:
    def worker(self, name, command, cpus, env):
        return Worker(argv_of(command), cpus, env, root / (name + ".log"))


for name in sys.argv[1:]:
    cell = replace(
        cfg.cell("g1-" + name + "-20sm"),
        sharing="timeslice",
        sms_per_tenant=None,
        id="orin-" + name,
    )
    client = WorkerClient()
    with WorkerEngine(cfg, cell, Solo()) as engine:
        try:
            inputs = stack_b_inputs(engine, client, cfg, cell)
            run = MailboxRun()
            asyncio.run(measure(engine, client, cfg, cell, inputs, run, None))
            write_records(root / (name + ".jsonl"), run.records)
            lat = [r.latency_s * 1000 for r in run.records if r.latency_s is not None]
            stats = dict(
                cell=asdict(cell),
                facts=engine.facts,
                scheduled=len(run.records),
                served=len(lat),
                misses=sum(r.missed for r in run.records),
                faults=len(run.emitter_faults),
                ms=np.percentile(lat, [50, 99, 100]).tolist(),
            )
            print(stats, flush=True)
            (root / (name + ".json")).write_text(json.dumps(stats, indent=2))
        finally:
            engine.resident.stop()
