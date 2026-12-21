"""Verify issue #4 from committed raw records. No GPU inference is started."""

import json
from pathlib import Path

from harness import results
from harness.report import DeviceTrace, load_cell, report, stages_ms, summarize
from harness.tests.test_report import SAVED_RUNS

root = Path(__file__).resolve().parents[2]
fixtures = root / "harness/tests/fixtures"
for name, expected in SAVED_RUNS.items():
    summary = report(fixtures / name)
    for metric in ("latency_ms", "stages_ms", "tail_ms"):
        assert summary[metric] == expected[metric], (name, metric)
    assert summary["deadline_misses"]["missed"] == expected["missed"]
    _, records, _ = load_cell(fixtures / name)
    residual = max(abs(sum(stages_ms(r).values()) - r.latency_s * 1000) for r in records)
    assert residual < 1e-8
    print(
        json.dumps(
            dict(
                run=name,
                n=len(records),
                latency_ms=summary["latency_ms"],
                misses=summary["deadline_misses"]["missed"],
                max_stage_residual_ms=residual,
                clock_available="clock_mhz" in summary,
            )
        )
    )

saved = results.load(root / "results/2026-12-10-build-ab-20sm")
cell = "ab-new-T5-20261210-032134"
records = saved.records(cell)
device = DeviceTrace(saved.power(cell))
summary = summarize(records, device)
residual = max(
    abs(sum(stages_ms(r).values()) - r.latency_s * 1000) for r in records if r.outcome == "ok"
)
assert len(records) == 60 and residual < 1e-8
assert "clock_mhz" in summary and "tail_ms" in summary
print(
    json.dumps(
        dict(
            run=cell,
            n=len(records),
            max_stage_residual_ms=residual,
            clock_mhz=summary["clock_mhz"],
            tail_ms=summary["tail_ms"],
            misses=summary["deadline_misses"]["missed"],
        )
    )
)
