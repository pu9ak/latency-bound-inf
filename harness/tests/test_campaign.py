import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("campaign_analysis", SCRIPTS / "campaign_analyse.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_paired_test_keeps_entire_start_together():
    before = [np.array([1.0, 2.0, 3.0]) for _ in range(10)]
    same = analysis.paired_p(before, before, "p99")
    shifted = analysis.paired_p(before, [b + 5 for b in before], "p99")
    assert same["estimate"] == 0 and same["p"] == 1
    assert shifted["estimate"] == 5 and shifted["p"] == 2 / 1024
    assert shifted["permutations"] == 1024


def test_action_oracle_uses_scheduled_tick_even_if_dispatch_is_late():
    rows = [
        dict(outcome="ok", req_id=0, control_tick=0, t_usable=0.1),
        dict(outcome="ok", req_id=1, control_tick=25, t_usable=1.01),
    ]
    ticks = [dict(tick=30, scheduled=1.0, dispatch=1.02, request=0)]
    assert not analysis.audit_dispatch(rows, ticks)
    ticks[0]["request"] = 1
    assert analysis.audit_dispatch(rows, ticks)


def test_freshness_score_retains_empty_dispatches():
    ticks = [dict(tick=i, observation=25 * ((i - 1) // 25)) for i in range(1, 276)]
    ticks[25]["observation"] = 0
    ticks[26]["observation"] = None
    assert analysis.score(ticks) == dict(old_ticks=1, empty_ticks=1, affected=2)


def test_trace_export_joins_request_pid_and_rejects_foreign_kernel(tmp_path):
    import campaign_trace

    base, pid = 1_000_000, 123
    db = sqlite3.connect(tmp_path / "profile.sqlite")
    db.executescript("""
        create table TARGET_INFO_SESSION_START_TIME(systemClockNs integer);
        create table StringIds(id integer,value text);
        create table NVTX_EVENTS(start integer,end integer,text text,textId integer);
        create table CUPTI_ACTIVITY_KIND_KERNEL(
            start integer,end integer,globalPid integer,shortName integer,streamId integer);
        create table GPU_CONTEXT_SWITCH_EVENTS(
            tag integer,contextId integer,globalPid integer,timestamp integer,
            gpuId integer,seqNo integer);
    """)
    db.execute("insert into TARGET_INFO_SESSION_START_TIME values (?)", (base,))
    db.execute("insert into StringIds values (1,'test kernel')")
    db.execute("insert into NVTX_EVENTS values (1000,4000,'campaign tenant 0 request 0',null)")
    db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (1500,3000,?,1,1)", (pid << 24,))
    db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (1500,3000,?,1,1)", (999 << 24,))
    db.execute("insert into GPU_CONTEXT_SWITCH_EVENTS values (8,1,?,0,0,0)", (pid << 24,))
    db.execute("insert into GPU_CONTEXT_SWITCH_EVENTS values (7,1,?,5000,0,1)", (pid << 24,))
    db.commit()
    db.close()
    manifest = dict(
        run_id="test",
        job=dict(condition="A0", block="00"),
        tenants=[
            dict(
                pid=[pid],
                calls=[dict(req_id=0, marker_before_ns=base + 999, marker_after_ns=base + 1001)],
            )
        ],
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    tenant = tmp_path / "tenant-0"
    tenant.mkdir()
    (tenant / "records.jsonl").write_text(
        json.dumps(dict(req_id=0, tile_id="00000", t_send=1.0, outcome="ok")) + "\n"
    )
    report = campaign_trace.export(tmp_path)
    assert report["valid"] and report["kernel_launches"] == 1
    assert report["requests"][0]["kernel_union_ms"] == 0.0015
