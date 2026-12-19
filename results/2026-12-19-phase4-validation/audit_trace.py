"""Reconstruct measured robot requests from independent trace and host events."""
import csv
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).parent
calls = {x['index']: x for x in json.loads((ROOT/'robot-trace-buffered-calls.json').read_text())}
cell = next((ROOT/'robot-traced-buffered').iterdir())
records = [json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()]
c = sqlite3.connect(ROOT/'robot-boundary-buffered.sqlite')
ranges = c.execute("select start,end,globalTid,text from NVTX_EVENTS where text like 'phase4_policy_call=%' order by start").fetchall()
low, high = [], []
for start, end, tid, text in ranges:
    index = int(text.split(';')[0].split('=')[1])
    host = calls[index]
    low += [start-host['push_after_ns'], end-host['pop_after_ns']]
    high += [start-host['push_before_ns'], end-host['done_ns']]
lo, hi = max(low), min(high)
assert lo <= hi, 'No constant clock mapping fits the observed start/end brackets'
c.execute('create index if not exists phase4_runtime_corr on CUPTI_ACTIVITY_KIND_RUNTIME(correlationId, globalTid, start)')


def union_ns(intervals):
    total = 0
    last = None
    for a,b in sorted(intervals):
        if last is None or a > last:
            total += b-a
        else:
            total += max(0,b-last)
        last = max(last or b,b)
    return total


rows = []
for start,end,tid,text in ranges:
    index = int(text.split(';')[0].split('=')[1]); host = calls[index]; record = records[index-3]
    intervals = []
    for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
        intervals += c.execute(f'select g.start,g.end from {table} g join CUPTI_ACTIVITY_KIND_RUNTIME r on g.correlationId=r.correlationId where r.globalTid=? and r.start>=? and r.end<=?',(tid,start,end)).fetchall()
    assert intervals, 'No GPU events linked to the worker request'
    gpu_end_host_upper = max(b for a,b in intervals)-lo
    ready = round(record['t_engine_ready']*1e9)
    assert ready >= gpu_end_host_upper, 'CPU ready precedes possible GPU completion'
    schedule = c.execute('select start,isSchedIn from SCHED_EVENTS where globalTid=? order by start',(tid,)).fetchall()
    running = []; entered=None
    for t,isin in schedule:
        if isin: entered=t
        elif entered is not None:
            if t>start and entered<end: running.append((max(entered,start),min(t,end)))
            entered=None
    rows.append(dict(request=record['req_id'], engine_ms=(record['t_engine_ready']-record['t_engine_submit'])*1000,
        gpu_active_union_ms=union_ns(intervals)/1e6, worker_cpu_counter_ms=host['worker_cpu_ns']/1e6,
        worker_scheduled_ms=union_ns(running)/1e6, process_cpu_counter_ms=host['process_cpu_ns']/1e6,
        return_to_loop_ms=(record['t_last_token']-record['t_engine_ready'])*1000,
        ready_after_gpu_lower_us=(ready-gpu_end_host_upper)/1e3, gpu_events=len(intervals)))
result = dict(clock_offset_lower_ns=lo,clock_offset_upper_ns=hi,clock_mapping_width_us=(hi-lo)/1000,
    all_gpu_completion_checks_passed=True, requests=rows,
    scope='Diagnostic trace under concurrent compile; no performance percentiles or CPU-tail inference.',
    attribution_limit='Thread scheduling records distinguish on-CPU from off-CPU. Off-CPU runnable delay versus blocking is not resolved: scheduler state is Unknown. GPU API duration is not automatically pure blocking.')
(ROOT/'trace-audit.json').write_text(json.dumps(result,indent=2)+'\n')
with (ROOT/'trace-audit.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(result,indent=2))
