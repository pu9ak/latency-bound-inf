import json,sqlite3
from pathlib import Path
ROOT=Path(__file__).parent
meta=json.loads((ROOT/'satellite-trace-calls.json').read_text());calls={x['index']:x for x in meta['calls']}
c=sqlite3.connect(ROOT/'satellite-boundary.sqlite')
ranges=c.execute("select start,end,text from NVTX_EVENTS where text like 'phase4_satellite_call=%' order by start").fetchall()
lo=[];hi=[]
for a,b,text in ranges:
 i=int(text.split(';')[0].split('=')[1]);h=calls[i]
 lo += [a-h['push_after_ns'],b-h['pop_after_ns']];hi += [a-h['push_before_ns'],b-h['done_ns']]
lower,upper=max(lo),min(hi);assert lower<=upper
rows=[]
tables={x[0] for x in c.execute("select name from sqlite_master where type='table'")}
for a,b,text in ranges:
 i=int(text.split(';')[0].split('=')[1]);boundary=meta['boundaries'][i]
 pids=[x[0] for x in c.execute('select globalPid from PROCESSES where pid=?',(boundary['pid'],))]
 assert pids
 intervals=[]
 for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
  if table not in tables:continue
  for pid in pids:
   intervals += c.execute(f'select start,end from {table} where globalPid=? and start>=? and end<=?',(pid,a,b)).fetchall()
 assert intervals
 first_lower=min(x for x,y in intervals)-upper;last_upper=max(y for x,y in intervals)-lower
 assert first_lower>=boundary['submit_ns'],'GPU work precedes decoded submission'
 assert last_upper<=boundary['ready_ns'],'ready precedes possible last GPU completion'
 rows.append(dict(request=i-3,server_pid=boundary['pid'],gpu_events=len(intervals),
  engine_ms=(boundary['ready_ns']-boundary['submit_ns'])/1e6,
  first_gpu_after_submit_lower_us=(first_lower-boundary['submit_ns'])/1000,
  ready_after_last_gpu_lower_us=(boundary['ready_ns']-last_upper)/1000,
  engine_process_cpu_ms=boundary['process_cpu_ns']/1e6))
out=dict(clock_mapping_lower_ns=lower,clock_mapping_upper_ns=upper,clock_mapping_width_us=(upper-lower)/1000,
 all_checks_passed=True,requests=rows,scope='Functional diagnostic only; software tracing changes performance. Clock bound describes host-to-trace mapping, not total device timestamp error.')
(ROOT/'satellite-trace-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
