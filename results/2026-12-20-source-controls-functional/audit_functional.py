"""Validate functional records without calculating performance summaries."""
import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args();root=args.directory
report=json.loads((root/'report.json').read_text());assert report['clock_policy_unchanged']
assert len(report['cases'])==4
ids=set();cells=[];counter_read_skew=[]
for case in report['cases']:
 assert case['returncode']==0 and case['complete']
 data=json.loads(Path(case['records']).read_text());assert data['complete'] and data['functional']
 assert len(data['cells'])==6
 for c in data['cells']:
  path=Path(c['directory']);m=json.loads((path/'manifest.json').read_text())
  assert m['complete'] and m['functional_checks']['passed'] and not m['performance_eligible']
  assert m['record_schema_version']==1 and m['run_id'] not in ids;ids.add(m['run_id'])
  records=[json.loads(line) for line in (path/'records.jsonl').read_text().splitlines()]
  assert [r['req_id'] for r in records]==list(range(len(records)))
  for call in c['client_calls']:
   assert call['process_cpu_ns']>=0 and call['main_thread_cpu_ns']>=0
   if call['main_thread_cpu_ns']>call['process_cpu_ns']:
    counter_read_skew.append(call['main_thread_cpu_ns']-call['process_cpu_ns'])
   if case['stack']=='A':assert call['server_process_cpu_ns']>=0
  if case['stack']=='B':
   assert len(m['control_ticks'])==150
   assert all(len(call['actions'])==50 and all(len(action)==6 for action in call['actions']) for call in c['policy_calls'])
  if case['load']=='compute':assert m['resource_co_runner']['stopped'] and m['resource_co_runner']['iterations']>0
  if c['arm']['source'] in ('device','device-memory'):
   power=list(csv.DictReader((path/'power.csv').open()));assert float(power[-1]['t'])>=m['measurement_end_monotonic']
  cells.append(dict(stack=case['stack'],load=case['load'],source=c['arm']['source'],run_id=m['run_id'],scheduled=m['frames_requested'],requests_sent=c['requests_sent'],complete=True,functional_pass=True,performance_eligible=False))
output=dict(cells=cells,unique_run_ids=len(ids),passed=True,maximum_observed_thread_minus_process_ns=max(counter_read_skew,default=0),cpu_clock_scope='Process and thread clocks are read sequentially, not atomically. Their intervals differ slightly; a small thread-minus-process excess is retained rather than clamped. This observed excess is not a calibrated error bound.',scope='Functional identity, outcomes, action shapes, CPU counters, co-runner cleanup and device-sample end bracketing. No performance or deadline-rate conclusion.')
(root/'functional-audit.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(dict(cells=len(cells),unique_run_ids=len(ids),passed=True)))
