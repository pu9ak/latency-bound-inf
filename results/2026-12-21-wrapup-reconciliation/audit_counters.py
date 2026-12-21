"""Reuse only the existing unshared cold-alone reference round."""
import csv,hashlib,json
from pathlib import Path
from visualizer.ncu import derived
ROOT=Path(__file__).parent;SOURCE=ROOT.parents[1]/'results/2026-12-19-memory-ncu/ncu-groups.csv'
rows=[]
for raw in csv.DictReader(SOURCE.open()):
 if raw['repeat']!='20261219-064850-alone-r2-cold':continue
 typed={}
 for key,value in raw.items():
  try:typed[key]=float(value) if value else None
  except ValueError:typed[key]=value
 d=derived(typed);rows.append(dict(group=raw['group'],memory_stall_pct=d['memory_stall_pct'],l2_hit_pct=typed['l2_hit_pct'],time_ms=d['time_ms'],clock_mhz=d['clock_mhz'],sms=d['sms'],scope=raw['counter_scope']))
assert len(rows)==10
result=dict(repeat='20261219-064850-alone-r2-cold',source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),rows=rows,scope='Existing cold-alone round2 only. Excludes shared-host round1 and MPS aggregate counters. Kernel replay timing is not end-to-end latency. Stall share is a sampled warp-state fraction, not a causal fraction of frame time.')
(ROOT/'counter-reference-audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(rows,indent=2))
