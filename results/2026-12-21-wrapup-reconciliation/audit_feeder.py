"""Audit saved scheduled outcomes; keep priming and diagnostic traces separate."""
import csv,hashlib,json,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;SOURCE=Path('/home/pulak/Desktop/thor-four-experiments-campaign/analysis')
requests=[x for x in csv.DictReader((SOURCE/'requests.csv').open()) if x['mode']=='timing'];ticks=[x for x in csv.DictReader((SOURCE/'dispatches.csv').open()) if x['mode']=='timing']
def quant(values):
 if not values:return None
 return dict(n=len(values),p50_ms=float(np.quantile(values,.5)),p99_ms=float(np.quantile(values,.99)),max_ms=max(values))
rows=[]
for condition in sorted({x['condition'] for x in requests}):
 group=[x for x in requests if x['condition']==condition];scored=[x for x in group if x['deadline']];releases=[1000*(float(x['t_arrival'])-float(x['t_scheduled'])) for x in group if x['t_arrival'] and x['t_scheduled']]
 def misses(delta):return sum(x['outcome']!='ok' or not x['t_usable'] or float(x['t_usable'])>float(x['deadline'])+delta for x in scored)
 dispatch=[1000*(float(x['dispatch'])-float(x['scheduled'])) for x in ticks if x['condition']==condition]
 row=dict(condition=condition,requests=len(group),scored=len(scored),unscored_priming=len(group)-len(scored),answers=sum(x['outcome']=='ok' for x in group),misses=misses(0),misses_cutoff_2ms_earlier=misses(-.002),misses_cutoff_2ms_later=misses(.002),arrival_lateness=quant(releases),dispatch_lateness=quant(dispatch))
 row['source_run_ids']=sorted({x['run_id'] for x in group});rows.append(row)
by_run=collections.defaultdict(list)
for request in requests:
 by_run[(request['run_id'],request['tenant'])].append(request)
independent_mismatches=[]
for tick in ticks:
 number=int(tick['tick']);cutoff=float(tick['scheduled'])
 eligible=[x for x in by_run[(tick['run_id'],tick['tenant'])] if x['outcome']=='ok' and x['t_usable'] and float(x['t_usable'])<=cutoff and x['control_tick'] and int(x['control_tick'])<number<=int(x['control_tick'])+int(x['n_actions'])]
 expected=max(eligible,key=lambda x:(int(x['control_tick']),int(x['req_id'])))['req_id'] if eligible else ''
 if tick['request']!=expected:independent_mismatches.append(dict(run_id=tick['run_id'],tick=number,expected=expected,actual=tick['request']))
assert not independent_mismatches,independent_mismatches[:5]
audit=json.loads((SOURCE/'dispatch-audit.json').read_text());selected=[x for x in audit if x['mode']=='timing'];assert all(not x['mismatches'] for x in selected)
result=dict(independently_reconstructed_ticks=len(ticks),independent_mismatches=independent_mismatches,conditions=rows,checked_dispatch_ticks=sum(x['checked_ticks'] for x in selected),dispatch_mismatches=0,scope='Background-observational timing runs only. Arrival lateness is separate from mailbox/service delay and actual action-dispatch lateness. Cutoff shifts are sensitivity checks, not changed deadlines or causal feeder estimates.',sources={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in ['requests.csv','dispatches.csv','dispatch-audit.json']})
(ROOT/'feeder-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2)[:6500])
