"""Audit the preserved pilot's nominal release and dispatch timestamps offline."""
import collections,csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;PILOT=ROOT.parent/'2026-12-22-source-controls-pilot';groups=collections.defaultdict(lambda:dict(arrivals=[],dispatch=[],scored=0,misses=0,prime=0,empty=0,requests=0,early=0,later=0,slacks=[]));checked=0;worst=[];mismatches=[]
def q(values):return dict(n=len(values),p50_ms=float(np.quantile(values,.5)),p99_ms=float(np.quantile(values,.99)),max_ms=max(values)) if values else None
for path in sorted((PILOT/'raw').glob('*.records.json')):
 report=json.loads(path.read_text());assert report['complete'];j=report['job']
 for c in report['cells']:
  folder=PILOT/'cells'/Path(c['directory']).name;m=json.loads((folder/'manifest.json').read_text());records=[json.loads(x) for x in (folder/'records.jsonl').read_text().splitlines()];assert m['complete'];key=(j['stack'],j['load'],c['arm']['source']);g=groups[key]
  for r in records:
   lateness=(r['t_arrival']-r['t_scheduled'])*1000;g['arrivals'].append(lateness);g['requests']+=1
   scored=r['deadline'] is not None;g['scored']+=scored;g['prime']+=not scored;miss=scored and (r['outcome']!='ok' or r['t_usable'] is None or r['t_usable']>r['deadline']);g['misses']+=miss
   if scored:
    g['early']+=r['outcome']!='ok' or r['t_usable'] is None or r['t_usable']>r['deadline']-.002
    g['later']+=r['outcome']!='ok' or r['t_usable'] is None or r['t_usable']>r['deadline']+.002
    if r['t_usable'] is not None:g['slacks'].append((r['deadline']-r['t_usable'])*1000)
   worst.append(dict(stack=j['stack'],load=j['load'],source=c['arm']['source'],block=j['block'],req_id=r['req_id'],arrival_lateness_ms=lateness,missed=bool(miss),deadline_slack_ms=(r['deadline']-r['t_usable'])*1000 if scored and r['t_usable'] else None))
  for tick in m.get('control_ticks',[]):
   n=tick['tick'];cutoff=tick['scheduled'];eligible=[r for r in records if r['outcome']=='ok' and r['t_usable'] is not None and r['t_usable']<=cutoff and r['control_tick']<n<=r['control_tick']+r['n_actions']];expected=max(eligible,key=lambda r:(r['control_tick'],r['req_id']))['req_id'] if eligible else None
   if tick['request']!=expected:mismatches.append(dict(cell=folder.name,tick=n,expected=expected,actual=tick['request']))
   g['dispatch'].append((tick['dispatch']-cutoff)*1000);g['empty']+=tick['command'] is None;checked+=1
assert checked==13200 and not mismatches
summary=[dict(stack=k[0],load=k[1],source=k[2],arrival=q(v['arrivals']),dispatch=q(v['dispatch']),requests=v['requests'],scored=v['scored'],misses=v['misses'],priming=v['prime'],empty_ticks=v['empty'],misses_cutoff2ms_earlier=v['early'],misses_cutoff2ms_later=v['later'],minimum_deadline_slack_ms=min(v['slacks']) if v['slacks'] else None) for k,v in sorted(groups.items())]
(ROOT/'summary.json').write_text(json.dumps(dict(groups=summary,checked_ticks=checked,mismatches=mismatches,worst_arrivals=sorted(worst,key=lambda r:r['arrival_lateness_ms'],reverse=True)[:12],scope='Four starts per workload/load/source. Descriptive engineering pilot, not an isolated causal comparison or population tail bound.'),indent=2)+'\n')
print('Verified ticks',checked,'scored',sum(x['scored'] for x in summary),'misses',sum(x['misses'] for x in summary))
for x in summary:
 if x['source']=='off':print(x)
