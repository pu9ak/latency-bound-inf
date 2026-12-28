"""Post-hoc CPU diagnostics. Read only the accepted BC/BM rows and frozen timings."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, median
import csv
import json
import sqlite3
import sys

out = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else out.parents[4] / 'thor-four-experiments-campaign'
rows = [r for r in json.loads((root/'queue.json').read_text())['rows']
        if r['condition'] in ('BC','BM') and r['experiment'] in ('2','4') and r['status']=='complete']
assert Counter((r['experiment'],r['condition']) for r in rows)=={('2','BC'):10,('2','BM'):10,('4','BC'):3,('4','BM'):3}

def folder(row):
    return (root/'attempts'/Path(row['attempts'][-1]['directory']).name).resolve()

def save(name, data):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def report(data, fields):
    idx={(r['arm'],r['block'],r['req']):r for r in data}
    blocks=sorted({b for _,b,_ in idx})
    assert len(data)==len(idx)==len(blocks)*18
    for name in fields:
        deltas=[[idx['BM',b,n][name]-idx['BC',b,n][name] for n in range(1,10)] for b in blocks]
        pooled=sum(deltas,[])
        print(name, 'BC BM means',*[round(mean(r[name] for r in data if r['arm']==arm),3) for arm in ('BC','BM')],
              'diff mean',round(mean(pooled),3),'median',round(median(pooled),3),
              'block means',*[round(mean(d),3) for d in deltas])

with (out.parent/'data/matched_runs_requests.csv').open() as f:
    frozen=list(csv.DictReader(f))
timing=[]
identities={}
for row in rows:
    if row['experiment']!='2':
        continue
    d=folder(row)
    calls=json.loads((d/'policy_calls.json').read_text())
    reqs=[r for r in frozen if int(r['order'])==int(row['order'])]
    assert len(reqs)==10
    for r in reqs:
        assert r['condition']==row['condition'] and r['outcome']=='ok' and r['mode']=='timing'
        if r['req_id']=='0':
            continue
        matches=[j for j in calls if float(r['t_engine_start'])<=j['start']<=j['end']<=float(r['t_engine_ready'])]
        assert len(matches)==1
        j=matches[0]
        wall=1000*(j['end']-j['start'])
        thread=j['thread_cpu_ns']/1e6
        n=int(r['req_id'])
        b=int(r['block'])
        key=(b,n)
        identity=(r['tile_id'],r['control_tick'])
        assert identities.setdefault(key,identity)==identity and int(r['control_tick'])==25*n
        timing.append(dict(arm=r['condition'],block=b,req=n,source_tick=int(r['control_tick']),attempt=d.name,
            call_ms=wall,thread_ms=thread,off_thread_ms=wall-thread,
            **json.loads(r['engine_stages_ms']),engine_ms=float(r['engine_ms']),app_ms=float(r['application_ms']),
            first_use_tick=int(r['first_use_tick']),digest=j['action_sha256']))
assert len(identities)==90
save('timing.csv',timing)
report(timing,'call_ms thread_ms off_thread_ms preprocess inference postprocess engine_ms app_ms first_use_tick'.split())
x={(r['arm'],r['block'],r['req']):r for r in timing}
print('outputs equal',sum(x['BM',*i]['digest']==x['BC',*i]['digest'] for i in identities))
print('first-use change',Counter(x['BM',*i]['first_use_tick']-x['BC',*i]['first_use_tick'] for i in identities))

# Intervals unavailable for a host-side launch gap, e.g. all runtime calls.
def merge(spans):
    intervals=[]
    for s,e in sorted(spans):
        if intervals and intervals[-1][1]>=s:
            intervals[-1][1]=max(intervals[-1][1],e)
        else:
            intervals.append([s,e])
    return intervals

def remaining(gaps,excluded):
    # Both inputs are sorted, non-overlapping half-open intervals.
    j=0
    for s,e in gaps:
        while j<len(excluded) and excluded[j][1]<=s:
            j+=1
        while j<len(excluded) and excluded[j][0]<e:
            a,b=excluded[j]
            if a>s:
                yield s,a
            s=max(s,b)
            if s>=e:
                break
            j+=1
        if s<e:
            yield s,e

def ms(pairs):
    return sum(e-s for s,e in pairs)/1e6

traces=[]
for row in rows:
    if row['experiment']!='4':
        continue
    d=folder(row)
    audit=json.loads((d/'trace-audit.json').read_text())
    manifest=json.loads((d/'manifest.json').read_text())
    assert audit['valid'] and audit['run_id']==manifest['run_id']
    assert manifest['tenants'][0]['inputs']['episode']==0
    with (root/'analysis/requests.csv').open() as f:
        sources={int(r['req_id']):(r['tile_id'],r['control_tick']) for r in csv.DictReader(f)
                 if r['run_id']==audit['run_id'] and r['mode']=='nsys' and r['outcome']=='ok'}
    assert all(sources[i]==identities[0,i] for i in range(1,10))
    db=sqlite3.connect((d/'profile.sqlite').as_uri()+'?mode=ro',uri=True)
    marks=dict((int(text.split()[-1]),(s,e)) for s,e,text in db.execute(
        "select start,end,text from NVTX_EVENTS where text like 'campaign tenant 0 request %'"))
    assert set(marks)==set(range(10))
    # All recorded GPU operations for the policy have one stream and launch thread per refill.
    db.execute('pragma temp_store=memory')
    for n in range(1,10):
        a,b=marks[n]
        runtime=list(db.execute('select start,end,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME where start>=? and start<?',(a,b)))
        api={i:(s,e,t) for s,e,t,i in runtime}
        assert len(api)==len(runtime)
        ops=[]
        for kind in ['KERNEL','MEMCPY','MEMSET']:
            ops.extend((*r,kind) for r in db.execute('select start,end,globalPid,streamId,correlationId from CUPTI_ACTIVITY_KIND_'+kind+' where start<? and end>?',(b,a)))
        ops.sort()
        owners={(pid,stream,api[i][2]) for s,e,pid,stream,i,k in ops}
        assert len(owners)==1
        pid,stream,tid=owners.pop()
        assert tid >> 24 == pid >> 24
        assert all(a<=api[i][0]<=s<e<=b for s,e,p,t,i,k in ops)
        # Trace timestamps of successive kernels sometimes overlap. Require that
        # ALL earlier spans have ended and NO later API call has started.
        gaps=[]
        last=ops[0][1]
        earliest=b
        pending=[]
        for op in reversed(ops[1:]):
            earliest=min(earliest, api[op[4]][0])
            pending.append(earliest)
        for op,until in zip(ops[1:],reversed(pending)):
            if last<until:
                gaps.append((last,until))
            last=max(last,op[1])
        calls=merge((s,e) for s,e,t,i in runtime if t==tid)
        outside=list(remaining(gaps,calls))
        sched=list(db.execute('select start,isSchedIn from SCHED_EVENTS where globalTid=? and start>=? and start<? order by start',(tid,a,b)))
        assert sched and all(i!=j for (_,i),(_,j) in zip(sched,sched[1:]))
        if sched[0][1]==0:
            sched.insert(0,(a,1))
        if sched[-1][1]==1:
            sched.append((b,0))
        on=[(s,e) for (s,_),(e,_) in zip(sched[::2],sched[1::2])]
        # Separate host metric independent of when the previous GPU kernel finished.
        # Measure from first to last correlated API, excluding runtime and off-CPU spans.
        window=[(min(api[i][0] for _,_,_,_,i,_ in ops),
                 max(api[i][1] for _,_,_,_,i,_ in ops))]
        host=list(remaining(window,calls))
        host_on=ms(host)-ms(remaining(host,on))
        rec,=[q for q in audit['requests'] if int(q['req_id'])==n]
        kernels=[(s,e) for s,e,p,t,i,k in ops if k=='KERNEL']
        assert len(kernels)==rec['kernel_count']
        kernels=merge(kernels)
        assert abs(ms(kernels)-rec['kernel_union_ms'])<0.00001
        traces.append(dict(arm=row['condition'],block=int(row['block']),req=n,attempt=d.name,
            wall=(b-a)/1e6,kernels=ms(kernels),gpu_ops=len(ops),pre_api=ms(gaps),outside_api=ms(outside),
            running_outside_api=ms(outside)-ms(remaining(outside,on)),host_on=host_on,
            background=rec['background_context_overlap_ms']))
    db.close()
save('traces.csv',traces)
report(traces,'wall kernels gpu_ops pre_api outside_api running_outside_api host_on background'.split())
idx={(r['arm'],r['block'],r['req']):r for r in traces}
for threshold in (0,1,5,10,float('inf')):
    pairs=[(r,idx['BM',b,n]) for (arm,b,n),r in idx.items() if arm=='BC' and
           max(r['background'],idx['BM',b,n]['background'])<=threshold]
    print('overlap <=',threshold,'ms',len(pairs),'pairs',Counter(r['block'] for r,_ in pairs))
    if pairs:
        for field in ['wall','kernels','running_outside_api','host_on']:
            changes=[y[field]-x[field] for x,y in pairs]
            print(field, 'mean', round(mean(changes),3), 'median',round(median(changes),3),
                  'positive',sum(v>0 for v in changes))
