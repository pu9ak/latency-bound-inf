"""Prespecified analysis after all initial blocks; no interim significance tests."""
import itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent


def quantiles(values):
    a=np.asarray(values,dtype=float);q=np.quantile(a,[.5,.95,.99],method='linear')
    return dict(n=len(a),p50=float(q[0]),p95=float(q[1]),p99=float(q[2]),maximum=float(a.max()),p99_minus_p50=float(q[2]-q[0]))


def paired_test(pairs):
    def statistic(a,b):return float(np.median(np.concatenate(a))-np.median(np.concatenate(b)))
    observed=statistic([p[0] for p in pairs],[p[1] for p in pairs]);null=[]
    for bits in itertools.product((0,1),repeat=len(pairs)):
        null.append(statistic([p[b] for p,b in zip(pairs,bits,strict=True)],[p[1-b] for p,b in zip(pairs,bits,strict=True)]))
    return dict(effect_ms=observed,exact_two_sided_p=sum(abs(v)>=abs(observed)-1e-9 for v in null)/len(null),assignments=len(null))


def analyse():
    state=json.loads((ROOT/'progress.json').read_text());assert state['status']=='initial-collection-complete' and len(state['completed'])==20
    assert state['clock_restore']['verified'] and not (ROOT/'unexpected-gpu-holder.json').exists()
    rows=[];grouped={};matches=[];repeats=[]
    for entry in state['completed']:
        data=json.loads((ROOT/'runs'/Path(entry['records']).name).read_text());job=data['job'];assert data['complete'];lookup={}
        for arm in data['arms']:
            assert arm['complete'] and len(arm['records'])==10
            vals=[]
            for r in arm['records']:
                assert np.asarray(r['actions']).shape==(50,6) and np.isfinite(r['actions']).all()
                row=dict(block=job['block'],regime=job['clock_regime'],cadence=arm['cadence'],request=r['request'],input_seed=r['input_seed'],engine_ms=(r['t_engine_ready']-r['t_engine_submit'])*1000,client_ms=(r['t_received']-r['t_scheduled'])*1000,worker_queue_ms=(r['t_engine_start']-r['t_engine_submit'])*1000,return_ms=(r['t_received']-r['t_engine_ready'])*1000,process_cpu_ms=r['process_cpu_ns']/1e6,worker_cpu_ms=r['worker']['thread_cpu_ns']/1e6,send_gpu_mhz=r['clock_at_send']['gpu_hz']/1e6,send_cpu0_mhz=r['clock_at_send']['cpu0_khz']/1000,send_memory_mhz=r['clock_at_send']['memory_hz']/1e6,feeder_ms=(r['t_arrival']-r['t_scheduled'])*1000,missed=(r['deadline'] is not None and r['t_received']>r['deadline']),clock_read_us=(r['clock_at_send']['read_end_ns']-r['clock_at_send']['read_start_ns'])/1000,**r['stages_ms'])
                rows.append(row);vals.append(row['engine_ms']);lookup[(arm['cadence'],r['request'])]=r
            grouped[(job['clock_regime'],job['block'],arm['cadence'])]=np.array(vals)
            repeats.append(dict(regime=job['clock_regime'],block=job['block'],cadence=arm['cadence'],engine_ms=quantiles(vals)))
        for i in range(10):
            a,b=lookup[('one-hz',i)],lookup[('back-to-back',i)]
            assert a['input_seed']==b['input_seed']
            matches.append(dict(regime=job['clock_regime'],block=job['block'],request=i,exact_actions_match=a['actions_sha256']==b['actions_sha256'],max_abs_action_difference=float(np.max(np.abs(np.array(a['actions'])-np.array(b['actions']))))))
    regimes={}
    for regime in ['default','pinned']:
        pairs=[(grouped[(regime,b,'one-hz')],grouped[(regime,b,'back-to-back')]) for b in range(10)]
        stats={}
        for arm in ['back-to-back','one-hz']:
            r=[x for x in rows if x['regime']==regime and x['cadence']==arm];assert len(r)==100
            stats[arm]=dict(metrics={k:quantiles([v[k] for v in r]) for k in ['engine_ms','client_ms','process_cpu_ms','worker_cpu_ms','worker_queue_ms','return_ms','send_gpu_mhz','send_memory_mhz','send_cpu0_mhz','feeder_ms','clock_read_us','preprocess','inference','postprocess']},deadline_misses=sum(x['missed'] for x in r),scored_deadlines=100 if arm=='one-hz' else 0)
        regimes[regime]=dict(conditions=stats,test=paired_test(pairs))
    ordered=sorted(regimes,key=lambda k:regimes[k]['test']['exact_two_sided_p']);previous=0
    for rank,key in enumerate(ordered):
        t=regimes[key]['test'];adjusted=min(1,max(previous,(2-rank)*t['exact_two_sided_p']));previous=adjusted;t['holm_adjusted_p']=adjusted;t['confirmation_test_significant']=adjusted<.05;t['additional_sampling_permitted']=False;t['confirmation_permitted']=False
    out=dict(regimes=regimes,request_rows=rows,repeats=repeats,paired_output_checks=matches,
             limits='Platform clock intervention changes CPU,GPU,EMC together. CPU0 clock is a proxy, not worker-core frequency. Historical logs have no clocks; this cannot prove their past clock state. Reference monitors remain fixed in both cadences. This diagnostic uses the historical synthetic profile, not the real robot replay. p99 values are descriptive.')
    (ROOT/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v['test'] for k,v in regimes.items()},indent=2));print('Exact paired action matches',sum(x['exact_actions_match'] for x in matches),'/',len(matches))
    return out


if __name__=='__main__':analyse()
