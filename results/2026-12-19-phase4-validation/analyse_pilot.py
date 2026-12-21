"""Prespecified pilot analysis. Run once after both 100-request comparisons finish."""
import itertools
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).parent
PILOT=ROOT/'pilot'


def quantiles(values):
    x=np.asarray(values,dtype=float)
    q=np.quantile(x,[.5,.95,.99],method='linear')
    return dict(n=len(x),p50_ms=float(q[0]),p95_ms=float(q[1]),p99_ms=float(q[2]),
                max_ms=float(x.max()),p99_minus_p50_ms=float(q[2]-q[0]))


def paired_test(pairs):
    def statistic(on,off):
        return float(np.quantile(np.concatenate(on),.99,method='linear')-
                     np.quantile(np.concatenate(off),.99,method='linear'))
    observed=statistic([p[0] for p in pairs],[p[1] for p in pairs])
    null=[]
    for bits in itertools.product((0,1),repeat=len(pairs)):
        on=[p[b] for p,b in zip(pairs,bits,strict=True)]
        off=[p[1-b] for p,b in zip(pairs,bits,strict=True)]
        null.append(statistic(on,off))
    pvalue=sum(abs(s)>=abs(observed)-1e-10 for s in null)/len(null)
    return dict(effect_ms=observed,exact_two_sided_p=pvalue,randomizations=len(null))


def analyse():
    state=json.loads((PILOT/'progress.json').read_text())
    assert state['status']=='awaiting-prespecified-analysis', 'Do not make an interim significance decision'
    samples=[]; grouped={}; result={}; control={}; repeats=[]
    for entry in state['completed']:
        key=(entry['stack'],entry['pair'],entry['arm'])
        cfg=PILOT/'configs'/Path(entry['config']).name;cpu=json.loads(cfg.with_suffix('.cpu.json').read_text())
        warm=cpu['warmup_calls'];client=cpu['client_calls'][warm:]
        policy=cpu['policy_calls'][warm:];server=cpu['server_calls'][warm:]
        cell=PILOT/'runs'/Path(entry['cell_directory']).name;manifest=json.loads((cell/'manifest.json').read_text())
        records=[json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()]
        assert manifest['complete'] and len(records)==10 and len(client)==10
        assert all(r['outcome']=='ok' and r['t_engine_submit'] is not None and r['t_engine_ready'] is not None for r in records)
        ticks=manifest.get('control_ticks',[])
        control.setdefault((entry['stack'],entry['arm']),[]).extend(ticks)
        vals=[]
        for i,r in enumerate(records):
            engine=(r['t_engine_ready']-r['t_engine_submit'])*1000
            engine_cpu=(policy[i]['process_cpu_ns'] if entry['stack']=='B' else server[i]['boundary']['process_cpu_ns'])/1e6
            row=dict(stack=entry['stack'],pair=entry['pair'],arm=entry['arm'],req_id=r['req_id'],
                input_id=r['tile_id'],control_tick=r['control_tick'],engine_ms=engine,era=entry.get('era','original-window'),
                client_process_cpu_ms=client[i]['process_cpu_ns']/1e6,engine_process_cpu_ms=engine_cpu,
                engine_pid=(policy[i]['pid'] if entry['stack']=='B' else server[i]['boundary']['pid']),
                client_pid=client[i]['pid'],worker_queue_ms=(r['t_engine_start']-r['t_engine_submit'])*1000,
                return_to_loop_ms=((r['t_last_token']-r['t_engine_ready'])*1000 if entry['stack']=='B' else None),
                worker_cpu_ms=(policy[i]['worker_cpu_ns']/1e6 if policy else None),
                application_ms=(r['t_usable']-r['t_scheduled'])*1000,
                feeder_ms=(r['t_arrival']-r['t_scheduled'])*1000,
                before_engine_ms=(r['t_engine_submit']-r['t_send'])*1000,
                after_engine_ms=(r['t_usable']-r['t_engine_ready'])*1000,
                outside_policy_ms=((r['t_engine_start']-r['t_scheduled']+r['t_usable']-r['t_engine_ready'])*1000 if entry['stack']=='B' else None),
                deadline_scored=r['deadline'] is not None,
                deadline_slack_ms=((r['deadline']-r['t_usable'])*1000 if r['deadline'] is not None else None),
                missed=(r['deadline'] is not None and r['t_usable']>r['deadline']))
            samples.append(row);vals.append(engine)
        grouped[key]=np.array(vals)
        repeats.append(dict(stack=entry['stack'],pair=entry['pair'],arm=entry['arm'],era=entry.get('era','original-window'),
                            engine=quantiles(vals),input_ids=[r['tile_id'] for r in records]))
    for stack in ['A','B']:
        pairs=[(grouped[(stack,i,'on')],grouped[(stack,i,'off')]) for i in range(10)]
        test=paired_test(pairs)
        result[stack]=dict(test=test,conditions={})
        for arm in ['on','off']:
            rows=[r for r in samples if r['stack']==stack and r['arm']==arm]
            metrics=['engine_ms','client_process_cpu_ms','engine_process_cpu_ms','application_ms',
                     'feeder_ms','before_engine_ms','after_engine_ms']
            if stack=='B': metrics.extend(['worker_cpu_ms','worker_queue_ms','return_to_loop_ms','outside_policy_ms'])
            result[stack]['conditions'][arm]=dict(
                metrics={k:quantiles([r[k] for r in rows]) for k in metrics},
                scored_deadlines=sum(r['deadline_scored'] for r in rows),
                deadline_misses=sum(r['missed'] for r in rows),
                deadline_sensitivity_2ms=dict(
                    within_envelope=sum(r['deadline_scored'] and abs(r['deadline_slack_ms'])<=2 for r in rows),
                    misses_if_completion_2ms_earlier=sum(r['deadline_scored'] and r['deadline_slack_ms'] < -2 for r in rows),
                    misses_if_completion_2ms_later=sum(r['deadline_scored'] and r['deadline_slack_ms'] < 2 for r in rows)),
                independent_starts=10,
                same_process_for_client_and_engine=(stack=='B'))
            if stack=='B':
                priming=[r for r in rows if r['control_tick']==0]
                refills=[r for r in rows if r['control_tick']!=0]
                result[stack]['conditions'][arm]['priming']=dict(n=len(priming),engine=quantiles([r['engine_ms'] for r in priming]))
                result[stack]['conditions'][arm]['refills']=dict(n=len(refills),engine=quantiles([r['engine_ms'] for r in refills]))
                ticks=control[(stack,arm)];empty=sum(t['command'] is None for t in ticks)
                result[stack]['conditions'][arm]['control']=dict(
                    dispatch_ticks=len(ticks),empty_ticks=empty,nominal_stall_s=empty/30,
                    dispatch_lateness=quantiles([(t['dispatch']-t['scheduled'])*1000 for t in ticks]),
                    replay_observation_age=quantiles([(t['dispatch']-t['source_time'])*1000 for t in ticks if t['command'] is not None]))
    ordered=sorted(result,key=lambda k:result[k]['test']['exact_two_sided_p'])
    previous=0
    for rank,stack in enumerate(ordered):
        adjusted=min(1,max(previous,(len(ordered)-rank)*result[stack]['test']['exact_two_sided_p']))
        previous=adjusted
        result[stack]['test']['holm_adjusted_p']=adjusted
        result[stack]['test']['advance_to_200']=adjusted<.05
    out=dict(workloads=result,request_rows=samples,independent_start_summaries=repeats,
        p99_uncertainty='At n=100, an independent-sample distribution-free two-sided 95% population p99 interval has an unbounded upper endpoint. Correlation does not improve this guarantee. Randomization tests a paired-condition null, not absolute p99 precision.',
        interpretation='Gate applies only at 100. Additional 100, if permitted, are a separate confirmation set. Client and engine CPU intervals overlap in Stack B; never add their percentiles.')
    (PILOT/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v['test'] for k,v in result.items()},indent=2))
    return out


if __name__=='__main__':
    analyse()
