"""Readable CPU table, engine distributions and matched-input CPU comparison."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).parent
out=json.loads((ROOT/'pilot/analysis.json').read_text())
rows=out['request_rows']; workloads=out['workloads']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
COLORS={'off':'#2563eb','on':'#d97706'}
figures=ROOT/'figures';figures.mkdir(exist_ok=True)


def save(fig,name):
    fig.savefig(figures/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(figures/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)


# A table makes exact CPU percentiles readable without incompatible axis scales.
head=['Process / interval','Monitors','N','p50','p95','p99','Max','p99 − p50']
body=[]
for stack,key,label in [('A','client_process_cpu_ms','A · Python client\nsend → reply'),
                         ('A','engine_process_cpu_ms','A · llama-server\ndecoded input → output'),
                         ('B','client_process_cpu_ms','B · Python policy + harness\nsend → reply')]:
    for arm in ['off','on']:
        q=workloads[stack]['conditions'][arm]['metrics'][key]
        body.append([label,arm,str(q['n']),*[f'{q[k]:.3f}' for k in ['p50_ms','p95_ms','p99_ms','max_ms','p99_minus_p50_ms']]])
with (figures/'cpu-by-process.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(head);writer.writerows(body)
fig,ax=plt.subplots(figsize=(16,7));ax.axis('off')
fig.suptitle('CPU execution time by process role',fontsize=23,fontweight='bold',y=.99)
ax.set_title('Milliseconds per measured request · 100 requests per condition · 10 fresh starts',fontsize=14,pad=20)
t=ax.table(cellText=body,colLabels=head,cellLoc='right',colWidths=[.35,.08,.05,.10,.10,.10,.10,.12],loc='center')
t.auto_set_font_size(False);t.set_fontsize(14);t.scale(1,3.8)
for (r,c),cell in t.get_celld().items():
    cell.set_edgecolor('white')
    if r==0:cell.set_facecolor('#17324d');cell.set_text_props(color='white',weight='bold')
    else:cell.set_facecolor('#f0f4f8' if r%2 else '#ffffff')
    if c==0:cell.set_text_props(ha='left')
    if c==5:cell.set_text_props(weight='bold')
fig.text(.03,.02,'CPU time counts scheduled execution, including active runtime polling; it excludes sleep and descheduling.\nStack B contains both model and harness in one process.\nIntervals differ by role; do not add their p99 values. These are descriptive p99 estimates, not precision guarantees.',fontsize=12)
save(fig,'cpu-by-process')

fig,axes=plt.subplots(1,2,figsize=(13,5.5))
for ax,stack,title in zip(axes,['A','B'],['Satellite · Gemma 3 4B','Robot · SmolVLA'],strict=True):
    for arm in ['off','on']:
        x=np.sort([r['engine_ms'] for r in rows if r['stack']==stack and r['arm']==arm])
        ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',color=COLORS[arm],lw=2,label='Monitors '+arm)
    ax.set(title=title,xlabel='Decoded submission → CPU output (ms)',ylabel='Fraction of requests',ylim=(0,1.02))
    ax.grid(alpha=.18);ax.legend(loc='lower right')
fig.suptitle('Engine latency · 100 requests per condition',fontsize=20,fontweight='bold')
fig.text(.05,.01,'Fixed reference monitoring runs in both arms. Recorded shared-host conditions; no isolated-baseline claim.',fontsize=11)
fig.tight_layout(rect=(0,.05,1,.92));save(fig,'engine-distributions')

# Each fast/slow pair has exactly the same tile and input position.
lookup={(r['pair'],r['req_id'],r['arm']):r for r in rows if r['stack']=='A'}
fast=[];slow=[]
for pair in range(10):
    for i in range(10):
        a,b=lookup[(pair,i,'off')],lookup[(pair,i,'on')]
        assert a['input_id']==b['input_id']
        first,last=sorted([a,b],key=lambda r:r['engine_ms']);fast.append(first);slow.append(last)
fig,axes=plt.subplots(1,2,figsize=(12,5.7))
for ax,key,title in zip(axes,['client_process_cpu_ms','engine_process_cpu_ms'],['Python client CPU','llama-server engine CPU'],strict=True):
    for x,group,color in [(0,fast,'#0f766e'),(1,slow,'#7c3aed')]:
        values=[r[key] for r in group];median,p99=np.quantile(values,[.5,.99],method='linear')
        ax.bar(x,median,width=.5,color=color,alpha=.8)
        ax.plot([x,x],[median,p99],color=color,lw=2)
        ax.scatter([x],[p99],color=color,s=65,zorder=3)
        ax.annotate(f'p99 {p99:.3f}',(x,p99),xytext=(0,10),textcoords='offset points',ha='center',fontsize=12)
    ax.set(title=title,ylabel='CPU execution per request (ms)',xticks=[0,1],xticklabels=['Faster member','Slower member'])
    ax.margins(y=.25);ax.grid(axis='y',alpha=.18)
fig.suptitle('Matched satellite inputs: faster vs. slower engine call',fontsize=19,fontweight='bold')
fig.text(.04,.015,'100 matched-input pairs. Bar = median; dot = descriptive p99. Monitor arms are pooled for this view.\nThis shows association, not a causal CPU attribution. Python and server measurements use their stated intervals.',fontsize=11)
fig.tight_layout(rect=(0,.08,1,.91));save(fig,'matched-input-cpu')

summary=['# Phase 4 pilot results','',
'Each workload has 100 measured inference requests per condition across ten paired fresh-process starts. The two conditions enable or disable all optional monitors. Fixed reference monitoring and CPU meters run in both. These are observations under recorded shared-host activity, not an isolated-baseline comparison.','',
'The first attempt was interrupted by a GPU handoff. Three cells (30 measured requests) and an incomplete warmup are retained separately in attempt-1. Their whole matched pairs were excluded by ownership/clock provenance, without examining latency effects. The resumed collection completes the original 100 eligible requests per condition; it is not a statistical extension to 200.', '',
'Satellite results contain five paired starts from the earlier observed-background window and five after the renewed handoff. Treat the pooled result as this recorded mixture, not a single isolated population. Robot results are from the earlier window.', '',
'![CPU execution by process](figures/cpu-by-process.png)','',
'| Workload | Engine p99 difference, on − off (ms) | Exact paired p | Holm-adjusted p | Gate to 200 |',
'| --- | ---: | ---: | ---: | --- |']
for stack,label in [('A','Satellite'),('B','Robot')]:
    t=workloads[stack]['test'];summary.append(f"| {label} | {t['effect_ms']:.3f} | {t['exact_two_sided_p']:.5f} | {t['holm_adjusted_p']:.5f} | {'Permitted; confirmation required' if t['advance_to_200'] else 'Stop at 100'} |")
summary += ['', '| Workload | Optional monitors | Scored deadlines | Misses | Empty control ticks |', '| --- | --- | ---: | ---: | ---: |']
for stack,label in [('A','Satellite'),('B','Robot refills')]:
    for arm in ['off','on']:
        cond=workloads[stack]['conditions'][arm]
        empty=cond.get('control',{}).get('empty_ticks','—')
        summary.append(f"| {label} | {arm} | {cond['scored_deadlines']} | {cond['deadline_misses']} | {empty} |")
summary += ['', 'Satellite deadlines use scheduled release +20 s, an experimental next-capture cutoff. Robot refills use the remaining-buffer cutoff. Dispatch counts and lateness are separate from refill completion. Warmups and queue priming have no scored application deadline.', '', '| Robot elapsed component | Optional monitors off p99 (ms) | Optional monitors on p99 (ms) |',
'| --- | ---: | ---: |']
for key,label in [('outside_policy_ms','Outside policy worker, including validation'),('worker_queue_ms','Worker queue'),('return_to_loop_ms','Worker return to event loop'),('feeder_ms','Feeder lateness')]:
    off=workloads['B']['conditions']['off']['metrics'][key]['p99_ms'];on=workloads['B']['conditions']['on']['metrics'][key]['p99_ms']
    summary.append(f'| {label} | {off:.3f} | {on:.3f} |')
summary += ['', 'Outside-policy elapsed is computed per request from timestamps, then summarized. It includes wake-up, dispatch, handoff and validation. It does not measure monitoring effects inside the policy interval. Its p99 is not a sum of component p99 values.', '', 'Robot counts include ten queue-priming predictions and ninety refill predictions in each condition. Their summaries remain separate in the raw analysis. The prespecified primary test uses all 100 measured predictions; only refills have queue deadlines.', '', 'The primary test is a two-sided whole-run label randomization of the engine p99 difference. All 1,024 swaps preserve within-run dependence. Holm correction covers the two workload comparisons at family alpha 0.05. Any additional 100 requests are separate confirmation data. A non-significant result is not evidence of equivalence.', '',
'At 100 requests, a distribution-free two-sided 95% population p99 interval has an unbounded upper endpoint even for independent samples. These measurements do not establish the approved 5 ms p99 precision target. The 2 ms apparatus target and 20 ms effect of interest remain soft targets, not automatic pass/fail rules.', '',
'![Engine distributions](figures/engine-distributions.png)','',
'![Matched-input CPU comparison](figures/matched-input-cpu.png)','',
'The CPU intervals differ by process role. Server CPU covers decoded input through output generation. Python client CPU covers send through reply, including concurrent Python threads. Stack B runs policy and harness in one Python process, so its client and engine counters overlap. Do not add process p99 values. Blocking waits are excluded from CPU execution, but active GPU polling consumes CPU. CPU-time growth alone does not establish that CPU work caused the latency tail.', '',
'## Reproduction and raw evidence','',
'- [Prespecified protocol](pilot/protocol.json)',
'- [Final sample-size decision](pilot/decision.json)',
'- [Portable raw CSV tables](tables)',
'- [Recorded dependency versions](dependency-versions.json)',
'- [Per-request metrics and test output](pilot/analysis.json)',
'- [Configurations, logs and CPU-meter sidecars](pilot/configs)',
'- [Raw cells and dispatch histories](pilot/runs)',
'- [Progress and exact commands](pilot/progress.json)',
'- [Pilot provenance](pilot/metadata.json)',
'- [Independent audit of all 5,500 pilot dispatch decisions](pilot-outcome-audit.json)',
'- [Input and offline checkpoint fingerprints](input-checkpoint-fingerprints.json)',
'- [Offline and live reproduction instructions](REPRODUCE.md)',
'- [Earlier functional fault injection and independent 300-tick oracle](prior-functional/README.md)',
'- [CPU delay consistency checks](delay-reference.json)',
'- [Independent robot CUDA completion audit](trace-audit.json)',
'- [Independent satellite CUDA completion audit](satellite-trace-audit.json)',
'- [Resumed collection, exclusions and handoff guard](pilot/resume-protocol.json)',
'- [Resumed source and runtime-library provenance](pilot/metadata-resume.json)',
'- [Model and projector hashes](model-sha256.json)',
'- [Trace audit source](audit_trace.py)',
'- [Campaign source](campaign.py)',
'- [Cell and CPU-meter source](run_pilot_cell.py)',
'- [Statistical analysis source](analyse_pilot.py)', '',
'Reproduction uses the recorded Thor paths, pinned dataset revision, model hashes and private llama.cpp patch. Do not replay the campaign into an existing output folder. Copy the experiment sources to a fresh artifact root and update the paths explicitly. No issue is closed by this report.']
probe=json.loads((ROOT/'process-query-cost.json').read_text())
summary += ['', '## Co-tenant query CPU calibration', '',
'This separate diagnostic measures 100 completed discovery queries. It does not add inference samples. Values are CPU time per query, not per inference.', '',
'| Query component | p50 (ms) | p99 (ms) | Maximum (ms) |', '| --- | ---: | ---: | ---: |']
for key,scale,label in [('child_cpu_us',1000,'nvidia-smi discovery child'),('python_cpu_ns',1e6,'Python caller'),('elapsed_ns',1e6,'Query elapsed, including waiting')]:
    x=np.array([r[key]/scale for r in probe['rows']]);q=np.quantile(x,[.5,.99],method='linear')
    summary.append(f'| {label} | {q[0]:.3f} | {q[1]:.3f} | {x.max():.3f} |')
summary += ['', 'Persistent streaming samplers were not metered per inference. This standalone discovery calibration cannot substitute for their CPU p99. The consumer does not await discovery queries.']


# Secondary summaries disclose differences between collection windows without
# changing the prespecified pooled statistic or treating windows as randomized.
summary += ['', '## Collection windows and independent starts', '',
'These descriptive summaries expose the two satellite windows. Inputs and background conditions differ between windows, so their difference is not a contention effect.', '',
'| Window | Workload | Optional monitors | Requests | Engine p50 (ms) | Engine p99 (ms) |',
'| --- | --- | --- | ---: | ---: | ---: |']
for stack in ['A','B']:
    for era in sorted({r['era'] for r in rows if r['stack']==stack}):
        for arm in ['off','on']:
            vals=[r['engine_ms'] for r in rows if r['stack']==stack and r['era']==era and r['arm']==arm]
            q=np.quantile(vals,[.5,.99],method='linear')
            summary.append(f'| {era} | {stack} | {arm} | {len(vals)} | {q[0]:.3f} | {q[1]:.3f} |')
summary += ['', '| Workload | Optional monitors | Fresh starts | Range of start medians (ms) | Range of start maxima (ms) |',
'| --- | --- | ---: | ---: | ---: |']
for stack in ['A','B']:
    for arm in ['off','on']:
        starts=[r['engine'] for r in out['independent_start_summaries'] if r['stack']==stack and r['arm']==arm]
        med=[r['p50_ms'] for r in starts];maxima=[r['max_ms'] for r in starts]
        summary.append(f'| {stack} | {arm} | {len(starts)} | {min(med):.3f}–{max(med):.3f} | {min(maxima):.3f}–{max(maxima):.3f} |')
summary += ['', 'Each start has ten requests. Its maximum is shown as a descriptive repeat outcome, not a precise per-start population p99.', '',
'## Remaining checks', '',
'- Individual monitor sources were not isolated; the comparison switches all four together.',
'- Fixed reference monitoring remains in both conditions; absolute observer-free overhead is unknown.',
'- No randomized uncontended versus deliberately contended comparison was collected.',
'- Scheduler samples do not distinguish runnable delay from blocking on this host.',
'- SmolVLA diffusion randomness was not explicitly pinned. Input pairs match; identical output trajectories are not guaranteed.',
'- The CPU counters include model runtime and active polling. They do not isolate all harness overhead or justify a language rewrite.',
'- Full Phase 4 and issue closure remain open for these missing acceptance checks.']

summary += ['', '## Deadline sensitivity to the soft 2 ms envelope', '',
'This is a sensitivity calculation, not evidence that actual apparatus error is bounded by 2 ms. Raw deadline verdicts remain unchanged.', '',
'| Workload | Monitors | Scored | Within 2 ms of cutoff | Misses if completion shifted −2 / +2 ms |',
'| --- | --- | ---: | ---: | ---: |']
for stack in ['A','B']:
    for arm in ['off','on']:
        cond=workloads[stack]['conditions'][arm];v=cond['deadline_sensitivity_2ms']
        summary.append(f"| {stack} | {arm} | {cond['scored_deadlines']} | {v['within_envelope']} | {v['misses_if_completion_2ms_earlier']} / {v['misses_if_completion_2ms_later']} |")

summary += ['', '## Diagnostic CPU flame graphs', '',
'Widths are actual on-CPU sample counts, not unprofiled milliseconds. Consecutive frames within one module are collapsed for readability. All stacks contain at least one unresolved or incomplete frame. Raw symbols and unresolved frames remain in the linked JSON; function-level attribution is incomplete.', '',
'![Robot sampled CPU module stacks](figures/robot-cpu-flame.png)', '',
'[Robot raw stacks](figures/robot-cpu-flame.json): 2,800 samples across four fully captured policy calls. The initial profiler-start call is excluded from this sampled view.', '',
'![Satellite client sampled CPU module stacks](figures/satellite-cpu-flame.png)', '',
'[Satellite client raw stacks](figures/satellite-cpu-flame.json): 49 samples across two send-to-reply calls. The native server has zero CPU stack samples in this capture; no server flame graph or function-level variance claim is available. Its separate CUDA completion audit is valid. Neither flame graph identifies the unprofiled p99 request causally.']

summary += ['', '## Reading the CPU and latency tails', '',
'The satellite client CPU p99 rises from 7.568 ms with optional monitors off to 74.044 ms with them on. The counters include concurrent sampler threads during send-to-reply. Server CPU p99 is 74.430 versus 76.276 ms. These intervals differ; their percentiles cannot be added.', '',
'Robot process CPU p99 is 312.563 versus 335.870 ms, while outside-policy elapsed p99 is 2.257 versus 2.171 ms. Process CPU sums execution across threads, so it can exceed elapsed time. The latter metric does not include observer effects inside the policy call and does not prove the total 2 ms apparatus target.', '',
'The satellite engine p99 point estimate is lower with monitors on (1,717.544 versus 1,890.266 ms). This does not establish that monitoring reduced latency: the paired p-value is 1.0. The largest off-arm requests all belong to paired start 0; the largest on-arm requests belong to start 1. Whole-run randomization retains those clustered tails. Input format and native build are fixed across arms; no compression optimization is tested here. The causal source of those engine tails remains unresolved.', '',
'| Satellite tail | Pair | Request | Tile | Engine elapsed (ms) | Client CPU (ms) | Server CPU (ms) |',
'| --- | ---: | ---: | --- | ---: | ---: | ---: |']
for arm in ['off','on']:
    tail=sorted([r for r in rows if r['stack']=='A' and r['arm']==arm],key=lambda r:r['engine_ms'],reverse=True)[:3]
    for r in tail:
        summary.append(f"| {arm} | {r['pair']} | {r['req_id']} | {r['input_id']} | {r['engine_ms']:.3f} | {r['client_process_cpu_ms']:.3f} | {r['engine_process_cpu_ms']:.3f} |")
summary += ['', 'These unprofiled tail requests have CPU counters and background telemetry, but no request-specific CUDA trace. The separate completion traces validate hooks, not the cause of these particular tails. Retain Python provisionally; isolate the monitor source before considering a native rewrite.']

summary += ['', 'The independent pilot oracle checks all 200 satellite labels and 5,500 robot dispatch decisions against nominal action cutoffs, source order and action horizons. All checks pass. A refill installed after a tick’s nominal cutoff cannot replace that tick, even if dispatch wakes later. This verifies replay semantics; it does not validate physical robot safety or unrecorded full prediction tensors.', '',
'After the runtime campaign, reporting-only changes preserve measurement scope in cells.csv and expose explicit inference intervals separately from application latency. Legacy records retain unknown engine intervals. The full pre-reporting suite passed 336 tests; the final reporting/collector/analysis subset passed 47 tests. The counts overlap.']

# Put exact engine percentiles beside the comparison, rather than making the
# reader infer them from an ECDF. These are descriptive sample quantiles.
engine_table=['| Workload | Monitors | N | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | p99 − p50 (ms) |',
'| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for stack,label in [('A','Satellite'),('B','Robot')]:
    for arm in ['off','on']:
        q=workloads[stack]['conditions'][arm]['metrics']['engine_ms']
        values=' | '.join(f'{q[k]:.3f}' for k in ['p50_ms','p95_ms','p99_ms','max_ms','p99_minus_p50_ms'])
        engine_table.append(f"| {label} | {arm} | {q['n']} | {values} |")
pos=next(i for i,line in enumerate(summary) if line.startswith('| Workload | Engine p99 difference'))
summary[pos:pos]=engine_table+['', '[Download the CPU process table as CSV](figures/cpu-by-process.csv).', '']
(ROOT/'README.md').write_text('\n'.join(summary)+'\n')
print('Rendered CPU and engine tables, distributions, matched-input chart and review report.')
