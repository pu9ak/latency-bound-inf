"""Figures and review tables derived from raw matched idle-gap blocks."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;a=json.loads((ROOT/'analysis.json').read_text());rows=a['request_rows'];regimes=a['regimes'];out=ROOT/'figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
colors={'back-to-back':'#2563eb','one-hz':'#d97706'}


def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)


fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,regime in zip(axes,['default','pinned'],strict=True):
    for cadence in ['back-to-back','one-hz']:
        vals=np.sort([r['engine_ms'] for r in rows if r['regime']==regime and r['cadence']==cadence])
        ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',lw=2,color=colors[cadence],label=cadence)
    ax.set(title='Default platform clocks' if regime=='default' else 'Fixed platform clocks',xlabel='Decoded submission → complete CPU actions (ms)',ylabel='Fraction of requests',ylim=(0,1.02));ax.grid(alpha=.18);ax.legend(loc='lower right')
fig.suptitle('SmolVLA idle-gap comparison · 100 requests per condition',fontsize=18,fontweight='bold')
fig.text(.04,.01,'Matched historical synthetic observations and RNG seed. Fixed clocks change CPU, GPU and memory together.',fontsize=10)
fig.tight_layout(rect=(0,.06,1,.92));save(fig,'engine-distributions')
fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,regime in zip(axes,['default','pinned'],strict=True):
    for cadence in ['back-to-back','one-hz']:
        r=[x for x in rows if x['regime']==regime and x['cadence']==cadence]
        ax.scatter([x['send_gpu_mhz'] for x in r],[x['engine_ms'] for x in r],color=colors[cadence],label=cadence,alpha=.65,s=22)
    ax.set(title='Default platform clocks' if regime=='default' else 'Fixed platform clocks',xlabel='GPU clock immediately before submission (MHz)',ylabel='Engine elapsed time (ms)');ax.grid(alpha=.18);ax.legend()
fig.suptitle('Recorded submission clock and inference time',fontsize=18,fontweight='bold')
fig.text(.04,.01,'Each dot is one measured request. Association does not isolate a GPU-only mechanism; CPU and memory clocks also change.',fontsize=10)
fig.tight_layout(rect=(0,.06,1,.92));save(fig,'clock-at-submit')
header=['Clock policy','Cadence','N','p50','p95','p99','Max','p99 − p50'];body=[]
for regime in ['default','pinned']:
    for cadence in ['back-to-back','one-hz']:
        q=regimes[regime]['conditions'][cadence]['metrics']['engine_ms'];body.append([regime,cadence,str(q['n']),*[f'{q[k]:.3f}' for k in ['p50','p95','p99','maximum','p99_minus_p50']]])
fig,ax=plt.subplots(figsize=(13,5));fig.subplots_adjust(top=.77,bottom=.13);ax.axis('off');fig.suptitle('Inference time by cadence and clock policy',fontsize=20,fontweight='bold')
ax.set_title('Milliseconds per request · ten independent paired starts per policy',fontsize=12,pad=22)
t=ax.table(cellText=body,colLabels=header,cellLoc='right',colWidths=[.12,.16,.06,.12,.12,.12,.12,.16],loc='center');t.auto_set_font_size(False);t.set_fontsize(12);t.scale(1,2.8)
for (i,j),c in t.get_celld().items():
    c.set_edgecolor('white');c.set_facecolor('#17324d' if i==0 else '#f0f4f8' if i%2 else '#fff')
    if i==0:c.set_text_props(color='white',weight='bold')
    if j==5:c.set_text_props(weight='bold')
fig.text(.02,.01,'Descriptive sample percentiles. The prespecified primary contrast is the median cadence difference, not a population p99 bound.',fontsize=10)
save(fig,'inference-table')
with (ROOT/'request-metrics.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
summary=['# Issue 4: controlled SmolVLA idle-gap validation','',
'This diagnostic tests the historical synthetic input profile: three 256 × 256 RGB observations, six state values and the original task. It does not replace the approved real SO-100 research workload. The checkpoint is pinned to an offline snapshot. Both cadence arms receive identical inputs and RNG seeds.', '',
'![Inference table](figures/inference-table.png)', '',
'| Platform clock policy | Median difference, 1 Hz minus back-to-back | Exact paired p | Holm-adjusted p | Confirmation permitted |',
'| --- | ---: | ---: | ---: | --- |']
for regime,v in regimes.items():
    t=v['test'];summary.append(f"| {regime} | {t['effect_ms']:+.3f} ms | {t['exact_two_sided_p']:.5f} | {t['holm_adjusted_p']:.5f} | {'Yes; separate confirmation set' if t['confirmation_permitted'] else 'No; stop at 100'} |")
summary += ['', 'The contrast was specified before measurement because the historical observation compared median latency at 1 Hz with back-to-back inference. Whole-block label exchange preserves within-start dependence. Holm correction covers both clock-policy contrasts. p95/p99 and maxima are secondary descriptive outcomes.', '',
'![Engine distributions](figures/engine-distributions.png)', '',
'![Submission clocks](figures/clock-at-submit.png)', '',
'| Clock policy | Cadence | Client-process CPU p99 (ms) | Worker-thread CPU p99 (ms) | GPU clock at send median (MHz) |', '| --- | --- | ---: | ---: | ---: |']
for regime,v in regimes.items():
    for cadence,c in v['conditions'].items():
        m=c['metrics'];summary.append(f"| {regime} | {cadence} | {m['process_cpu_ms']['p99']:.3f} | {m['worker_cpu_ms']['p99']:.3f} | {m['send_gpu_mhz']['p50']:.1f} |")
checks=a['paired_output_checks'];matched=sum(x['exact_actions_match'] for x in checks);largest=max(x['max_abs_action_difference'] for x in checks)
summary += ['', f'Paired output arrays match exactly in {matched}/{len(checks)} input pairs. Largest absolute action difference is {largest:.9g}. Full measured 50 × 6 arrays are retained in raw records.', '',
'## Interpretation limits', '',
'- The pinning command changes CPU, GPU and EMC clocks together. The test can establish a platform-clock effect, not a GPU-only mechanism.',
'- CPU0 frequency is a proxy, not a measurement of the policy worker core.',
'- The original historical SmolVLA logs have no clock samples. Current controlled evidence cannot prove those past hardware states.',
'- Fixed reference monitoring is present in both cadence arms. It is not certified observation-free.',
'- These diagnostic cadences do not implement the robot action queue. A 1-second cutoff is diagnostic; back-to-back calls have no application deadline.',
'- Default and pinned treatments use recorded actual settings. Clock restoration is checked against all captured clock policies and CPU idle settings.',
'- Complete inference timestamps and failures are retained. Profiling is absent from these measured blocks.', '',
'## Raw evidence and reproduction', '',
'- [Protocol and randomized order](protocol.json)',
'- [Raw paired blocks, action arrays and logs](runs/)',
'- [Per-request metrics CSV](request-metrics.csv)',
'- [Statistics and independent-start summaries](analysis.json)',
'- [Continuous GPU utilization and clocks](reference-gpu.jsonl)',
'- [GPU process reference](reference-processes.jsonl)',
'- [20-second preflight](preflight.json)',
'- [Clock commands and actual states](clock-commands.jsonl)',
'- [Final restoration and completeness](progress.json)',
'- [Functional clock control](functional-clock-control.json)',
'- [Reporter/sweep regressions](report-sweep-regression.txt)',
'- [Collector](run_block.py) and [bounded orchestration](run_campaign.py)', '',
'From the repository root, with this bundle at results/2026-12-19-smolvla-idle-gap:', '',
'```sh',
'uv run python results/2026-12-19-smolvla-idle-gap/analyse.py',
'uv run python results/2026-12-19-smolvla-idle-gap/render.py',
'```', '',
'Do not replay run_campaign.py into this saved folder. Use a new output root, a fresh GPU lease, a verified clock backup and the recorded LeRobot environment. The exact loader uses the frozen harness path in the protocol. Native inputs, precision and full policy configuration are saved per block.', '',
'The initial functional attempt failed before model loading because the config loader received a string rather than Path. Its log is preserved under attempts. It contributes no inference requests. The corrected functional smoke is separate from all measured percentiles.']
(ROOT/'README.md').write_text('\n'.join(summary)+'\n')
print('Rendered review tables, ECDFs, clock scatter and raw metric CSV.')
