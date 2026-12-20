"""Report independent confirmation without a pooled sequential significance test."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent
initial=json.loads((ROOT/'analysis.json').read_text());confirmation=json.loads((ROOT/'confirmation/analysis.json').read_text())
rows=initial['request_rows']+confirmation['request_rows'];summary=dict(total_per_condition=200,measured_requests=len(rows),additional_sampling_permitted=False,tests={},conditions={},paired_output_matches=sum(x['exact_actions_match'] for d in [initial,confirmation] for x in d['paired_output_checks']),paired_outputs=400)
for regime in ['default','pinned']:
    a=initial['regimes'][regime]['test'];b=confirmation['regimes'][regime]['test'];replicated=a['effect_ms']*b['effect_ms']>0 and b['holm_adjusted_p']<.05
    summary['tests'][regime]=dict(initial=a,confirmation={k:v for k,v in b.items() if k!='confirmation_permitted'},same_direction=a['effect_ms']*b['effect_ms']>0,replicated=replicated)
    for arm in ['back-to-back','one-hz']:
        vals=[r['engine_ms'] for r in rows if r['regime']==regime and r['cadence']==arm];assert len(vals)==200;q=np.quantile(vals,[.5,.95,.99,1],method='linear')
        summary['conditions'][regime+'/'+arm]=dict(n=200,p50=float(q[0]),p95=float(q[1]),p99=float(q[2]),maximum=float(q[3]),p99_minus_p50=float(q[2]-q[0]))
summary['interpretation']='Large default-clock cadence effect replicates; small fixed-clock residual does not pass confirmation. Platform pinning changes CPU,GPU,EMC together, so GPU-only causation and historical clock state remain unproven. Combined200 quantiles are descriptive only.'
(ROOT/'final-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(9,5));x=np.arange(2);width=.33
for dx,d,label,color in [(-width/2,initial,'Initial 100 per condition','#2563eb'),(width/2,confirmation,'Independent 100 confirmation','#d97706')]:
    vals=[d['regimes'][r]['test']['effect_ms'] for r in ['default','pinned']];bars=ax.bar(x+dx,vals,width,color=color,label=label)
    ax.bar_label(bars,labels=[f'{v:.2f} ms' for v in vals],padding=4,fontsize=12)
ax.set(xticks=x,xticklabels=['Default platform clocks','Fixed platform clocks'],ylabel='Median inference increase at 1 Hz (ms)',ylim=(0,100));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.legend(loc='upper right',fontsize=10)
fig.suptitle('Idle-gap slowdown: independent confirmation',fontsize=18,fontweight='bold')
fig.text(.03,.015,'Matched inputs and seeds. Fixed treatment pins CPU, GPU and memory together.\nThe ~80 ms effect replicates; the small fixed-clock residual does not. No pooled p-value.',fontsize=10)
fig.tight_layout(rect=(0,.10,1,.91));(ROOT/'figures').mkdir(exist_ok=True)
fig.savefig(ROOT/'figures/confirmation-effect.png',dpi=180,bbox_inches='tight');fig.savefig(ROOT/'figures/confirmation-effect.svg',bbox_inches='tight');plt.close(fig)
p=ROOT/'README.md';base=(ROOT/'initial-report.md').read_text();prefix='''# Issue 4 completed: the idle-gap test

**The large slowdown reproduces under default clocks and mostly disappears with fixed platform clocks.**
The independent confirmation finds an increase of **78.42 ms** at 1 Hz, versus **0.98 ms** with fixed clocks.
The former replicates statistically; the latter does not. This supports a platform-clock contribution, not a GPU-only mechanism.

![Independent confirmation](figures/confirmation-effect.png)

| Clock policy | Initial median cadence difference | Initial adjusted p | Confirmation difference | Confirmation adjusted p | Result |
| --- | ---: | ---: | ---: | ---: | --- |
'''
for r,v in summary['tests'].items():
    a=v['initial'];b=v['confirmation'];prefix+=f"| {r} | {a['effect_ms']:+.3f} ms | {a['holm_adjusted_p']:.5f} | {b['effect_ms']:+.3f} ms | {b['holm_adjusted_p']:.5f} | {'Replicated' if v['replicated'] else 'Residual not confirmed'} |\n"
prefix+='''
Both initial contrasts passed the prespecified gate, so a separate 100-request confirmation set was collected for each condition.
There are **200 measured requests per clock/cadence condition, 800 measured requests total**, across forty fresh model processes.
All **400 matched input pairs return bit-identical action arrays**. No further sampling is permitted by this protocol.
The confirmation is analyzed independently; combined 200-request percentiles below are descriptive, with no pooled sequential p-value.

| Clock policy / cadence | N | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
for key,q in summary['conditions'].items():prefix+=f"| {key} | 200 | {q['p50']:.3f} | {q['p95']:.3f} | {q['p99']:.3f} | {q['maximum']:.3f} |\n"
prefix+='''
Reproduce the final view with `analyse.py`, `confirmation/analyse.py`, `render.py`, then `finalize.py`. The finalizer uses the saved initial methods and is idempotent.

[Final decision](final-summary.json) · [Independent confirmation data](confirmation/) · [Confirmation analysis](confirmation/analysis.json)

The original historical log has no clock readings, so its past cause remains unknowable.
This new matched test resolves the requested current-system check: clocks must be recorded and their policy held fixed when comparing cadences.
No harness rewrite is justified by this observation. Both stages verified restoration of the original clock policies and CPU idle settings.
The `preprocess`, `inference` and `postprocess` fields are synchronized host-stage durations, not pure GPU kernel time.

## Initial discovery set and methods

'''
base=base.replace('# Issue 4: controlled SmolVLA idle-gap validation\n\n','',1)
p.write_text(prefix+base)
print(json.dumps(summary['tests'],indent=2));print('Final counts',summary['measured_requests'],summary['paired_output_matches'])
