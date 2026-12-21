from pathlib import Path
import csv,collections,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).parent;rows=list(csv.DictReader((r/'cpu-check/timing.csv').open()));idx={(x['arm'],x['block'],x['req']):x for x in rows}
fig,axes=plt.subplots(1,2,figsize=(12,4.8));colors=['#4775a8','#d48b35']
for offset,(arm,label,color) in enumerate(zip(['BC','BM'],['Arithmetic workers','Copy workers'],colors)):
 values=[statistics.mean(float(x[k]) for x in rows if x['arm']==arm) for k in ['call_ms','thread_ms']]
 axes[0].bar([-.18+offset*.36,.82+offset*.36],values,width=.32,label=label,color=color)
 for i,v in enumerate(values):axes[0].text(i-.18+offset*.36,v+2,f'{v:.1f}',ha='center',fontsize=10)
axes[0].set_xticks([0,1],['Policy elapsed','Policy thread CPU']);axes[0].set_ylabel('Mean per refill (ms)');axes[0].set_ylim(0,240);axes[0].legend(frameon=False,fontsize=9);axes[0].set_title('More CPU time accompanies slower calls')
changes=collections.Counter(int(idx['BM',b,n]['first_use_tick'])-int(idx['BC',b,n]['first_use_tick']) for a,b,n in idx if a=='BC')
xs=[-1,0,1,2];bars=axes[1].bar(xs,[changes[x] for x in xs],color=['#228776','#71869b','#d48b35','#b75e39'])
axes[1].bar_label(bars,padding=3);axes[1].set_xticks(xs,['1 tick earlier','Same tick','1 tick later','2 ticks later'],rotation=15);axes[1].set_ylabel('Matched refill pairs');axes[1].set_ylim(0,53);axes[1].set_title('Identical actions became usable at different ticks')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
fig.suptitle('SmolVLA: 90 matched refills across 10 episodes',fontweight='bold',fontsize=15)
fig.text(.03,.025,'Post-hoc background-observational comparison. All 90 action hashes match.\nCPU execution can overlap GPU work; these bars do not identify causal CPU/GPU fractions or a population p99.',fontsize=9)
fig.tight_layout(rect=(0,.12,1,.95));fig.savefig(r/'cpu-followup.png',dpi=180);plt.close(fig)
