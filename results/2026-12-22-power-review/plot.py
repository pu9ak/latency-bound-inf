import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;rows=json.loads((R/'energy.json').read_text())['summary'];labels=[x['stack']+' / '+x['load'] for x in rows];fig,axes=plt.subplots(1,2,figsize=(11,4.7))
for i,x in enumerate(rows):
 color='#4775a8' if x['load']=='none' else '#d48b35';axes[0].barh(i,x['median_run_latency_ms'],color=color);axes[0].text(x['median_run_latency_ms']+40,i,f"{x['median_run_latency_ms']:.1f}",va='center',fontsize=9);value=x['rails']['board']['energy_per_answer_j'];axes[1].barh(i,value,color=color);axes[1].text(value+4,i,f'{value:.1f}',va='center',fontsize=9)
for ax in axes:ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
axes[0].set_title('Scored latency · median of run medians');axes[0].set_xlabel('Scheduled release to usable result (ms)');axes[0].set_xlim(0,max(x['median_run_latency_ms'] for x in rows)*1.2)
axes[1].set_title('Whole-board workload energy / answer');axes[1].set_xlabel('J per answered prediction');axes[1].set_xlim(0,max(x['rails']['board']['energy_per_answer_j'] for x in rows)*1.2)
fig.suptitle('One recorded mode: 120W · four starts per condition',fontweight='bold');fig.text(.02,.02,'A = satellite; B = robot. Load = dedicated compute co-runner. Board energy includes idle gaps and the co-runner.\nRobot priming is excluded from scored latency but included in whole-workload energy and answer counts. This is not S8.',fontsize=9);fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(R/'power-performance.png',dpi=180);plt.close(fig)
