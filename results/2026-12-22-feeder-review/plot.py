from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;d=json.loads((R/'summary.json').read_text());selected=[x for x in d['groups'] if x['source']=='off'];fig,axes=plt.subplots(1,2,figsize=(11,4.7))
for ax,field,title in zip(axes,['arrival','dispatch'],['Request arrival lateness','Robot action-dispatch lateness']):
 rows=[x for x in selected if x[field]];labels=[('Satellite' if x['stack']=='A' else 'Robot')+' / '+('compute load' if x['load']=='compute' else 'no added load') for x in rows];positions=list(range(len(rows)))
 ax.barh(positions,[x[field]['p99_ms'] for x in rows],height=.5,color='#4775a8',label='Observed p99');ax.scatter([x[field]['max_ms'] for x in rows],positions,color='#d48b35',s=45,label='Maximum',zorder=3);ax.set_yticks(positions,labels);ax.invert_yaxis();ax.set_xlabel('Lateness from nominal time (ms)');ax.set_title(title);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
 for y,x in zip(positions,rows):ax.annotate(f"{x[field]['max_ms']:.2f}",(x[field]['max_ms'],y),xytext=(7,0),textcoords='offset points',va='center',fontsize=9)
 ax.set_xlim(0,max(x[field]['max_ms'] for x in rows)*1.3)
axes[1].legend(frameon=False,fontsize=9);fig.suptitle('Optional monitors off · four independent starts per condition',fontweight='bold');fig.text(.02,.02,'Arrival and action dispatch are different events. All monitor settings remain in the raw audit.\nNo empty dispatch ticks or scored deadline misses were observed; this is not a hard real-time guarantee.',fontsize=9);fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(R/'lateness.png',dpi=180);plt.close(fig)
