import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).parent;d=json.loads((R/'summary.json').read_text());order=['off','device','device-memory','gpu_util','processes','tegrastats'];labels=['Optional monitors off','Device 10 ms','Device + memory clock','GPU utilization helper','Process polling','Tegrastats helper']
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,(stack,load) in zip(axes.flat,[('A','none'),('A','compute'),('B','none'),('B','compute')]):
 rows={x['source']:x for x in d['conditions'] if x['stack']==stack and x['load']==load};values=[rows[k]['cpu_p99_ms'] for k in order]
 bars=ax.barh(labels,values,color=['#71869b','#d48b35','#bc6d38','#4775a8','#228776','#8373a5']);ax.invert_yaxis();ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=9);ax.set_xlim(0,max(values)*1.2);ax.set_xlabel('Observed controller-process CPU p99 (ms)');ax.set_title(('Satellite' if stack=='A' else 'Robot')+' · '+('no added GPU load' if load=='none' else 'compute co-runner'));ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
fig.suptitle('16-block engineering pilot · four starts and 40 predictions per setting',fontweight='bold',fontsize=14)
fig.text(.03,.015,'CPU accumulates while requests are outstanding; this is not an equivalent latency penalty.\nRobot process CPU includes the policy. Helper-process CPU is separate. Observed p99 is not a population bound.',fontsize=10)
fig.tight_layout(rect=(0,.075,1,.95));fig.savefig(R/'cpu-pilot.png',dpi=180);plt.close(fig)
