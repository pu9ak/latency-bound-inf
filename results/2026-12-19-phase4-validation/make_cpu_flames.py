"""Diagnostic CPU module flame graphs from real sampled call chains.

Widths are on-CPU samples, not unprofiled time. Consecutive frames in one
module are collapsed. Raw stacks and unresolved frames remain in JSON.
"""
import collections,html,json,sqlite3,zlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)


def build(kind):
    if kind=='robot':
        db='robot-boundary-buffered';audit=json.loads((ROOT/'trace-audit.json').read_text())
        offset=(audit['clock_offset_lower_ns']+audit['clock_offset_upper_ns'])/2
        calls=json.loads((ROOT/'robot-trace-buffered-calls.json').read_text());pid=calls[0]['pid']
        cell=next((ROOT/'robot-traced-buffered').iterdir());records=[json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()]
        windows=[(int(r['t_engine_submit']*1e9+offset),int(r['t_engine_ready']*1e9+offset)) for r in records[1:]]
        label='Robot · Python policy + harness';count=4
    else:
        db='satellite-boundary';audit=json.loads((ROOT/'satellite-trace-audit.json').read_text())
        offset=(audit['clock_mapping_lower_ns']+audit['clock_mapping_upper_ns'])/2
        # Native server CUDA activity was captured, but its CPU sample coverage is zero.
        # Use the actual client NVTX process and full send/reply ranges, explicitly labeled.
        trace=sqlite3.connect(ROOT/(db+'.sqlite'))
        captured=trace.execute("select start,end,globalTid from NVTX_EVENTS where text like 'phase4_satellite_call=%' order by start").fetchall()
        windows=[(a,b) for a,b,tid in captured]
        gp=(captured[0][2]//(1<<24))*(1<<24)
        pid=trace.execute('select pid from PROCESSES where globalPid=?',(gp,)).fetchone()[0]
        label='Satellite · Python client (send → reply)';count=2
    c=sqlite3.connect(ROOT/(db+'.sqlite'))
    pids={r[0] for r in c.execute('select globalPid from PROCESSES where pid=?',(pid,))};assert pids
    proc=' or '.join('(e.globalTid>=? and e.globalTid<?)' for _ in pids)
    times=' or '.join('(e.start>=? and e.start<=?)' for _ in windows)
    args=[v for p in pids for v in (p,p+(1<<24))]+[v for w in windows for v in w]
    query=f'''select e.id,f.stackDepth,coalesce(s.value,'[unknown symbol]'),coalesce(m.value,'[unknown module]'),f.unresolved
        from COMPOSITE_EVENTS e join SAMPLING_CALLCHAINS f on f.id=e.id
        left join StringIds s on s.id=f.symbol left join StringIds m on m.id=f.module
        where e.threadState=1 and ({proc}) and ({times}) order by e.id,f.stackDepth desc'''
    raw=collections.defaultdict(list)
    for ident,depth,symbol,module,unknown in c.execute(query,args):
        raw[ident].append(dict(symbol=symbol,module=module,unresolved=bool(unknown)))
    assert raw,'No actual CPU samples for selected process intervals'
    paths=collections.Counter();unresolved=0
    for frames in raw.values():
        path=[];last=None
        for frame in frames:
            module=Path(frame['module']).name
            if module!=last:path.append(module);last=module
        paths[tuple(path)]+=1
        unresolved+=any(f['unresolved'] or f['symbol'] in ('[Broken backtraces]','[unknown symbol]') or f['module']=='[unknown module]' for f in frames)
    tree=dict(n=0,children={})
    for path,n in paths.items():
        node=tree;node['n']+=n
        for name in path:
            node=node['children'].setdefault(name,dict(n=0,children={}))
            node['n']+=n
    depth=max(map(len,paths));total=tree['n']
    fig,ax=plt.subplots(figsize=(14,max(4,depth*.37+2)))
    palette=['#2563eb','#0f766e','#b45309','#7c3aed','#be123c','#475569']
    def draw(node,left,level,name):
        width=node['n']/total
        color=palette[zlib.crc32(name.encode())%len(palette)]
        ax.add_patch(Rectangle((left,level),width,.92,facecolor=color,edgecolor='white',lw=.5))
        if width>.055:
            maxchars=max(5,int(width*140));text=name if len(name)<=maxchars else name[:maxchars-1]+'…'
            ax.text(left+.004,level+.46,text,ha='left',va='center',color='white',fontsize=9,clip_on=True)
        x=left
        for child,sub in sorted(node['children'].items(),key=lambda x:-x[1]['n']):
            draw(sub,x,level+1,child);x+=sub['n']/total
    draw(tree,0,0,f'{total} on-CPU samples')
    ax.set(xlim=(0,1),ylim=(-.3,depth+1.1));ax.axis('off')
    fig.suptitle(label+' · sampled CPU module stacks',fontsize=18,fontweight='bold')
    fig.text(.02,.02,f'{count} diagnostic calls; profiler active. Width = sample count, not unprofiled milliseconds.\nConsecutive frames within a module are collapsed. {unresolved}/{total} stacks contain unresolved or incomplete frames.',fontsize=11)
    fig.tight_layout(rect=(0,.09,1,.93))
    name=kind+'-cpu-flame'
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(OUT/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    (OUT/(name+'.json')).write_text(json.dumps(dict(process_pid=pid,diagnostic_calls=count,on_cpu_samples=total,
        stacks_with_unresolved_frames=unresolved,scope='Profiled diagnostic, not unprofiled p99 attribution',
        stacks={str(k):v for k,v in raw.items()}),indent=2)+'\n')
    return dict(kind=kind,samples=total,unresolved_stacks=unresolved)


if __name__=='__main__':
    print(json.dumps([build('robot'),build('satellite')],indent=2))
