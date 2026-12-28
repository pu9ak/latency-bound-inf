from lib2 import *
d=Dram(75,'c'); t=time.monotonic(); time.sleep(1.5); idle=(t,time.monotonic()); R=[]
SEC=4.2
for rep in range(2):
    for name,x in ([('none',None),('light',('140','copy')),('medium',('24','copy')),('full',('0','copy'))] if rep==0 else [('full',('0','copy')),('medium',('24','copy')),('light',('140','copy')),('none',None)]):
        t0=time.monotonic()+1.9
        tr=sp.Popen([PY,'track.py','12',str(SEC),str(t0)],stdout=sp.PIPE,text=True)
        time.sleep(1.0)
        m=sp.Popen([MEM,'--seconds',str(SEC+1.2),'--chase-cpu','13',*(['--load-cpus','4,5,6,7,8,9','--work',x[0],'--kind',x[1]] if x else [])],stdout=sp.PIPE,text=True)
        c=cams('c%d'%len(R),CUR,NEW,4,SEC-.6,cores=[10,11]); T=[tuple(map(float,l.split(','))) for l in tr.communicate()[0].split()]; M=[l.split(',') for l in m.communicate()[0].split('\n') if l.startswith('chase')]
        save('tracking-c%d'%len(R),'t_release,t_done,cpu_ms',T); save('memory-c%d'%len(R),'kind,cpu,t_start,t_end,count',M); ns=[(float(q[3])-float(q[2]))/float(q[4])*1e9 for q in M if float(q[2])>t0+.3 and float(q[3])<t0+SEC]
        T=[q for q in T if q[0]>t0+.2]
        R.append((name,t0+.5,t0+SEC-.3,pct(ns,.5),pct([q[2] for q in T],.5),max(q[2] for q in T),pct(c['cpu'],.5),pct(c['cpu'],.99)))
d.stop(); save('windows-c','frames,memory_load,t_begin,t_end',[('c%d'%i,r[0],r[1],r[2]) for i,r in enumerate(R)]+[('idle','idle',*idle)]); print('idle %.2f'%d.cpu(*idle))
for n in ('none','light','medium','full'):
    for r in [r for r in R if r[0]==n]: print('%-7s CPU traffic %5.1f GB/s (GPU, labmate %4.1f)  latency %4.0f ns/load  tracking step ms p50 %.2f max %.2f  camera frame ms p50 %.2f p99 %.2f'%(n,d.cpu(r[1],r[2]),d.gpu(r[1],r[2]),*r[3:]))
