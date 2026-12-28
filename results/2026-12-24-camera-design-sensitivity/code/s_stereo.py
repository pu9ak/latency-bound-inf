from lib2 import *
d=Dram(40,'s2'); t=time.monotonic(); time.sleep(1); idle=(t,time.monotonic()); R=[]
for full in (0,1,1,0):
    t0=time.monotonic()+3; p=sp.Popen([PY,'sgm.py','10,11,12','3',str(t0),'2'],stdout=sp.PIPE,text=True); time.sleep(2)
    m=sp.Popen([MEM,'--seconds','4.5','--chase-cpu','13','--load-cpus','4,5,6,7,8,9','--work','0','--kind','copy'],stdout=sp.DEVNULL) if full else None
    T=[tuple(map(float,l.split(','))) for l in p.communicate(timeout=20)[0].split()]; m and m.wait(10); save('stereo-s%d'%len(R),'t_release,t_done,step_ms',T)
    R.append((full,t0+.3,t0+3,[x[2] for x in T]))
d.stop(); save('windows-s','frames,memory_load,t_begin,t_end',[('s%d'%i,r[0],r[1],r[2]) for i,r in enumerate(R)]+[('idle','idle',*idle)]); base=d.cpu(*idle)
for f,a,b,v in sorted(R): print('stereo depth (3 cores, 10 Hz), memory load %d: CPU traffic %.1f GB/s, step ms p50 %.1f max %.1f, n %d'%(f,d.cpu(a,b)-base,pct(v,.5),max(v),len(v)))
