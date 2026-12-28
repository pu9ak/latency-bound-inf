from lib2 import *
d=Dram(75,'b'); t=time.monotonic(); time.sleep(1.5); idle=(t,time.monotonic()); R=[]
R.append(('C++ gray, 14 streams, real clip',cams('b0',CUR,MEVA,14,4.4)))
R.append(('C++ gray, 14 streams, real clip, staggered',cams('b1',STAG,MEVA,14,4.4)))
def ocv(n,clip,sec=5):
    k=[len(range(i,n,10)) for i in range(10)]; t0=time.monotonic()+5
    ps=[sp.Popen([PY,'ocv.py',str(c),str(m),clip,str(sec),str(t0),str(j*3)],stdout=sp.PIPE,text=True) for j,(c,m) in enumerate(zip(CORES,k)) if m]
    rows=[tuple(map(float,l.split(','))) for p in ps for l in p.communicate()[0].split()]; a,b=t0+.4,t0+sec; save('frames-b%d'%len(R),'t_release,t_done,cpu_ms',rows)
    q=[x for x in rows if a<=x[0]<b]; ep={}
    for r,dn,c in q: ep[r]=ep.get(r,False) or dn-r>1/30
    # frames actually finished inside the window set the traffic per frame
    done=sum(a<=x[1]<b for x in rows); return dict(a=a,b=b,frames=done,cpu=[x[2] for x in q],late=100*sum(x[1]-x[0]>1/30 for x in q)/len(q),epoch=100*sum(ep.values())/len(ep))
R.append(('OpenCV, 14 streams, our clip',ocv(14,NEW))); R.append(('OpenCV, 14 streams, real clip',ocv(14,MEVA))); R.append(('OpenCV, 10 streams, real clip',ocv(10,MEVA)))
d.stop(); save('windows-b','frames,case,t_begin,t_end',[('b%d'%i,g.replace(',',''),r['a'],r['b']) for i,(g,r) in enumerate(R)]+[('idle','idle',*idle)]); base=d.cpu(*idle)
for tag,r in R: g=d.cpu(r['a'],r['b'])-base; print('%-44s %5.1f GB/s %3.0f MB/frame  cpu ms p50 %.1f p99 %.1f  frames late %.1f%%  periods missed %.1f%%'%(tag,g,g*1e3*(r['b']-r['a'])/r['frames'],pct(r['cpu'],.5),pct(r['cpu'],.99),r['late'],r['epoch']))
