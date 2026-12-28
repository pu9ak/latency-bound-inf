from lib2 import *
import re,threading
d=Dram(60,'h')
def run(n,sink,sec=7,sync='true'):
    P=[]
    for i in range(n):
        P.append(sp.Popen(['gst-launch-1.0','-v','filesrc','location=meva/m.mp4','!','qtdemux','!','h264parse','!','nvv4l2decoder','!',*sink,'!','fpsdisplaysink','text-overlay=false','video-sink=fakesink','sync='+sync],stdout=sp.PIPE,stderr=sp.STDOUT,text=True))
    a=time.monotonic()+2.5; time.sleep(sec); b=time.monotonic()-.2
    for p in P: p.terminate()
    fps=[]; O=[]
    for p in P:
        o=p.communicate()[0]; O.append(o); m=re.findall(r'rendered: (\d+), dropped: (\d+), current: ([\d.]+), average: ([\d.]+)',o); fps.append((float(m[-1][3]),int(m[-1][1])) if m else (0,0))
    save('decoder-h%d'%len(R),'stream,rendered,dropped,fps_now,fps_mean',[(i,*x) for i,o in enumerate(O) for x in re.findall(r'rendered: (\d+), dropped: (\d+), current: ([\d.]+), average: ([\d.]+)',o)])
    return a,b,fps
t=time.monotonic(); time.sleep(1.2); idle=(t,time.monotonic()); R=[]
R.append(('1 stream flat out, stays in GPU memory',run(1,['identity'],6,'false')))
R.append(('14 streams at 30 fps, stays in GPU memory',run(14,['identity'])))
R.append(('14 streams at 30 fps, copied to CPU as NV12',run(14,['nvvidconv','!','video/x-raw,format=NV12'])))
t=time.monotonic(); time.sleep(1.2); idle2=(t,time.monotonic()); d.stop(); save('windows-h','frames,case,t_begin,t_end',[('h%d'%i,n.replace(',',''),a,b) for i,(n,(a,b,f)) in enumerate(R)]+[('idle','idle',*idle),('idle','idle',*idle2)])
print('idle: CPU %.1f/%.1f, other %.1f/%.1f GB/s'%(d.cpu(*idle),d.cpu(*idle2),d.gpu(*idle),d.gpu(*idle2)))
for n,(a,b,f) in R: print('%-46s CPU %.1f  other (incl. labmate) %.1f GB/s  fps min %.1f mean %.1f  dropped %d'%(n,d.cpu(a,b),d.gpu(a,b),min(x[0] for x in f),sum(x[0] for x in f)/len(f),sum(x[1] for x in f)))
