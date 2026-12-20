import time
from pathlib import Path


def clocks():
    start=time.monotonic_ns();out={}
    for label,path in [('gpu_hz','/sys/class/devfreq/gpu-gpc-0/cur_freq'),('memory_hz','/sys/class/devfreq/bwmgr/cur_freq'),('cpu0_khz','/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')]:
        try:out[label]=int(Path(path).read_text())
        except (OSError,ValueError):out[label]=None
    out['read_start_ns']=start;out['read_end_ns']=time.monotonic_ns()
    return out


def settings():
    paths=list(Path('/sys/class/devfreq').glob('*/min_freq'))+list(Path('/sys/class/devfreq').glob('*/max_freq'))
    paths+=list(Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_min_freq'))
    paths+=list(Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_max_freq'))
    paths+=list(Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_governor'))
    paths+=list(Path('/sys/devices/system/cpu').glob('cpu*/cpuidle/state*/disable'))
    return {str(p):p.read_text().strip() for p in sorted(paths)}
