"""100 CPU reference requests; real raw-clock waits, not assumed sleep durations."""
import asyncio
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

from harness.engines.lerobot import LeRobotClient

rows=[]
raw=lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


class Reference:
    delay=0
    actual=0

    def act(self, observation, task):
        start=raw()
        time.sleep(self.delay)
        self.actual=raw()-start
        return SimpleNamespace(n_actions=50, stages_ms={})


async def check():
    ref=Reference()
    stages=(['before']*33+['inside']*34+['after']*33)
    random.Random(20261219).shuffle(stages)
    async with LeRobotClient().session(ref) as send:
        await send(({},'warmup'))
        for i,stage in enumerate(stages):
            ref.delay=0.010 if stage=='inside' else 0
            begin=raw()
            outside=0
            if stage=='before':
                a=raw(); await asyncio.sleep(0.010); outside=raw()-a
            reply=await send(({},'reference'))
            inside=ref.actual
            if stage=='after':
                a=raw(); await asyncio.sleep(0.010); outside=raw()-a
            end=raw()
            measured=round((reply.t_engine_ready-reply.t_engine_start)*1e9)
            rows.append(dict(request=i, stage=stage, requested_ns=10_000_000,
                actual_inside_wait_raw_ns=inside, actual_outside_wait_raw_ns=outside,
                engine_worker_wall_ns=measured,
                call_return_padding_ns=measured-inside,
                full_interval_raw_ns=end-begin,
                queue_ns=round((reply.t_engine_start-reply.t_engine_submit)*1e9),
                return_to_loop_ns=round((reply.t_last_token-reply.t_engine_ready)*1e9)))
            assert end-begin >= inside+outside
            assert measured >= inside-100_000
    return rows


asyncio.run(check())
out=dict(requests=rows, n=len(rows),
    interpretation='Reference elapsed duration uses CLOCK_MONOTONIC_RAW; adapter uses CLOCK_MONOTONIC. Padding contains real call/return work or scheduling, not pure clock error. This is a CPU boundary consistency check, not GPU calibration or a p99 hardware estimate.',
    maximum_abs_call_return_padding_us=max(abs(r['call_return_padding_ns']) for r in rows)/1000)
Path(__file__).with_name('delay-reference.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v for k,v in out.items() if k!='requests'})
