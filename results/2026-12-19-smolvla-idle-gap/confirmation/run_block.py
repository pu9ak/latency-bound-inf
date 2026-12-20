"""One fresh model process; all per-call output remains buffered until finalization."""
import argparse,asyncio,hashlib,json,os,time,traceback
from pathlib import Path
import numpy as np
import torch
from common import clocks,settings
from harness import config as config_module
from harness.engines.lerobot import LeRobotClient,LeRobotEngine
from harness.synthetic import synthetic_observation

ROOT=Path(__file__).parent
parser=argparse.ArgumentParser();parser.add_argument('job',type=Path);args=parser.parse_args()
job=json.loads(args.job.read_text());plan=json.loads((ROOT/'protocol.json').read_text())
config=config_module.load(Path('/home/pulak/Desktop/latency-bound-inf-phase4/configs/stack_b.toml'))
from dataclasses import replace
policy=replace(config.policies['smolvla'],checkpoint=plan['checkpoint'])
result=dict(job=job,source_harness=plan['source_harness'],pid=os.getpid(),complete=False,arms=[],hardware_settings=settings(),start_ns=time.monotonic_ns())


async def measure(engine):
    client=LeRobotClient();bodies=[client.prepare_observation(synthetic_observation(i,engine.camera_shapes(),6),plan['synthetic']['task']) for i in range(64)]
    result['input_sha256']={str(i):{key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in body[0].items()} for i,body in enumerate(bodies)}
    result['engine']=engine.describe();result['model_config']=repr(engine.policy.policy.config)
    for arm in job['arm_order']:
        engine.policy.policy.reset();torch.manual_seed(job['seed']);np.random.seed(job['seed'])
        warm=[];records=[];arm_row=dict(cadence=arm,complete=False,warmups=warm,records=records);result['arms'].append(arm_row)
        worker=[];original=engine.act
        def act(observation,task):
            before=clocks();cpu=time.process_time_ns();thread=time.thread_time_ns();start=time.monotonic_ns()
            try:return original(observation,task)
            finally:worker.append(dict(start_ns=start,end_ns=time.monotonic_ns(),process_cpu_ns=time.process_time_ns()-cpu,thread_cpu_ns=time.thread_time_ns()-thread,clock_before=before,clock_after=clocks()))
        engine.act=act
        try:
            async with client.session(engine.endpoint) as send:
                for i in range(plan['warmup_calls_per_arm']):
                    reply=await send(bodies[i]);assert reply.actions.shape==(50,6) and np.isfinite(reply.actions).all()
                    warm.append(dict(index=i,t_engine_submit=reply.t_engine_submit,t_engine_ready=reply.t_engine_ready,worker=worker[-1]))
                anchor=time.monotonic()+(1.0 if arm=='one-hz' else 0)
                for i in range(job['target_requests_per_arm']):
                    due=anchor+i if arm=='one-hz' else time.monotonic()
                    await asyncio.sleep(max(0,due-time.monotonic()))
                    wake=time.monotonic();before=clocks();cpu=time.process_time_ns();reply=await send(bodies[(job['block']*10+i)%64]);received=time.monotonic()
                    row=dict(request=i,input_seed=(job['block']*10+i)%64,t_scheduled=due,t_arrival=wake,t_engine_submit=reply.t_engine_submit,t_engine_start=reply.t_engine_start,t_engine_ready=reply.t_engine_ready,t_received=received,deadline=(due+1 if arm=='one-hz' else None),process_cpu_ns=time.process_time_ns()-cpu,clock_at_send=before,worker=worker[-1],stages_ms=reply.engine_stages_ms,actions=reply.actions)
                    records.append(row)
                    assert reply.actions.shape==(50,6) and np.isfinite(reply.actions).all()
                    assert due<=wake<=reply.t_engine_submit<=reply.t_engine_start<=reply.t_engine_ready<=received
        finally:
            engine.act=original
            for row in records:
                row['actions_sha256']=hashlib.sha256(row['actions'].tobytes()).hexdigest();row['actions']=row['actions'].tolist()
        arm_row['complete']=True
    result['complete']=True


try:
    with LeRobotEngine(policy) as engine:asyncio.run(measure(engine))
except BaseException as exc:
    result['error']=repr(exc);traceback.print_exc();raise
finally:
    result['end_ns']=time.monotonic_ns();result['hardware_settings_end']=settings()
    args.job.with_suffix('.records.json').write_text(json.dumps(result,indent=2)+'\n')
