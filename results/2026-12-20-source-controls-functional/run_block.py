"""Source controls on one resident engine; fresh model state for each block."""
import argparse
import ctypes
import hashlib
import json
import os
import resource
import time
from contextlib import asynccontextmanager
from pathlib import Path

from harness import config, controller, device, serving
from harness.engines import lerobot, openai_chat
from harness.tiles import load_tiles


def process_clock(pid):
    libc = ctypes.CDLL(None)
    value = ctypes.c_int()
    if libc.clock_getcpuclockid(ctypes.c_int(pid), ctypes.byref(value)):
        raise RuntimeError('cannot read native server CPU clock')
    return value.value


class Resident:
    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, key):
        return getattr(self.engine, key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def describe(self):
        return self.engine.describe() | {'lifecycle': 'resident across source arms; new engine for each block'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    for arm in job['arms']:
        if hashlib.sha256(Path(arm['config']).read_bytes()).hexdigest() != arm['config_sha256']:
            raise RuntimeError('Frozen source configuration changed')
    configurations = [config.load(Path(arm['config'])) for arm in job['arms']]
    selection = serving.select(configurations[0])
    directory = args.job.parent / (args.job.stem+'-resident')
    directory.mkdir()
    base = configurations[0]
    resident = controller.make_engine(selection, base, directory, None, {}, base.cells[0])
    old_make, old_client = controller.make_engine, controller.make_client
    old_act, old_events = lerobot.LeRobotEngine.act, openai_chat.engine_events
    client_calls, policy_calls, native_calls = [], [], []
    helper_clocks, query_calls = {}, []
    output = dict(job=job, cells=[], complete=False, runtime_commit=controller.harness_commit(), functional=bool(job.get('functional', False)), worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    error = None
    old_query = device.gpu_co_tenants

    def query(excluded):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic_ns()
        try:
            return old_query(excluded)
        finally:
            end = time.monotonic_ns()
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            query_calls.append(dict(start_ns=start, end_ns=end,
                                    reaped_child_cpu_ns=round(((after.ru_utime-before.ru_utime)+(after.ru_stime-before.ru_stime))*1e9),
                                    scope='whole co-tenant query subprocess; do not allocate partial overlaps to requests'))

    def tracked(cls, label):
        class Tracked(cls):
            def __enter__(self):
                super().__enter__()
                if self._process is not None and self._process.poll() is None:
                    helper_clocks[label] = dict(pid=self._process.pid, clock=process_clock(self._process.pid))
                return self
        return Tracked
    controller.GpuUtilization = tracked(controller.GpuUtilization, 'gpu_util')
    controller.Tegrastats = tracked(controller.Tegrastats, 'tegrastats')
    device.gpu_co_tenants = query

    def events(boundary, sent, received):
        value = old_events(boundary, sent, received)
        native_calls.append(dict(boundary=boundary, sent=sent, received=received))
        return value

    def act(engine, observation, task):
        cpu, worker, started = time.process_time_ns(), time.thread_time_ns(), time.monotonic_ns()
        try:
            value = old_act(engine, observation, task)
        except BaseException as exc:
            policy_calls.append(dict(start_ns=started, end_ns=time.monotonic_ns(), error=repr(exc),
                                     process_cpu_ns=time.process_time_ns()-cpu,
                                     worker_cpu_ns=time.thread_time_ns()-worker, pid=os.getpid()))
            raise
        ended, cpu_end, worker_end = time.monotonic_ns(), time.process_time_ns(), time.thread_time_ns()
        policy_calls.append(dict(start_ns=started, end_ns=ended, pid=os.getpid(),
                                 process_cpu_ns=cpu_end-cpu, worker_cpu_ns=worker_end-worker,
                                 action_sha256=hashlib.sha256(value.actions.tobytes()).hexdigest(),
                                 actions=value.actions.tolist()))
        return value

    def make_client(selected, cfg):
        client = old_client(selected, cfg)
        old_session = client.session

        @asynccontextmanager
        async def session(endpoint):
            clock = process_clock(resident.process.pid) if cfg.stack == 'A' else None
            async with old_session(endpoint) as send:
                async def measured(body):
                    helper_before = {key: time.clock_gettime_ns(value['clock']) for key, value in helper_clocks.items()}
                    native_start = time.clock_gettime_ns(clock) if clock is not None else None
                    cpu, thread, start = time.process_time_ns(), time.thread_time_ns(), time.monotonic_ns()
                    try:
                        return await send(body)
                    finally:
                        end, cpu_end, thread_end = time.monotonic_ns(), time.process_time_ns(), time.thread_time_ns()
                        native_end = time.clock_gettime_ns(clock) if clock is not None else None
                        helper_cpu = {key: dict(pid=value['pid'], cpu_ns=time.clock_gettime_ns(value['clock'])-helper_before[key]) for key, value in helper_clocks.items()}
                        client_calls.append(dict(start_ns=start, end_ns=end, pid=os.getpid(),
                                                 process_cpu_ns=cpu_end-cpu,
                                                 main_thread_cpu_ns=thread_end-thread,
                                                 source_helper_cpu=helper_cpu,
                                                 server_process_cpu_ns=native_end-native_start if clock is not None else None))
                yield measured
        client.session = session
        return client

    try:
        with resident:
            # Identical read-only replay objects are prepared before any source/load arm.
            client = old_client(selection, base)
            if base.stack == 'A':
                tiles, source = load_tiles(base.tiles)
                prepared = controller.stack_a_inputs(client, base, tiles)
                controller.load_tiles = lambda _: (tiles, source)
                controller.stack_a_inputs = lambda *_: prepared
            else:
                prepared = controller.stack_b_inputs(resident, client, base, base.cells[0])
                controller.stack_b_inputs = lambda *_: prepared
            output['resident'] = resident.describe()
            controller.make_engine = lambda *_: Resident(resident)
            controller.make_client = make_client
            lerobot.LeRobotEngine.act = act
            openai_chat.engine_events = events
            for arm, cfg in zip(job['arms'], configurations, strict=True):
                client_calls.clear(); policy_calls.clear(); native_calls.clear()
                helper_clocks.clear(); query_calls.clear()
                if base.stack == 'B':
                    import torch
                    torch.manual_seed(job['seed'])
                    resident.policy.policy.reset()
                result = None
                info = dict(arm=arm, config=arm['config'], complete=False)
                output['cells'].append(info)
                try:
                    result = controller.run_cell(cfg, cfg.cells[0], selection, None, job.get('model_sha256'),
                                                 observed_contention=not bool(job.get('functional', False)), functional=bool(job.get('functional', False)))
                    manifest = json.loads((result/'manifest.json').read_text())
                    records = [json.loads(line) for line in (result/'records.jsonl').read_text().splitlines()]
                    info.update(directory=str(result), complete=manifest['complete'], records=len(records),
                                requests_sent=sum(r['t_send'] is not None for r in records))
                    if not manifest['complete']:
                        raise RuntimeError('Incomplete controller cell')
                finally:
                    info.update(client_calls=list(client_calls), policy_calls=list(policy_calls),
                                native_calls=list(native_calls), query_calls=list(query_calls))
                    args.job.with_suffix('.records.json').write_text(json.dumps(output, indent=2)+'\n')
        output['complete'] = True
    except BaseException as exc:
        error = exc; output['error'] = repr(exc)
    finally:
        controller.make_engine, controller.make_client = old_make, old_client
        lerobot.LeRobotEngine.act, openai_chat.engine_events = old_act, old_events
        device.gpu_co_tenants = old_query
        args.job.with_suffix('.records.json').write_text(json.dumps(output, indent=2)+'\n')
    if error:
        raise error


if __name__ == '__main__':
    main()
