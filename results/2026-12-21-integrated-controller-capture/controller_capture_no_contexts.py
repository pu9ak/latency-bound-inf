"""Capture the actual controller's send callbacks without replacing its schedule."""
import argparse
import ctypes
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from harness import config, controller, serving
from harness.engines import lerobot


def process_clock(pid):
    value = ctypes.c_int()
    if ctypes.CDLL(None).clock_getcpuclockid(ctypes.c_int(pid), ctypes.byref(value)):
        raise RuntimeError('native process CPU clock is unavailable')
    return value.value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--nvtx-library', type=Path, required=True)
    parser.add_argument('--functional', action='store_true')
    parser.add_argument('--nsys-session', help='start an existing nsys launch session after warmup')
    parser.add_argument('--trace-output', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    cfg = config.load(args.config)
    selection = serving.select(cfg)
    lib = ctypes.CDLL(str(args.nvtx_library.resolve()))
    lib.push.argtypes = [ctypes.c_char_p]
    lib.push.restype = ctypes.c_int
    lib.pop.argtypes = []
    lib.pop.restype = ctypes.c_int
    lib.push(b'controller capture initialization'); lib.pop()
    old_mailbox, old_control = controller.run_mailbox, controller.run_control
    old_closed = controller.run_closed_loop_frames
    old_make = controller.make_engine
    old_act = lerobot.LeRobotEngine.act
    requests, policy_calls, active = [], [], {}
    output = dict(config=str(args.config), runtime_commit=controller.harness_commit(),
                  controller_pid=os.getpid(), requests=requests, policy_calls=policy_calls,
                  source='actual harness.controller; scheduling functions unchanged', complete=False)
    capturing = False

    def begin_capture():
        nonlocal capturing
        if not args.nsys_session:
            return
        if args.trace_output is None:
            raise ValueError('--nsys-session requires --trace-output')
        command = ['nsys', 'start', '--session='+args.nsys_session, '--gpuctxsw=false', '--sample=none', '--cpuctxsw=none',
                   '--output='+str(args.trace_output.resolve())]
        before = time.monotonic_ns()
        answer = subprocess.run(command, capture_output=True, text=True, timeout=60)
        output['collector_start'] = dict(command=command, before_ns=before,
            after_ns=time.monotonic_ns(), returncode=answer.returncode,
            stdout=answer.stdout, stderr=answer.stderr)
        if answer.returncode:
            raise RuntimeError('Nsight collection did not start; preserve the attempt')
        capturing = True

    def end_capture():
        nonlocal capturing
        if not capturing:
            return
        command = ['nsys', 'stop', '--session='+args.nsys_session]
        before = time.monotonic_ns()
        answer = subprocess.run(command, capture_output=True, text=True, timeout=90)
        output['collector_stop'] = dict(command=command, before_ns=before,
            after_ns=time.monotonic_ns(), returncode=answer.returncode,
            stdout=answer.stdout, stderr=answer.stderr)
        capturing = False
        if answer.returncode:
            raise RuntimeError('Nsight collection did not stop normally')

    class TrackedEngine:
        def __init__(self, engine):
            self.engine = engine

        def __getattr__(self, name):
            return getattr(self.engine, name)

        def __enter__(self):
            self.engine.__enter__()
            pid = self.engine.process.pid if cfg.stack == 'A' else os.getpid()
            active['engine_pid'] = pid
            active['clock'] = process_clock(pid)
            output['engine_pid'] = pid
            return self

        def __exit__(self, *exc):
            try:
                # run_cell has recorded measurement end before engine cleanup.
                end_capture()
            finally:
                self.engine.__exit__(*exc)
            return False

    def make(*a, **kw):
        return TrackedEngine(old_make(*a, **kw))

    def marker_send(send):
        async def marked(frame, *a, **kw):
            index = frame.frame_id
            active['request'] = index
            before_cpu = time.process_time_ns()
            before_native = time.clock_gettime_ns(active['clock'])
            row = dict(req_id=index, input_id=frame.tile_id, scheduled=frame.t_scheduled,
                       deadline=frame.deadline, pid=os.getpid(), tid=threading.get_native_id(),
                       push_before_ns=time.monotonic_ns())
            lib.push(f'frameglass frame {index}'.encode())
            row['push_after_ns'] = time.monotonic_ns()
            try:
                record = await send(frame, *a, **kw)
                row.update(outcome=record.outcome, error=record.error)
                return record
            finally:
                row['pop_before_ns'] = time.monotonic_ns()
                lib.pop()
                row['pop_after_ns'] = time.monotonic_ns()
                row['engine_process_cpu_ns'] = time.clock_gettime_ns(active['clock'])-before_native
                row['controller_process_cpu_ns'] = time.process_time_ns()-before_cpu
                requests.append(row)
                active.pop('request', None)
        return marked

    async def mailbox(send, *a, **kw):
        begin_capture()
        return await old_mailbox(marker_send(send), *a, **kw)

    async def control(run, send, *a, **kw):
        begin_capture()
        return await old_control(run, marker_send(send), *a, **kw)

    async def closed(send, *a, **kw):
        begin_capture()
        return await old_closed(marker_send(send), *a, **kw)

    def act(engine, observation, task):
        cpu, worker = time.process_time_ns(), time.thread_time_ns()
        row = dict(req_id=active.get('request'), start_ns=time.monotonic_ns(),
                   pid=os.getpid(), tid=threading.get_native_id())
        try:
            return old_act(engine, observation, task)
        finally:
            row.update(end_ns=time.monotonic_ns(), process_cpu_ns=time.process_time_ns()-cpu,
                       worker_cpu_ns=time.thread_time_ns()-worker)
            policy_calls.append(row)

    controller.make_engine = make
    controller.run_mailbox, controller.run_control = mailbox, control
    controller.run_closed_loop_frames = closed
    lerobot.LeRobotEngine.act = act
    before_dirs = set(cfg.harness.runs_dir.glob('*'))
    failure = None
    try:
        cell = controller.run_cell(cfg, cfg.cells[0], selection, None, None,
                                   functional=args.functional, observed_contention=not args.functional)
        output['cell_directory'] = str(cell)
        manifest = json.loads((cell/'manifest.json').read_text())
        if not manifest.get('run_id') or manifest.get('record_schema_version') != 1:
            raise RuntimeError('controller run identity/schema metadata is not installed')
        output.update(run_id=manifest['run_id'], complete=manifest['complete'])
    except BaseException as exc:
        failure = exc; output['error'] = repr(exc)
    finally:
        output['created_cells'] = [str(p) for p in set(cfg.harness.runs_dir.glob('*'))-before_dirs]
        (args.out/'controller-events.json').write_text(json.dumps(output, indent=2)+'\n')
        controller.make_engine = old_make
        controller.run_mailbox, controller.run_control = old_mailbox, old_control
        controller.run_closed_loop_frames = old_closed
        lerobot.LeRobotEngine.act = old_act
    if failure:
        raise failure


if __name__ == '__main__':
    main()
