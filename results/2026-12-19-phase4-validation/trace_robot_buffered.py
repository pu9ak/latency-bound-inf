"""Process-local, functional-only trace of the real SmolVLA adapter."""
import json, os, sys, threading, time
from pathlib import Path
import torch
from harness import controller
from harness.engines.lerobot import LeRobotEngine

OUT = Path(__file__).parent
original = LeRobotEngine.act
calls = []

def traced_act(self, observation, task):
    index = len(calls)
    if index == 3:
        torch.cuda.cudart().cudaProfilerStart()
    before = time.monotonic_ns()
    torch.cuda.nvtx.range_push(f"phase4_policy_call={index};host_before_ns={before}")
    after = time.monotonic_ns()
    cpu = time.process_time_ns()
    thread_cpu = time.thread_time_ns()
    try:
        return original(self, observation, task)
    finally:
        done = time.monotonic_ns()
        cpu_done = time.process_time_ns()
        thread_done = time.thread_time_ns()
        torch.cuda.nvtx.range_pop()
        popped = time.monotonic_ns()
        calls.append(dict(index=index, pid=os.getpid(), tid=threading.get_native_id(),
            push_before_ns=before, push_after_ns=after, done_ns=done, pop_after_ns=popped,
            process_cpu_ns=cpu_done-cpu, worker_cpu_ns=thread_done-thread_cpu))

LeRobotEngine.act = traced_act
sys.argv = ['controller', 'configs/stack_b_replay.toml', '--functional',
            '--runs-dir', str(OUT / 'robot-traced-buffered')]
try:
    controller.main()
finally:
    (OUT / 'robot-trace-buffered-calls.json').write_text(json.dumps(calls, indent=2)+'\n')
    # Report flushing must happen after request and consumer timing have ended.
    torch.cuda.cudart().cudaProfilerStop()
