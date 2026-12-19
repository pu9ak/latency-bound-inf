"""One fresh-process pilot cell; CPU reference meters are fixed in both arms."""
import argparse
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from harness import config as configs, controller, serving
from harness.engines import lerobot, openai_chat

parser = argparse.ArgumentParser()
parser.add_argument('config', type=Path)
parser.add_argument('--functional', action='store_true')
args = parser.parse_args()
config = configs.load(args.config)
selection = serving.select(config)
client_calls, policy_calls, server_calls = [], [], []
old_make = controller.make_client
old_act = lerobot.LeRobotEngine.act
old_events = openai_chat.engine_events


def act(self, observation, task):
    cpu, thread, start = time.process_time_ns(), time.thread_time_ns(), time.monotonic_ns()
    try:
        return old_act(self, observation, task)
    finally:
        end = time.monotonic_ns()
        policy_calls.append(dict(call=len(policy_calls), pid=os.getpid(), start_ns=start,
                                 end_ns=end, process_cpu_ns=time.process_time_ns()-cpu,
                                 worker_cpu_ns=time.thread_time_ns()-thread))


def events(boundary, sent, received):
    result = old_events(boundary, sent, received)
    server_calls.append(dict(call=len(server_calls), boundary=boundary))
    return result


def make_client(selection, cfg):
    client = old_make(selection, cfg)
    old_session = client.session

    @asynccontextmanager
    async def session(endpoint):
        async with old_session(endpoint) as send:
            async def metered(body):
                cpu, start = time.process_time_ns(), time.monotonic_ns()
                try:
                    return await send(body)
                finally:
                    end = time.monotonic_ns()
                    client_calls.append(dict(call=len(client_calls), pid=os.getpid(),
                                             start_ns=start, end_ns=end,
                                             process_cpu_ns=time.process_time_ns()-cpu))
            yield metered

    client.session = session
    return client


lerobot.LeRobotEngine.act = act
openai_chat.engine_events = events
controller.make_client = make_client
result = None
model_hash = None
if config.stack == 'A':
    models = json.loads((Path(__file__).parent / 'model-sha256.json').read_text())
    model_hash = models[str(config.llama_server.model)]['sha256']
try:
    result = controller.run_cell(config, config.cells[0], selection, None, model_hash,
                                 functional=args.functional, observed_contention=not args.functional)
finally:
    report = dict(config=str(args.config), warmup_calls=config.harness.warmup_frames,
                  reference_scope='CPU meters fixed in both monitor arms; no per-call writes',
                  client_calls=client_calls, policy_calls=policy_calls, server_calls=server_calls,
                  cell_directory=str(result) if result else None)
    (args.config.with_suffix('.cpu.json')).write_text(json.dumps(report, indent=2)+'\n')
