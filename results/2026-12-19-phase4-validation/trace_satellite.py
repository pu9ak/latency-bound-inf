"""Functional-only satellite trace. Flush only after the cell is finished."""
import asyncio,json,time
from contextlib import asynccontextmanager
from pathlib import Path
import torch
from harness import controller,config as configs,serving
from harness.engines import openai_chat

ROOT=Path(__file__).parent
cfg=configs.load(ROOT/'satellite-trace.toml')
old_make=controller.make_client;old_events=openai_chat.engine_events
calls=[];boundaries=[]


def events(boundary,sent,received):
    result=old_events(boundary,sent,received);boundaries.append(boundary);return result


def make(selection,config):
    client=old_make(selection,config);old_session=client.session
    @asynccontextmanager
    async def session(endpoint):
        async with old_session(endpoint) as send:
            async def traced(body):
                index=len(calls)
                if index==cfg.harness.warmup_frames:torch.cuda.cudart().cudaProfilerStart()
                before=time.monotonic_ns();torch.cuda.nvtx.range_push(f'phase4_satellite_call={index};host_ns={before}')
                after=time.monotonic_ns()
                try:return await send(body)
                finally:
                    done=time.monotonic_ns();torch.cuda.nvtx.range_pop();popped=time.monotonic_ns()
                    calls.append(dict(index=index,push_before_ns=before,push_after_ns=after,done_ns=done,pop_after_ns=popped))
            yield traced
    client.session=session;return client


controller.make_client=make;openai_chat.engine_events=events
try:
    controller.run_cell(cfg,cfg.cells[0],serving.select(cfg),None,None,functional=True)
finally:
    (ROOT/'satellite-trace-calls.json').write_text(json.dumps(dict(calls=calls,boundaries=boundaries),indent=2)+'\n')
    torch.cuda.cudart().cudaProfilerStop()
