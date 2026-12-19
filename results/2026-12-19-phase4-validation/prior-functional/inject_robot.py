"""Inject a delayed real GPU reply, then invalid actions, through the current controller."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from harness import config, controller, serving
from harness.engines.lerobot import LeRobotClient

ROOT = Path(__file__).parent
cfg = config.load(Path('configs/stack_b_replay.toml'))
cfg = replace(cfg, harness=replace(cfg.harness, runs_dir=ROOT/'robot-injected'))


class FaultClient(LeRobotClient):
    @asynccontextmanager
    async def session(self, endpoint):
        async with super().session(endpoint) as send:
            count = 0

            async def inject(body):
                nonlocal count
                index = count
                count += 1
                reply = await send(body)
                if index == cfg.harness.warmup_frames + 1:
                    print('Injecting 1.8 s after the first refill reply', flush=True)
                    await asyncio.sleep(1.8)
                elif index == cfg.harness.warmup_frames + 2:
                    print('Injecting invalid actions in the following reply', flush=True)
                    reply = replace(reply, actions=np.full((50, 6), np.nan))
                return reply

            yield inject


with patch.object(controller, 'make_client', lambda *args: FaultClient()):
    controller.run_cell(cfg, cfg.cells[0], serving.select(cfg), None, None, functional=True)
