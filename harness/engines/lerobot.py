"""A LeRobot policy (SmolVLA, pi0.5, ...) as a serving engine and its client, for Stack B.

The split follows harness/engines/base.py, with the policy in this process:

- `LeRobotEngine` is the server. Starting it loads the policy onto its device
  (harness.engines.lerobot_policy) and checks the inputs the config declares
  against the loaded policy. Its endpoint is itself: `act()` runs one
  observation and reports the engine's own stage times.
- `LeRobotClient` is the client. A body is one observation and the task text.
  Its session calls `act()` on one worker thread, so one request is on the GPU
  at a time and the event loop keeps emitting frames meanwhile, and it
  timestamps the reply when it is back on the event loop.

LeRobot and torch are imported when the engine starts, not at import time, so
the controller and the tests run without them.
"""

import asyncio
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from harness.config import PolicyConfig
from harness.engines.base import PolicyInputs, Reply

PROTOCOL = "in-process-policy"


def load_policy(settings: PolicyConfig) -> tuple[object, str]:
    """Load the policy onto its device. Returns it and LeRobot's version."""
    import lerobot

    from harness.engines.lerobot_policy import LeRobotPolicy

    policy = LeRobotPolicy(settings.checkpoint, settings.type, settings.device)
    return policy, lerobot.__version__


def shape_mismatches(settings: PolicyConfig, policy) -> list[str]:
    """Where the inputs the config declares differ from what the loaded policy takes."""
    problems = []
    if settings.cameras is not None:
        loaded = {key: tuple(shape) for key, shape in policy.camera_shapes().items()}
        if loaded != settings.cameras:
            problems.append(f"cameras: config says {settings.cameras}, policy takes {loaded}")
    if settings.state_dim is not None and settings.state_dim != policy.state_dim():
        problems.append(
            f"state_dim: config says {settings.state_dim}, policy takes {policy.state_dim()}"
        )
    return problems


class LeRobotEngine:
    name = "lerobot"
    protocol = PROTOCOL

    def __init__(
        self,
        settings: PolicyConfig,
        load: Callable[[PolicyConfig], tuple[object, str]] | None = None,
    ):
        self.settings = settings
        self._load = load or load_policy  # tests pass a fake policy here
        self.policy = None
        self.version = "not loaded"

    def __enter__(self) -> "LeRobotEngine":
        self.policy, self.version = self._load(self.settings)
        problems = shape_mismatches(self.settings, self.policy)
        if problems:
            self.policy = None
            raise ValueError(f"policy {self.settings.name}: " + "; ".join(problems))
        return self

    def __exit__(self, *exc) -> None:
        self.policy = None

    @property
    def endpoint(self) -> "LeRobotEngine":
        return self  # in process: the client calls act() directly

    def pids(self) -> set[int]:
        return {os.getpid()}

    def describe(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "protocol": self.protocol,
            "policy": self.settings.name,
            "type": self.settings.type,
            "checkpoint": self.settings.checkpoint,
            "device": self.settings.device,
            "quant": self.quant(),
        }

    def quant(self) -> str:
        """The precision the weights were loaded in, e.g. 'bfloat16'."""
        return self.policy.weight_dtype()

    def prepare_cell(self, cell) -> None:
        """Nothing per cell: the policy is the same for every cell that names it."""

    def policy_inputs(self, settings) -> PolicyInputs:
        """What the loaded policy takes, which the config's declared shapes were checked against."""
        return PolicyInputs(
            cameras=self.camera_shapes(),
            state_dim=self.state_dim(),
            quant=self.quant(),
            manifest={"lerobot_version": self.version},
        )

    def camera_shapes(self) -> dict[str, tuple[int, int, int]]:
        return {key: tuple(shape) for key, shape in self.policy.camera_shapes().items()}

    def state_dim(self) -> int:
        return self.policy.state_dim()

    def act(self, observation: object, task: str):
        """Run one observation; blocks. Returns the policy's ChunkReply."""
        return self.policy.act(observation, task)


class LeRobotClient:
    name = "lerobot"
    protocol = PROTOCOL

    def prepare_observation(self, observation: dict, task: str) -> object:
        return observation, task

    @asynccontextmanager
    async def session(self, endpoint: LeRobotEngine):
        worker = ThreadPoolExecutor(max_workers=1)
        loop = asyncio.get_running_loop()

        def act(observation, task):
            started = time.monotonic()
            chunk = endpoint.act(observation, task)
            # act() returns a postprocessed CPU array, after GPU completion.
            # Capture this on the worker, before event-loop scheduling delay.
            ready = time.monotonic()
            return chunk, started, ready

        async def send(body: tuple[dict, str]) -> Reply:
            observation, task = body
            submitted = time.monotonic()
            chunk, started, ready = await loop.run_in_executor(worker, act, observation, task)
            t = time.monotonic()  # client-observed: back on the event loop
            return Reply(
                t_first_token=None,  # the chunk arrives all at once
                t_last_token=t,
                text="",
                n_prompt_tokens=None,
                n_output_tokens=None,
                engine_prompt_ms=None,
                engine_decode_ms=None,
                n_actions=chunk.n_actions,
                actions=getattr(chunk, "actions", None),
                engine_stages_ms=chunk.stages_ms,
                t_engine_submit=submitted,
                t_engine_start=started,
                t_engine_ready=ready,
            )

        try:
            yield send
        finally:
            worker.shutdown()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "protocol": self.protocol,
            "workers": 1,
            "engine_timing": "decoded submission to CPU output; time.monotonic",
        }
