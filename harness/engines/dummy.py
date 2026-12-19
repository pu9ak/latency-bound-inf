"""A stand-in model that sleeps instead of inferring.

Used to validate the harness itself (DESIGN.md section 4, gate 1): the sleep
distribution is known, so the overwrite count and miss rate it should produce
can be predicted and compared with what the harness recorded.

Sleeps are drawn in the order requests are served, from a seeded generator,
so `harness.gate1` can regenerate the same draws and replay them through a
model of the mailbox.

The split mirrors a real engine: `DummyEngine` is the server (it draws and
sleeps, and reports the sleep as its prompt time), and `DummyClient` is the
client (it calls the engine in process and timestamps the answer on return).
"""

import asyncio
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import numpy as np

from harness.engines.base import PolicyInputs, Reply


@dataclass(frozen=True)
class SleepDistribution:
    kind: str  # "uniform" or "constant"
    low_s: float
    high_s: float
    seed: int

    def draws(self, n: int) -> list[float]:
        """The first n sleep durations this distribution produces."""
        rng = np.random.default_rng(self.seed)
        if self.kind == "constant":
            return [self.low_s] * n
        if self.kind == "uniform":
            return rng.uniform(self.low_s, self.high_s, size=n).tolist()
        raise ValueError(f"unknown sleep distribution {self.kind!r}")


PROTOCOL = "in-process-sleep"


class DummyEngine:
    name = "dummy"
    version = "sleep"
    protocol = PROTOCOL

    def __init__(self, distribution: SleepDistribution, label: str = "keep"):
        self.distribution = distribution
        self.label = label
        self._rng = np.random.default_rng(distribution.seed)
        self.sleeps: list[float] = []  # every draw, in service order, including warm-up

    def __enter__(self) -> "DummyEngine":
        return self

    def __exit__(self, *exc) -> None:
        pass

    @property
    def endpoint(self) -> "DummyEngine":
        return self  # in process: the client calls serve() directly

    def pids(self) -> set[int]:
        return {os.getpid()}

    def describe(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "protocol": self.protocol,
            "label": self.label,
        }

    def _next_sleep(self) -> float:
        if self.distribution.kind == "constant":
            sleep = self.distribution.low_s
        else:
            sleep = float(self._rng.uniform(self.distribution.low_s, self.distribution.high_s))
        self.sleeps.append(sleep)
        return sleep

    def prepare_actions(self, chunk: int, dim: int):
        self.actions = np.zeros((chunk, dim), dtype=np.float32)

    def prepare_cell(self, cell) -> None:
        """A control cell's replies carry a fixed action chunk of the cell's shape."""
        if cell.control:
            self.prepare_actions(cell.control.chunk, cell.control.dim)

    def policy_inputs(self, settings) -> PolicyInputs:
        """No policy is loaded: the config's declared shapes (none, if it declares none)."""
        return PolicyInputs(
            cameras=settings.cameras or {}, state_dim=settings.state_dim or 0, quant="n/a"
        )

    async def serve(self) -> tuple[str, float]:
        """Answer one request: sleep the next draw. Returns the label and the sleep in seconds."""
        sleep = self._next_sleep()
        await asyncio.sleep(sleep)
        return self.label, sleep


class DummyClient:
    name = "dummy"
    protocol = PROTOCOL

    def prepare(self, image_png: bytes, prompt: str, max_tokens: int) -> object:
        return None  # nothing to encode; the image is never looked at

    def prepare_observation(self, observation: dict, task: str) -> object:
        return None  # Stack B: the observation is never looked at either

    @asynccontextmanager
    async def session(self, endpoint: DummyEngine):
        async def send(body: object) -> Reply:
            label, sleep = await endpoint.serve()
            t = time.monotonic()
            return Reply(
                t_first_token=t,
                t_last_token=t,
                text=label,
                actions=getattr(endpoint, "actions", None),
                n_actions=len(endpoint.actions) if hasattr(endpoint, "actions") else None,
                n_prompt_tokens=0,
                n_output_tokens=1,
                engine_prompt_ms=sleep * 1000,
                engine_decode_ms=0.0,
            )

        yield send

    def describe(self) -> dict:
        return {"name": self.name, "protocol": self.protocol}
