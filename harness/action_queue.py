"""Open-loop action replay. All times are monotonic seconds, all indices are control ticks."""

import asyncio
import time
from dataclasses import dataclass

import numpy as np

from harness.feeder import EmitterFault, MailboxRun, sleep_until
from harness.mailbox import Frame


@dataclass
class Action:
    command: np.ndarray
    observation: int
    source_time: float
    request: int


class ActionQueue:
    """One command per future tick. The newest prediction wins unexpired overlaps."""

    def __init__(self, hz: int, chunk: int, dim: int):
        self.hz, self.chunk, self.dim = hz, chunk, dim
        self.actions: dict[int, Action] = {}
        self.origin: float | None = None
        self.consumed = 0

    def due(self, tick: int) -> float:
        return self.origin + tick / self.hz

    def install(self, commands, observation: int, source_time: float, request: int) -> float:
        values = np.asarray(commands)
        if values.shape != (self.chunk, self.dim) or values.dtype.kind not in "fiu":
            raise ValueError(f"expected a numeric {self.chunk} x {self.dim} action chunk")
        if not np.isfinite(values).all():
            raise ValueError("non-finite action")
        pending = {
            observation + i: Action(value, observation, source_time, request)
            for i, value in enumerate(values, 1)
        }
        # This code and dispatch share a single event loop. No await between
        # the timestamp and publication, so expired slots are never installed.
        installed = time.monotonic()
        if self.origin is not None:
            installed_ns = round(installed * 1e9)
            valid = {
                target: action
                for target, action in pending.items()
                # Compare at the clock's ns resolution. Different ways of adding
                # fractional ticks can differ by a floating point rounding bit.
                if target > self.consumed and round(self.due(target) * 1e9) >= installed_ns
            }
            if not valid:
                raise ValueError("all predicted actions expired before installation")
            self.actions.update(valid)
        else:
            self.actions.update(pending)
        return installed

    def dispatch(self, tick: int) -> Action | None:
        if tick != self.consumed + 1:
            raise ValueError("control ticks must be consecutive")
        self.consumed = tick
        return self.actions.pop(tick, None)

    def covered_until(self) -> int:
        last = self.consumed
        while last + 1 in self.actions:
            last += 1
        return last


async def run_control(
    run: MailboxRun, send_frame, ids, cell, start_delay_s, stop_at, late_fraction
):
    """Bootstrap with observation zero. Each subsequent control tick consumes one slot."""
    settings = cell.control
    queue = ActionQueue(settings.hz, settings.chunk, settings.dim)

    async def predict(tick, due, wake, deadline):
        req = run.frames_emitted
        run.frames_emitted += 1
        frame = Frame(req, ids[tick % len(ids)], wake, deadline, t_scheduled=due)
        record = await send_frame(frame, tick, queue)
        run.records.append(record)
        return record

    start = time.monotonic() + start_delay_s
    if stop_at is not None and start >= stop_at:
        return
    await sleep_until(start)
    initial = await predict(0, start, time.monotonic(), None)
    if initial.outcome != "ok":
        raise ValueError(f"could not prime action queue: {initial.error}")
    queue.origin = time.monotonic()
    pending = None
    try:
        for tick in range(1, cell.frames + 1):
            scheduled = queue.due(tick)
            if stop_at is not None and scheduled >= stop_at:
                break
            await sleep_until(scheduled)
            wake = time.monotonic()
            if wake - scheduled > late_fraction / settings.hz:
                run.emitter_faults.append(EmitterFault(tick, wake - scheduled))
            command = queue.dispatch(tick)
            last = queue.covered_until()
            left = last - tick
            run.control_ticks.append(
                {
                    "tick": tick,
                    "scheduled": scheduled,
                    "dispatch": wake,
                    "remaining": left,
                    "request": command.request if command else None,
                    "source_time": command.source_time if command else None,
                    "observation": command.observation if command else None,
                    "command": command.command.tolist() if command else None,
                }
            )
            if pending is not None and pending.done():
                pending.result()
                pending = None
            # Avoid a refill whose entire useful period is outside this replay.
            # When the queue is already empty (left == 0), target the next tick
            # that could still be saved from stalling rather than a zero budget.
            if pending is None and left <= settings.refill and last < cell.frames:
                cutoff = queue.due(last if left > 0 else tick + 1)
                pending = asyncio.create_task(predict(tick, scheduled, wake, cutoff))
        if pending is not None:
            await pending
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
