"""Before a cell starts anything, check that the GPU is idle enough to measure on.

Labmates' jobs share the GPU. A periodic one slowed 9 of 50 frames in gate 2
and nothing in the run flagged it. So the controller samples total GPU load
for `preflight_window_s` before it starts the tenant or any planned co-runner.
If any sample is above `gpu_load_limit_pct` the GPU is busy. The peak, not the
mean, is compared: a periodic job shows up as a burst, which a mean over the
window would hide.

A busy GPU does not stop an overnight run. The check is repeated, a fresh
window each time with a pause between, for up to `preflight_wait_s`, and stops
early if the cell would no longer fit before --max-minutes. If the GPU is still
busy, the cell is skipped (GpuBusy): no tenant starts and no frame is sent, its
manifest says `"skipped": "gpu_busy"`, and the controller goes on to the next
cell.

The source is the same nvidia-smi stream as gpu_util.csv. It reports total
load only: the Thor has no per-process GPU load, so our own idle processes and
a labmate's count the same.

Without nvidia-smi there is nothing to measure. That is expected only on a
laptop running the dummy engine (gate 1), where the verdict is `unmeasured` and
the cell runs. With a real engine a missing nvidia-smi, or one whose lines are
not numbers, raises PreflightFailed, which stops the whole run: every later
cell would fail the same way, and a broken PATH on the Thor must not silently
turn the check off.

Every attempt's raw samples go to the cell's preflight.csv (attempt, t,
gpu_util_pct), stamped on the same monotonic clock as gpu_util.csv; the
manifest keeps the limit, the window, the wait and each attempt's verdict. The
peak is not stored; it is recomputed from the samples when needed. Load during
the run is checked afterwards, from gpu_util.csv, by harness/report.py.
"""

import csv
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from harness.device import gpu_util_command

# Pause between attempts while waiting for a quiet GPU. It only spaces the
# attempts out; it does not change what a cell measures.
RETRY_PAUSE_S = 10.0

CSV_COLUMNS = ["attempt", "t", "gpu_util_pct"]  # attempt counts from 1, as in the messages

# An attempt's verdict.
PASS = "pass"
BUSY = "busy"  # a sample above the limit: wait, then skip the cell
UNREADABLE = "unreadable"  # nvidia-smi printed no numbers: stop the run
NO_NVIDIA_SMI = "no nvidia-smi"  # with a real engine: stop the run
UNMEASURED = "unmeasured"  # no nvidia-smi, dummy engine: run anyway


class GpuBusy(RuntimeError):
    """The GPU stayed busier than the limit for the whole wait: skip this cell."""


class PreflightFailed(RuntimeError):
    """GPU load could not be measured: stop the run, every cell would fail the same way."""


@dataclass
class Attempt:
    samples: list[tuple[float, str]]  # (monotonic t, nvidia-smi line as printed)
    verdict: str

    def loads(self) -> list[float]:
        """The samples that parse as a percentage."""
        values = []
        for _, text in self.samples:
            try:
                values.append(float(text))
            except ValueError:
                continue
        return values


@dataclass
class Preflight:
    limit_pct: float
    window_s: float
    wait_s: float
    attempts: list[Attempt] = field(default_factory=list)
    stopped_waiting: str | None = None  # "wait_s" or "max_minutes" if it gave up while busy

    @property
    def verdict(self) -> str:
        return self.attempts[-1].verdict

    def message(self) -> str:
        """What the last attempt saw, and how long the wait was if there was one."""
        last = self.attempts[-1]
        loads = last.loads()
        limit = f"limit {self.limit_pct:g}%"
        if last.verdict == UNMEASURED:
            return "GPU load not measured: no nvidia-smi on this machine (dummy engine)"
        if last.verdict == NO_NVIDIA_SMI:
            return f"GPU load not measured: nvidia-smi not found on PATH; {limit}"
        if last.verdict == UNREADABLE:
            return (
                f"GPU load unreadable: none of {len(last.samples)} nvidia-smi lines "
                f"in {self.window_s:g} s was a number; {limit}"
            )
        over = sum(load > self.limit_pct for load in loads)
        text = (
            f"GPU load peak {max(loads):g}% over {self.window_s:g} s "
            f"(mean {sum(loads) / len(loads):.1f}%, {over} of {len(loads)} samples "
            f"above the limit); {limit}"
        )
        if len(self.attempts) > 1:
            text += f"; attempt {len(self.attempts)}"
        if self.stopped_waiting == "wait_s":
            text += f"; gave up after preflight_wait_s = {self.wait_s:g} s"
        elif self.stopped_waiting == "max_minutes":
            text += "; gave up waiting: the cell would no longer fit in --max-minutes"
        return text

    def manifest(self) -> dict:
        return {
            "gpu_load_limit_pct": self.limit_pct,
            "window_s": self.window_s,
            "wait_s": self.wait_s,
            "stopped_waiting": self.stopped_waiting,
            "attempts": [{"attempt": i, "verdict": a.verdict} for i, a in self.numbered()],
        }

    def numbered(self) -> list[tuple[int, Attempt]]:
        return list(enumerate(self.attempts, start=1))

    def write_csv(self, path: Path) -> None:
        """Every attempt's samples, as nvidia-smi printed them (header only if unmeasured)."""
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for i, attempt in self.numbered():
                for t, text in attempt.samples:
                    writer.writerow([i, f"{t:.6f}", text])


def sample_gpu_load(window_s: float, interval_ms: int = 100) -> list[tuple[float, str]] | None:
    """nvidia-smi's total GPU load lines for `window_s`, stamped on arrival; None without it."""
    if not shutil.which("nvidia-smi"):
        return None
    process = subprocess.Popen(
        gpu_util_command(interval_ms),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    samples: list[tuple[float, str]] = []

    def read_lines() -> None:
        for line in process.stdout:
            samples.append((time.monotonic(), line.strip()))

    reader = threading.Thread(target=read_lines, daemon=True)
    reader.start()
    time.sleep(window_s)
    process.terminate()
    process.wait()
    reader.join(timeout=5)
    return list(samples)


def check_gpu_load(limit_pct: float, window_s: float, allow_unmeasured: bool) -> Attempt:
    """One window of total GPU load, judged against the limit.

    `allow_unmeasured` lets the cell run when there is no nvidia-smi (dummy engine only).
    """
    samples = sample_gpu_load(window_s)
    if samples is None:
        return Attempt([], UNMEASURED if allow_unmeasured else NO_NVIDIA_SMI)
    attempt = Attempt(samples, PASS)
    loads = attempt.loads()
    if not loads:
        attempt.verdict = UNREADABLE
    elif max(loads) > limit_pct:
        attempt.verdict = BUSY
    return attempt


def wait_for_quiet_gpu(
    limit_pct: float,
    window_s: float,
    wait_s: float,
    allow_unmeasured: bool,
    run_s: float,
    stop_at: float | None,
    on_attempt=lambda preflight: None,
) -> Preflight:
    """Check, and while the GPU is busy check again, for up to `wait_s`. Never raises.

    `run_s` is how long the cell needs once the GPU is quiet. A retry is not
    started if, after it, the cell would no longer finish before `stop_at`
    (--max-minutes). `on_attempt` is called after each attempt, e.g. to print it.
    """
    give_up_at = time.monotonic() + wait_s
    preflight = Preflight(limit_pct, window_s, wait_s)
    while True:
        preflight.attempts.append(check_gpu_load(limit_pct, window_s, allow_unmeasured))
        on_attempt(preflight)
        if preflight.verdict != BUSY:
            return preflight
        next_attempt_ends = time.monotonic() + RETRY_PAUSE_S + window_s
        if next_attempt_ends > give_up_at:
            preflight.stopped_waiting = "wait_s"
            return preflight
        if stop_at is not None and next_attempt_ends + run_s > stop_at:
            preflight.stopped_waiting = "max_minutes"
            return preflight
        time.sleep(RETRY_PAUSE_S)


def require(preflight: Preflight) -> None:
    """Raise GpuBusy (skip the cell) or PreflightFailed (stop the run) unless it may start."""
    if preflight.verdict == BUSY:
        raise GpuBusy(preflight.message())
    if preflight.verdict in (UNREADABLE, NO_NVIDIA_SMI):
        raise PreflightFailed(preflight.message())
