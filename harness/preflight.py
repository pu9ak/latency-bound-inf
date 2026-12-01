"""Before a cell starts anything, check that the GPU is idle enough to measure on.

Labmates' jobs share the GPU. A periodic one slowed 9 of 50 frames in gate 2
and nothing in the run flagged it. So the controller samples total GPU load
for `preflight_window_s` before it starts the tenant or any planned co-runner,
and stops the cell if any sample is above `gpu_load_limit_pct`. The peak, not
the mean, is compared: a periodic job shows up as a burst, which a mean over the
window would hide.

The source is the same nvidia-smi stream as gpu_util.csv. It reports total
load only: the Thor has no per-process GPU load, so our own idle processes and
a labmate's count the same.

Without nvidia-smi there is nothing to measure. That is expected only on a
laptop running the dummy engine (gate 1), where the verdict is `unmeasured` and
the cell runs. With a real engine a missing nvidia-smi fails the check: a broken
PATH on the Thor must not silently turn it off.

The manifest keeps the raw samples, the limit and the verdict. The peak is not
stored; it is recomputed from the samples when needed. Load during the run is
checked afterwards, from gpu_util.csv, by harness/report.py.
"""

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

from harness.device import gpu_util_command


class GpuBusy(RuntimeError):
    """The GPU was busier than the cell's limit, so the cell did not start."""


@dataclass
class Preflight:
    limit_pct: float
    window_s: float
    samples: list[tuple[float, str]]  # (monotonic t, nvidia-smi line as printed)
    verdict: str  # "pass", "fail", or "unmeasured" (no nvidia-smi, dummy engine only)
    found_nvidia_smi: bool = True

    def loads(self) -> list[float]:
        """The samples that parse as a percentage."""
        values = []
        for _, text in self.samples:
            try:
                values.append(float(text))
            except ValueError:
                continue
        return values

    def message(self) -> str:
        loads = self.loads()
        if not self.found_nvidia_smi:
            if self.verdict == "unmeasured":
                return "GPU load not measured: no nvidia-smi on this machine (dummy engine)"
            return f"GPU load not measured: nvidia-smi not found on PATH; limit {self.limit_pct:g}%"
        if not loads:
            return (
                f"GPU load unreadable: none of {len(self.samples)} nvidia-smi lines "
                f"in {self.window_s:g} s was a number; limit {self.limit_pct:g}%"
            )
        over = sum(load > self.limit_pct for load in loads)
        return (
            f"GPU load peak {max(loads):g}% over {self.window_s:g} s "
            f"(mean {sum(loads) / len(loads):.1f}%, {over} of {len(loads)} samples "
            f"above the limit); limit {self.limit_pct:g}%"
        )

    def manifest(self) -> dict:
        return {
            "gpu_load_limit_pct": self.limit_pct,
            "window_s": self.window_s,
            "verdict": self.verdict,
            "found_nvidia_smi": self.found_nvidia_smi,
            "samples": [{"t": round(t, 6), "gpu_util_pct": text} for t, text in self.samples],
        }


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


def check_gpu_load(limit_pct: float, window_s: float, allow_unmeasured: bool) -> Preflight:
    """Sample total GPU load and judge it against the limit. Never raises; see `require`.

    `allow_unmeasured` lets the cell run when there is no nvidia-smi (dummy engine only).
    """
    samples = sample_gpu_load(window_s)
    if samples is None:
        verdict = "unmeasured" if allow_unmeasured else "fail"
        return Preflight(limit_pct, window_s, [], verdict, found_nvidia_smi=False)
    preflight = Preflight(limit_pct, window_s, samples, "pass")
    loads = preflight.loads()
    if not loads or max(loads) > limit_pct:
        preflight.verdict = "fail"
    return preflight


def require(preflight: Preflight) -> None:
    """Raise GpuBusy unless the preflight passed or was allowed to go unmeasured."""
    if preflight.verdict == "fail":
        raise GpuBusy(preflight.message())
