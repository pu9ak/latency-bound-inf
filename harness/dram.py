"""System-wide DRAM traffic during a cell, from the SoC fabric's counters: dram.csv.

The counter program needs the capability cap_perfmon, which an administrator gave to one built
binary (`sudo setcap cap_perfmon=ep`). Its source is harness/native/dram_counters.c; a rebuilt
or copied binary needs the capability again, so this module never builds it.

Columns are cumulative bytes (harness.memory_curves calibrates them on copies of known size):
t_monotonic, cpu_rd, cpu_wr, noncpu_rd, noncpu_wr, gpu_rd, gpu_wr.
"""

import subprocess
import sys
import time
from pathlib import Path

COUNTER = Path.home() / ".cache/lbi-dram-counters/dram_counters"
# The program writes in 4 KB blocks, up to 60 rows: wait this many rows before stopping it, so
# that everything up to the end of the cell has reached the file.
FLUSH_ROWS = 70


class DramCounters:
    def __init__(self, path: Path, interval_ms: float, max_s: float, counter: Path = COUNTER):
        self.path = path
        self.interval_ms = interval_ms
        self.max_s = max_s  # the program ends by itself after this long, if we cannot stop it
        self.counter = counter
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "DramCounters":
        with self.path.open("w") as out:
            self.process = subprocess.Popen(
                [str(self.counter), str(self.max_s), str(self.interval_ms)],
                stdout=out,
                stderr=subprocess.PIPE,
                text=True,
            )
        time.sleep(0.2)
        if self.process.poll() is not None:
            raise RuntimeError(f"DRAM counters did not start: {self.process.stderr.read()}")
        return self

    def __exit__(self, *exc) -> None:
        time.sleep(FLUSH_ROWS * self.interval_ms / 1000)
        if self.process.poll() is not None:
            print("warning: the DRAM counters stopped before the cell ended", file=sys.stderr)
        self.process.terminate()
        self.process.wait(timeout=5)
        self._drop_partial_line()

    def _drop_partial_line(self) -> None:
        text = self.path.read_text()
        self.path.write_text(text[: text.rfind("\n") + 1])

    def describe(self) -> dict:
        return {"counter": str(self.counter), "interval_ms": self.interval_ms}
