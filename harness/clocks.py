"""Pin the CPU, GPU and memory clocks to their maximum for a run, and put them back.

Uses `jetson_clocks` through the four commands that sudo allows here without a password. The
settings to go back to are stored first. A marker file says that clocks are pinned by us: if a
run is killed before it can restore them, the next one keeps the stored settings instead of
overwriting them with the pinned ones, and restores them when it ends.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

STORED = Path("/home/pulak/.cache/lbi-l4t_dfs.conf")  # the path in the sudo rule
MARKER = Path.home() / ".cache/lbi-clocks-pinned.json"
CPU = Path("/sys/devices/system/cpu")
GPU = Path("/sys/class/devfreq/gpu-gpc-0")
MEMORY = Path("/sys/class/devfreq/bwmgr")


def read_khz_ranges() -> dict[str, list[int]]:
    """[min, max] of every clock we pin: each CPU, the GPU and the memory controller."""
    ranges = {}
    for policy in sorted(CPU.glob("cpu[0-9]*/cpufreq"), key=lambda p: int(p.parent.name[3:])):
        ranges[policy.parent.name] = [
            int((policy / f"scaling_{end}_freq").read_text()) for end in ("min", "max")
        ]
    for name, path in [("gpu", GPU), ("memory", MEMORY)]:
        ranges[name] = [int((path / f"{end}_freq").read_text()) for end in ("min", "max")]
    return ranges


def jetson_clocks(*args: str) -> None:
    result = subprocess.run(
        ["sudo", "-n", "/usr/bin/jetson_clocks", *args],
        input="y\n",  # --store asks before it overwrites the last run's file
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"jetson_clocks {' '.join(args)}: {result.stderr or result.stdout}")


class PinnedClocks:
    """`with PinnedClocks() as clocks:`; `clocks.info` goes into each cell's manifest."""

    def __enter__(self) -> "PinnedClocks":
        before = read_khz_ranges()
        left_pinned = MARKER.exists()
        if not left_pinned:
            jetson_clocks("--store", str(STORED))
        MARKER.write_text(json.dumps({"pid": os.getpid(), "before": before}) + "\n")
        self.info = {"pinned": True, "before": before, "earlier_run_left_pinned": left_pinned}
        try:
            jetson_clocks()
            time.sleep(1)
            self.info["during"] = read_khz_ranges()
            loose = [k for k, (low, high) in self.info["during"].items() if low != high]
            if loose:
                raise RuntimeError(f"clocks not pinned: {loose}")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        jetson_clocks("--restore", str(STORED))
        MARKER.unlink(missing_ok=True)
        after = read_khz_ranges()
        if all(low == high for low, high in after.values()):
            print("warning: clocks are still pinned after the restore", file=sys.stderr)
