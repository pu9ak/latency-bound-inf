"""#19 check: CUDA memory held (nsys --cuda-memory-usage events) against nvidia-smi per process.

    uv run python visualizer/scripts/cuda_memory_check.py <bundle dir> [<bundle dir> ...]

Device memory held = device allocations minus device frees over the whole trace (the events
start with the process under nsys launch). nvidia-smi's figure for tenant 0's process is
meta.json gpu_apps, read while the tenants ran. The difference is what the driver holds without an
allocation call (CUDA context, kernel code).
"""

import json
import re
import sys
from pathlib import Path


def main() -> None:
    for bundle_dir in map(Path, sys.argv[1:]):
        bundle = json.loads((bundle_dir / "bundle.json").read_text())
        meta = json.loads((bundle_dir / "meta.json").read_text())
        cm = bundle.get("cuda_memory")
        if not cm:
            print(f"{bundle_dir.name}: no CUDA memory events")
            continue
        mib = 1024 * 1024
        device = cm["held_bytes_end"]["device"] / mib
        pinned = cm["held_bytes_end"]["pinned host"] / mib
        smi = [float(m.group(1)) for a in meta.get("gpu_apps") or []
               if (m := re.match(r"([\d.]+)\s*MiB", a["used_memory"]))]  # fmt: skip
        line = f"{bundle_dir.name}: events {cm['events']}, {cm['scope']}; device {device:.1f} MiB"
        line += f", pinned host {pinned:.1f} MiB"
        if len(smi) == 1:
            line += f"; nvidia-smi {smi[0]:.0f} MiB; difference {smi[0] - device:+.1f} MiB "
            line += f"({100 * (smi[0] - device) / smi[0]:+.1f}%)"
        print(line)


if __name__ == "__main__":
    main()
