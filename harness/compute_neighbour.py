"""The "compute" neighbour load: busy GPU neighbours that touch almost no memory.

harness.tenancy starts one compute_neighbour process per background tenant for a cell with
load = "compute" (instead of a llama-server and its load generator). The program
(compute_neighbour.cu, next to this file) launches an arithmetic-only kernel back to back, so
the neighbour takes its share of the GPU (its time slices, or its MPS partition) without
moving data through L2 or DRAM. It separates "a neighbour is running" from "a neighbour's
data evicts tenant 0's" (lab trial, #43 step 9).

The binary is built on first use into ~/.cache/lbi-compute-neighbour/, named by the source's
SHA-256, for the GPU's architecture (CUDA_ARCH, default sm_110).
"""

import hashlib
import os
import subprocess
from pathlib import Path

SOURCE = Path(__file__).with_name("compute_neighbour.cu")
BUILD_DIR = Path.home() / ".cache" / "lbi-compute-neighbour"
NVCC = Path(os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc"))
KERNEL_MS = 50.0  # GPU time per kernel; back to back, so the neighbour is always runnable


def binary() -> Path:
    """The built program for the current source; built here if missing."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    path = BUILD_DIR / f"compute_neighbour-{digest}"
    if not path.exists():
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        arch = os.environ.get("CUDA_ARCH", "sm_110")
        subprocess.run(
            [str(NVCC), f"-arch={arch}", "-O3", "-o", str(path), str(SOURCE)],
            check=True,
            capture_output=True,
        )
    return path


def command(out: Path, kernel_ms: float = KERNEL_MS) -> list[str]:
    return [str(binary()), str(out), str(kernel_ms)]
