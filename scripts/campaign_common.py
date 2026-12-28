"""Small shared utilities for the four-experiment campaign."""

import ctypes
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CAMPAIGN = REPO.parent / "thor-four-experiments-campaign"
BACKUP = Path("/home/pulak/.cache/lbi-l4t_dfs.conf")
PYTHON = "/data/projects/pulak/envs/lerobot/bin/python"
ENV = dict(
    os.environ,
    PYTHONPATH=str(REPO) + ":/home/pulak/Desktop/thor-harness-review/dataset-deps",
    HF_HUB_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_XET="1",
    PYTHONUNBUFFERED="1",
    PYTHONDONTWRITEBYTECODE="1",
)


def background_allowed(queue):
    """Only an explicitly amended protocol may admit unrelated GPU clients."""
    policy = queue.get("protocol", {}).get("external_activity", "reject")
    if policy not in ("reject", "observe"):
        raise ValueError(f"Unknown external activity policy: {policy}")
    return policy == "observe"


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def settings():
    paths = list(Path("/sys/class/devfreq").glob("*/min_freq"))
    paths += list(Path("/sys/class/devfreq").glob("*/max_freq"))
    for pattern in (
        "cpu*/cpufreq/scaling_min_freq",
        "cpu*/cpufreq/scaling_max_freq",
        "cpu*/cpufreq/scaling_governor",
        "cpu*/cpuidle/state*/disable",
    ):
        paths += list(Path("/sys/devices/system/cpu").glob(pattern))
    return {str(p): p.read_text().strip() for p in sorted(paths)}


def command(args, timeout=30, **kwargs):
    answer = subprocess.run(args, capture_output=True, text=True, timeout=timeout, **kwargs)
    if answer.returncode:
        raise RuntimeError(f"Command failed {args}: {answer.stdout} {answer.stderr}")
    return answer.stdout


def holders():
    text = command(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    return {int(line.split(",")[0]): line for line in text.splitlines() if line.strip()}


def identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rfind(")") + 2 :].split()
        return None if fields[0] in ("Z", "X") else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def process_clock(pid):
    value = ctypes.c_int()
    if ctypes.CDLL(None).clock_getcpuclockid(pid, ctypes.byref(value)):
        raise RuntimeError("process CPU clock unavailable")
    return value.value


def stop(process, sig=signal.SIGTERM, timeout=20):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
            raise RuntimeError(f"Forced cleanup of {process.pid}") from None


def wait_ready(process, path, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Worker {process.pid} exited before readiness")
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.05)
    raise TimeoutError(f"Readiness timeout: {path}")
