"""Own one resource load from readiness through verified process cleanup."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


class CoRunner:
    def __init__(self, cell, directory: Path, *, ready_timeout_s=60, stop_timeout_s=15):
        self.cell = cell
        self.directory = directory
        self.ready_timeout_s = ready_timeout_s
        self.stop_timeout_s = stop_timeout_s
        self.process = None
        self.log = None
        self.info = {"mode": cell.co_runner, "started": False, "stopped": False}

    def __enter__(self):
        if self.cell.co_runner == "none":
            return self
        binary = Path(self.cell.co_runner_bin).resolve()
        ready = self.directory / "co-runner-ready.json"
        if ready.exists():
            raise RuntimeError(f"refuse stale co-runner readiness: {ready}")
        command = [
            str(binary), "--mode", self.cell.co_runner, "--ready", str(ready),
            "--size", str(self.cell.co_runner_size),
            "--memory-mib", str(self.cell.co_runner_memory_mib),
            "--batch", str(self.cell.co_runner_batch),
            "--pause-ms", str(self.cell.co_runner_pause_ms),
        ]
        self.info.update(command=command, sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
        self.log = (self.directory / "co-runner.jsonl").open("w")
        self.errors = (self.directory / "co-runner.stderr").open("w")
        try:
            self.process = subprocess.Popen(
                command, stdout=self.log, stderr=self.errors, start_new_session=True
            )
            self.info.update(pid=self.process.pid, started=True)
            deadline = time.monotonic() + self.ready_timeout_s
            while not ready.exists():
                if self.process.poll() is not None:
                    raise RuntimeError("co-runner exited before readiness")
                if time.monotonic() >= deadline:
                    raise TimeoutError("co-runner readiness timed out")
                time.sleep(0.02)
            state = json.loads(ready.read_text())
            if (
                state.get("pid") != self.process.pid
                or state.get("mode") != self.cell.co_runner
                or state.get("clock") != "CLOCK_MONOTONIC"
                or not isinstance(state.get("ready_ns"), int)
                or self.process.poll() is not None
            ):
                raise RuntimeError("invalid co-runner readiness")
            self.info["ready"] = state
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type=None, exc=None, tb=None):
        if self.process is None:
            if self.log is not None:
                self.log.close()
                self.errors.close()
            return
        early = self.process.poll() is not None
        try:
            if not early:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=self.stop_timeout_s)
                except subprocess.TimeoutExpired:
                    self.info["forced_cleanup"] = True
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5)
            self.info.update(
                stopped=self.process.poll() is not None,
                returncode=self.process.returncode,
                exited_early=early,
            )
        finally:
            self.log.close()
            self.errors.close()
        if exc_type is None and (early or self.process.returncode != 0):
            raise RuntimeError(f"co-runner failed: {self.info}")
        if self.process.returncode == 0 and "ready" in self.info:
            previous = self.info["ready"]["ready_ns"]
            count = 0
            for line in (self.directory / "co-runner.jsonl").read_text().splitlines():
                row = json.loads(line)
                if not (
                    row["iteration"] == count
                    and previous <= row["start_ns"] <= row["end_ns"]
                    and row["gpu_ms"] >= 0
                ):
                    raise RuntimeError("invalid co-runner iteration order or clock")
                previous = row["end_ns"]
                count += 1
            self.info["iterations"] = count
            if exc_type is None and not count:
                raise RuntimeError("co-runner produced no measured iterations")

    def describe(self):
        return dict(self.info)
