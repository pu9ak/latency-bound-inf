"""What runs on the CPU next to a model: cameras, or arithmetic that keeps the same cores as busy.

- cameras: colour conversion and motion statistics with OpenCV on real footage that was decoded
  before the run. The hardware decoder that would deliver it uses the GPU a little, which would
  mix GPU sharing into a memory result;
- cameras-hardware: the same with that decoder running, to check what leaving it out changes;
- cameras-software: H.264 decoding on the CPU and brightness only, for EdgePace's 30 streams;
- arithmetic: no memory traffic;
- robot-NAME: a robot's periodic CPU tasks (harness/native/robot.cpp), one of the sets in
  [sensor.robot]. Its camera task leaves the newest pictures in shared memory, where the VLA
  workers read them. robot-NAME-arithmetic keeps each task's cores as busy.

Runs harness/native/cameras.cpp from before the warm-up until after the last request. Its rows
go to cameras.csv, one per frame and stream (a robot's to robot.csv, one per task and job);
harness.isolation keeps those released while the cell was measuring.
"""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from harness import native
from harness.config import CellConfig, SensorConfig
from harness.workers.protocol import PICTURES

READY_TIMEOUT_S = 60
STOP_TIMEOUT_S = 20
MODES = {
    "cameras": "decoded",
    "cameras-hardware": "hardware",
    "cameras-software": "software",
    "arithmetic": "arithmetic",
}  # a cell's `sensor` -> the program's mode


def command(settings: SensorConfig, cell: CellConfig, directory: Path) -> list[str]:
    if cell.sensor.startswith("robot-"):
        return robot_command(settings, cell, directory)
    cap = (cell.cap_mbps or settings.cap_mbps) if cell.capped else 0
    clip = settings.software_clip if cell.sensor == "cameras-software" else settings.clip
    return [
        str(native.binary("cameras.cpp")),
        "--mode", MODES[cell.sensor],
        "--clip", str(clip),
        "--streams", str(cell.streams or settings.streams),
        "--cpus", ",".join(str(c) for c in settings.cpus),
        "--hz", str(settings.hz),
        "--cpu-ms", str(settings.arithmetic_ms),
        "--cap-mbps", str(cap),
        "--out", str(directory / "cameras.csv"),
        "--ready", str(directory / "cameras-ready.json"),
    ]  # fmt: skip


def robot_command(settings: SensorConfig, cell: CellConfig, directory: Path) -> list[str]:
    robot = settings.robot
    name, arithmetic = robot.set_of(cell.sensor)
    argv = [str(native.binary("robot.cpp"))]
    for task in robot.sets[name]:
        t = robot.tasks[task]
        cpus = "+".join(str(c) for c in t.cpus)
        spin = t.arithmetic_ms if arithmetic else 0
        cap = t.cap_mbps if cell.capped else 0
        argv += ["--task", f"{task},{t.hz},{cpus},{spin},{cap}"]
    argv += ["--inputs", robot.inputs, "--pictures", str(PICTURES)]
    for option, value in robot.options.items():
        argv += [f"--{option}", str(value)]
    return [*argv, "--out", str(directory / "robot.csv"),
            "--ready", str(directory / "cameras-ready.json")]  # fmt: skip


class Sensor:
    """`with Sensor(...)`: running and warmed up inside the block. Does nothing for "none"."""

    def __init__(self, settings: SensorConfig, cell: CellConfig, directory: Path):
        self.cell = cell
        self.settings = settings
        self.directory = directory
        self.process: subprocess.Popen | None = None
        self.info: dict = {"sensor": cell.sensor}

    def __enter__(self) -> "Sensor":
        if self.cell.sensor == "none":
            return self
        argv = command(self.settings, self.cell, self.directory)
        self.info["command"] = argv
        ready = self.directory / "cameras-ready.json"
        with (self.directory / "cameras.log").open("w") as log:
            self.process = subprocess.Popen(
                argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        try:
            give_up = time.monotonic() + READY_TIMEOUT_S
            while not (ready.exists() and ready.read_text().endswith("\n")):
                if self.process.poll() is not None:
                    raise RuntimeError(f"cameras exited: {self._log()}")
                if time.monotonic() > give_up:
                    raise TimeoutError("cameras were not ready in time")
                time.sleep(0.02)
        except BaseException:
            self._stop()
            raise
        self.info |= json.loads(ready.read_text())
        ready.unlink()
        return self

    def __exit__(self, exc_type=None, *exc) -> None:
        if self.process is None:
            return
        died = self.process.poll() is not None
        self._stop()
        self.info["returncode"] = self.process.returncode
        if exc_type is None and (died or self.process.returncode != 0):
            raise RuntimeError(f"cameras failed during the cell: {self._log()}")

    def _stop(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)  # it writes its rows, then exits
            try:
                self.process.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)

    def _log(self) -> str:
        return (self.directory / "cameras.log").read_text()[-2000:]

    def pids(self) -> set[int]:
        """Ours: cameras-hardware holds GPU memory and must not count as somebody else's job."""
        return {self.process.pid} if self.process else set()

    def describe(self) -> dict:
        return dict(self.info)
