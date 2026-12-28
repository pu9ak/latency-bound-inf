"""Who else used the CPU during a cell, and whether our own threads had to wait for it.

gpuq keeps our agents off the GPU, but nothing keeps other programs off the CPU cores that a
cell measures. This process samples /proc once a second, on the harness's own cores, and writes
interference.csv:

    t, who, name, pid, cpu, cpu_s, wait_s

- who = "other": a program that is not part of the run. `cpu_s` is the CPU time it used since the
  previous sample, `cpu` the core it was last seen on;
- who = "kernel": the same for a kernel thread;
- who = "gone": CPU time that nothing above explains: programs that started and ended between two
  samples, such as a shell loop's. It is the kernel's busy time of all cores minus every process
  seen, so it is rough (a few hundredths of a core), and its core is unknown;
- who = "ours": a process of the run. `wait_s` is how long its threads were ready to run but had
  no core. It is the harm itself, whoever caused it.

Ours are the controller, everything it started, and this user's MPS servers. Only program names
are kept: no user names and no command lines. GPU processes are watched separately
(harness.device.ProcessSampler): a run with somebody else's is not usable at all.

`disturbance` turns the file into numbers and a verdict. The two CPU limits were set on
2026-12-24 before any run that has this file. The pilot then showed that they miss short-lived
programs, so "gone" and the limit on the sensor's waiting were added, before the main run.
"""

import argparse
import csv
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

INTERVAL_S = 1.0
TICK_S = 1 / os.sysconf("SC_CLK_TCK")
KTHREADD = 2
COLUMNS = ["t", "who", "name", "pid", "cpu", "cpu_s", "wait_s"]
# A run is disturbed if other programs took more than this share of the cores that the cell
# measures (the sensor's and the model's), over the run or within any one second.
MEAN_LIMIT_PCT, WORST_SECOND_LIMIT_PCT = 2.0, 10.0
# Or if the sensor's threads, each alone on its core, waited longer than this share of the time.
# In the pilot the cameras' p99 was 9.2-9.4 ms in runs up to 0.06%, and over 11 ms from 0.12% on.
SENSOR_WAIT_LIMIT_PCT = 0.1
SENSOR_PROGRAMS = ("cameras-", "robot-")


def busy_ticks() -> int:
    """CPU ticks that all cores together have spent on programs (interrupts left out)."""
    with open("/proc/stat") as f:
        user, nice, system = map(int, f.readline().split()[1:4])
    return user + nice + system


def processes() -> dict[int, tuple[str, int, int, int]]:
    """pid -> (name, parent, CPU ticks so far, core it last ran on)."""
    found = {}
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            try:
                with open(f"/proc/{entry.name}/stat") as f:
                    text = f.read()
            except OSError:  # it ended
                continue
            fields = text[text.rfind(")") + 2 :].split()
            found[int(entry.name)] = (
                text[text.find("(") + 1 : text.rfind(")")],
                int(fields[1]),
                int(fields[11]) + int(fields[12]),
                int(fields[36]),
            )
    return found


def descendants(root: int, table: dict[int, tuple]) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, (_, parent, _, _) in table.items():
        children.setdefault(parent, []).append(pid)
    found, todo = set(), [root]
    while todo:
        pid = todo.pop()
        if pid not in found:
            found.add(pid)
            todo += children.get(pid, [])
    return found


def is_our_mps(pid: int, name: str) -> bool:
    """The MPS daemon detaches from the controller, so it is recognised by name and user."""
    try:
        return name.startswith("nvidia-cuda-mps") and os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        return False


def waited_ns(pid: int) -> int:
    """How long the threads of one of our processes have waited on a run queue."""
    total = 0
    try:
        for thread in os.scandir(f"/proc/{pid}/task"):
            with open(f"{thread.path}/schedstat") as f:
                total += int(f.read().split()[1])
    except OSError:
        pass
    return total


def sample_until_stopped(root: int, out) -> None:
    stopping = False

    def stop(*_) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the controller decides when to stop
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    before, busy, waits = processes(), busy_ticks(), {}
    due = time.monotonic()
    while not stopping:
        due = max(due + INTERVAL_S, time.monotonic())
        time.sleep(max(0.0, due - time.monotonic()))
        table = processes()
        busy_before, busy = busy, busy_ticks()
        unseen = busy - busy_before
        ours = descendants(root, table)
        t = f"{time.monotonic():.3f}"
        for pid, (name, parent, ticks, cpu) in table.items():
            if pid in ours or is_our_mps(pid, name):
                waited = waited_ns(pid)
                new = waited - waits.get(pid, waited)
                waits[pid] = waited
                who, wait_s = "ours", f"{max(0, new) / 1e9:.6f}"
            else:
                who, wait_s = ("kernel" if KTHREADD in (pid, parent) else "other"), ""
            # A process that is new since the last sample has used all its time since then.
            used = ticks - (before[pid][2] if pid in before else 0)
            unseen -= max(0, used)
            if used > 0 or (who == "ours" and float(wait_s) > 0):
                writer.writerow([t, who, name, pid, cpu, f"{used * TICK_S:.2f}", wait_s])
        # Negative when the two clocks disagree; kept, so that the errors cancel out in a sum.
        writer.writerow([t, "gone", "", 0, -1, f"{unseen * TICK_S:.2f}", ""])
        before = table
    out.flush()


class Interference:
    """`with Interference(path):` samples in a process of its own for the length of the block."""

    def __init__(self, path: Path):
        self.path = path
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "Interference":
        if Path("/proc/self/stat").exists():
            self.process = subprocess.Popen(
                [sys.executable, "-m", "harness.interference", str(os.getpid()), str(self.path)],
                cwd=Path(__file__).parents[1],
            )
        return self

    def __exit__(self, *exc) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)


def disturbance(
    rows: list[dict], cores: set[int], begin: float, end: float, sensor_cores: int = 0
) -> dict:
    """What the rows of interference.csv say about [begin, end] on these cores.

    A program is counted on the core it was last seen on, so one that moves around within a
    second is placed roughly, and "gone" time is counted in full. The waiting needs no such guess.
    `sensor_cores` is how many cores the sensor's threads have; 0 if none runs.
    """
    others: dict[float, float] = {}
    by_name: dict[str, float] = {}
    kernel = waited = sensor_waited = 0.0
    for row in rows:
        t = float(row["t"])
        if not begin < t <= end + INTERVAL_S:  # a row covers the second before it
            continue
        if row["who"] == "ours":
            waited += float(row["wait_s"] or 0)
            if row["name"].startswith(SENSOR_PROGRAMS):
                sensor_waited += float(row["wait_s"] or 0)
        elif row["who"] == "gone" or int(row["cpu"]) in cores:
            if row["who"] == "kernel":
                kernel += float(row["cpu_s"])
            else:
                others[t] = others.get(t, 0.0) + float(row["cpu_s"])
                name = row["name"] or "short-lived programs"
                by_name[name] = by_name.get(name, 0.0) + float(row["cpu_s"])
    available = len(cores) * (end - begin)
    mean = 100 * sum(others.values()) / available
    worst = 100 * max(others.values(), default=0.0) / (len(cores) * INTERVAL_S)
    sensor = 100 * sensor_waited / (sensor_cores * (end - begin)) if sensor_cores else 0.0
    top = sorted(by_name.items(), key=lambda item: -item[1])[:3]
    return {
        "others_cpu": mean,
        "others_worst_s": worst,
        "kernel_cpu": 100 * kernel / available,
        "ours_waited_ms": waited * 1e3,
        "sensor_waited": sensor,
        "others_top": ", ".join(f"{name} {s:.1f} s" for name, s in top),
        "disturbed": mean > MEAN_LIMIT_PCT
        or worst > WORST_SECOND_LIMIT_PCT
        or sensor > SENSOR_WAIT_LIMIT_PCT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=int, help="the controller's pid")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("w", newline="") as out:
        sample_until_stopped(args.root, out)


if __name__ == "__main__":
    main()
