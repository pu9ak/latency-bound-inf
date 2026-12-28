"""What the device is doing during a run: power, clocks, GPU load, co-tenants, power mode.

Power and the GPU clock come straight from sysfs, read every 10 ms on the same
monotonic clock as the requests, so each request can be matched to the power
it drew and the clock speed it ran at (harness/report.py). The GPU clock is not
fixed: a governor raises it under load and lowers it when the GPU idles.
The memory clock is optional and slower (memory_clock_interval_s in the config):
on the Thor one read of it costs ~145 us, against ~12 us for the GPU clock.
tegrastats is also kept running for temperatures and memory, but on JetPack 7
it prints no GPU frequency or load, and its one-second timestamps are too
coarse to attribute energy to a single request.

On a machine without these sensors (a laptop running the dummy engine) the
sampler still runs and still timestamps its rows; the values are NaN or None.
"""

import csv
import math
import shutil
import subprocess
import threading
import time
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

HWMON = Path("/sys/class/hwmon")
_GPU_CLOCKS = [  # Hz, readable without root: Thor, then AGX Orin
    Path("/sys/class/devfreq/gpu-gpc-0/cur_freq"),
    Path("/sys/class/devfreq/17000000.gpu/cur_freq"),
]
GPU_CLOCK_FILE = next((path for path in _GPU_CLOCKS if path.exists()), _GPU_CLOCKS[0])
# Hz, external memory (EMC). The live clock: on 2026-12-03 it moved between 2750 and
# 3200 MHz within 3 s. Each read asks the BPMP firmware (driver tegra-bpmp-bwmgr),
# ~145 us, so it is sampled less often than the rest. Its target_freq is cheaper but
# stays at the bandwidth manager's floor (665.6 MHz), so it is not used.
MEMORY_CLOCK_FILE = Path("/sys/class/devfreq/bwmgr/cur_freq")
# The GPU power-gating mask fixes how many SMs the GPU has. It is loaded once at boot
# from GPU_PG_MASK_NEXT_BOOT and does not follow the live nvpmodel mode: on 2026-11-30
# the Thor had 12 SMs, not 20, while nvpmodel still said 120W.
GPU_PG_MASK = Path("/sys/module/nv_gpu_static_pg/parameters/gpu_pg_mask_param")
GPU_PG_MASK_NEXT_BOOT = Path("/opt/nvidia/l4t-gpusetup/gpu_pg_mask")

# The sampler's file in a cell directory. Older cells lack memory_mhz (before
# 2026-12-03) or gpu_mhz too (before 2026-11-19); readers accept both.
POWER_CSV = "power.csv"
POWER_COLUMNS = ["t", "gpu_w", "board_w", "gpu_mhz", "memory_mhz"]
SENSORS = ("gpu_power", "board_power", "gpu_clock", "memory_clock")


def gpu_util_command(interval_ms: int) -> list[str]:
    """nvidia-smi streaming total GPU load in percent, one line per interval."""
    return [
        "nvidia-smi",
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
        f"-lms={interval_ms}",
    ]


@dataclass
class DeviceSample:
    t: float  # monotonic seconds
    gpu_w: float  # VDD_GPU rail; NaN if no sensor or the read failed
    board_w: float  # whole-board input (VIN); NaN if no sensor or the read failed
    gpu_mhz: float | None = None  # GPU core clock; None if not read in this sample
    memory_mhz: float | None = None  # external memory clock; None if not read in this sample


def _find_gpu_rail() -> tuple[Path, Path] | None:
    """Return (voltage_file, current_file) for the VDD_GPU channel of the INA3221 sensor."""
    if not HWMON.exists():
        return None
    for hwmon in HWMON.iterdir():
        for label_file in hwmon.glob("in*_label"):
            if label_file.read_text().strip() == "VDD_GPU":
                channel = label_file.name.removeprefix("in").removesuffix("_label")
                return hwmon / f"in{channel}_input", hwmon / f"curr{channel}_input"
    return None


def _find_board_power() -> Path | None:
    """Return the power file of the INA238 sensor labelled VIN (whole-board input power)."""
    if not HWMON.exists():
        return None
    for hwmon in HWMON.iterdir():
        label_file = hwmon / "label"
        if label_file.exists() and label_file.read_text().strip() == "VIN":
            return hwmon / "power1_input"
    return None


def _read_int(path: Path) -> int:
    return int(path.read_text())


class DeviceSampler:
    """Background thread that samples power and clocks every `interval_s`.

    The memory clock is read only every `memory_clock_interval_s` (0: never);
    rows in between have no memory_mhz. Use as a context manager around the
    measured part of a run:

        with DeviceSampler() as device:
            ...
        device.write_csv(run_dir / POWER_CSV)

    `sensors` says which sources were found and how often the memory clock is
    read; `read_failures` counts failed reads per sensor. Both go in the manifest.
    A failed read gives NaN or None for that value only; sampling goes on.
    """

    def __init__(self, interval_s: float = 0.01, memory_clock_interval_s: float = 0.0):
        self.interval_s = interval_s
        self.memory_clock_interval_s = memory_clock_interval_s
        self.samples: list[DeviceSample] = []
        self.read_failures = dict.fromkeys(SENSORS, 0)
        self._gpu_rail = _find_gpu_rail()
        self._board_power_file = _find_board_power()
        self._gpu_clock_file = GPU_CLOCK_FILE if GPU_CLOCK_FILE.exists() else None
        wants_memory_clock = memory_clock_interval_s > 0 and MEMORY_CLOCK_FILE.exists()
        self._memory_clock_file = MEMORY_CLOCK_FILE if wants_memory_clock else None
        self._next_memory_read: float | None = None  # set by the first sample
        self.sensors = {
            "gpu_power": self._gpu_rail is not None,
            "board_power": self._board_power_file is not None,
            "gpu_clock": self._gpu_clock_file is not None,
            "memory_clock": self._memory_clock_file is not None,
            "memory_clock_interval_s": memory_clock_interval_s,
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_until_stopped, daemon=True)

    def _read(self, sensor: str, read: Callable[[], float]) -> float | None:
        """One sensor's value, or None if the read failed (counted, never raised)."""
        try:
            return read()
        except (OSError, ValueError):
            self.read_failures[sensor] += 1
            return None

    def _memory_read_due(self, t: float) -> bool:
        """True on the first sample at or after each multiple of the memory interval."""
        if self._next_memory_read is None:
            self._next_memory_read = t
        if t < self._next_memory_read:
            return False
        self._next_memory_read += self.memory_clock_interval_s
        if self._next_memory_read <= t:  # fell behind: skip the missed reads, do not burst
            self._next_memory_read = t + self.memory_clock_interval_s
        return True

    def _read_once(self) -> DeviceSample:
        t = time.monotonic()
        gpu_w = board_w = gpu_mhz = memory_mhz = None
        if self._gpu_rail is not None:
            voltage_file, current_file = self._gpu_rail
            gpu_w = self._read(
                "gpu_power", lambda: _read_int(voltage_file) * _read_int(current_file) / 1e6
            )
        if self._board_power_file is not None:
            board_w = self._read("board_power", lambda: _read_int(self._board_power_file) / 1e6)
        if self._gpu_clock_file is not None:
            gpu_mhz = self._read("gpu_clock", lambda: _read_int(self._gpu_clock_file) / 1e6)
        if self._memory_clock_file is not None and self._memory_read_due(t):
            memory_mhz = self._read(
                "memory_clock", lambda: _read_int(self._memory_clock_file) / 1e6
            )
        return DeviceSample(
            t=t,
            gpu_w=math.nan if gpu_w is None else gpu_w,
            board_w=math.nan if board_w is None else board_w,
            gpu_mhz=gpu_mhz,
            memory_mhz=memory_mhz,
        )

    def _sample_until_stopped(self) -> None:
        next_sample = time.monotonic()
        while not self._stop.is_set():
            self.samples.append(self._read_once())
            next_sample += self.interval_s
            self._stop.wait(max(0.0, next_sample - time.monotonic()))

    def __enter__(self) -> "DeviceSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        # Capture the right endpoint after measurement. No timed request waits for this read.
        self.samples.append(self._read_once())

    def write_csv(self, path: Path) -> None:
        def mhz(value: float | None) -> str:
            return "" if value is None else f"{value:.1f}"

        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(POWER_COLUMNS)
            for s in self.samples:
                writer.writerow(
                    [
                        f"{s.t:.6f}",
                        f"{s.gpu_w:.3f}",
                        f"{s.board_w:.3f}",
                        mhz(s.gpu_mhz),
                        mhz(s.memory_mhz),
                    ]
                )


def device_sample(row: dict[str, str]) -> DeviceSample:
    """One power.csv row as a sample. A missing or empty clock column is None."""

    def optional(value: str | None) -> float | None:
        return float(value) if value else None

    return DeviceSample(
        t=float(row["t"]),
        gpu_w=float(row["gpu_w"]),
        board_w=float(row["board_w"]),
        gpu_mhz=optional(row.get("gpu_mhz")),
        memory_mhz=optional(row.get("memory_mhz")),
    )


def read_device_samples(cell_dir: Path) -> list[DeviceSample]:
    """A cell's power and clock samples, from its power.csv."""
    with (cell_dir / POWER_CSV).open() as f:
        return [device_sample(row) for row in csv.DictReader(f)]


def stop_process(process: subprocess.Popen, timeout_s: float = 10.0) -> None:
    """Ask a subprocess to stop; escalate to SIGKILL if it does not exit in time."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


class Tegrastats:
    """Runs tegrastats for the duration of a `with` block, logging to a file.

    Does nothing on a machine without tegrastats.
    """

    def __init__(self, logfile: Path, interval_ms: int = 100):
        self.command = ["tegrastats", "--interval", str(interval_ms), "--logfile", str(logfile)]
        self._process: subprocess.Popen | None = None

    def __enter__(self) -> "Tegrastats":
        if shutil.which("tegrastats"):
            self._process = subprocess.Popen(self.command)
        return self

    def __exit__(self, *exc) -> None:
        if self._process is not None:
            stop_process(self._process)


class GpuUtilization:
    """Logs GPU utilisation from `nvidia-smi -lms` for a `with` block.

    nvidia-smi is the only source of GPU load on the Thor; tegrastats has none.
    One long-lived nvidia-smi process streams a line per interval; each line is
    stamped on the monotonic clock as it is read. Does nothing without nvidia-smi.
    """

    def __init__(self, logfile: Path, interval_ms: int = 100):
        self.logfile = logfile
        self.interval_ms = interval_ms
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def _read_lines(self) -> None:
        with self.logfile.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "gpu_util_pct"])
            for line in self._process.stdout:
                writer.writerow([f"{time.monotonic():.6f}", line.strip()])

    def __enter__(self) -> "GpuUtilization":
        if shutil.which("nvidia-smi"):
            self._process = subprocess.Popen(
                gpu_util_command(self.interval_ms),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._thread = threading.Thread(target=self._read_lines, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._process is not None:
            stop_process(self._process)
            self._thread.join(timeout=5)


def read_gpu_utilization_csv(path: Path) -> list[tuple[float, float]]:
    """(t, percent) rows; lines nvidia-smi could not parse are skipped."""
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                rows.append((float(row["t"]), float(row["gpu_util_pct"])))
            except ValueError:
                continue
    return rows


def gpu_co_tenants(exclude_pids: set[int]) -> list[dict]:
    """Run on the sampler thread only. A failed query is distinct from an empty result."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=2,
        check=True,
    )
    tenants = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        pid_text, rest = line.split(",", 1)
        name, used_mib = rest.rsplit(",", 1)
        pid = int(pid_text.strip())
        if pid not in exclude_pids:
            tenants.append(dict(pid=pid, name=name.strip(), used_mib=used_mib.strip()))
    return tenants


class ProcessSampler:
    """Sample GPU memory holders independently. Join by time after measurement."""

    def __init__(self, exclude_pids: set[int], interval_s: float = 1.0):
        self.exclude_pids = exclude_pids
        self.interval_s = interval_s
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        next_sample = time.monotonic()
        while not self.stop.is_set():
            row = {"start": time.monotonic()}
            try:
                row["processes"] = gpu_co_tenants(self.exclude_pids)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                row["error"] = str(exc)
            now = time.monotonic()
            row["end"] = now
            self.samples.append(row)
            next_sample += self.interval_s
            if next_sample <= now:
                next_sample = now + self.interval_s
            self.stop.wait(max(0.0, next_sample - now))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def attach(self, records, manifest):
        manifest["process_monitor"] = dict(interval_s=self.interval_s, samples=self.samples)
        ends = [s["end"] for s in self.samples]
        for record in records:
            if record.t_send is None:
                continue
            index = bisect_right(ends, record.t_send) - 1
            if index < 0:
                continue
            sample = self.samples[index]
            if "processes" in sample and record.t_send - sample["start"] <= 2 * self.interval_s:
                record.t_process_sample = sample["end"]
                record.co_tenants = sample["processes"]


def _command_output(command: list[str]) -> str | None:
    """stdout of a command, or None if it is not installed or fails."""
    if not shutil.which(command[0]):
        return None
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def power_mode() -> str:
    """The current nvpmodel power mode name, e.g. '120W'. 'unknown' off a Jetson."""
    output = _command_output(["nvpmodel", "-q"])
    if not output:
        return "unknown"
    first_line = output.splitlines()[0]  # "NV Power Mode: 120W"
    return first_line.split(":", 1)[1].strip()


def _file_text(path: Path) -> str | None:
    """A file's text, or None if it is missing or unreadable."""
    try:
        return path.read_text()
    except OSError:
        return None


def harness_commit() -> str:
    """This repo's commit, with '-dirty' if there are uncommitted changes."""
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
    )
    return result.stdout.strip()


def device_snapshot() -> dict[str, str | None]:
    """Raw text of the device-describing commands and files, for a cell's manifest.

    gpu_pg_mask is the mask in force (it sets the SM count): one number, raw text.
    gpu_pg_mask_next_boot is the whole file the next boot loads: a licence header
    and several masks, so the two texts always differ. A change is pending when
    the file's `gpu_pg_mask_param=` value differs from gpu_pg_mask (on 2026-12-02:
    17353 in force, 512 in the file).
    """
    return {
        "nvpmodel_q": _command_output(["nvpmodel", "-q"]),
        "jetson_release": _command_output(["jetson_release", "-v"]),
        "nv_tegra_release": _file_text(Path("/etc/nv_tegra_release")),
        "nvidia_smi": _command_output(["nvidia-smi"]),
        "gpu_pg_mask": _file_text(GPU_PG_MASK),
        "gpu_pg_mask_next_boot": _file_text(GPU_PG_MASK_NEXT_BOOT),
    }
