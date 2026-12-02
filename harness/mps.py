"""CUDA MPS for a cell: one private daemon, optionally with static SM partitions.

Three ways for tenants to share the GPU (a cell's `sharing`):

- `timeslice`: no MPS. Each tenant has its own CUDA context and the driver
  time-slices between them.
- `mps`: one MPS server; all tenants share one context and may use every SM.
- `mps-partitioned`: MPS in static partitioning mode (`-S`). The SMs are split
  into disjoint partitions, one per tenant, in whole chunks of SMs. A cell's
  `sms_per_tenant` sets the size of each partition (one number for all
  tenants, or one per tenant). Without it the split is equal: each tenant gets
  floor(chunks / tenants) chunks and any remainder stays idle. On the Thor (10
  chunks of 2 SMs) 2 or 5 tenants leave nothing over; 3 tenants leave 2 SMs
  idle, 4 tenants leave 4.

`check_partition_sizes` runs the same size checks for every selected cell
before the controller starts any of them (and alone with `--check`).

Nothing here assumes a particular GPU. The SMs and the chunk size come from
MPS (`lspart`) when the daemon starts, and the partition sizes are checked
against them before any tenant starts. Config load checks only what does not
depend on the device. After each `sm_partition add` the SM count is read back
from `lspart`: the drop in the GPU's free SMs is that partition's size.
`describe()` records the detected GPU, the read-back counts and the raw
`lspart` text, so a manifest says what MPS gave each tenant, not what the
config asked for.

The daemon uses its own pipe directory, so labmates' CUDA processes, which use
the default one, never connect to it. Unix socket paths are limited to 108
bytes, so the directory must have a short path.
"""

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

SHARING = ("timeslice", "mps", "mps-partitioned")


def partition_sms(raw: int | list[int], tenants: int) -> tuple[int, ...]:
    """A cell's `sms_per_tenant` (one number, or one per tenant) as one size per tenant.

    Only the device-independent checks; chunk size and total are checked by `Mps`.
    """
    sizes = tuple(raw) if isinstance(raw, list) else (raw,) * tenants
    if len(sizes) != tenants:
        raise ValueError(f"sms_per_tenant has {len(sizes)} sizes for {tenants} tenants")
    for sms in sizes:
        if not isinstance(sms, int) or isinstance(sms, bool) or sms <= 0:
            raise ValueError(f"sms_per_tenant: {sms!r} is not a positive whole number of SMs")
    return sizes


class Mps:
    """Starts the MPS daemon for a `with` block (unless sharing is `timeslice`)."""

    def __init__(
        self,
        sharing: str,
        n_tenants: int,
        directory: Path,
        sms_per_tenant: tuple[int, ...] | None = None,  # None: equal split
    ):
        if sharing not in SHARING:
            raise ValueError(f"sharing must be one of {SHARING}, not {sharing!r}")
        if sms_per_tenant is not None and sharing != "mps-partitioned":
            raise ValueError("sms_per_tenant needs sharing = 'mps-partitioned'")
        self.sharing = sharing
        self.n_tenants = n_tenants
        self.pipe_dir = directory / "pipe"
        self.log_dir = directory / "log"
        self.sms_requested = sms_per_tenant  # as configured; None: equal split
        self.sms_planned: tuple[int, ...] | None = None  # the sizes asked of MPS, one per tenant
        self.partitions: list[str] = []  # "<GPU UUID>/<partition id>", one per tenant
        self.sms_verified: list[int] = []  # one per tenant, as MPS reports it
        self.lspart: str | None = None  # raw `lspart` after the last partition was made
        self.gpu_sms: int | None = None  # from `lspart` when the daemon starts
        self.sms_per_chunk: int | None = None

    @property
    def active(self) -> bool:
        return self.sharing != "timeslice"

    def _control(self, command: str) -> str:
        result = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input=command + "\n",
            capture_output=True,
            text=True,
            env=os.environ | {"CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir)},
        )
        return result.stdout

    def __enter__(self) -> "Mps":
        if not self.active:
            return self
        self._start_daemon()
        if self.sharing == "mps-partitioned":
            try:
                self._partition()
            except BaseException:
                self.__exit__()  # a `with` does not call __exit__ when __enter__ fails
                raise
        return self

    def _start_daemon(self) -> None:
        if len(str(self.pipe_dir / "control_privileged")) > 100:
            raise ValueError(f"MPS pipe directory path too long for a socket: {self.pipe_dir}")
        if (self.pipe_dir / "control").exists() and self._control("get_server_list").strip():
            raise RuntimeError(f"an MPS daemon is already running on {self.pipe_dir}")
        self.pipe_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        daemon = ["nvidia-cuda-mps-control", "-d"]
        if self.sharing == "mps-partitioned":
            daemon.append("-S")
        env = os.environ | {
            "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir),
            "CUDA_MPS_LOG_DIRECTORY": str(self.log_dir),
        }
        subprocess.run(daemon, env=env, check=True)
        time.sleep(1)

    def _read_gpu(self) -> "LspartGpu":
        """The GPU's SMs and chunk size, from this daemon's `lspart`."""
        gpu = read_lspart(self._control("lspart"))
        self.gpu_sms, self.sms_per_chunk = gpu.sms, gpu.sms_per_chunk
        return gpu

    def _partition(self) -> None:
        gpu = self._read_gpu()
        self.sms_planned = plan_partitions(self.sms_requested, self.n_tenants, gpu)
        free_sms = gpu.free_sms
        uuid = gpu_uuid()
        for sms in self.sms_planned:
            reply = self._control(f"sm_partition add {uuid} {sms // self.sms_per_chunk}")
            created = re.search(r"Partition (\S+) created", reply)
            if created is None:
                raise RuntimeError(f"could not create an MPS partition: {reply!r}; see the MPS log")
            self.partitions.append(created.group(1))
            # Read the size back from MPS: the free SMs drop by the partition's SMs.
            self.lspart = self._control("lspart")
            now_free = read_lspart(self.lspart).free_sms
            self.sms_verified.append(free_sms - now_free)
            free_sms = now_free
        if self.sms_verified != list(self.sms_planned):
            raise RuntimeError(
                f"asked MPS for partitions of {list(self.sms_planned)} SMs, "
                f"lspart reports {self.sms_verified}:\n{self.lspart}"
            )

    def env(self, tenant: int) -> dict[str, str]:
        """Environment that puts tenant `tenant` (0 = measured) on this MPS server."""
        if not self.active:
            return {}
        env = {"CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir)}
        if self.partitions:
            env["CUDA_MPS_SM_PARTITION"] = self.partitions[tenant]
        return env

    def describe(self) -> dict:
        """For the manifest. `sms_per_tenant` is the measured tenant's (tenant 0's) SMs."""
        return {
            "sharing": self.sharing,
            "sms_per_tenant": self.sms_verified[0] if self.sms_verified else None,
            "sms_requested": list(self.sms_requested) if self.sms_requested else None,  # config
            "sms_planned": list(self.sms_planned) if self.sms_planned else None,  # asked of MPS
            "sms_verified": self.sms_verified or None,  # from lspart, one per tenant
            "gpu_sms": self.gpu_sms,  # detected from lspart, not configured
            "sms_per_chunk": self.sms_per_chunk,
            "partitions": self.partitions,
            "lspart": self.lspart,
        }

    def __exit__(self, *exc) -> None:
        if self.active:
            self._control("quit")
            time.sleep(1)


class LspartGpu(NamedTuple):
    free_chunks: int
    used_chunks: int
    free_sms: int
    used_sms: int

    @property
    def sms(self) -> int:
        return self.free_sms + self.used_sms

    @property
    def sms_per_chunk(self) -> int:
        chunks = self.free_chunks + self.used_chunks
        if chunks == 0 or self.sms % chunks:
            raise RuntimeError(f"lspart reports {self.sms} SMs in {chunks} chunks")
        return self.sms // chunks


class DoesNotFit(ValueError):
    """Valid sizes, but this GPU, as booted, has too few SMs for them: skip the cell."""


def plan_partitions(
    sizes: tuple[int, ...] | None, n_tenants: int, gpu: LspartGpu
) -> tuple[int, ...]:
    """Partition sizes for this GPU: the equal split if `sizes` is None, else `sizes` checked.

    Raises ValueError if a size is not a whole number of chunks (a config error),
    and DoesNotFit if the sizes need more SMs than this GPU has free (the SM
    count can change between boots, so the same config may fit on another boot).
    """
    chunk = gpu.sms_per_chunk
    if sizes is None:
        chunks = gpu.free_chunks // n_tenants
        if chunks == 0:
            raise DoesNotFit(f"{n_tenants} tenants do not fit in {gpu.free_chunks} chunks")
        return (chunks * chunk,) * n_tenants
    this_gpu = f"this GPU has {gpu.sms} SMs in chunks of {chunk}"
    odd = [sms for sms in sizes if sms % chunk]
    if odd:
        raise ValueError(f"sms_per_tenant {odd} is not a whole number of chunks: {this_gpu}")
    if sum(sizes) > gpu.free_sms:
        raise DoesNotFit(
            f"sms_per_tenant {list(sizes)} needs {sum(sizes)} SMs, "
            f"{gpu.free_sms} are free: {this_gpu}"
        )
    return sizes


class PartitionCheck(NamedTuple):
    problems: list[str]  # config or setup errors, one line each, naming the cell: stop the run
    skipped: str | None  # why the device-dependent checks did not run, if they did not
    does_not_fit: dict[str, str] = {}  # cell id -> why this GPU cannot hold it: skip the cell
    plans: dict[str, tuple[int, ...]] = {}  # cell id -> partition sizes on this GPU
    gpu_sms: int | None = None  # the GPU's SMs, from lspart


def check_partition_sizes(
    cells: list, mps_dir: Path | None, use_device: bool = True
) -> PartitionCheck:
    """Check every mps-partitioned cell's sizes against this GPU, before any cell runs.

    Starts a short-lived private MPS daemon (`-S`) in a temporary directory under
    `mps_dir`, reads `lspart` once, checks each cell with `plan_partitions`, and
    stops the daemon, also on error. It creates no partitions. Like a cell's own
    daemon it has its own pipe directory, so `lspart` talks only to it: a
    labmate's MPS daemon (default pipe directory) is neither seen nor touched, and
    its partitions, if any, are not counted against ours. Returns problems
    (config errors), the cells this GPU cannot hold, and the sizes each other
    cell will get (an equal split depends on the GPU's SM count, which can
    differ between boots); never raises for a bad size.
    """
    partitioned = [c for c in cells if c.sharing == "mps-partitioned"]
    if not partitioned:
        return PartitionCheck([], None)
    if not use_device:
        return PartitionCheck([], "dummy engine: SM chunk and GPU size not checked")
    if shutil.which("nvidia-cuda-mps-control") is None:  # these cells would fail at start
        names = ", ".join(c.id for c in partitioned)
        return PartitionCheck(
            [f"cells {names}: mps-partitioned, but no nvidia-cuda-mps-control"], None
        )
    mps_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="chk-", dir=mps_dir))  # short: socket path limit
    probe = Mps("mps-partitioned", 1, directory)
    try:
        probe._start_daemon()
        gpu = probe._read_gpu()
    except Exception as exc:  # reported: no cell can be checked without the GPU's sizes
        return PartitionCheck([f"could not read the GPU from a private MPS daemon: {exc}"], None)
    finally:
        probe.__exit__()
        shutil.rmtree(directory, ignore_errors=True)
    problems, does_not_fit, plans = [], {}, {}
    for cell in partitioned:
        try:
            plans[cell.id] = plan_partitions(cell.sms_per_tenant, cell.tenants, gpu)
        except DoesNotFit as exc:
            does_not_fit[cell.id] = str(exc)
        except ValueError as exc:
            problems.append(f"cell {cell.id}: {exc}")
    return PartitionCheck(problems, None, does_not_fit, plans, gpu.sms)


def read_lspart(lspart: str) -> LspartGpu:
    """Chunks and SMs from `lspart`'s GPU line (the first 5-field line after the two headers)."""
    for line in lspart.splitlines()[2:]:
        fields = line.split()
        if len(fields) == 5:  # GPU, free chunks, used chunks, free SMs, used SMs
            return LspartGpu(*(int(x) for x in fields[1:]))
    raise RuntimeError(f"could not read lspart output:\n{lspart}")


def gpu_uuid() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()[0]
