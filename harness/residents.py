"""What the `worker` engine keeps running between the cells of one run: an MPS daemon with its
partition, and the policy processes on it (harness/engines/worker.py).

The controller makes one `Residents` for a whole run and closes it at the end. Both are
restarted only when a cell asks for another partition.
"""

from pathlib import Path

from harness.config import CellConfig
from harness.engines.worker import Worker, argv_of
from harness.mps import Mps


class Residents:
    """The MPS daemon and model processes that stay up between the cells of one run."""

    def __init__(self, mps_dir: Path, log_dir: Path):
        self.mps_dir = mps_dir
        self.log_dir = log_dir
        self._mps: Mps | None = None
        self._partition: tuple | None = None
        self._workers: dict[tuple[str, ...], Worker] = {}

    def __enter__(self) -> "Residents":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for worker in self._workers.values():
            worker.stop()
        self._workers.clear()
        if self._mps is not None:
            self._mps.__exit__()
        self._mps = self._partition = None

    def pids(self) -> set[int]:
        """Every process of ours that holds GPU memory between cells: no cell's co-tenants."""
        ours = {worker.process.pid for worker in self._workers.values()}
        if self._mps is not None and self._mps.active:
            ours |= _mps_servers(self._mps.pipe_dir)
        return ours

    def mps(self, cell: CellConfig) -> "ResidentMps":
        return ResidentMps(self, cell)

    def start_mps(self, cell: CellConfig) -> Mps:
        partition = (cell.sharing, cell.sms_per_tenant)
        if partition != self._partition:
            self.close()
            mps = Mps(cell.sharing, 1, self.mps_dir, cell.sms_per_tenant)
            mps.__enter__()
            self._mps, self._partition = mps, partition
        return self._mps

    def worker(self, name: str, command: tuple[str, ...], cpus: tuple[int, ...], env: dict):
        """The running process for this command, started if need be. `name` names its log."""
        worker = self._workers.get(command)
        if worker is None or not worker.alive:
            log = self.log_dir / f"{name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            worker = Worker(argv_of(command), cpus, env | self._mps.env(0), log)
            self._workers[command] = worker
        return worker


def _mps_servers(pipe_dir: Path) -> set[int]:
    """The MPS server processes that our daemon on `pipe_dir` started."""
    setting = f"CUDA_MPS_PIPE_DIRECTORY={pipe_dir}".encode()
    found = set()
    for process in Path("/proc").glob("[0-9]*"):
        try:
            name = (process / "comm").read_text().strip()
            if name.startswith("nvidia-cuda-mps") and setting in (
                (process / "environ").read_bytes().split(b"\0")
            ):
                found.add(int(process.name))
        except OSError:  # it ended meanwhile, or belongs to another user
            continue
    return found


class ResidentMps:
    """Stands in for a cell's own Mps (harness.tenancy), but leaves the daemon running."""

    def __init__(self, residents: Residents, cell: CellConfig):
        self._residents, self._cell = residents, cell
        self._mps = Mps(cell.sharing, 1, residents.mps_dir, cell.sms_per_tenant)

    def __enter__(self) -> "ResidentMps":
        self._mps = self._residents.start_mps(self._cell)
        return self

    def __exit__(self, *exc) -> None:
        pass

    def __getattr__(self, name: str):
        return getattr(self._mps, name)
