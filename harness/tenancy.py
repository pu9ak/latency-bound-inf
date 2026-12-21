"""The other tenants of a cell: N-1 background VLM servers, each in its own container.

Tenant 0 is the measured one; the controller starts it. This module starts,
for the length of a `with` block:

1. the MPS daemon, if the cell's sharing asks for one (harness.mps);
2. one llama-server container per background tenant, same model as tenant 0,
   on ports base_port + 1, base_port + 2, ...;
3. one load-generator process per background tenant (harness.background),
   after every server is healthy.

A cell with load = "compute" starts neither: each background tenant is one
harness.compute_neighbour process, busy on the GPU with almost no memory traffic.

On exit it stops them in reverse order, whatever happened inside the block.
Each background tenant's requests are logged to background-<i>.jsonl in the
cell directory and its server log to llama-server-<i>.log.
"""

import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from harness import compute_neighbour
from harness.config import CellConfig, Config
from harness.engines import llama_server
from harness.mps import Mps


def container_name(cell: CellConfig, tenant: int) -> str:
    """The docker container name of one tenant of a cell."""
    return f"lbi-{cell.id}-tenant{tenant}"


def server_config(
    config: Config, port: int, container_name: str | None, env: dict
) -> llama_server.LlamaServerConfig:
    """llama-server settings for one tenant: in a container unless `container_name` is None."""
    settings = config.llama_server
    container = None
    if container_name is not None:
        # A plain alone cell has no [tenancy] section, so no MPS directory to share.
        writable = (config.tenancy.mps_dir,) if config.tenancy else ()
        container = llama_server.Container(
            image=config.container.image,
            name=container_name,
            cuda_dir=config.container.cuda_dir,
            writable=writable,
        )
    return llama_server.LlamaServerConfig(
        model=settings.model,
        mmproj=settings.mmproj,
        port=port,
        server_bin=settings.server_bin,
        request_timeout_s=settings.request_timeout_s,
        container=container,
        env=env,
    )


def server_config_problems(config: Config, cells: list[CellConfig]) -> list[str]:
    """Build every tenant's llama-server settings for each cell, start nothing; say what fails.

    For the controller's --check: a config that server_config() cannot build
    must stop the run before any cell starts, not when a cell starts its server.
    """
    problems = []
    for cell in cells:
        for i in range(cell.tenants):
            # Tenant 0 is in a container only for placement = "container"; the others always.
            in_container = i > 0 or cell.placement == "container"
            name = container_name(cell, i) if in_container else None
            try:
                server_config(config, config.llama_server.port + i, name, {})
            except Exception as error:  # any failure here would stop the cell at its start
                problems.append(f"cell {cell.id}: tenant {i}: no server settings: {error!r}")
                break
    return problems


class Tenants:
    def __init__(self, config: Config, cell: CellConfig, cell_dir: Path):
        self.config = config
        self.cell = cell
        self.cell_dir = cell_dir
        # A plain alone cell (one tenant, no MPS) needs no [tenancy] section; config.load checks.
        mps_dir = config.tenancy.mps_dir if config.tenancy else Path()
        self.mps = Mps(cell.sharing, cell.tenants, mps_dir, cell.sms_per_tenant)
        self._stack = ExitStack()
        self._generators: list[subprocess.Popen] = []

    def tenant0_env(self) -> dict[str, str]:
        return self.mps.env(0)

    def __enter__(self) -> "Tenants":
        try:
            self._stack.enter_context(self.mps)
            if self.cell.load == "compute":
                for i in range(1, self.cell.tenants):
                    self._start_compute(i)
                self._stack.callback(self._stop_generators)
                return self
            ports = []
            for i in range(1, self.cell.tenants):
                port = self.config.llama_server.port + i
                name = container_name(self.cell, i)
                server = llama_server.LlamaServer(
                    server_config(self.config, port, name, self.mps.env(i)),
                    logfile=self.cell_dir / f"llama-server-{i}.log",
                )
                self._stack.enter_context(server)
                ports.append(port)
            if self.cell.load != "idle":  # idle tenants hold the model in memory, nothing more
                for i, port in enumerate(ports, start=1):
                    self._start_generator(i, port)
            self._stack.callback(self._stop_generators)
        except BaseException:
            self._stack.close()
            raise
        return self

    def _start_generator(self, i: int, port: int) -> None:
        tenancy = self.config.tenancy
        command = [
            sys.executable,
            "-m",
            "harness.background",
            str(self.config.path),
            "--port",
            str(port),
            "--load",
            self.cell.load,
            "--period-s",
            str(tenancy.background_period_s),
            "--burst-size",
            str(tenancy.burst_size),
            "--tile-offset",
            str(i * 7),  # different tiles from tenant 0 and each other
            "--seed",
            str(i),
            "--out",
            str(self.cell_dir / f"background-{i}.jsonl"),
        ]
        self._generators.append(subprocess.Popen(command))

    def _start_compute(self, i: int) -> None:
        """Background tenant i as a compute neighbour; its kernels go to background-<i>.jsonl."""
        out = self.cell_dir / f"background-{i}.jsonl"
        with (self.cell_dir / f"compute-neighbour-{i}.log").open("w") as log:
            self._generators.append(
                subprocess.Popen(
                    compute_neighbour.command(out), stdout=log, stderr=subprocess.STDOUT,
                    env=os.environ | self.mps.env(i),
                )
            )  # fmt: skip

    def _stop_generators(self) -> None:
        for i, process in enumerate(self._generators, start=1):
            code = process.poll()
            if code is not None:
                print(
                    f"warning: background tenant {i} exited early with status {code}",
                    file=sys.stderr,
                )
            else:
                process.terminate()
        for process in self._generators:
            try:
                process.wait(timeout=30)  # lets the request in flight finish
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def describe(self) -> dict:
        tenancy = self.config.tenancy  # None for a plain alone cell
        return {
            "tenants": self.cell.tenants,
            "load": self.cell.load,
            "background_period_s": tenancy.background_period_s if tenancy else None,
            "burst_size": tenancy.burst_size if tenancy else None,
            "placement": self.cell.placement,
            "image": self.config.container.image if self.config.container else None,
            "compute_neighbour": (
                {
                    "binary": str(compute_neighbour.binary()),
                    "kernel_ms": compute_neighbour.KERNEL_MS,
                }
                if self.cell.load == "compute"
                else None
            ),
        } | self.mps.describe()

    def __exit__(self, *exc) -> None:
        self._stack.close()
