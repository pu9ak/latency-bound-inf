"""A policy in a process of its own that stays loaded from cell to cell (Stack B).

The `lerobot` engine loads its policy anew for every cell. pi0.5 takes minutes to load and
compile, and the runs of a block last one minute each, so here the policy outlives the cell.
harness.residents keeps the processes, and the MPS partition they run on, between cells.

`WorkerEngine` is a cell's view of that: the engine half of harness/engines/base.py. Which
process answers depends on the cell's `gpu`:

- "model": the model;
- "arithmetic": a program that keeps the partition as busy without memory traffic;
- "idle": nobody; every request returns at once. It only marks the measured time.

The model is resident in all three, so its memory is allocated in every arm.
"""

import asyncio
import json
import os
import select
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from harness import native
from harness.config import CellConfig, Config, PolicyConfig
from harness.engines.base import Reply

if TYPE_CHECKING:
    from harness.residents import Residents

PROTOCOL = "worker-pipe"
LOAD_TIMEOUT_S = 900
REPLY_TIMEOUT_S = 60
STOP_TIMEOUT_S = 20
REPO = Path(__file__).resolve().parents[2]


class WorkerFailed(RuntimeError):
    pass


class Worker:
    """One model process and its pipe (harness/workers/protocol.py)."""

    def __init__(self, argv: list[str], cpus: tuple[int, ...], env: dict[str, str], log: Path):
        self.argv = argv
        self.log = log
        with log.open("a") as errors:
            self.process = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                cwd=REPO,
                env=os.environ | {"HF_HUB_OFFLINE": "1"} | env,
                start_new_session=True,
                preexec_fn=(lambda: os.sched_setaffinity(0, cpus)) if cpus else None,
            )
        self._next_id = 0
        try:
            self.facts = self._read(LOAD_TIMEOUT_S)
        except BaseException:
            self.stop()
            raise

    def _read(self, timeout_s: float) -> dict:
        # The worker writes one line per request, so nothing waits in Python's buffer.
        readable, _, _ = select.select([self.process.stdout], [], [], timeout_s)
        if not readable:
            self.stop()  # a late answer must not be taken for the next request's
            raise WorkerFailed(f"no answer within {timeout_s} s; worker stopped")
        line = self.process.stdout.readline()
        if not line:
            raise WorkerFailed(f"worker exited; last log lines:\n{self.log.read_text()[-1500:]}")
        return json.loads(line)

    def ask(self, index: int, cap_gbps: float) -> dict:
        request = {"id": self._next_id, "input": index, "cap_gbps": cap_gbps}
        self._next_id += 1
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = self._read(REPLY_TIMEOUT_S)
        if reply["id"] != request["id"]:
            raise WorkerFailed(f"answer {reply['id']} to request {request['id']}")
        if "error" in reply:
            raise WorkerFailed(reply["error"])
        return reply

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self) -> None:
        if self.alive:
            self.process.stdin.close()  # asks it to finish
            try:
                self.process.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=10)


def policy_command(policy: PolicyConfig) -> tuple[str, ...]:
    return tuple(word.replace("{checkpoint}", policy.checkpoint) for word in policy.command)


def argv_of(command: tuple[str, ...]) -> list[str]:
    """A worker's command line; "native:NAME" stands for a program of harness/native."""
    program = command[0]
    if program.startswith("native:"):
        program = str(native.binary(program.removeprefix("native:")))
    return [program, *command[1:]]


class WorkerEngine:
    protocol = PROTOCOL

    def __init__(self, config: Config, cell: CellConfig, residents: "Residents"):
        self.policy = config.policies[cell.policy]
        self.cell = cell
        self.residents = residents
        self.cpus = config.sensor.model_cpus if config.sensor else ()
        # What the Python workers build their inputs from, so that they match [observations].
        self.env = {"LBI_OBSERVATIONS": json.dumps(asdict(config.observations))}
        self.resident: Worker | None = None  # the model's own process
        self.answering: Worker | None = None  # who answers this cell's requests; None: nobody
        self.cap_gbps = (cell.cap_gbps or self.policy.cap_gbps or 0.0) if cell.capped else 0.0

    @property
    def name(self) -> str:
        return self.facts["engine"]

    @property
    def version(self) -> str:
        return str(self.facts.get("torch") or "native")

    @property
    def facts(self) -> dict:
        return self.resident.facts if self.resident else {"engine": "worker"}

    def __enter__(self) -> "WorkerEngine":
        self.resident = self.residents.worker(
            self.policy.name, policy_command(self.policy), self.cpus, self.env
        )
        if self.cell.gpu == "model":
            self.answering = self.resident
        elif self.cell.gpu == "arithmetic":
            command = ("native:arithmetic_worker.cu", str(self.policy.arithmetic_ms))
            self.answering = self.residents.worker("arithmetic", command, self.cpus, self.env)
        return self

    def __exit__(self, *exc) -> None:
        pass  # the process stays for the next cell; Residents.close stops it

    @property
    def endpoint(self) -> "WorkerEngine":
        return self

    def ask(self, index: int) -> dict:
        if self.answering is None:
            now = time.monotonic()
            return {"t_start": now, "t_ready": now}
        return self.answering.ask(index, self.cap_gbps if self.cell.gpu == "model" else 0.0)

    def prepare_cell(self, cell: CellConfig) -> None:
        pass

    def pids(self) -> set[int]:
        return {os.getpid()} | self.residents.pids()

    def describe(self) -> dict:
        return {
            "protocol": self.protocol,
            "version": self.version,
            "gpu": self.cell.gpu,
            "cap_gbps": self.cap_gbps,
            "cpus": list(self.cpus),
            "resident": {"argv": self.resident.argv, **self.facts},
            "answering": self.answering.facts if self.answering else None,
        }


class WorkerClient:
    """A body is the number of a prepared input; the worker made the inputs when it loaded."""

    name = "worker"
    protocol = PROTOCOL

    @asynccontextmanager
    async def session(self, endpoint: WorkerEngine):
        thread = ThreadPoolExecutor(max_workers=1)
        loop = asyncio.get_running_loop()

        async def send(body: int) -> Reply:
            submitted = time.monotonic()
            answer = await loop.run_in_executor(thread, endpoint.ask, body)
            return Reply(
                t_first_token=None,
                t_last_token=time.monotonic(),
                text="",
                n_prompt_tokens=answer.get("n_prompt_tokens"),
                n_output_tokens=answer.get("n_output_tokens"),
                engine_prompt_ms=None,
                engine_decode_ms=None,
                n_actions=answer.get("n_actions"),
                engine_stages_ms=answer.get("stages_ms"),
                t_engine_submit=submitted,
                t_engine_start=answer["t_start"],
                t_engine_ready=answer["t_ready"],
            )

        try:
            yield send
        finally:
            thread.shutdown()

    def describe(self) -> dict:
        return {"name": self.name, "protocol": self.protocol}
