"""Which serving engine and which request client a run uses, and building them.

A config picks both in its `[serving]` table:

    [serving]
    engine = "llama"          # a key of ENGINES
    client = "openai-chat"    # a key of CLIENTS; default: the engine's own client

Both keys are optional. With no `[serving]` table a Stack A config runs
llama-server with the OpenAI chat client, as every config did before the table
existed, and a Stack B config runs its LeRobot policy in process with the
lerobot client. The `worker` engine asks a policy in a process of its own, which stays
loaded between cells (harness/engines/worker.py). An engine serves the stacks its
spec names: `dummy` serves both, `llama` only Stack A, `lerobot` and `worker` only
Stack B.
The controller's `--engine` flag, where given, replaces the table's selection
with that engine and its default client (gate 1 runs any config with
`--engine dummy`).

`select` refuses an unknown name, an engine for the other stack, or a client
that does not speak the engine's protocol, before any cell starts, so no
server is launched for a pair that cannot talk.
"""

from dataclasses import dataclass
from pathlib import Path

from harness.config import CellConfig, Config
from harness.engines import dummy, lerobot, llama_server, openai_chat, worker
from harness.engines.base import RequestClient, ServingEngine
from harness.residents import Residents
from harness.tenancy import server_config


class IncompatibleSelection(ValueError):
    """The config names an engine or client that does not exist, or a pair that cannot talk."""


@dataclass(frozen=True)
class EngineSpec:
    protocol: str
    default_client: str
    stacks: tuple[str, ...]  # the config stacks it serves (harness.config.STACKS)


ENGINES = {
    "llama": EngineSpec(protocol=openai_chat.PROTOCOL, default_client="openai-chat", stacks=("A",)),
    "lerobot": EngineSpec(protocol=lerobot.PROTOCOL, default_client="lerobot", stacks=("B",)),
    "worker": EngineSpec(protocol=worker.PROTOCOL, default_client="worker", stacks=("B",)),
    "dummy": EngineSpec(protocol=dummy.PROTOCOL, default_client="dummy", stacks=("A", "B")),
}
CLIENTS = {  # client name -> the protocol it speaks
    "openai-chat": openai_chat.PROTOCOL,
    "lerobot": lerobot.PROTOCOL,
    "worker": worker.PROTOCOL,
    "dummy": dummy.PROTOCOL,
}
DEFAULT_ENGINE = {"A": "llama", "B": "lerobot"}  # per stack


@dataclass(frozen=True)
class Selection:
    engine: str  # a key of ENGINES; also the manifest's `engine_kind`
    client: str  # a key of CLIENTS
    protocol: str

    def describe(self) -> dict:
        return {"engine": self.engine, "client": self.client, "protocol": self.protocol}


def select(config: Config, engine_override: str | None = None) -> Selection:
    """The engine and client this run uses. Raises IncompatibleSelection."""
    if engine_override is not None:
        engine, client = engine_override, None  # the flag replaces the table's selection
    else:
        engine = config.serving.engine or DEFAULT_ENGINE[config.stack]
        client = config.serving.client
    if engine not in ENGINES:
        raise IncompatibleSelection(f"{config.path}: unknown engine {engine!r}; have {[*ENGINES]}")
    spec = ENGINES[engine]
    if config.stack not in spec.stacks:
        serves = [name for name, s in ENGINES.items() if config.stack in s.stacks]
        raise IncompatibleSelection(
            f"{config.path}: engine {engine!r} does not serve a Stack {config.stack} config; "
            f"engines for it: {serves}"
        )
    client = client or spec.default_client
    if client not in CLIENTS:
        raise IncompatibleSelection(f"{config.path}: unknown client {client!r}; have {[*CLIENTS]}")
    if CLIENTS[client] != spec.protocol:
        compatible = [name for name, protocol in CLIENTS.items() if protocol == spec.protocol]
        raise IncompatibleSelection(
            f"{config.path}: client {client!r} speaks {CLIENTS[client]!r}, but engine "
            f"{engine!r} serves {spec.protocol!r}; clients for it: {compatible}"
        )
    return Selection(engine=engine, client=client, protocol=spec.protocol)


def make_engine(
    selection: Selection,
    config: Config,
    cell_dir: Path,
    container_name: str | None = None,
    env: dict[str, str] | None = None,
    cell: CellConfig | None = None,
    residents: Residents | None = None,
) -> ServingEngine:
    """The measured tenant's engine, not started; in a container if `container_name` is given.

    A Stack B engine runs the policy `cell` names. The worker engine finds it
    among `residents`, which loads it if it is not there yet.
    """
    if selection.engine == "dummy":
        label = config.model.labels[0] if config.model and config.model.labels else ""
        return dummy.DummyEngine(config.dummy, label=label)
    if selection.engine == "lerobot":
        if cell is None or cell.policy is None:
            raise ValueError("the lerobot engine runs the policy a cell names; no cell given")
        return lerobot.LeRobotEngine(config.policies[cell.policy])
    if selection.engine == "worker":
        return worker.WorkerEngine(config, cell, residents)
    if config.llama_server is None:
        raise ValueError(f"{config.path} has no [llama_server] section")
    server = server_config(config, config.llama_server.port, container_name, env or {})
    return llama_server.LlamaServer(server, logfile=cell_dir / "llama-server.log")


def make_client(selection: Selection, config: Config) -> RequestClient:
    if selection.client == "dummy":
        return dummy.DummyClient()
    if selection.client == "lerobot":
        return lerobot.LeRobotClient()
    if selection.client == "worker":
        return worker.WorkerClient()
    timeout = config.llama_server.request_timeout_s if config.llama_server else 300.0
    return openai_chat.OpenAIChatClient(request_timeout_s=timeout)
