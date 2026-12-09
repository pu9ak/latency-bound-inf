"""Which serving engine and which request client a run uses, and building them.

A config picks both in its `[serving]` table:

    [serving]
    engine = "llama"          # a key of ENGINES
    client = "openai-chat"    # a key of CLIENTS; default: the engine's own client

Both keys are optional. With no `[serving]` table a config runs llama-server
with the OpenAI chat client, as every config did before the table existed.
The controller's `--engine` flag, where given, replaces the table's selection
with that engine and its default client (gate 1 runs any config with
`--engine dummy`).

`select` refuses an unknown name, or a client that does not speak the engine's
protocol, before any cell starts, so no server is launched for a pair that
cannot talk.
"""

from dataclasses import dataclass
from pathlib import Path

from harness.config import Config
from harness.engines import dummy, llama_server, openai_chat
from harness.engines.base import RequestClient, ServingEngine
from harness.tenancy import server_config


class IncompatibleSelection(ValueError):
    """The config names an engine or client that does not exist, or a pair that cannot talk."""


@dataclass(frozen=True)
class EngineSpec:
    protocol: str
    default_client: str


ENGINES = {
    "llama": EngineSpec(protocol=openai_chat.PROTOCOL, default_client="openai-chat"),
    "dummy": EngineSpec(protocol=dummy.PROTOCOL, default_client="dummy"),
}
CLIENTS = {  # client name -> the protocol it speaks
    "openai-chat": openai_chat.PROTOCOL,
    "dummy": dummy.PROTOCOL,
}
DEFAULT_ENGINE = "llama"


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
        engine = config.serving.engine or DEFAULT_ENGINE
        client = config.serving.client
    if engine not in ENGINES:
        raise IncompatibleSelection(f"{config.path}: unknown engine {engine!r}; have {[*ENGINES]}")
    spec = ENGINES[engine]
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
) -> ServingEngine:
    """The measured tenant's engine, not started; in a container if `container_name` is given."""
    if selection.engine == "dummy":
        return dummy.DummyEngine(config.dummy, label=config.model.labels[0])
    if config.llama_server is None:
        raise ValueError(f"{config.path} has no [llama_server] section")
    server = server_config(config, config.llama_server.port, container_name, env or {})
    return llama_server.LlamaServer(server, logfile=cell_dir / "llama-server.log")


def make_client(selection: Selection, config: Config) -> RequestClient:
    if selection.client == "dummy":
        return dummy.DummyClient()
    timeout = config.llama_server.request_timeout_s if config.llama_server else 300.0
    return openai_chat.OpenAIChatClient(request_timeout_s=timeout)
