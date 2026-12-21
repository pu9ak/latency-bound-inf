"""The two halves of serving a request: the engine and the client.

A `ServingEngine` (ENG in roadmap #16) owns the server side: it starts the
process, waits until it is ready, says where to reach it (`endpoint`), which
processes are its own, which build it is, and stops it. It knows nothing about
request bodies.

A `RequestClient` (CLIENT) owns the request side: it turns a stack's input
into a request body once, up front (Stack A: an image and a prompt, `prepare`;
Stack B: an observation and the task text, `prepare_observation`), opens one
transport session to an endpoint, and sends prepared bodies through it,
decoding each reply and timing it on arrival. It knows nothing about processes.

The two meet only at the endpoint and its wire protocol: an engine serves one
`protocol`, a client speaks one, and harness.serving refuses a pair that differ
before anything starts. The controller holds the engine open for a whole cell
with `with engine:` and sends through `client.session(engine.endpoint)`, one
session for the warm-up and the measured frames.
"""

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # config imports engines.dummy, so import these only for the type checker
    from harness.config import CellConfig, PolicyConfig


@dataclass
class Reply:
    """One decoded reply. Times are client-observed (time.monotonic() on arrival);
    the `engine_*` durations are what the engine itself reported, kept apart."""

    t_first_token: float | None
    t_last_token: float | None
    text: str
    n_prompt_tokens: int | None
    n_output_tokens: int | None
    engine_prompt_ms: float | None
    engine_decode_ms: float | None
    # Robot policies: actions in the chunk, and the engine's own stage timings.
    n_actions: int | None = None
    engine_stages_ms: dict[str, float] | None = None
    actions: object | None = None  # CPU array, never serialized into request records
    # Optional engine boundary, on this host's time.monotonic clock. Missing means
    # unavailable, never an estimate from prompt/decode durations. Submission is
    # before worker queueing; ready means a complete CPU-visible output.
    t_engine_submit: float | None = None
    t_engine_start: float | None = None
    t_engine_ready: float | None = None


# What a failed request records: no tokens, no times.
NO_REPLY = Reply(None, None, "", None, None, None, None)


@dataclass(frozen=True)
class PolicyInputs:
    """What a Stack B policy takes, as the engine knows it, and what the manifest records of it."""

    cameras: dict[str, tuple[int, ...]]  # key -> (channels, height, width)
    state_dim: int
    quant: str  # the precision the weights run in, or "n/a"
    manifest: dict = field(default_factory=dict)  # extra manifest entries, e.g. the LeRobot version


Send = Callable[[object], Awaitable[Reply]]


class ServingEngine(Protocol):
    name: str  # "llama.cpp", "dummy", ...: the `engine` field of every record
    protocol: str  # the wire protocol its endpoint serves, e.g. "openai-chat-sse"

    @property
    def version(self) -> str:
        """Build commit or package version."""
        ...

    @property
    def endpoint(self) -> object:
        """Where a client reaches the running engine: a URL, or an in-process object."""
        ...

    def __enter__(self) -> "ServingEngine":
        """Start the engine and return once it is ready to answer."""
        ...

    def __exit__(self, *exc) -> None:
        """Stop the engine and everything it started."""
        ...

    def prepare_cell(self, cell: "CellConfig") -> None:
        """Per-cell setup that needs the cell's settings, called once the engine is ready.

        Engines whose behaviour does not depend on the cell do nothing here.
        """
        ...

    def policy_inputs(self, settings: "PolicyConfig") -> PolicyInputs:
        """Stack B: the inputs the loaded policy takes. Engines that serve no policy lack it."""
        ...

    def pids(self) -> set[int]:
        """Processes this engine owns, so they are not counted as co-tenants."""
        ...

    def describe(self) -> dict:
        """Effective settings, for the manifest."""
        ...


class RequestClient(Protocol):
    name: str  # "openai-chat", "dummy", ...
    protocol: str  # the wire protocol it speaks; must equal the engine's

    def prepare(self, image_png: bytes, prompt: str, max_tokens: int) -> object:
        """Stack A: build the request body for one image. Called before timing starts."""
        ...

    def prepare_observation(self, observation: dict, task: str) -> object:
        """Stack B: build the request body for one observation. Called before timing starts.

        Only clients that serve Stack B (lerobot, dummy) have it."""
        ...

    def session(self, endpoint: object) -> AbstractAsyncContextManager[Send]:
        """An async context whose value sends one prepared body and returns its Reply."""
        ...

    def describe(self) -> dict:
        """Effective settings, for the manifest."""
        ...
