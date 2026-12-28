"""What each stack sends, and what makes a reply valid. Scheduling and records stay in the
controller.

A stack's workload prepares every request body before timing starts
(`stack_a_inputs`, `stack_b_inputs`) and returns an `Inputs` that knows the
stack's validity rule for a reply (`reply_problem`) and which body each frame
sends (`body`). The controller holds no stack-specific or engine-specific
checks: it asks the inputs.

`functional_problems` is what a functional run (`controller --functional`) must
show beyond the usual record checks.
"""

from dataclasses import dataclass, field

import numpy as np

from harness.config import CellConfig, Config
from harness.engines.base import Reply, RequestClient, ServingEngine
from harness.feeder import MailboxRun
from harness.replay import load_so100
from harness.synthetic import synthetic_observation
from harness.tiles import Tile


@dataclass
class Inputs:
    """What a cell sends, prepared before timing starts. Frame i sends bodies[i % n]."""

    ids: list[str]  # each record's tile_id: a tile file name, or synthetic-<seed>
    bodies: list[object]
    model: str  # every record's `model`
    quant: str  # every record's `quant`
    manifest: dict = field(default_factory=dict)  # what the inputs were, for the cell's manifest
    # A recorded episode: an index past its end is an error, never a wrap to the start.
    episode: bool = False

    def body(self, index: int) -> object:
        if self.episode:
            if index >= len(self.bodies):
                raise ValueError(f"SO-100 episode exhausted at index {index}")
            return self.bodies[index]
        return self.bodies[index % len(self.bodies)]

    def reply_problem(self, reply: Reply, chunk: int | None) -> str | None:
        """Why a reply is not usable, or None. `chunk` is the action count a queue expects, if any.

        The stack's content check comes first, so its error is the one recorded
        when a reply is both wrong and untimed. An untimed reply is never usable.
        """
        problem = self.content_problem(reply, chunk)
        if problem is None and reply.t_last_token is None:
            return "missing reply timestamp"
        return problem

    def content_problem(self, reply: Reply, chunk: int | None) -> str | None:
        return None


def label_problem(text: str, labels: tuple[str, ...]) -> str | None:
    """Why a Stack A answer is not an accepted label, or None.

    With no labels configured, any non-empty answer is accepted.
    """
    label = text.strip()
    if not label or (labels and label not in labels):
        return f"invalid label: {text!r}"
    return None


@dataclass
class StackAInputs(Inputs):
    """Stack A: a VLM answers each tile with one label, within the token limit."""

    labels: tuple[str, ...] = ()  # the words the answer must be one of, if any are given
    max_tokens: int = 0

    def content_problem(self, reply: Reply, chunk: int | None) -> str | None:
        problem = label_problem(reply.text, self.labels)
        if problem is not None:
            return problem
        if reply.n_output_tokens is not None and not 0 < reply.n_output_tokens <= self.max_tokens:
            return "invalid output token count"
        return None


@dataclass
class StackBInputs(Inputs):
    """Stack B: a policy answers each observation with a chunk of actions."""

    def content_problem(self, reply: Reply, chunk: int | None) -> str | None:
        if chunk is not None and reply.n_actions != chunk:
            return "wrong action count"
        if reply.n_actions is not None and reply.n_actions <= 0:
            return "invalid action count"
        if reply.actions is None:
            return None  # nothing to check: the queue, if any, rejects it on install
        values = np.asarray(reply.actions)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[1] == 0
            or values.dtype.kind not in "fiu"
        ):
            return "expected a numeric 2D action chunk"
        if not np.isfinite(values).all():
            return "non-finite action"
        if reply.n_actions is not None and values.shape[0] != reply.n_actions:
            return "action count mismatch"
        return None


def stack_a_inputs(client: RequestClient, config: Config, tiles: list[Tile]) -> StackAInputs:
    """Tiles encoded as request bodies, with the prompt the config gives."""
    model = config.model
    bodies = [client.prepare(t.png, model.prompt, model.max_tokens) for t in tiles]
    return StackAInputs(
        ids=[t.tile_id for t in tiles],
        bodies=bodies,
        model=model.name,
        quant=model.quant,
        labels=model.labels,
        max_tokens=model.max_tokens,
    )


def stack_b_inputs(
    engine: ServingEngine, client: RequestClient, config: Config, cell: CellConfig
) -> StackBInputs:
    """Prepare recorded observations or a seeded synthetic regression pool.

    The engine says what the policy takes (`policy_inputs`): the loaded policy's
    shapes for a real engine, the config's declared shapes for the dummy one.
    """
    settings = config.policies[cell.policy]
    observations = config.observations
    if settings.command is not None:
        # The policy's process made the same observations when it loaded: send their numbers.
        numbers = range(observations.pool_size)
        return StackBInputs(
            ids=[f"synthetic-{observations.first_seed + i}" for i in numbers],
            bodies=list(numbers),
            model=settings.checkpoint if cell.gpu == "model" else cell.gpu,
            quant=getattr(engine, "facts", {}).get("quant", "n/a"),  # the dummy has no facts
        )
    shapes = engine.policy_inputs(settings)
    if observations.source == "so100":
        ids, rows, replay = load_so100(cell.control.episode, cell.frames)
        if shapes.state_dim != 6 or not set(replay["views"]).issubset(shapes.cameras):
            raise ValueError("SO-100 needs a six-dimensional state and camera1/camera2 inputs")
        bodies = [client.prepare_observation(obs, task) for obs, task in rows]
        return StackBInputs(
            ids=ids,
            bodies=bodies,
            model=settings.checkpoint,
            quant=shapes.quant,
            manifest=shapes.manifest | replay,
            episode=True,
        )
    seeds = range(observations.first_seed, observations.first_seed + observations.pool_size)
    bodies = [
        client.prepare_observation(
            synthetic_observation(seed, shapes.cameras, shapes.state_dim), observations.task
        )
        for seed in seeds
    ]
    return StackBInputs(
        ids=[f"synthetic-{seed}" for seed in seeds],
        bodies=bodies,
        model=settings.checkpoint,
        quant=shapes.quant,
        manifest=shapes.manifest
        | {
            "camera_shapes": {key: list(shape) for key, shape in shapes.cameras.items()},
            "state_dim": shapes.state_dim,
        },
    )


def functional_problems(run: MailboxRun, cell: CellConfig) -> list[str]:
    """What a functional run must show, from its records and control ticks. Empty when all hold.

    These are the checks the shared-host functional validation needs: a served
    first request, request ids once each, the policy's chunk shape, and, for a
    control cell, every tick and at least one refill served and dispatched.
    """
    problems = []
    records = run.records
    served = [r for r in records if r.outcome == "ok"]
    if not records or records[0].outcome != "ok":
        problems.append("the first request did not succeed")
    if not served:
        problems.append("no request succeeded")
    if [r.req_id for r in records] != list(range(run.frames_emitted)):
        problems.append("request ids are not 0..n-1, each exactly once, in order")
    if cell.control is None:
        return problems
    chunk, dim = cell.control.chunk, cell.control.dim
    if len(run.control_ticks) != cell.frames:
        problems.append(f"{len(run.control_ticks)} control ticks, expected {cell.frames}")
    if any(r.n_actions != chunk for r in served):
        problems.append(f"a served chunk is not {chunk} actions")
    if any(t["command"] is not None and len(t["command"]) != dim for t in run.control_ticks):
        problems.append(f"a dispatched command is not {dim} values")
    if not any(r.control_tick and r.outcome == "ok" for r in records):
        problems.append("no refill was served")
    if not any(t["request"] not in (None, 0) for t in run.control_ticks):
        problems.append("no control tick dispatched a refill's action")
    return problems
