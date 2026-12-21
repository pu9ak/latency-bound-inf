"""The one config file: every number that affects a result lives here, not in code.

A config is a TOML file (see configs/). `load` parses and validates it and keeps
the file's hash so a cell's manifest can say exactly which settings produced it.

A config is for one stack, named by the top-level `stack` key:

- "A" (the default): a VLM labels images. Needs [model]; cells send tiles.
- "B": a robot policy turns observations into action chunks. Needs
  [policies.<name>] and [observations]; each cell names its policy.
"""

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from harness.engines.dummy import SleepDistribution

# Supported axes. Explicit power profiles are resolved against nvpmodel at runtime.
# Unsupported co-runners are refused rather than silently omitted.
CO_RUNNERS = ("none", "compute", "memory")
POWER_MODES = ("current", "MAXN", "120W", "90W", "70W")

# Multi-tenant cells: what the background tenants do, how the GPU is shared,
# and where the measured tenant runs. See harness/background.py and harness/mps.py.
# idle: resident, no requests; compute: an arithmetic-only GPU program, busy but with almost no
# memory traffic (harness.compute_neighbour), instead of a llama-server
LOADS = ("none", "idle", "steady", "bursty", "saturating", "compute")
SHARING = ("timeslice", "mps", "mps-partitioned")
PLACEMENTS = ("host", "container")

STACKS = ("A", "B")
SCHEDULES = ("mailbox", "closed-loop")
OBSERVATION_SOURCES = ("synthetic", "so100")  # recorded LIBERO observations are a later extension
MONITORS = ("device", "tegrastats", "gpu_util", "processes")


def partition_sms(raw: int | list[int], tenants: int) -> tuple[int, ...]:
    """A cell's `sms_per_tenant` (one number, or one per tenant) as one size per tenant.

    Only the device-independent checks; chunk size and total are checked by harness.mps.
    """
    sizes = tuple(raw) if isinstance(raw, list) else (raw,) * tenants
    if len(sizes) != tenants:
        raise ValueError(f"sms_per_tenant has {len(sizes)} sizes for {tenants} tenants")
    for sms in sizes:
        if not isinstance(sms, int) or isinstance(sms, bool) or sms <= 0:
            raise ValueError(f"sms_per_tenant: {sms!r} is not a positive whole number of SMs")
    return sizes


@dataclass(frozen=True)
class HarnessConfig:
    runs_dir: Path
    warmup_frames: int = 20
    # The first frame comes max(start_delay_s, the cell's period) after warm-up, so
    # it follows the same idle gap as every later frame (harness.controller.start_wait_s).
    start_delay_s: float = 1.0
    emitter_max_late_fraction: float = 0.1
    sampler_interval_s: float = 0.01
    # How often to read the memory clock; 0 never. One read costs ~145 us on the Thor.
    memory_clock_interval_s: float = 0.0
    # Preflight (harness/preflight.py): total GPU load is sampled for this long
    # before anything starts; a sample above the limit means the GPU is busy.
    # While busy, the check repeats for up to preflight_wait_s, then the cell is skipped.
    gpu_load_limit_pct: float = 10.0
    preflight_window_s: float = 10.0
    preflight_wait_s: float = 0.0
    # Independent observer controls for matched overhead experiments. An empty
    # tuple disables observers, not request outcomes or deadline accounting.
    monitors: tuple[str, ...] = MONITORS


@dataclass(frozen=True)
class ModelConfig:
    name: str  # what the record's `model` field says, e.g. "gemma-3-4b-it"
    quant: str  # e.g. "QAT Q4_0"
    prompt: str
    max_tokens: int
    labels: tuple[str, ...]  # the words the model is expected to answer with


@dataclass(frozen=True)
class PolicyConfig:
    """One Stack B policy: what LeRobot loads, and the inputs it expects.

    `cameras` and `state_dim` are what the config says the policy takes. When
    given, the controller checks them against the loaded policy and refuses a
    mismatch; when left out, the manifest still records what the policy took.
    """

    name: str  # the key in [policies.<name>], which cells refer to
    type: str  # LeRobot policy type, e.g. "smolvla", "pi05"
    checkpoint: str  # Hugging Face repo id or local path
    device: str = "cuda"
    cameras: dict[str, tuple[int, int, int]] | None = None  # key -> (channels, height, width)
    state_dim: int | None = None


@dataclass(frozen=True)
class ObservationConfig:
    """Stack B inputs: what each frame carries. Frame i uses observation i % pool_size."""

    task: str  # the language instruction; the same on every frame
    source: str = "synthetic"  # seeded noise images plus a unit-normal state vector
    pool_size: int = 64
    first_seed: int = 0


@dataclass(frozen=True)
class LlamaServerSettings:
    server_bin: Path
    model: Path
    mmproj: Path
    port: int = 8081
    request_timeout_s: float = 300.0


@dataclass(frozen=True)
class ServingConfig:
    """The `[serving]` table: names, checked and resolved by harness.serving.select."""

    engine: str | None = None  # None: the stack's default, llama (A) or lerobot (B)
    client: str | None = None  # None: the engine's own client


@dataclass(frozen=True)
class TilesConfig:
    dir: Path | None  # directory of PNG tiles with an index.csv; None or missing -> synthetic
    synthetic_count: int = 64
    image_size: int = 896


@dataclass(frozen=True)
class ContainerConfig:
    image: str  # built from setup/containers/llama-server.Dockerfile
    cuda_dir: Path  # host CUDA toolkit, mounted into every container


@dataclass(frozen=True)
class TenancyConfig:
    mps_dir: Path  # short path: MPS sockets live here
    background_period_s: float = 3.0  # steady and bursty: one request per period on average
    burst_size: int = 5  # bursty: this many back to back, every burst_size * period


@dataclass(frozen=True)
class ControlConfig:
    hz: int = 30
    chunk: int = 50
    refill: int = 25
    dim: int = 6
    episode: int = 0

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()):
            raise ValueError("control settings must be integers")
        if self.hz <= 0 or self.dim <= 0 or not 0 < self.refill < self.chunk or self.episode < 0:
            raise ValueError("control needs positive hz and dim, 0 < refill < chunk, episode >= 0")


@dataclass(frozen=True)
class CellConfig:
    id: str
    cadence_s: float | None
    frames: int | None
    schedule: str = "mailbox"  # "mailbox" (fixed-rate, depth-1) or "closed-loop" (back-to-back)
    duration_s: float | None = None  # closed-loop: stop emitting after this many seconds
    co_runner: str = "none"
    co_runner_bin: str | None = None
    co_runner_size: int = 4096
    co_runner_memory_mib: int = 512
    co_runner_batch: int = 1
    co_runner_pause_ms: float = 0.0
    power_mode: str = "current"
    tenants: int = 1  # VLM servers on the GPU, the measured one included
    load: str = "none"  # what each background tenant does
    sharing: str = "timeslice"
    placement: str = (
        "host"  # where the measured tenant runs; background tenants are always containers
    )
    sms_per_tenant: tuple[int, ...] | None = None  # mps-partitioned; None: equal split
    # Seconds after its release by which a frame's answer must arrive.
    # None: the frame period (cadence_s), i.e. before the next frame is released.
    deadline_s: float | None = None
    control: ControlConfig | None = None
    policy: str | None = None  # Stack B: the [policies.<name>] this cell runs

    @property
    def deadline_after_s(self) -> float | None:
        if self.control or self.schedule == "closed-loop":
            return None  # control has per-refill cutoffs; closed-loop has no deadline
        return self.cadence_s if self.deadline_s is None else self.deadline_s


@dataclass(frozen=True)
class Config:
    path: Path
    sha256: str
    harness: HarnessConfig
    model: ModelConfig | None  # Stack A only
    llama_server: LlamaServerSettings | None
    dummy: SleepDistribution
    tiles: TilesConfig
    cells: list[CellConfig] = field(default_factory=list)
    container: ContainerConfig | None = None
    tenancy: TenancyConfig | None = None
    serving: ServingConfig = ServingConfig()
    stack: str = "A"
    policies: dict[str, PolicyConfig] = field(default_factory=dict)  # Stack B only
    observations: ObservationConfig | None = None  # Stack B only
    text: str = ""  # the file as loaded, the bytes `sha256` was taken of

    def cell(self, cell_id: str) -> CellConfig:
        for cell in self.cells:
            if cell.id == cell_id:
                return cell
        raise KeyError(f"no cell {cell_id!r} in {self.path}; have {[c.id for c in self.cells]}")


def _cell(raw: dict) -> CellConfig:
    schedule = raw.get("schedule", "mailbox")
    if schedule not in SCHEDULES:
        raise ValueError(f"cell {raw['id']}: schedule must be one of {SCHEDULES}, not {schedule!r}")
    control = ControlConfig(**raw["control"]) if "control" in raw else None
    if schedule == "closed-loop":
        if control is not None:
            raise ValueError(f"cell {raw['id']}: closed-loop cells cannot also set control")
        if "cadence_s" in raw or "deadline_s" in raw:
            raise ValueError(f"cell {raw['id']}: closed-loop cells have no cadence_s or deadline_s")
        duration_s = float(raw["duration_s"]) if "duration_s" in raw else None
        frames = int(raw["frames"]) if "frames" in raw else None
        if duration_s is None and frames is None:
            raise ValueError(f"cell {raw['id']}: closed-loop needs duration_s or frames")
        if duration_s is not None and duration_s <= 0:
            raise ValueError(f"cell {raw['id']}: duration_s must be positive")
        if frames is not None and frames <= 0:
            raise ValueError(f"cell {raw['id']}: frames must be positive")
        cadence_s = None
    else:
        if "duration_s" in raw:
            raise ValueError(f"cell {raw['id']}: duration_s is only for schedule = 'closed-loop'")
        if control and ("cadence_s" in raw or "deadline_s" in raw):
            raise ValueError("control cells derive cadence and deadlines from the action queue")
        duration_s = None
        cadence_s = 1 / control.hz if control else float(raw["cadence_s"])
        frames = int(raw["frames"])
        if cadence_s <= 0 or frames <= 0:
            raise ValueError(f"cell {raw['id']}: cadence_s and frames must be positive")
    cell = CellConfig(
        control=control,
        id=raw["id"],
        schedule=schedule,
        duration_s=duration_s,
        cadence_s=cadence_s,
        frames=frames,
        co_runner=raw.get("co_runner", "none"),
        co_runner_bin=raw.get("co_runner_bin"),
        co_runner_size=int(raw.get("co_runner_size", 4096)),
        co_runner_memory_mib=int(raw.get("co_runner_memory_mib", 512)),
        co_runner_batch=int(raw.get("co_runner_batch", 1)),
        co_runner_pause_ms=float(raw.get("co_runner_pause_ms", 0.0)),
        power_mode=raw.get("power_mode", "current"),
        tenants=int(raw.get("tenants", 1)),
        load=raw.get("load", "none"),
        sharing=raw.get("sharing", "timeslice"),
        placement=raw.get("placement", "host"),
        sms_per_tenant=(
            partition_sms(raw["sms_per_tenant"], int(raw.get("tenants", 1)))
            if "sms_per_tenant" in raw
            else None
        ),
        deadline_s=float(raw["deadline_s"]) if "deadline_s" in raw else None,
        policy=raw.get("policy"),
    )
    if cell.deadline_s is not None and cell.deadline_s <= 0:
        raise ValueError(f"cell {cell.id}: deadline_s must be positive")
    for name, value, allowed in [
        ("load", cell.load, LOADS),
        ("sharing", cell.sharing, SHARING),
        ("placement", cell.placement, PLACEMENTS),
    ]:
        if value not in allowed:
            raise ValueError(f"cell {cell.id}: {name} must be one of {allowed}, not {value!r}")
    if cell.sms_per_tenant is not None and cell.sharing != "mps-partitioned":
        raise ValueError(f"cell {cell.id}: sms_per_tenant needs sharing = 'mps-partitioned'")
    if cell.tenants < 1:
        raise ValueError(f"cell {cell.id}: tenants must be at least 1")
    if (cell.tenants > 1) != (cell.load != "none"):
        raise ValueError(f"cell {cell.id}: background tenants need a load, and a load needs them")
    if cell.co_runner not in CO_RUNNERS:
        raise NotImplementedError(
            f"cell {cell.id}: co_runner {cell.co_runner!r} is not implemented yet "
            f"(have {CO_RUNNERS})"
        )
    if cell.co_runner != "none":
        if not cell.co_runner_bin:
            raise ValueError(f"cell {cell.id}: co_runner_bin is required for a resource load")
        if cell.sharing != "timeslice":
            raise ValueError(f"cell {cell.id}: resource co-runners currently require timeslice")
        if not (
            128 <= cell.co_runner_size <= 16384
            and 16 <= cell.co_runner_memory_mib <= 8192
            and 1 <= cell.co_runner_batch <= 100
            and 0 <= cell.co_runner_pause_ms <= 10000
        ):
            raise ValueError(f"cell {cell.id}: invalid co-runner load settings")
    if cell.power_mode not in POWER_MODES:
        raise NotImplementedError(
            f"cell {cell.id}: unknown power_mode {cell.power_mode!r}; "
            f"choose one of {POWER_MODES}"
        )
    return cell


def _policy(name: str, raw: dict) -> PolicyConfig:
    cameras = raw.get("cameras")
    if cameras is not None:
        cameras = {key: tuple(int(n) for n in shape) for key, shape in cameras.items()}
        if any(len(shape) != 3 for shape in cameras.values()):
            raise ValueError(f"policy {name}: each camera is [channels, height, width]")
    return PolicyConfig(
        name=name,
        type=raw["type"],
        checkpoint=raw["checkpoint"],
        device=raw.get("device", "cuda"),
        cameras=cameras,
        state_dim=int(raw["state_dim"]) if "state_dim" in raw else None,
    )


def _observations(raw: dict) -> ObservationConfig:
    observations = ObservationConfig(
        task="" if raw.get("source") == "so100" else raw["task"],
        source=raw.get("source", "synthetic"),
        pool_size=int(raw.get("pool_size", 64)),
        first_seed=int(raw.get("first_seed", 0)),
    )
    if observations.source not in OBSERVATION_SOURCES:
        raise NotImplementedError(
            f"observations: source {observations.source!r} is not implemented yet "
            f"(have {OBSERVATION_SOURCES})"
        )
    if observations.pool_size <= 0:
        raise ValueError("observations: pool_size must be positive")
    return observations


def _check_stack(path: Path, stack: str, raw: dict, cells: list[CellConfig]) -> None:
    """Each stack's required sections, and cells that only make sense for the other stack."""
    if stack not in STACKS:
        raise ValueError(f"{path}: stack must be one of {STACKS}, not {stack!r}")
    if stack == "A":
        if "model" not in raw:
            raise ValueError(f"{path}: a Stack A config needs a [model] section")
        for cell in cells:
            if cell.control is not None:
                raise ValueError("control requires Stack B")
            if cell.policy is not None:
                raise ValueError(f"cell {cell.id}: `policy` is for Stack B configs")
        return
    for section in ("policies", "observations"):
        if section not in raw:
            raise ValueError(f"{path}: a Stack B config needs a [{section}] section")
    for cell in cells:
        if cell.policy not in raw["policies"]:
            raise ValueError(
                f"cell {cell.id}: policy must be one of {sorted(raw['policies'])}, "
                f"not {cell.policy!r}"
            )
        if raw["observations"].get("source") == "so100" and (
            not cell.control or cell.control.hz != 30 or cell.control.dim != 6
        ):
            raise ValueError("SO-100 replay needs 30 Hz and six action dimensions")
        # Background tenants are VLM servers (harness/tenancy.py); a Stack B cell runs alone.
        if cell.tenants != 1 or cell.sharing != "timeslice" or cell.placement != "host":
            raise NotImplementedError(
                f"cell {cell.id}: a Stack B cell runs alone on the host "
                "(tenants = 1, sharing = 'timeslice', placement = 'host')"
            )


def load(path: Path) -> Config:
    data = path.read_bytes()
    raw = tomllib.loads(data.decode())

    stack = raw.get("stack", "A")
    harness = raw.get("harness", {})
    model = raw.get("model")
    llama = raw.get("llama_server")
    dummy = raw.get("dummy", {})
    tiles = raw.get("tiles", {})
    container = raw.get("container")
    tenancy = raw.get("tenancy")
    serving = raw.get("serving", {})
    unknown = set(serving) - {"engine", "client"}
    if unknown:
        raise ValueError(f"{path}: [serving] takes engine and client, not {sorted(unknown)}")

    cells = [_cell(c) for c in raw.get("cells", [])]
    ids = [c.id for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate cell ids in {path}: {ids}")
    _check_stack(path, stack, raw, cells)
    for cell in cells:
        needs_container = cell.tenants > 1 or cell.placement == "container"
        if needs_container and container is None:
            raise ValueError(f"cell {cell.id} runs containers but {path} has no [container]")
        if (cell.tenants > 1 or cell.sharing != "timeslice") and tenancy is None:
            raise ValueError(f"cell {cell.id} needs a [tenancy] section in {path}")

    limit = float(harness.get("gpu_load_limit_pct", 10.0))
    window = float(harness.get("preflight_window_s", 10.0))
    wait = float(harness.get("preflight_wait_s", 0.0))
    monitors = harness.get("monitors", list(MONITORS))
    if (
        not isinstance(monitors, list)
        or any(not isinstance(name, str) or name not in MONITORS for name in monitors)
        or len(set(monitors)) != len(monitors)
    ):
        raise ValueError(f"{path}: monitors must be a unique list drawn from {MONITORS}")
    if not 0 <= limit <= 100 or window <= 0 or wait < 0:
        raise ValueError(
            f"{path}: need 0 <= gpu_load_limit_pct <= 100, preflight_window_s > 0 "
            "and preflight_wait_s >= 0"
        )

    return Config(
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        text=data.decode(),
        harness=HarnessConfig(
            runs_dir=Path(harness["runs_dir"]).expanduser(),
            warmup_frames=int(harness.get("warmup_frames", 20)),
            start_delay_s=float(harness.get("start_delay_s", 1.0)),
            emitter_max_late_fraction=float(harness.get("emitter_max_late_fraction", 0.1)),
            sampler_interval_s=float(harness.get("sampler_interval_s", 0.01)),
            memory_clock_interval_s=float(harness.get("memory_clock_interval_s", 0.0)),
            gpu_load_limit_pct=limit,
            preflight_window_s=window,
            preflight_wait_s=wait,
            monitors=tuple(monitors),
        ),
        model=(
            ModelConfig(
                name=model["name"],
                quant=model["quant"],
                prompt=model["prompt"],
                max_tokens=int(model["max_tokens"]),
                labels=tuple(model.get("labels", [])),
            )
            if model
            else None
        ),
        llama_server=(
            LlamaServerSettings(
                server_bin=Path(llama["server_bin"]),
                model=Path(llama["model"]),
                mmproj=Path(llama["mmproj"]),
                port=int(llama.get("port", 8081)),
                request_timeout_s=float(llama.get("request_timeout_s", 300.0)),
            )
            if llama
            else None
        ),
        dummy=SleepDistribution(
            kind=dummy.get("kind", "uniform"),
            low_s=float(dummy.get("low_s", 0.2)),
            high_s=float(dummy.get("high_s", 2.0)),
            seed=int(dummy.get("seed", 0)),
        ),
        tiles=TilesConfig(
            dir=Path(tiles["dir"]).expanduser() if tiles.get("dir") else None,
            synthetic_count=int(tiles.get("synthetic_count", 64)),
            image_size=int(tiles.get("image_size", 896)),
        ),
        cells=cells,
        container=(
            ContainerConfig(image=container["image"], cuda_dir=Path(container["cuda_dir"]))
            if container
            else None
        ),
        tenancy=(
            TenancyConfig(
                mps_dir=Path(tenancy["mps_dir"]).expanduser(),
                background_period_s=float(tenancy.get("background_period_s", 3.0)),
                burst_size=int(tenancy.get("burst_size", 5)),
            )
            if tenancy
            else None
        ),
        serving=ServingConfig(engine=serving.get("engine"), client=serving.get("client")),
        stack=stack,
        policies={name: _policy(name, p) for name, p in raw.get("policies", {}).items()},
        observations=_observations(raw["observations"]) if "observations" in raw else None,
    )
