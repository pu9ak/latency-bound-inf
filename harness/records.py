"""The per-request record and its JSONL file.

One line per request. A run directory holds `records.jsonl`; the report reads
only this file and the power samples, never the engine's own logs.

The file holds what was measured. Latency, the miss flag and feeder lateness
are properties computed on load, so they are never stored and never go stale.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

# What became of a request. `overwritten` is a frame the mailbox replaced before
# the model took it: it was never sent and has no timings after t_arrival.
OUTCOMES = ("ok", "overwritten", "error")


@dataclass
class RequestRecord:
    req_id: int

    # Actual feeder wake and request handoff. The scheduled release is below.
    # t_send is None for a frame that was overwritten before it was sent.
    t_arrival: float
    t_send: float | None

    # When the first and last output tokens reached the client. None on error.
    # For a robot policy the whole action chunk arrives at once: t_last_token is
    # when it was ready and t_first_token is None.
    t_first_token: float | None
    t_last_token: float | None

    # Absolute cutoff. Throughput requests and control startup have no deadline.
    deadline: float | None

    n_prompt_tokens: int | None
    n_output_tokens: int | None
    output_text: str

    # The engine's own timing of the same request. The gap between this and the
    # client-side latency is transport, queueing and Python overhead.
    # LLM engines report prompt and decode time; other engines report named
    # stages in `engine_stages_ms` instead (e.g. preprocess, inference, postprocess).
    engine_prompt_ms: float | None
    engine_decode_ms: float | None

    # What was running and how the device was configured.
    engine: str
    model: str
    quant: str
    power_mode: str
    co_tenants: list[dict] = field(default_factory=list)

    error: str | None = None

    # Robot policies: actions in the returned chunk, and the engine's stage timings.
    # Both default to None so records written before these fields existed still load.
    n_actions: int | None = None
    engine_stages_ms: dict[str, float] | None = None

    # One of OUTCOMES, and which input this was (a tile file name, or a synthetic seed).
    outcome: str = "ok"
    tile_id: str | None = None

    # When the feeder meant the input to arrive. t_arrival is when it actually did,
    # so t_arrival - t_scheduled is how late the feeder woke up. None for runs
    # that only kept one of the two.
    t_scheduled: float | None = None

    # None preserves the original arrival-to-token convention in historical logs.
    timing: str | None = None
    t_usable: float | None = None
    control_tick: int | None = None
    t_process_sample: float | None = None
    # Separate from scheduled-release/application deadline scoring. None for
    # adapters without verified engine hooks (including unmodified HTTP servers).
    t_engine_submit: float | None = None
    t_engine_start: float | None = None
    t_engine_ready: float | None = None

    def __post_init__(self) -> None:
        if self.timing not in (None, "scheduled"):
            raise ValueError(f"unknown timing convention {self.timing!r}")
        if self.timing == "scheduled" and self.t_scheduled is None:
            raise ValueError("scheduled records require a release timestamp")
        if self.error is not None and self.outcome == "ok":
            self.outcome = "error"
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, not {self.outcome!r}")
        engine_times = (self.t_engine_submit, self.t_engine_start, self.t_engine_ready)
        if any(t is not None for t in engine_times):
            if any(t is None or not math.isfinite(t) for t in engine_times):
                raise ValueError("engine timestamps require three finite host-clock events")
            if not self.t_engine_submit <= self.t_engine_start <= self.t_engine_ready:
                raise ValueError("engine timestamps must follow submission, start, ready order")

    @classmethod
    def overwritten(
        cls,
        req_id: int,
        t_arrival: float,
        deadline: float | None,
        tile_id: str | None,
        t_scheduled: float | None = None,
        **static,
    ) -> "RequestRecord":
        """The record of a frame the mailbox replaced before it was sent.

        `static` is the run's engine, model, quant and power_mode.
        """
        return cls(
            req_id=req_id,
            t_arrival=t_arrival,
            t_send=None,
            t_first_token=None,
            t_last_token=None,
            deadline=deadline,
            n_prompt_tokens=None,
            n_output_tokens=None,
            output_text="",
            engine_prompt_ms=None,
            engine_decode_ms=None,
            outcome="overwritten",
            tile_id=tile_id,
            t_scheduled=t_scheduled,
            **static,
        )

    @property
    def engine_total_ms(self) -> float | None:
        """Time the engine itself spent on this request, however it reports it."""
        if self.engine_stages_ms:
            return sum(self.engine_stages_ms.values())
        if self.engine_prompt_ms is not None and self.engine_decode_ms is not None:
            return self.engine_prompt_ms + self.engine_decode_ms
        return None

    @property
    def inference_latency_s(self) -> float | None:
        """Decoded submission to completed host output, including engine queueing.

        Invalid replies have no successful latency. This does not replace the
        absolute application deadline or its missing-answer accounting.
        """
        if self.outcome != "ok" or self.t_engine_submit is None or self.t_engine_ready is None:
            return None
        return self.t_engine_ready - self.t_engine_submit

    @property
    def t_origin(self) -> float:
        if self.timing == "scheduled" and self.t_scheduled is not None:
            return self.t_scheduled
        return self.t_arrival

    @property
    def t_done(self) -> float | None:
        if self.outcome != "ok":
            return None
        return self.t_usable if self.timing == "scheduled" else self.t_last_token

    @property
    def latency_s(self) -> float | None:
        """Release to usable result (arrival to last token for legacy data), in seconds."""
        if self.t_done is None:
            return None
        return self.t_done - self.t_origin

    @property
    def feeder_late_s(self) -> float | None:
        """Scheduled to actual arrival: how late the feeder's tick fired."""
        if self.t_scheduled is None:
            return None
        return self.t_arrival - self.t_scheduled

    @property
    def waiting_s(self) -> float | None:
        """Arrival to send: time spent in the mailbox behind an earlier request."""
        if self.t_send is None:
            return None
        return self.t_send - self.t_arrival

    @property
    def missed(self) -> bool | None:
        """True if the answer came after the deadline or never came."""
        if self.deadline is None:
            return None
        return self.t_done is None or self.t_done > self.deadline


def write_records(path: Path, records: list[RequestRecord]) -> None:
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")


def read_records(path: Path) -> list[RequestRecord]:
    records = []
    with path.open() as f:
        for line in f:
            fields = json.loads(line)
            # Files written before 2026-11-19 also stored these derived values; drop them.
            fields.pop("latency_s", None)
            fields.pop("missed", None)
            fields.pop("feeder_late_s", None)
            records.append(RequestRecord(**fields))
    return records
