"""The arithmetic behind every number the harness reports for one cell.

`harness.report` (one raw cell directory), `harness.compare` and
`harness.partition` (a results folder) and `harness.sweep` all read a cell as a
`CellData` and compute from it with `analyze_cell` or the functions here. So a
cell gets the same numbers whichever way it is read: the same control-tick
filter, the same cut-short frames, the same stop reason and the same load check.

Nothing here draws or prints. `harness.report` makes the plots and the per-miss
CSV; `harness.tables` renders the printed tables.
"""

import json
import math
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import numpy as np

from harness import results
from harness.collect import background_rows
from harness.device import DeviceSample, read_device_samples, read_gpu_utilization_csv
from harness.records import RequestRecord, read_records

GAP_GUARD_S = 1.0  # skip load samples this soon after our request ends: 2x the longest tail seen
TAIL_FRACTION = 0.01  # the slowest 1% of served frames, at least one, is "the tail"
STOP_REASONS = ("completed", "max_minutes", "aborted")


class DeviceTrace:
    """A cell's power and clock samples as sorted arrays, for fast lookups by time.

    A long cell has ~300k samples (one every 10 ms for most of an hour), and each
    request looks up its own window, so windows are found by binary search
    rather than by scanning every sample.
    """

    def __init__(self, samples: list[DeviceSample]):
        samples = sorted(samples, key=lambda s: s.t)
        self.t = np.array([s.t for s in samples], dtype=float)
        self.power_w = {
            "gpu": np.array([s.gpu_w for s in samples], dtype=float),
            "board": np.array([s.board_w for s in samples], dtype=float),
        }
        # Clocks in MHz, NaN where a sample has none; a clock with no value at all
        # (no sensor, or a cell recorded before it was sampled) is left out.
        self.clocks_mhz = {}
        # Per clock, only the samples that have a reading, as sorted (times, values).
        # clock_at searches these, so it does not rebuild them on every lookup.
        self._readings = {}
        for name, values in [
            ("gpu", [s.gpu_mhz for s in samples]),
            ("memory", [s.memory_mhz for s in samples]),
        ]:
            if any(v is not None for v in values):
                clock = np.array([np.nan if v is None else v for v in values], dtype=float)
                self.clocks_mhz[name] = clock
                read = ~np.isnan(clock)
                self._readings[name] = (self.t[read], clock[read])

    def _window(self, t_start: float, t_end: float) -> slice:
        """Samples taken from t_start to t_end, both included."""
        first = np.searchsorted(self.t, t_start, side="left")
        last = np.searchsorted(self.t, t_end, side="right")
        return slice(first, last)

    def energy_j(self, rail: str, t_start: float, t_end: float) -> float:
        """Energy on one rail ('gpu' or 'board') between two monotonic times.

        Mean power of the samples in the window times its length. Samples are 10 ms
        apart, so a request lasting over a second has around a hundred of them.
        """
        in_window = self.power_w[rail][self._window(t_start, t_end)]
        if len(in_window) == 0:
            return float("nan")
        return float(in_window.mean()) * (t_end - t_start)

    def clock_at(self, clock: str, t: float) -> float:
        """A clock ('gpu' or 'memory') in MHz at the last reading at or before t; NaN if none.

        Samples without a reading of this clock are passed over: the memory clock is
        read only every memory_clock_interval_s, so most rows have none.
        """
        times, values = self._readings[clock]
        index = np.searchsorted(times, t, side="right") - 1
        return float(values[index]) if index >= 0 else float("nan")

    def time_to_reach(self, clock: str, t_start: float, t_end: float, mhz: float) -> float:
        """Seconds from t_start to the first reading from t_start to t_end at or above mhz.

        NaN if no reading in the window reaches it. Used for how long the unpinned
        GPU clock takes to climb from idle once a frame is sent.
        """
        window = self._window(t_start, t_end)
        values = self.clocks_mhz[clock][window]
        reached = np.flatnonzero(values >= mhz)  # NaN compares False
        return float(self.t[window][reached[0]] - t_start) if len(reached) else float("nan")

    def clock_readings(self, clock: str, t_start: float, t_end: float) -> np.ndarray:
        """A clock's readings from t_start to t_end, samples without one left out."""
        in_window = self.clocks_mhz[clock][self._window(t_start, t_end)]
        return in_window[~np.isnan(in_window)]

    def median_clock(self, clock: str, t_start: float, t_end: float) -> float:
        """Median of a clock's samples from t_start to t_end; NaN if there are none."""
        in_window = self.clock_readings(clock, t_start, t_end)
        return float(np.median(in_window)) if len(in_window) else float("nan")


def gap_intervals(records: list[RequestRecord]) -> list[tuple[float, float]]:
    """The gaps between our requests: last token (plus the guard) to the next send."""
    sent = sorted((r for r in records if r.t_send is not None), key=lambda r: r.t_send)
    return [
        (before.t_done + GAP_GUARD_S, after.t_send)
        for before, after in pairwise(sent)
        if before.t_done is not None
    ]


def load_in_intervals(
    samples: list[tuple[float, float]], intervals: list[tuple[float, float]]
) -> np.ndarray:
    """The load of each (t, load) sample whose t falls in some [start, end) interval.

    Binary search over the interval starts. Each start is paired with the
    furthest end so far: a sample is inside some interval exactly when it is
    before that furthest end, so overlapping intervals need no merging.
    """
    spans = sorted((start, end) for start, end in intervals if start < end)
    if not samples or not spans:
        return np.empty(0)
    starts = np.array([start for start, _ in spans])
    furthest_end = np.maximum.accumulate(np.array([end for _, end in spans]))
    times = np.array([t for t, _ in samples])
    loads = np.array([load for _, load in samples])
    index = np.searchsorted(starts, times, side="right") - 1
    known = index >= 0
    inside = np.zeros(len(times), dtype=bool)
    inside[known] = times[known] < furthest_end[index[known]]
    return loads[inside]


def load_between_requests(
    manifest: dict, records: list[RequestRecord], gpu_util: list[tuple[float, float]]
) -> dict:
    """GPU load samples in the gaps between our requests, against the preflight limit.

    Verdict `clean` (no gap sample over the limit), `contaminated` (at least one),
    or `not applicable` (other tenants, a co-runner, no limit, or no gap samples).
    """
    limit = manifest.get("preflight", {}).get("gpu_load_limit_pct")
    tenants = manifest.get("tenancy", {}).get("tenants", 1)
    reason = None
    if tenants > 1 or manifest.get("co_runner", "none") != "none":
        reason = "other tenants share the GPU; total load cannot separate them"
    elif limit is None:
        reason = "no preflight limit in the manifest"

    in_gaps = load_in_intervals(gpu_util, gap_intervals(records))
    if reason is None and len(in_gaps) == 0:
        reason = "no GPU load samples fell between requests"

    result = {
        "limit_pct": limit,
        "n_gap_samples": int(len(in_gaps)),
        "n_over_limit": int(np.sum(in_gaps > limit)) if limit is not None else None,
        "peak_pct": float(in_gaps.max()) if len(in_gaps) else None,
    }
    if reason is not None:
        return result | {"verdict": "not applicable", "reason": reason}
    return result | {"verdict": "contaminated" if result["n_over_limit"] else "clean"}


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion. Stays sensible when the count is 0 or n."""
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    centre = (p + z**2 / (2 * trials)) / (1 + z**2 / trials)
    half_width = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / (1 + z**2 / trials)
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def percentiles(values: list[float]) -> dict:
    """p50, p99, their ratio, and the max, in the units given. NaN values are left out."""
    values = np.array(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return {"p50": None, "p99": None, "p99_over_p50": None, "max": None}
    p50, p99 = np.percentile(values, [50, 99])
    return {
        "p50": round(float(p50), 1),
        "p99": round(float(p99), 1),
        "p99_over_p50": round(float(p99 / p50), 3) if p50 else None,
        "max": round(float(values.max()), 1),
    }


def percentiles_ms(values_s: list[float]) -> dict:
    """`percentiles` of values given in seconds, reported in milliseconds."""
    return percentiles([v * 1000 for v in values_s])


def mean_max_ms(values_ms: list[float]) -> dict:
    return {"mean": round(float(np.mean(values_ms)), 1), "max": round(float(np.max(values_ms)), 1)}


def stages_ms(record: RequestRecord) -> dict[str, float]:
    """Split one served frame's latency, release to completion, into consecutive stages.

    feeder          scheduled release to actual wake (new records)
    publication     reply to usable result (new records)
    wait            arrival to send: waiting in the mailbox behind an earlier frame,
                    plus the feeder handing the frame over
    engine stages   as the engine reports them: prompt and decode for llama-server
                    (prompt includes encoding the image), preprocess / inference /
                    postprocess for a robot policy; none if the engine gave no timing
    outside_engine  the rest: transport, server-side queueing, client overhead

    The stages add up to `record.latency_s` (in ms).
    """
    stages = {"wait": (record.t_send - record.t_arrival) * 1000}
    if record.engine_stages_ms:
        stages |= record.engine_stages_ms
    elif record.engine_total_ms is not None:
        stages |= {"prompt": record.engine_prompt_ms, "decode": record.engine_decode_ms}
    engine_ms = record.engine_total_ms or 0.0
    if record.timing == "scheduled":
        stages["feeder"] = (record.t_arrival - record.t_origin) * 1000
        stages["publication"] = (record.t_done - record.t_last_token) * 1000
    stages["outside_engine"] = (record.t_last_token - record.t_send) * 1000 - engine_ms
    return stages


def request_clocks_mhz(record: RequestRecord, device: DeviceTrace) -> dict[str, float]:
    """The clocks one served frame ran at, matched by the sampler's timestamps.

    `<clock>_at_send` is the last sample at or before the send: the state the
    governor left the GPU in. `<clock>_during` is the median from send to answer.
    Empty if the cell has no clock samples.
    """
    clocks = {}
    for clock in device.clocks_mhz:
        clocks[f"{clock}_at_send"] = device.clock_at(clock, record.t_send)
        clocks[f"{clock}_during"] = device.median_clock(clock, record.t_send, record.t_done)
    return clocks


def breakdown(record: RequestRecord, device: DeviceTrace) -> dict[str, float]:
    """One served frame's stages (ms) and clocks (MHz), as one flat row."""
    return stages_ms(record) | request_clocks_mhz(record, device)


def slowest(served: list[RequestRecord]) -> list[RequestRecord]:
    """The slowest TAIL_FRACTION of served frames by latency, and at least one."""
    n_slowest = max(1, math.ceil(len(served) * TAIL_FRACTION))
    return sorted(served, key=lambda r: r.latency_s)[-n_slowest:]


def keys_in_order(rows: list[dict[str, float]]) -> list[str]:
    """Every key that appears in any row (stage or clock names), in the order the rows give them."""
    return list(dict.fromkeys(name for row in rows for name in row))


def tail_by_stage(served: list[RequestRecord]) -> dict:
    """How much longer each stage takes in the slowest 1% of served frames than in the median.

    Mean of the slowest frames minus the median of all frames, per stage. The
    deltas add up (nearly; a median of sums is not a sum of medians) to the gap
    between the slowest frames' mean latency and the median latency, so the
    largest delta says where the tail comes from.
    """
    tail = slowest(served)
    all_stages = [stages_ms(r) for r in served]
    tail_stages = [stages_ms(r) for r in tail]

    def tail_minus_median(all_values: list[float], tail_values: list[float]) -> float | None:
        if not all_values or not tail_values:
            return None
        return round(float(np.mean(tail_values)) - float(np.median(all_values)), 1)

    return {
        "n_slowest": len(tail),
        "slowest_1pct_mean_minus_median": tail_minus_median(
            [r.latency_s * 1000 for r in served], [r.latency_s * 1000 for r in tail]
        ),
        "by_stage": {
            name: tail_minus_median(
                [s[name] for s in all_stages if name in s],
                [s[name] for s in tail_stages if name in s],
            )
            for name in keys_in_order(all_stages)
        },
    }


def clock_summary(served: list[RequestRecord], device: DeviceTrace) -> dict:
    """Clocks at send and during served frames (MHz), and during the slowest 1%."""
    rows = [request_clocks_mhz(r, device) for r in served]
    tail_rows = [request_clocks_mhz(r, device) for r in slowest(served)]
    summary = {}
    for name in keys_in_order(rows):
        summary[name] = percentiles([row[name] for row in rows])
        tail_values = np.array([row[name] for row in tail_rows])
        tail_values = tail_values[~np.isnan(tail_values)]
        summary[name]["slowest_1pct_mean"] = (
            round(float(tail_values.mean()), 1) if len(tail_values) else None
        )
    return summary


def answered_records(records: list[RequestRecord]) -> list[RequestRecord]:
    return [r for r in records if r.outcome == "ok"]


def miss_rate_at(records: list[RequestRecord], deadline_s: float) -> float:
    """Share of frames that were overwritten, failed, or finished later than deadline_s."""
    misses = sum(1 for r in records if r.latency_s is None or r.latency_s > deadline_s)
    return misses / len(records)


def miss_rate_curve(
    records: list[RequestRecord], max_deadline_s: float, n_points: int = 400
) -> tuple[np.ndarray, np.ndarray]:
    """Miss rate as a function of deadline, from 0 to max_deadline_s."""
    deadlines = np.linspace(0, max_deadline_s, n_points)
    return deadlines, np.array([miss_rate_at(records, d) for d in deadlines])


def deadline_misses(records: list[RequestRecord]) -> dict | None:
    """Frames that missed their deadline, and why: answered late, overwritten, or failed.

    Every frame with a deadline counts, so a frame that got no answer is a miss.
    None if no frame has a deadline (throughput mode of the older runner).
    """
    with_deadline = [r for r in records if r.deadline is not None]
    if not with_deadline:
        return None
    missed = [r for r in with_deadline if r.missed]
    low, high = wilson_interval(len(missed), len(with_deadline))
    return {
        "missed": len(missed),
        "of": len(with_deadline),
        "rate": round(len(missed) / len(with_deadline), 4),
        "ci95": [round(low, 4), round(high, 4)],
        "by_reason": {
            "late": sum(r.outcome == "ok" for r in missed),
            "overwritten": sum(r.outcome == "overwritten" for r in missed),
            "error": sum(r.outcome == "error" for r in missed),
        },
        "by_cause": count_causes(records),
        "median_service_exceeds_budget": median_service_exceeds_budget(records),
    }


# Why each missed frame missed: one cause per frame, then the evidence for it.
#
# A scheduled frame spends its budget on feeder delay, mailbox wait and
# service through publication. Preserve the legacy cause labels. A miss
# explained by wake-up delay alone is not attributed to the mailbox.
# The cause says which part sank a frame, not whether that part was unusual: a
# cell whose median service is over the budget misses on every frame with no
# frame slower than usual. `deadline_misses.median_service_exceeds_budget` and
# the `service_minus_median_ms` column tell "D cannot be met" from "slower than
# usual".
CAUSES = ("overwritten", "queued", "slow_service", "unknown")


def service_time_s(record: RequestRecord) -> float | None:
    """Send to answer, in seconds; None for a frame with no answer."""
    if record.t_send is None or record.t_done is None:
        return None
    return record.t_done - record.t_send


def cell_median_service_s(records: list[RequestRecord]) -> float | None:
    """The cell's normal service time: the median over served frames."""
    served = [service_time_s(r) for r in answered_records(records)]
    return float(np.median(served)) if served else None


def miss_cause(
    outcome: str,
    wait_s: float | None,
    service_s: float | None,
    budget_s: float,
    median_service_s: float | None,
) -> str:
    """The one cause of a missed frame. Small enough to check each row by hand.

    Two tests, one per part of the latency:
    - the service sank it: service > budget, so it misses even with no wait;
    - the wait sank it: a frame of median service would have made the budget
      without this wait and missed with it (median <= budget < wait + median).
      If the median itself is over the budget, no frame of median service makes
      it, so the frame's own service stands in: own service <= budget < wait +
      own service.

    overwritten   the mailbox replaced the frame while the model was busy with
                  an earlier one, so it was never sent.
    slow_service  only the service test holds.
    queued        only the wait test holds. In a cell whose median service is
                  over the budget, this is a frame whose own service fit but
                  that waited behind frames that overran.
    unknown       the log cannot pick one cause:
                  - no answer (an error), so there is no service time;
                  - both tests hold, so the wait and the service would each
                    have sunk the frame alone;
                  - neither test holds, so the frame missed only because it
                    both waited and was slower than the median.
    """
    if outcome == "overwritten":
        return "overwritten"
    if service_s is None or wait_s is None or median_service_s is None:
        return "unknown"
    service_sank_it = service_s > budget_s
    if median_service_s <= budget_s:
        wait_sank_it = budget_s < wait_s + median_service_s
    else:
        wait_sank_it = service_s <= budget_s < wait_s + service_s
    if service_sank_it == wait_sank_it:
        return "unknown"
    return "slow_service" if service_sank_it else "queued"


def cause_of(record: RequestRecord, median_s: float | None) -> str:
    """`miss_cause` of one missed record."""
    if (
        record.timing == "scheduled"
        and record.t_done is not None
        and record.t_done - record.t_arrival <= record.deadline - record.t_origin
    ):
        return "unknown"
    return miss_cause(
        record.outcome,
        record.waiting_s,
        service_time_s(record),
        record.deadline - record.t_origin,
        median_s,
    )


def missed_records(records: list[RequestRecord]) -> list[RequestRecord]:
    """Frames with a deadline that they missed, the same set `deadline_misses` counts."""
    return [r for r in records if r.deadline is not None and r.missed]


def count_causes(records: list[RequestRecord]) -> dict[str, int]:
    """Missed frames by cause; the counts add up to the number of misses."""
    median_s = cell_median_service_s(records)
    causes = [cause_of(r, median_s) for r in missed_records(records)]
    return {cause: causes.count(cause) for cause in CAUSES}


def median_service_exceeds_budget(records: list[RequestRecord]) -> bool | None:
    """True if the cell's median service is over its budget D = T: the deadline
    cannot be met even by a typical frame with no wait. None with no served frame."""
    median_s = cell_median_service_s(records)
    budgets = [r.deadline - r.t_origin for r in records if r.deadline is not None]
    if median_s is None or not budgets:
        return None
    return median_s > float(np.median(budgets))


# A stopped cell. The interrupt also stops the engine, so the frame in flight
# fails with no answer. That failure is the operator's, not the system's.
def cut_short_by_interrupt(manifest: dict, records: list[RequestRecord]) -> list[int]:
    """req_ids of the frames an interrupt cut short, in a cell the manifest marks `aborted`.

    These are the error frames after the last answered or overwritten frame.
    The records hold no monotonic time of the interrupt, so the rule is: once
    the interrupt stops the engine, every frame after it fails. An error that
    a later frame recovered from was a failure of the run, and stays a miss.
    Empty for a cell that ran to the end.
    """
    if not manifest.get("aborted"):
        return []
    cut_short = []
    for record in sorted(records, key=lambda r: r.req_id, reverse=True):
        if record.outcome != "error":
            break
        cut_short.append(record.req_id)
    return sorted(cut_short)


def interruption(manifest: dict, records: list[RequestRecord]) -> dict | None:
    """How an interrupted cell stopped; None for a cell that ran to the end."""
    if not manifest.get("aborted"):
        return None
    return {
        "aborted": manifest["aborted"],
        "frames_sent": len(records),
        "frames_requested": manifest.get("frames_requested"),
        "cut_short_by_interrupt": cut_short_by_interrupt(manifest, records),
    }


def stop_reason(manifest: dict) -> str | None:
    """Why the cell stopped: `completed`, `max_minutes` (the run's time limit ended it early)
    or `aborted` (the operator or an error). None for a skipped cell, which measured nothing.

    Manifests from before the field was written are read as the rest of their fields say.
    """
    if manifest.get("skipped"):
        return None
    if "stop_reason" in manifest:
        return manifest["stop_reason"]
    if manifest.get("aborted"):
        return "aborted"
    if manifest.get("complete") is False:
        return "max_minutes"
    return "completed"


def scheduled_frames(manifest: dict, records: list[RequestRecord], cut_short: list[int]) -> int:
    """How many frames count for deadlines, by how the cell stopped.

    completed:    every frame the cell was set to send, so one never emitted counts too.
    max_minutes:  the frames it emitted. The time limit ended the run, so the frames
                  after it were never due in this run.
    aborted:      the frames it sent, less those the interrupt cut short.
    """
    reason = stop_reason(manifest)
    if reason == "aborted":
        return len(records) - len(cut_short)
    if reason == "max_minutes":
        return len(records)
    return max(manifest.get("frames_requested") or 0, len(records))


def scored_records(records: list[RequestRecord], cut_short: list[int]) -> list[RequestRecord]:
    """The frames that count for deadlines: all but those an interrupt cut short."""
    return [r for r in records if r.req_id not in cut_short]


MISS_COLUMNS = [
    "req_id",
    "tile_id",
    "outcome",
    "cause",
    "budget_ms",
    "late_by_ms",  # answer minus deadline; empty for a frame with no answer
    "wait_ms",
    "service_ms",
    "median_service_ms",  # the cell's, repeated so each row can be checked alone
    "service_minus_median_ms",  # > 0: slower than usual; the cause alone does not say
    "feeder_late_ms",
    "most_extra_stage",  # the stage furthest above its cell median (stages_ms)
    "most_extra_ms",
    "gpu_at_send_mhz",
    "gpu_during_mhz",
    "memory_at_send_mhz",
    "memory_during_mhz",
    # Total load of all processes from send to answer, our own frame included:
    # it cannot separate tenants. neighbour_overlap_s does that.
    "gpu_load_max_pct",
    "gpu_load_mean_pct",
    # Seconds from send to answer during which a neighbour had a request
    # running, summed over neighbours, then per neighbour as `tenant:seconds`.
    # Empty in a cell with no neighbours.
    "neighbour_overlap_s",
    "neighbour_overlap_by_tenant",
    "n_co_tenants",
    "co_tenants",  # pid:name of every other GPU process at send, from the record
    "in_service_req_id",  # the served frame the model was busy with when this one arrived
    "error",
]


def ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000, 1)


def rounded(value: float | None) -> float | None:
    """One decimal; None for a missing or NaN value."""
    if value is None or math.isnan(value):
        return None
    return round(float(value), 1)


def busy_intervals(neighbour_requests: dict[int, list[dict]]) -> dict[int, list[tuple]]:
    """Each neighbour's requests as (send, done) times, by tenant number.

    Takes requests.csv rows (`Results.neighbour_requests`, or `background_rows`
    of a cell directory grouped by tenant); a row without both times is skipped.
    """
    return {
        tenant: [
            (row["t_send"], row["t_last_token"])
            for row in rows
            if row.get("t_send") is not None and row.get("t_last_token") is not None
        ]
        for tenant, rows in neighbour_requests.items()
    }


def overlap_s(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    """Seconds of [start, end] covered by the intervals, which must not overlap each other.

    One neighbour's requests never overlap: its server has one slot.
    """
    return sum(max(0.0, min(end, done) - max(start, send)) for send, done in intervals)


class InService:
    """Which served frame the model was busy with at a given time.

    The measured tenant has one request in flight at a time, so the frame busy
    at t is the last one sent at or before t, if it had not yet answered.
    Found by binary search over the sorted send times, as DeviceTrace does.
    """

    def __init__(self, served: list[RequestRecord]):
        self.served = sorted(served, key=lambda r: r.t_send)
        self.t_send = np.array([r.t_send for r in self.served], dtype=float)

    def at(self, t: float) -> int | None:
        index = np.searchsorted(self.t_send, t, side="right") - 1
        if index < 0 or t >= self.served[index].t_done:
            return None
        return self.served[index].req_id


def miss_rows(
    records: list[RequestRecord],
    device: DeviceTrace,
    gpu_util: list[tuple[float, float]],
    neighbours: dict[int, list[tuple[float, float]]] | None = None,
) -> list[dict]:
    """One row per missed frame (MISS_COLUMNS): its cause and the evidence for it.

    `neighbours` is `busy_intervals` of the cell's background tenants; empty or
    None for a cell with none. Stages, clocks, load and neighbour overlap need a
    send and an answer, so a frame that was overwritten or failed has only the
    fields it can have. Its in_service_req_id names the frame that kept the
    model busy.
    """
    served = answered_records(records)
    in_service = InService(served)
    median_s = cell_median_service_s(records)
    stage_medians = {}
    per_frame = [stages_ms(r) for r in served]
    for name in keys_in_order(per_frame):
        stage_medians[name] = float(np.median([s[name] for s in per_frame if name in s]))
    # Load samples sorted by time, so each frame's window is two binary searches.
    by_time = sorted(gpu_util, key=lambda sample: sample[0])
    util_t = np.array([t for t, _ in by_time], dtype=float)
    util_pct = np.array([u for _, u in by_time], dtype=float)

    rows = []
    for record in missed_records(records):
        answered = record.t_done is not None
        service_s = service_time_s(record)
        row = {
            "req_id": record.req_id,
            "tile_id": record.tile_id,
            "outcome": record.outcome,
            "cause": cause_of(record, median_s),
            "budget_ms": ms(record.deadline - record.t_origin),
            "late_by_ms": ms(record.t_done - record.deadline) if answered else None,
            "wait_ms": ms(record.waiting_s),
            "service_ms": ms(service_s),
            "median_service_ms": ms(median_s),
            "service_minus_median_ms": ms(service_s - median_s) if answered else None,
            "feeder_late_ms": ms(record.feeder_late_s),
            "n_co_tenants": len(record.co_tenants)
            if record.t_send is not None
            and (record.timing is None or record.t_process_sample is not None)
            else None,
            "co_tenants": ";".join(f"{t['pid']}:{t['name']}" for t in record.co_tenants),
            "in_service_req_id": in_service.at(record.t_arrival),
            "error": record.error,
        }
        if record.t_send is not None and "gpu" in device.clocks_mhz:
            row["gpu_at_send_mhz"] = rounded(device.clock_at("gpu", record.t_send))
        if record.outcome == "ok":
            extra = {name: value - stage_medians[name] for name, value in stages_ms(record).items()}
            row["most_extra_stage"] = max(extra, key=extra.get)
            row["most_extra_ms"] = round(extra[row["most_extra_stage"]], 1)
            for name, value in request_clocks_mhz(record, device).items():
                row[f"{name}_mhz"] = rounded(value)
            first = np.searchsorted(util_t, record.t_send, side="left")
            last = np.searchsorted(util_t, record.t_done, side="right")
            load = util_pct[first:last]
            if len(load):
                row["gpu_load_max_pct"] = float(load.max())
                row["gpu_load_mean_pct"] = round(float(np.mean(load)), 1)
            if neighbours:
                by_tenant = {
                    tenant: round(overlap_s(record.t_send, record.t_done, intervals), 2)
                    for tenant, intervals in sorted(neighbours.items())
                }
                row["neighbour_overlap_s"] = round(sum(by_tenant.values()), 2)
                row["neighbour_overlap_by_tenant"] = ";".join(
                    f"{tenant}:{seconds:g}" for tenant, seconds in by_tenant.items()
                )
        rows.append(row)
    return rows


def summarize(
    records: list[RequestRecord], device: DeviceTrace, cut_short: list[int] | None = None
) -> dict:
    """The summary of one cell's records. `cut_short` lists the frames an interrupt
    cut short (`cut_short_by_interrupt`): they count in `outcomes`, not in misses."""
    cut_short = cut_short or []
    answered = answered_records(records)
    by_outcome = {
        outcome: sum(r.outcome == outcome for r in records)
        for outcome in ("ok", "overwritten", "error")
    }
    summary = {"n_requests": len(records), "n_errors": by_outcome["error"], "outcomes": by_outcome}
    # Every emitted frame, served or not: the feeder's lateness does not depend on the model.
    feeder_late = [r.feeder_late_s for r in records if r.feeder_late_s is not None]
    if feeder_late:
        summary["feeder_late_ms"] = percentiles_ms(feeder_late)
    misses = deadline_misses(scored_records(records, cut_short))
    if misses is not None:
        if cut_short:
            misses["cut_short_by_interrupt"] = len(cut_short)
        summary["deadline_misses"] = misses
    if not answered:
        return summary

    # Report explicit completion hooks without substituting model-reported stage sums.
    # Legacy records remain unknown; keep their application deadline accounting.
    engine_intervals = [
        r.inference_latency_s for r in answered if r.inference_latency_s is not None
    ]
    if engine_intervals:
        summary["inference_latency_ms"] = percentiles_ms(engine_intervals)
        summary["n_inference_intervals"] = len(engine_intervals)

    first_send = min(r.t_send for r in answered)
    last_answer = max(r.t_done for r in answered)
    summary |= {
        "latency_ms": percentiles_ms([r.latency_s for r in answered]),
        "waiting_ms": mean_max_ms([r.waiting_s * 1000 for r in answered]),
        # Requests finished per second while the run was going.
        # Meaningful in throughput mode; in latency mode it is set by the input period.
        "throughput_rps": round(len(answered) / (last_answer - first_send), 4),
        "energy_per_request_j": {
            rail: round(
                float(np.mean([device.energy_j(rail, r.t_send, r.t_done) for r in answered])),
                2,
            )
            for rail in ("gpu", "board")
        },
    }

    if "gpu" in device.clocks_mhz:  # over the whole cell, idle time included
        clocks = device.clocks_mhz["gpu"][~np.isnan(device.clocks_mhz["gpu"])]
        summary["gpu_mhz"] = {"mean": round(float(clocks.mean()), 0), "min": float(clocks.min())}

    # Only streaming engines have a first token separate from the last.
    first_token_s = [r.t_first_token - r.t_origin for r in answered if r.t_first_token is not None]
    if first_token_s:
        summary["time_to_first_token_ms"] = percentiles_ms(first_token_s)

    prefill = [r.engine_prompt_ms for r in answered if r.engine_prompt_ms is not None]
    if prefill:
        summary["prefill_ms"] = mean_max_ms(prefill)

    # How much of the latency the engine itself accounts for, and where the rest goes.
    with_engine_timing = [r for r in answered if r.engine_total_ms is not None]
    if with_engine_timing:
        summary["engine_ms"] = percentiles([r.engine_total_ms for r in with_engine_timing])
    per_frame = [stages_ms(r) for r in answered]
    summary["stages_ms"] = {
        name: percentiles([row[name] for row in per_frame if name in row])
        for name in keys_in_order(per_frame)
    }
    summary["tail_ms"] = tail_by_stage(answered)
    if device.clocks_mhz:
        summary["clock_mhz"] = clock_summary(answered, device)
    return summary


def workload_energy(manifest: dict, records: list[RequestRecord], device: DeviceTrace) -> dict:
    """Whole measured workload energy, including idle gaps and unsuccessful requests."""
    answered = sum(r.outcome == "ok" for r in records)
    result = {
        "inputs_emitted": len(records),
        "answers": answered,
        "unanswered_emitted": len(records) - answered,
        "scope": "scheduled release to measurement return; setup and warmup excluded",
        "method": "time-weighted trapezoid; interpolated boundaries; no missing samples discarded",
        "rails": {
            rail: {"energy_j": None, "mean_w": None, "energy_per_answer_j": None}
            for rail in ("gpu", "board")
        },
    }
    end = manifest.get("measurement_end_monotonic")
    if not records or end is None:
        result["unavailable"] = "missing release or measurement-end event"
        return result
    start = min(r.t_origin for r in records)
    result.update(start=start, end=end, duration_s=end - start)
    if end <= start:
        result["unavailable"] = "invalid measurement window"
        return result
    first = int(np.searchsorted(device.t, start, side="right")) - 1
    last = int(np.searchsorted(device.t, end, side="left"))
    for rail in ("gpu", "board"):
        values = {"energy_j": None, "mean_w": None, "energy_per_answer_j": None}
        result["rails"][rail] = values
        if first < 0 or last >= len(device.t):
            values["unavailable"] = "power samples do not bracket the measurement window"
            continue
        times = device.t[first : last + 1]
        watts = device.power_w[rail][first : last + 1]
        if len(times) < 2 or not np.isfinite(watts).all() or np.any(np.diff(times) <= 0):
            values["unavailable"] = "missing, duplicate or invalid power samples"
            continue
        interior = (times > start) & (times < end)
        edges = np.array([start, end])
        edge_watts = np.interp(edges, times, watts)
        t = np.concatenate(([start], times[interior], [end]))
        w = np.concatenate(([edge_watts[0]], watts[interior], [edge_watts[1]]))
        energy = float(np.trapezoid(w, t))
        values.update(
            energy_j=round(energy, 6),
            mean_w=round(energy / (end - start), 6),
            energy_per_answer_j=round(energy / answered, 6) if answered else None,
            maximum_sample_gap_s=float(np.max(np.diff(times))),
        )
    return result


def cell_metrics(
    manifest: dict, records: list[RequestRecord], device: DeviceTrace, cut: list[int]
) -> dict:
    """Report startup separately and score refills against individual queue cutoffs."""
    measured = [r for r in records if r.control_tick != 0]
    summary = summarize(measured, device, cut)
    summary["workload_energy"] = workload_energy(manifest, records, device)
    summary["timing"] = manifest.get("timing", "arrival")
    if "process_monitor" in manifest:
        samples = manifest["process_monitor"]["samples"]
        summary["process_monitor"] = {
            "samples": len(samples),
            "errors": sum("error" in s for s in samples),
            "sends_without_sample": sum(
                r.t_send is not None and r.t_process_sample is None for r in measured
            ),
        }
    if "complete" in manifest:
        summary["complete"] = manifest["complete"]
    reason = stop_reason(manifest)
    if reason is not None:
        summary["stop_reason"] = reason
    if "control" in manifest:
        ticks = manifest["control_ticks"]
        empty = sum(t["request"] is None for t in ticks)
        ages = [t["dispatch"] - t["source_time"] for t in ticks if t["request"] is not None]
        summary["control"] = {
            "ticks": len(ticks),
            "ticks_requested": manifest["ticks_requested"],
            "empty_ticks": empty,
            "stall_ms": 1000 * empty / manifest["control"]["hz"],
            "observation_age_ms": percentiles_ms(ages) if ages else None,
            "dispatch_late_ms": percentiles_ms([t["dispatch"] - t["scheduled"] for t in ticks])
            if ticks
            else None,
            "startup_ms": ms(records[0].latency_s) if records else None,
        }
    else:
        cadence = manifest.get("period_s", manifest.get("cadence_s"))
        scored = scored_records(records, cut)
        if cadence is not None and scored:
            summary["miss_rate_at_cadence"] = round(miss_rate_at(scored, cadence), 4)
    return summary


def load_cell(run_dir: Path) -> tuple[dict, list[RequestRecord], DeviceTrace]:
    """The manifest (or older run.json), records and device samples of a directory."""
    if (run_dir / "manifest.json").exists():
        manifest = json.loads((run_dir / "manifest.json").read_text())
        manifest.setdefault("period_s", manifest.get("cadence_s"))
    else:
        manifest = json.loads((run_dir / "run.json").read_text())
        manifest.setdefault("cell_id", run_dir.name)
    records = read_records(run_dir / "records.jsonl")
    device = DeviceTrace(read_device_samples(run_dir))
    return manifest, records, device


def neighbour_requests_of(run_dir: Path) -> dict[int, list[dict]]:
    """A cell directory's background-N.jsonl as requests.csv rows, by tenant number N."""
    by_tenant: dict[int, list[dict]] = {}
    for row in background_rows(run_dir.name, run_dir):
        by_tenant.setdefault(row["tenant"], []).append(row)
    return by_tenant


@dataclass
class CellData:
    """One cell as the analyses read it. Built from a raw directory or from a results folder,
    so the same cell gives the same numbers either way."""

    name: str
    manifest: dict
    records: list[RequestRecord]  # every record as recorded, control startup included
    device: DeviceTrace
    gpu_util: list[tuple[float, float]]
    neighbours: dict[int, list[tuple[float, float]]]  # busy_intervals of background tenants

    @classmethod
    def from_dir(cls, run_dir: Path) -> "CellData":
        manifest, records, device = load_cell(run_dir)
        return cls(
            name=run_dir.name,
            manifest=manifest,
            records=records,
            device=device,
            gpu_util=read_gpu_utilization_csv(run_dir / "gpu_util.csv"),
            neighbours=busy_intervals(neighbour_requests_of(run_dir)),
        )

    @classmethod
    def from_results(cls, loaded: results.Results, name: str) -> "CellData":
        return cls(
            name=name,
            manifest=loaded.manifest(name),
            records=loaded.records(name),
            device=DeviceTrace(loaded.power(name)),
            gpu_util=loaded.gpu_util(name),
            neighbours=busy_intervals(loaded.neighbour_requests(name)),
        )

    @cached_property
    def measured(self) -> list[RequestRecord]:
        """Every record but the control bootstrap (tick 0): what the cell is scored on."""
        return [r for r in self.records if r.control_tick != 0]

    @cached_property
    def cut_short(self) -> list[int]:
        """req_ids an interrupt cut short; empty for a cell that ran to the end."""
        return cut_short_by_interrupt(self.manifest, self.records)

    @cached_property
    def scored(self) -> list[RequestRecord]:
        """The measured frames that count for deadlines (not the frames cut short)."""
        return scored_records(self.measured, self.cut_short)


def analyze_cell(cell: CellData) -> dict:
    """The summary of one cell. `harness.report` and `harness.compare` both print this."""
    manifest = cell.manifest
    summary = {"run": cell.name, "cell_id": manifest.get("cell_id")}
    if manifest.get("skipped"):
        summary["skipped"] = manifest["skipped"]  # nothing was measured
    interrupted = interruption(manifest, cell.records)
    if interrupted is not None:
        summary["interrupted"] = interrupted
    summary |= cell_metrics(manifest, cell.records, cell.device, cell.cut_short)
    summary["gpu_load_between_requests"] = load_between_requests(
        manifest, cell.measured, cell.gpu_util
    )
    return summary
