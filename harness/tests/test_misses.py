"""The cause of each missed frame (issue #5): the rule, the per-miss table, and the counts."""

import asyncio
import csv
import time

import pytest

from harness.device import DeviceSample
from harness.feeder import run_mailbox
from harness.mailbox import Frame
from harness.records import RequestRecord
from harness.report import (
    CAUSES,
    MISS_COLUMNS,
    DeviceTrace,
    deadline_misses,
    miss_cause,
    miss_rows,
    write_misses_csv,
)

STATIC = {"engine": "test", "model": "m", "quant": "q", "power_mode": "p"}
T = 1.0  # frame period and budget of the synthetic cells, in seconds


# The rule alone, on numbers a reader can check by hand. Budget 1 s, median service 0.4 s.
@pytest.mark.parametrize(
    ("outcome", "wait_s", "service_s", "cause"),
    [
        ("overwritten", None, None, "overwritten"),
        ("ok", 0.0, 1.5, "slow_service"),  # misses with no wait at all
        ("ok", 0.5, 1.2, "slow_service"),  # 0.5 + 0.4 fits: the wait alone was harmless
        ("ok", 0.8, 0.4, "queued"),  # 0.8 + 0.4 misses; 0.4 alone fits
        ("ok", 0.7, 0.35, "queued"),  # faster than median, still sunk by the wait
        ("ok", 0.5, 0.6, "unknown"),  # 0.5 + 0.4 fits and 0.6 fits: it took both
        ("ok", 0.8, 1.3, "unknown"),  # either alone would have missed
        ("error", 0.0, None, "unknown"),  # no answer, so no service time
    ],
)
def test_miss_cause(outcome, wait_s, service_s, cause):
    assert miss_cause(outcome, wait_s, service_s, budget_s=1.0, median_service_s=0.4) == cause


def test_a_median_service_over_the_budget_blames_the_service_not_the_wait():
    # Every normal frame is too slow for D, so a frame that did not wait is slow_service.
    assert miss_cause("ok", 0.0, 1.2, budget_s=1.0, median_service_s=1.1) == "slow_service"


def record(req_id, t_send, service_s, outcome="ok", co_tenants=()):
    """Frame req_id arrives at req_id * T; None for t_send means overwritten."""
    t_arrival = req_id * T
    if outcome == "overwritten":
        return RequestRecord.overwritten(req_id, t_arrival, t_arrival + T, None, **STATIC)
    t_last = None if outcome == "error" else t_send + service_s
    return RequestRecord(
        req_id=req_id,
        t_arrival=t_arrival,
        t_send=t_send,
        t_first_token=t_last,
        t_last_token=t_last,
        deadline=t_arrival + T,
        n_prompt_tokens=1,
        n_output_tokens=1,
        output_text="keep",
        engine_prompt_ms=None if t_last is None else service_s * 1000 - 10,
        engine_decode_ms=None if t_last is None else 0.0,
        co_tenants=list(co_tenants),
        error="ConnectError" if outcome == "error" else None,
        **STATIC,
    )


NEIGHBOUR = {"pid": 42, "name": "train.py", "used_mib": "900"}

# A synthetic cell with one miss of each cause. Median service is 0.4 s.
CELL = [
    record(0, 0.0, 0.4),
    record(1, 1.0, 2.3, co_tenants=[NEIGHBOUR]),  # slow_service: busy until 3.3
    record(2, None, None, "overwritten"),  # replaced by frame 3 at 3.0
    record(3, 3.3, 0.4),  # waited 0.3 behind frame 1, answered 3.7: on time
    record(4, 4.0, 0.4),
    record(5, 5.0, 1.75),  # slow_service, busy until 6.75
    record(6, 6.75, 0.4),  # queued: waited 0.75, answered 7.15
    record(7, 7.15, 0.9),  # unknown: waited 0.15 and took 0.9, answered 8.05; neither alone misses
    record(8, 8.05, 0.4),
    record(9, 9.0, 0.4),
    record(10, 10.0, None, "error"),  # unknown: no answer
]


def device_trace() -> DeviceTrace:
    """GPU at 315 MHz before t = 5, 1386 MHz from then on; one sample every 10 ms."""
    return DeviceTrace(
        [
            DeviceSample(t=i / 100, gpu_w=10, board_w=30, gpu_mhz=315 if i < 500 else 1386)
            for i in range(1200)
        ]
    )


GPU_UTIL = [(i / 10, 90.0 if 10 <= i < 30 else 20.0) for i in range(120)]  # busy from 1 s to 3 s


def rows_by_id():
    return {row["req_id"]: row for row in miss_rows(CELL, device_trace(), GPU_UTIL)}


def test_every_missed_frame_gets_exactly_one_row_and_the_counts_add_up():
    misses = deadline_misses(CELL)
    rows = miss_rows(CELL, device_trace(), GPU_UTIL)
    missed_ids = [r.req_id for r in CELL if r.missed]

    assert [row["req_id"] for row in rows] == missed_ids
    assert len(rows) == misses["missed"]
    assert sum(misses["by_cause"].values()) == misses["missed"]
    assert list(misses["by_cause"]) == list(CAUSES)
    for cause in CAUSES:
        assert misses["by_cause"][cause] == sum(row["cause"] == cause for row in rows)


def test_each_synthetic_miss_gets_its_cause():
    causes = {req_id: row["cause"] for req_id, row in rows_by_id().items()}
    assert causes == {
        1: "slow_service",
        2: "overwritten",
        5: "slow_service",
        6: "queued",
        7: "unknown",
        10: "unknown",
    }


def test_rows_carry_the_evidence():
    rows = rows_by_id()

    slow = rows[1]
    assert slow["wait_ms"] == 0.0
    assert slow["service_ms"] == 2300.0
    assert slow["late_by_ms"] == 1300.0
    assert slow["median_service_ms"] == 400.0
    assert slow["most_extra_stage"] == "prompt"
    assert slow["most_extra_ms"] == pytest.approx(1900.0)
    assert slow["gpu_at_send_mhz"] == 315
    assert slow["gpu_load_max_pct"] == 90.0
    assert slow["n_co_tenants"] == 1
    assert slow["co_tenants"] == "42:train.py"

    assert rows[2]["in_service_req_id"] == 1  # overwritten while frame 1 ran
    assert rows[2]["service_ms"] is None

    queued = rows[6]
    assert queued["wait_ms"] == 750.0
    assert queued["most_extra_stage"] == "wait"
    assert queued["in_service_req_id"] == 5
    assert queued["gpu_at_send_mhz"] == 1386
    assert queued["gpu_during_mhz"] == 1386

    failed = rows[10]
    assert failed["error"] == "ConnectError"
    assert failed["late_by_ms"] is None
    assert failed["gpu_at_send_mhz"] == 1386
    assert "gpu_load_max_pct" not in failed


def test_misses_csv_has_one_line_per_miss(tmp_path):
    rows = miss_rows(CELL, device_trace(), GPU_UTIL)
    path = tmp_path / "out" / "misses.csv"
    write_misses_csv(rows, path)
    with path.open() as f:
        read_back = list(csv.DictReader(f))
    assert list(read_back[0]) == MISS_COLUMNS
    assert [int(row["req_id"]) for row in read_back] == [row["req_id"] for row in rows]
    assert read_back[1]["service_ms"] == ""  # the overwritten frame has none


def test_a_cell_with_no_misses_has_zero_of_every_cause():
    on_time = [record(i, float(i), 0.4) for i in range(3)]
    assert deadline_misses(on_time)["by_cause"] == dict.fromkeys(CAUSES, 0)
    assert miss_rows(on_time, device_trace(), []) == []


def test_a_mailbox_run_with_a_scripted_engine_gives_each_cause():
    """The feeder's own records, not hand-made ones, through a depth-1 mailbox.

    Period 0.2 s. Frame 1 takes 0.58 s, so frame 2 is overwritten by frame 3,
    which waits ~0.18 s and then misses with a 0.06 s service (queued). Frame 1
    itself is slow_service. Every other frame is served in 0.06 s, on time.
    Margins are 40 ms or more, far above asyncio's timer jitter.
    """
    period = 0.2
    service_by_frame = {1: 0.58}

    async def scripted(frame: Frame) -> RequestRecord:
        t_send = time.monotonic()
        await asyncio.sleep(service_by_frame.get(frame.frame_id, 0.06))
        t_end = time.monotonic()
        return RequestRecord(
            req_id=frame.frame_id,
            t_arrival=frame.t_obs,
            t_send=t_send,
            t_first_token=t_end,
            t_last_token=t_end,
            deadline=frame.deadline,
            n_prompt_tokens=None,
            n_output_tokens=None,
            output_text="keep",
            engine_prompt_ms=None,
            engine_decode_ms=None,
            tile_id=frame.tile_id,
            t_scheduled=frame.t_scheduled,
            **STATIC,
        )

    run = asyncio.run(
        run_mailbox(scripted, period, 8, ["a"], overwritten_fields=STATIC, start_delay_s=0.0)
    )
    trace = DeviceTrace([DeviceSample(t=time.monotonic(), gpu_w=0, board_w=0)])
    rows = {row["req_id"]: row["cause"] for row in miss_rows(run.records, trace, [])}

    assert rows == {1: "slow_service", 2: "overwritten", 3: "queued"}
    assert deadline_misses(run.records)["by_cause"] == {
        "overwritten": 1,
        "queued": 1,
        "slow_service": 1,
        "unknown": 0,
    }
