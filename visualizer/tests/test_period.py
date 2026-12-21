"""visualizer.period: misses from raw timestamps, and the cross-check against the harness."""

from harness.records import RequestRecord
from visualizer.period import misses_at, verify


def record(i, arrival, send, done, period=1.0, outcome="ok"):
    return RequestRecord(
        req_id=i, t_arrival=arrival, t_send=send, t_first_token=done, t_last_token=done,
        deadline=arrival + period, n_prompt_tokens=1, n_output_tokens=1, output_text="keep",
        engine_prompt_ms=None, engine_decode_ms=None, engine="e", model="m", quant="q",
        power_mode="p", outcome=outcome,
    )  # fmt: skip


def test_late_and_unanswered_frames_are_misses_and_the_history_agrees():
    records = [
        record(0, 0.0, 0.0, 0.8),  # on time
        record(1, 1.0, 1.0, 2.4),  # late: 0.4 s after its deadline
        record(2, 2.0, None, None, outcome="overwritten"),  # never sent: unanswered
        record(3, 3.0, 3.1, 3.9),  # waited 0.1 s, on time
    ]
    m = misses_at(records, 1.0)
    assert (m["scheduled"], m["on_time"], m["late"], m["unanswered"]) == (4, 2, 1, 1)
    assert misses_at(records, 1.5)["late"] == 0  # a fixed D from the same records
    history = [
        {"req_id": 0, "wait_ms": 0.0, "service_ms": 800.0, "lateness_ms": -200.0},
        {"req_id": 1, "wait_ms": 0.0, "service_ms": 1400.0, "lateness_ms": 400.0},
        {"req_id": 2, "wait_ms": None, "service_ms": None, "lateness_ms": None},
        {"req_id": 3, "wait_ms": 100.0, "service_ms": 800.0, "lateness_ms": -100.0},
    ]
    v = verify(records, history, m)
    assert v["agree"] and v["misses_ours"] == v["misses_harness"] == 2
    history[1]["lateness_ms"] = -1.0  # a history that hides the overrun must be caught
    assert not verify(records, history, m)["agree"]
