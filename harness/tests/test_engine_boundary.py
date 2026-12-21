"""Engine completion must survive worker queueing and delayed event-loop delivery."""

import asyncio
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from harness.engines.lerobot import LeRobotClient
from harness.engines.openai_chat import engine_events
from harness.engines.openai_chat import send as send_chat
from harness.records import RequestRecord


class Endpoint:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()

    def act(self, observation, task):
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("test worker was not released")
        result = SimpleNamespace(n_actions=50, stages_ms={"inference": 0.0})
        self.returned.set()
        return result


def test_worker_ready_precedes_delayed_event_loop_delivery():
    endpoint = Endpoint()

    async def one():
        async with LeRobotClient().session(endpoint) as send:
            pending = asyncio.create_task(send(({}, "task")))
            assert await asyncio.to_thread(endpoint.entered.wait, 5)
            endpoint.release.set()
            # This deliberately holds the event loop. Sleep releases the GIL,
            # letting the worker finish while its reply cannot be delivered.
            time.sleep(0.05)
            assert endpoint.returned.is_set()
            return await pending

    reply = asyncio.run(one())
    assert reply.t_engine_submit <= reply.t_engine_start <= reply.t_engine_ready
    assert reply.t_engine_ready < reply.t_last_token
    assert reply.t_last_token - reply.t_engine_ready >= 0.02


def test_engine_submission_includes_single_worker_queueing():
    endpoint = Endpoint()

    async def two():
        async with LeRobotClient().session(endpoint) as send:
            first = asyncio.create_task(send(({}, "first")))
            assert await asyncio.to_thread(endpoint.entered.wait, 5)
            second = asyncio.create_task(send(({}, "second")))
            await asyncio.sleep(0)  # let the second request enter the worker queue
            released = time.monotonic()
            endpoint.release.set()
            return await first, await second, released

    first, second, released = asyncio.run(two())
    assert second.t_engine_submit <= released <= second.t_engine_start
    assert first.t_engine_ready <= second.t_engine_start <= second.t_engine_ready


def record(**extra):
    return RequestRecord(
        req_id=0,
        t_arrival=1,
        t_send=1,
        t_first_token=None,
        t_last_token=5,
        deadline=4,
        n_prompt_tokens=None,
        n_output_tokens=None,
        output_text="",
        engine_prompt_ms=None,
        engine_decode_ms=None,
        engine="test",
        model="m",
        quant="q",
        power_mode="current",
        timing="scheduled",
        t_scheduled=0,
        t_usable=6,
        **extra,
    )


def test_engine_interval_does_not_rewrite_the_application_deadline():
    measured = record(t_engine_submit=1, t_engine_start=2, t_engine_ready=3)
    assert measured.inference_latency_s == 2
    assert measured.latency_s == 6
    assert measured.missed is True
    assert record().inference_latency_s is None  # no inferred HTTP interval
    assert (
        record(
            error="invalid output", t_engine_submit=1, t_engine_start=2, t_engine_ready=3
        ).inference_latency_s
        is None
    )


@pytest.mark.parametrize("times", [(1, None, 3), (1, 2, float("nan")), (3, 2, 1)])
def test_partial_or_unordered_engine_events_are_rejected(times):
    with pytest.raises(ValueError, match="engine timestamps"):
        record(
            **dict(zip(("t_engine_submit", "t_engine_start", "t_engine_ready"), times, strict=True))
        )


def test_server_hook_requires_an_explicit_clock_and_boundary():
    boundary = dict(
        version="decoded-rgb-v1",
        clock="CLOCK_MONOTONIC",
        submit_ns=2_000_000_000,
        start_ns=2_000_000_000,
        ready_ns=3_000_000_000,
    )
    assert engine_events(boundary, 1, 4) == dict(
        t_engine_submit=2,
        t_engine_start=2,
        t_engine_ready=3,
    )
    assert engine_events(None, 1, 4) == {}
    for changes in [
        dict(clock="CLOCK_REALTIME"),
        dict(version="unknown"),
        dict(ready_ns=5_000_000_000),
        dict(submit_ns=500_000_000),
        dict(start_ns=1_000_000_000),
        dict(ready_ns=3e9),
        dict(submit_ns=True),
    ]:
        with pytest.raises(ValueError, match="engine boundary"):
            engine_events(boundary | changes, 1, 4)


def test_stream_transports_the_engine_boundary_without_replacing_client_receipt():
    import json

    observed = {}

    def handler(request):
        observed["submit"] = time.monotonic_ns()
        observed["ready"] = time.monotonic_ns()
        boundary = dict(
            version="decoded-rgb-v1",
            clock="CLOCK_MONOTONIC",
            submit_ns=observed["submit"],
            start_ns=observed["submit"],
            ready_ns=observed["ready"],
        )
        chunks = [
            dict(choices=[dict(delta=dict(content="keep"))]),
            dict(choices=[], engine_boundary=boundary),
        ]
        stream = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
        return httpx.Response(200, text=stream + "data: [DONE]\n\n")

    async def one():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await send_chat(client, "http://localhost:1", b"{}")

    reply = asyncio.run(one())
    assert reply.text == "keep"
    assert reply.t_engine_submit == observed["submit"] / 1e9
    assert reply.t_engine_ready == observed["ready"] / 1e9
    assert reply.t_last_token >= reply.t_engine_ready
