"""The engine/client split (#29): selection, refusal before launch, and each client's timing."""

import asyncio
import json
import sys
import time

import httpx
import pytest

from harness import config as config_module
from harness import controller, serving
from harness.engines import openai_chat
from harness.engines.dummy import DummyClient, DummyEngine, SleepDistribution
from harness.engines.openai_chat import OpenAIChatClient
from harness.records import RequestRecord
from harness.serving import IncompatibleSelection, select
from harness.tests.test_preflight import (  # noqa: F401 - fixtures
    events,
    manifest_of,
    no_nvidia_smi,
    short_pause,
    write_config,
)


def load(tmp_path, serving_table: str = ""):
    path = write_config(tmp_path)
    path.write_text(path.read_text() + serving_table)
    return config_module.load(path)


def test_no_serving_table_keeps_the_old_default(tmp_path):
    selection = select(load(tmp_path))
    assert (selection.engine, selection.client) == ("llama", "openai-chat")
    assert selection.protocol == "openai-chat-sse"


def test_the_table_picks_the_engine_and_its_client(tmp_path):
    selection = select(load(tmp_path, '[serving]\nengine = "dummy"\n'))
    assert (selection.engine, selection.client) == ("dummy", "dummy")
    named = select(load(tmp_path, '[serving]\nengine = "llama"\nclient = "openai-chat"\n'))
    assert named.client == "openai-chat"


def test_the_engine_flag_replaces_the_tables_selection(tmp_path):
    config = load(tmp_path, '[serving]\nengine = "llama"\nclient = "openai-chat"\n')
    selection = select(config, engine_override="dummy")  # gate 1 on any config
    assert (selection.engine, selection.client) == ("dummy", "dummy")


@pytest.mark.parametrize(
    "table, message",
    [
        ('engine = "llama"\nclient = "dummy"\n', "speaks 'in-process-sleep', but engine 'llama'"),
        ('engine = "dummy"\nclient = "openai-chat"\n', "clients for it: \\['dummy'\\]"),
        ('engine = "vllm"\n', "unknown engine 'vllm'"),
        ('client = "grpc"\n', "unknown client 'grpc'"),
    ],
)
def test_an_incompatible_or_unknown_pair_is_refused(tmp_path, table, message):
    with pytest.raises(IncompatibleSelection, match=message):
        select(load(tmp_path, "[serving]\n" + table))


def test_an_unknown_serving_key_is_a_config_error(tmp_path):
    with pytest.raises(ValueError, match="takes engine and client, not \\['model'\\]"):
        load(tmp_path, '[serving]\nmodel = "x"\n')


def test_the_controller_refuses_a_pair_before_any_check_or_server(tmp_path, monkeypatch):
    path = write_config(tmp_path)
    path.write_text(path.read_text() + '[serving]\nengine = "llama"\nclient = "dummy"\n')

    def must_not_run(*args, **kwargs):
        raise AssertionError("nothing may start for a pair that cannot talk")

    for name in ("check_cells", "run_cell", "make_engine", "file_sha256"):
        monkeypatch.setattr(controller, name, must_not_run)
    monkeypatch.setattr(sys, "argv", ["controller", str(path), "--check"])
    with pytest.raises(SystemExit) as stopped:
        controller.main()
    assert str(stopped.value.code).startswith("serving: ")  # a message: exit status 1
    assert not (tmp_path / "runs").exists()


@pytest.mark.usefixtures("no_nvidia_smi", "events")
def test_a_dummy_cell_records_the_selection_and_keeps_the_record_format(tmp_path, monkeypatch):
    sessions = []

    class CountingClient(DummyClient):  # one session for warm-up and measured frames
        def session(self, endpoint):
            sessions.append(endpoint)
            return super().session(endpoint)

    monkeypatch.setattr(controller, "make_client", lambda selection, config: CountingClient())
    config = config_module.load(write_config(tmp_path))
    controller.run_cell(config, config.cell("c"), select(config, "dummy"), None, None)

    assert len(sessions) == 1 and isinstance(sessions[0], DummyEngine)
    manifest = manifest_of(tmp_path, "c")
    assert manifest["engine_kind"] == "dummy"
    assert manifest["serving"] == {
        "engine": "dummy",
        "client": "dummy",
        "protocol": "in-process-sleep",
    }
    assert manifest["client"]["name"] == "dummy"
    assert manifest["engine"]["name"] == "dummy" and manifest["engine"]["version"] == "sleep"
    (cell_dir,) = (tmp_path / "runs").glob("c-*")
    records = [json.loads(line) for line in (cell_dir / "records.jsonl").open()]
    assert records and {r["outcome"] for r in records} <= {"ok", "overwritten"}
    served = [r for r in records if r["outcome"] == "ok"]
    # The same fields as before the split: no client or protocol field per record.
    fields = list(RequestRecord.__dataclass_fields__)
    assert all(list(r) == fields for r in served)
    assert {r["engine"] for r in records} == {"dummy@sleep"}


def test_the_dummy_client_times_the_answer_and_keeps_the_engines_sleep():
    engine = DummyEngine(SleepDistribution("constant", 0.02, 0.02, 0), label="drop")

    async def one():
        async with DummyClient().session(engine.endpoint) as send:
            t0 = time.monotonic()
            return t0, await send(DummyClient().prepare(b"", "p", 1))

    t0, reply = asyncio.run(one())
    assert reply.text == "drop" and engine.sleeps == [0.02]
    assert reply.engine_prompt_ms == pytest.approx(20.0)  # engine-reported
    assert reply.t_last_token - t0 >= 0.02  # client-observed, on return


@pytest.mark.usefixtures("no_nvidia_smi", "events")
@pytest.mark.parametrize("enabled", [[], ["device"], ["processes"], ["gpu_util"], ["tegrastats"]])
def test_observer_controls_leave_request_and_deadline_records_intact(
    tmp_path, monkeypatch, enabled
):
    path = write_config(tmp_path)
    path.write_text(
        path.read_text().replace("[harness]", f"[harness]\nmonitors = {json.dumps(enabled)}")
    )
    loaded = config_module.load(path)
    entered = []

    def observer(name):
        class Observer:
            sensors = {}
            read_failures = {}

            def __init__(self, *args):
                pass

            def __enter__(self):
                entered.append(name)
                return self

            def __exit__(self, *args):
                pass

            def attach(self, records, manifest):
                pass

            def write_csv(self, path):
                path.write_text("t,gpu_w,board_w,gpu_mhz,memory_mhz\n")

        return Observer

    for name, cls in [
        ("device", "DeviceSampler"),
        ("processes", "ProcessSampler"),
        ("gpu_util", "GpuUtilization"),
        ("tegrastats", "Tegrastats"),
    ]:
        monkeypatch.setattr(controller, cls, observer(name))
    result = controller.run_cell(loaded, loaded.cell("c"), select(loaded, "dummy"), None, None)
    manifest = json.loads((result / "manifest.json").read_text())
    records = [json.loads(line) for line in (result / "records.jsonl").read_text().splitlines()]
    assert entered == enabled
    assert manifest["monitors"] == enabled and manifest["complete"]
    assert len(records) == 3 and all(r["t_scheduled"] is not None for r in records)
    assert all(r["deadline"] == r["t_scheduled"] + 0.1 for r in records)


SSE = (
    'data: {"choices": [{"delta": {"content": "Keep"}}]}\n\n'
    'data: {"choices": [], "usage": {"prompt_tokens": 260, "completion_tokens": 1}, '
    '"timings": {"prompt_ms": 812.5, "predicted_ms": 0.4}}\n\n'
    "data: [DONE]\n\n"
)


def test_the_chat_client_reuses_one_session_and_keeps_engine_timings_apart(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)["max_tokens"]))
        return httpx.Response(200, text=SSE, headers={"Content-Type": "text/event-stream"})

    clients = []
    real_async_client = httpx.AsyncClient

    def async_client(**kwargs):
        clients.append(kwargs)
        return real_async_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(openai_chat.httpx, "AsyncClient", async_client)
    client = OpenAIChatClient(request_timeout_s=7.0)
    body = client.prepare(b"png", "label?", 1)

    async def two():
        async with client.session("http://127.0.0.1:9") as send:
            return [await send(body), await send(body)]

    replies = asyncio.run(two())
    assert clients == [{"timeout": 7.0}]  # one transport session for both requests
    assert seen == [("http://127.0.0.1:9/v1/chat/completions", 1)] * 2
    reply = replies[0]
    assert reply.text == "Keep" and reply.n_prompt_tokens == 260 and reply.n_output_tokens == 1
    assert (reply.engine_prompt_ms, reply.engine_decode_ms) == (812.5, 0.4)
    assert reply.t_first_token == reply.t_last_token  # one token, timed on arrival


def test_engines_and_clients_describe_their_settings(tmp_path):
    config = load(tmp_path)
    assert serving.make_client(select(config), config).describe()["protocol"] == "openai-chat-sse"
    dummy = serving.make_engine(select(config, "dummy"), config, tmp_path)
    assert dummy.describe() == {
        "name": "dummy",
        "version": "sleep",
        "protocol": "in-process-sleep",
        "label": "keep",
    }
