import dataclasses
import json
import os
import stat
from pathlib import Path

import pytest

from harness.engines.llama_server import (
    Container,
    LlamaServer,
    LlamaServerConfig,
    container_pid,
)
from harness.engines.openai_chat import encode_request, parse_stream_line
from harness.synthetic import synthetic_png


def test_parse_stream_line_skips_blank_lines_and_end_marker():
    assert parse_stream_line("") is None
    assert parse_stream_line("data: [DONE]") is None
    chunk = parse_stream_line('data: {"choices": [{"delta": {"content": "Field"}}]}')
    assert chunk["choices"][0]["delta"]["content"] == "Field"


def test_request_forces_fixed_output_and_no_prompt_cache():
    body = json.loads(encode_request(synthetic_png(0, size=8), "label?", n_output_tokens=4))
    assert body["max_tokens"] == 4
    assert body["ignore_eos"] is True
    assert body["temperature"] == 0
    assert body["cache_prompt"] is False
    image_part, text_part = body["messages"][0]["content"]
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
    assert text_part["text"] == "label?"


def test_synthetic_images_are_reproducible_and_distinct():
    assert synthetic_png(1, size=16) == synthetic_png(1, size=16)
    assert synthetic_png(1, size=16) != synthetic_png(2, size=16)


def executable(path: Path, script: str) -> Path:
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    """A `docker` on PATH: `run` stays up like the client, `inspect` prints PID 4242."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(
        bin_dir / "docker",
        f'case "$1" in\n'
        f"  run) echo $$ > {bin_dir}/client.pid; exec sleep 30 ;;\n"
        f"  inspect) echo 4242 ;;\n"
        f"  stop) kill $(cat {bin_dir}/client.pid) ;;\n"
        f"esac\n",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


def server(tmp_path, monkeypatch, container: Container | None) -> LlamaServer:
    """A LlamaServer whose binary only sleeps and whose health check passes at once."""
    monkeypatch.setattr(LlamaServer, "_wait_until_healthy", lambda self: None)
    config = LlamaServerConfig(
        model=tmp_path / "model.gguf",
        mmproj=tmp_path / "mmproj.gguf",
        server_bin=executable(tmp_path / "llama-server", "exec sleep 30\n"),
        container=container,
    )
    return LlamaServer(config, logfile=tmp_path / "llama-server.log")


def test_container_cell_excludes_the_servers_host_pid(tmp_path, monkeypatch, fake_docker):
    container = Container("img", "lbi-a-tenant0", Path("/usr/local/cuda"))
    engine = server(tmp_path, monkeypatch, container)
    with engine:
        client = engine.process.pid
        assert engine.container_pid == 4242
        assert engine.pids() == {client, 4242}


def test_host_cell_still_excludes_its_server(tmp_path, monkeypatch):
    engine = server(tmp_path, monkeypatch, container=None)
    with engine:
        assert engine.container_pid is None
        assert engine.pids() == {engine.process.pid}


def test_container_pid_is_none_when_docker_cannot_say(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    executable(bin_dir / "docker", "echo 'Error: No such object' >&2; exit 1\n")
    assert container_pid("gone") is None
    executable(bin_dir / "docker", "echo 0\n")  # a stopped container
    assert container_pid("stopped") is None


def test_the_engine_says_where_it_serves_and_how_it_was_started(tmp_path, monkeypatch, fake_docker):
    container = Container("img", "lbi-a-tenant0", Path("/usr/local/cuda"))
    engine = server(tmp_path, monkeypatch, container)
    assert engine.endpoint == "http://127.0.0.1:8081"
    settings = engine.describe()
    assert settings["protocol"] == "openai-chat-sse"
    assert settings["container"] == {"image": "img", "name": "lbi-a-tenant0"}
    assert settings["command"][-3:] == ["--parallel", "1", "--no-cont-batching"]
    mps = {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50"}
    engine.config = dataclasses.replace(engine.config, env=mps)
    assert engine.describe()["env"] == mps


def test_llama_server_closes_log_if_popen_fails(tmp_path):
    config = LlamaServerConfig(
        model=tmp_path / "model.gguf",
        mmproj=tmp_path / "mmproj.gguf",
        server_bin=tmp_path / "nonexistent-llama-server",
    )
    engine = LlamaServer(config, logfile=tmp_path / "llama-server.log")
    with pytest.raises(FileNotFoundError):
        engine.__enter__()
    assert engine._log is not None and engine._log.closed
