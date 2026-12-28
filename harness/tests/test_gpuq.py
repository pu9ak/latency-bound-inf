"""gpuq against a fake nvidia-smi: no GPU, and no contact with the real queue."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from harness import gpuq

SCRIPT = Path(gpuq.__file__)


@pytest.fixture
def box(tmp_path):
    """A private queue, coordination file and fake GPU. `box.gpu(lines)` sets who holds it."""

    class Box:
        env = os.environ | {
            "GPUQ_STATE": str(tmp_path / "state"),
            "GPUQ_COORDINATION": str(tmp_path / "coordination.md"),
            "GPUQ_QUIET_S": "0.2",
            "GPUQ_POLL_S": "0.1",
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
        }
        state = tmp_path / "state"
        coordination = tmp_path / "coordination.md"

        def gpu(self, processes="", load="0"):
            (tmp_path / "processes").write_text(processes)
            (tmp_path / "load").write_text(load)

        def __call__(self, *args, stdin=""):
            return subprocess.run(
                [sys.executable, str(SCRIPT), *args],
                capture_output=True, text=True, env=self.env, input=stdin, timeout=60,
            )  # fmt: skip

        def job(self, job_id):
            return json.loads((self.state / "jobs" / f"{job_id:05d}.json").read_text())

        def until(self, job_id, *statuses):
            give_up = time.monotonic() + 30
            while time.monotonic() < give_up:
                if self.job(job_id)["status"] in statuses:
                    return self.job(job_id)
                time.sleep(0.05)
            raise AssertionError(f"job {job_id} is {self.job(job_id)}")

        def hook(self, command):
            out = self("hook", stdin=json.dumps({"tool_input": {"command": command}}))
            assert out.returncode == 0
            return json.loads(out.stdout)["hookSpecificOutput"] if out.stdout else None

    fake = tmp_path / "nvidia-smi"
    fake.write_text(
        f"#!/bin/sh\ncase $1 in *compute-apps*) cat {tmp_path}/processes;; "
        f"*) cat {tmp_path}/load;; esac\n"
    )
    fake.chmod(0o755)
    box = Box()
    box.gpu()
    yield box
    for path in (box.state / "jobs").glob("*.json"):
        box("cancel", str(int(path.stem)))


FOREIGN = "1, 30000, python"  # pid 1 is root's, so it is not this user's
BUSY_COMMAND = "uv run python -m harness.controller configs/stack_a.toml"


def test_jobs_run_in_order_and_are_announced(box):
    out = box.state.parent / "order"
    for name in "ab":
        box("submit", "--name", name, "--minutes", "1", "--", "sh", "-c", f"echo {name} >> {out}")
    box.until(2, "succeeded")
    assert out.read_text() == "a\nb\n"
    text = box.coordination.read_text()
    assert "job 1 (a) has the whole GPU" in text and "job 2 (b) succeeded" in text


def test_a_job_waits_for_another_users_process_without_blocking_our_agents(box):
    box.gpu(FOREIGN)
    box("submit", "--name", "a", "--minutes", "1", "--", "true")
    time.sleep(1)
    assert box.job(1)["status"] == "pending"
    assert "root pid 1 (30000 MiB)" in box("status").stdout
    assert box.hook(BUSY_COMMAND) is None  # it may be days: agents may still share the GPU
    box.gpu()
    box.until(1, "succeeded")


def test_a_job_that_waits_only_for_our_own_process_claims_the_gpu(box):
    box.gpu(f"{os.getpid()}, 100, python")
    box("submit", "--name", "mine", "--minutes", "1", "--", "true")
    time.sleep(1)
    denial = box.hook(BUSY_COMMAND)
    assert denial["permissionDecision"] == "deny"
    assert "job 1 (mine) is next" in denial["permissionDecisionReason"]


def test_load_without_a_visible_process_is_not_free(box):
    box.gpu(load="60")
    box("submit", "--name", "a", "--minutes", "1", "--", "true")
    time.sleep(1)
    assert box.job(1)["status"] == "pending"


def test_a_running_job_blocks_everyone_but_itself_and_records_intruders(box):
    inside = f"{sys.executable} {SCRIPT} check > {box.state.parent}/inside; sleep 30"
    box("submit", "--name", "long", "--minutes", "1", "--", "sh", "-c", inside)
    box.until(1, "running")
    box.gpu(FOREIGN)
    assert box("check").returncode == 1
    assert box.hook(BUSY_COMMAND)["permissionDecision"] == "deny"
    assert box.hook("git status") is None
    time.sleep(1)
    assert [p["pid"] for p in box.job(1)["intruders"]] == [1]
    box("cancel", "1")
    box.until(1, "cancelled")
    assert (box.state.parent / "inside").read_text() == "free to use\n"
    assert box("check").returncode == 0


def test_the_time_limit_stops_the_job_and_everything_it_started(box):
    marker = box.state.parent / "child"
    script = f"setsid sleep 60 & echo $! > {marker}; wait"
    box("submit", "--name", "slow", "--minutes", "0.02", "--", "sh", "-c", script)
    assert box.until(1, "timed out")["returncode"] != 0
    pid = int(marker.read_text())
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text()


def test_failure_stops_the_jobs_that_need_it_and_retry_runs_again(box):
    box.gpu(FOREIGN)
    box("submit", "--name", "a", "--minutes", "1", "--", "sh", "-c", "exit 3")
    box("submit", "--name", "b", "--minutes", "1", "--after", "1", "--", "true")
    box.gpu()
    assert box.until(1, "failed")["returncode"] == 3
    assert box.until(2, "failed")["problem"] == "job 1 failed"
    box("retry", "1")
    time.sleep(0.5)
    assert box.until(1, "failed")["returncode"] == 3


def test_a_job_that_gives_way_to_others_waits_again_ahead_of_later_ones(box):
    script = "test -e second || { touch second; exit 3; }"
    box("submit", "--name", "a", "--minutes", "1", "--requeue", "2", "--cwd", str(box.state.parent),
        "--", "sh", "-c", script)  # fmt: skip
    box("submit", "--name", "b", "--minutes", "1", "--", "true")
    later = box.until(2, "succeeded")
    first = box.job(1)
    assert (first["status"], first["requeues"]) == ("succeeded", 1)
    assert first["ended"] <= later["started"]


def test_giving_way_ends_after_the_last_requeue(box):
    box("submit", "--name", "a", "--minutes", "1", "--requeue", "1", "--", "sh", "-c", "exit 3")
    assert box.until(1, "failed")["requeues"] == 0


def test_run_streams_the_log_and_returns_the_exit_status(box):
    done = box("run", "--name", "a", "--minutes", "1", "--", "sh", "-c", "echo hello; exit 4")
    assert done.returncode == 4 and "hello" in done.stdout


def test_hold_blocks_agents_and_the_queue_until_release(box):
    box("hold", "--minutes", "5", "--reason", "demo")
    box("submit", "--name", "a", "--minutes", "1", "--", "true")
    time.sleep(0.6)
    assert "demo" in box.hook(BUSY_COMMAND)["permissionDecisionReason"]
    assert box.job(1)["status"] == "pending"
    box("release")
    box.until(1, "succeeded")


def test_the_hook_lets_everything_through_when_it_cannot_decide(box):
    box("hold", "--minutes", "5", "--reason", "demo")
    assert box("hook", stdin="not json").stdout == ""
    assert box("hook", stdin='{"tool_input": {}}').stdout == ""
    (box.state / "queue.json").write_text("{broken")
    assert box.hook(BUSY_COMMAND) is None


@pytest.mark.parametrize("command", [
    BUSY_COMMAND,
    "cd x && uv run python -m visualizer.capture configs/a.toml --name b",
    "nohup nice -n 5 /data/projects/pulak/envs/lerobot/bin/python train.py > log 2>&1 &",
    "CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server -m x.gguf",
    "timeout 60 nsys profile ./a.out",
    "bash -c 'sudo jetson_clocks'",
    "docker run --rm --gpus all image",
    "for i in 1 2; do taskset -c 1 llama-bench -m x; done",
])  # fmt: skip
def test_commands_that_start_gpu_work(command):
    assert gpuq.command_uses_gpu(command)


@pytest.mark.parametrize("command", [
    "grep -rn 'harness.controller' docs",
    "gpuq submit --name a --minutes 5 -- uv run python -m harness.controller c.toml",
    "uv run python -m harness.controller c.toml --check",
    "uv run python -m harness.controller c.toml --engine dummy",
    "uv run pytest && uv run ruff check",
    "/data/projects/pulak/envs/lerobot/bin/python -c 'print(1)'",
    "nvidia-smi; nvpmodel -q",
    "git commit -m 'run llama-server; nsys'",
    "echo 'unbalanced",
])  # fmt: skip
def test_commands_that_do_not(command):
    assert not gpuq.command_uses_gpu(command)


def test_free_text_reservations():
    at = datetime.fromisoformat("2026-12-22T00:10:00-05:00")
    start = "Codex 2026-12-21T23:58:28-05:00: reserves a bounded120minute GPU window for x.\n"
    assert "Codex reserved the GPU until" in gpuq.live_reservation(start, at)
    assert gpuq.live_reservation(start, at + timedelta(hours=3)) is None
    done = "Codex GPU done 2026-12-22T00:04:00.042922-05:00: stopped.\n"
    assert gpuq.live_reservation(start + done, at) is None
    assert gpuq.live_reservation(done + "Codex 2026-12-22T00:05:00-05:00: reserves a bounded "
                                 "45minute window\n", at)  # fmt: skip
