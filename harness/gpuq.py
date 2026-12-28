#!/usr/bin/env python3
"""gpuq: a job queue that gives one job at a time the whole GPU, and keeps our agents off it.

    gpuq submit --name NAME --minutes N -- COMMAND...   queue a job; it starts when the GPU is free
    gpuq run    --name NAME --minutes N -- COMMAND...   the same, and wait for it (its exit status)
    gpuq status                                         who has the GPU, and what is queued
    gpuq log ID [-f]    cancel ID    retry ID    pause | resume
    gpuq hold --minutes N --reason TEXT    take the GPU by hand; `gpuq release` gives it back
    gpuq check                             exit 0 if this process may use the GPU now, 1 if not

Free means: no process holds GPU memory, total load is at most LOAD_LIMIT_PCT and no
reservation in the coordination file is live, for QUIET_S seconds in a row. Load alone is
not enough: a labmate's model that is between requests shows 0%.

One dispatcher process (started by the first `submit`) runs the queue in order. A job runs in
its own session with GPUQ_JOB=<id> in its environment, which is how its processes are told
from everyone else's. On its time limit it gets SIGINT, then SIGTERM, then SIGKILL; only the
job's own processes are ever signalled.

A job submitted with `--requeue N` that ends with status 3 (somebody else took the GPU) goes back
to waiting, up to N times. Its command must then do only what is still missing.

The GPU is *claimed* while a job runs, while someone holds it, and while a queued job waits
only for processes of this user (so our own agents cannot keep starting work in front of it).
While it is claimed:

- the Claude Code and Codex hook (`gpuq hook`) refuses commands that would start GPU work and
  says why, so the agent queues instead;
- harness.controller and visualizer.capture refuse to start (`require_access`);
- each start and end is written to the coordination file that agents already read;
- any other process that still appears on the GPU is recorded in the job (`intruders`).

What it cannot do: stop other people. Labmates use their own accounts, so gpuq waits for them,
and if one starts during a job it records that and leaves them alone.

Standard library only: the hook runs it with the system Python, outside any environment.
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

STATE = Path(os.environ.get("GPUQ_STATE", Path.home() / ".local/state/gpuq"))
COORDINATION = Path(
    os.environ.get("GPUQ_COORDINATION", Path.home() / "Desktop/GPU_COORDINATION.md")
)
QUIET_S = float(os.environ.get("GPUQ_QUIET_S", 60))  # the GPU must stay free this long
POLL_S = float(os.environ.get("GPUQ_POLL_S", 5))
LOAD_LIMIT_PCT = 5.0
STOP_GRACE_S = (60, 15)  # after SIGINT (clocks and MPS are restored here), after SIGTERM
JOB_VARIABLE = "GPUQ_JOB"
EXIT_BUSY = 3  # a job's way to say that somebody else took the GPU (harness.controller)
PENDING, RUNNING = "pending", "running"
SUCCEEDED, FAILED, CANCELLED, TIMED_OUT = "succeeded", "failed", "cancelled", "timed out"
FINISHED = (SUCCEEDED, FAILED, CANCELLED, TIMED_OUT)


# --- state on disk: one JSON file per job, one for the queue; written under one lock ---


@contextmanager
def locked():
    (STATE / "jobs").mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / "lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)  # a reader sees the old file or the new one, never half of one


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def jobs() -> list[dict]:
    return [read_json(p) for p in sorted((STATE / "jobs").glob("*.json"))]


def job_path(job_id: int) -> Path:
    return STATE / "jobs" / f"{job_id:05d}.json"


def update_job(job_id: int, **changes) -> dict:
    with locked():
        job = read_json(job_path(job_id)) | changes
        write_json(job_path(job_id), job)
    return job


def queue_state() -> dict:
    """paused, hold {until, reason, by}, claim {why, job, since} and the dispatcher's last look."""
    return read_json(STATE / "queue.json")


def update_queue(**changes) -> None:
    with locked():
        write_json(STATE / "queue.json", queue_state() | changes)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def announce(text: str) -> None:
    """One entry in the file our agents read before GPU work. Never fails a job."""
    try:
        with COORDINATION.open("a") as f:
            f.write(f"\ngpuq {now()}: {text}\n")
    except OSError as exc:
        print(f"gpuq: could not write {COORDINATION}: {exc}", file=sys.stderr)


# --- the GPU ---


def gpu_processes() -> list[dict]:
    """Processes holding GPU memory: pid, name, MiB, user, and the gpuq job they belong to."""
    answer = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=True,
    )  # fmt: skip
    found = []
    for line in answer.stdout.splitlines():
        if line.strip():
            pid, mib, name = (x.strip() for x in line.split(",", 2))
            found.append(
                {"pid": int(pid), "mib": mib, "name": name, "user": owner(int(pid)),
                 "job": job_of(int(pid))}
            )  # fmt: skip
    return found


def gpu_load_pct() -> float:
    answer = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30, check=True,
    )  # fmt: skip
    return float(answer.stdout.split()[0])


def owner(pid: int) -> str:
    try:
        import pwd

        return pwd.getpwuid(Path(f"/proc/{pid}").stat().st_uid).pw_name
    except (OSError, KeyError):
        return "unknown"


def job_of(pid: int) -> int | None:
    """The gpuq job a process belongs to, from its environment; None if not ours to read."""
    try:
        for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
            if item.startswith(JOB_VARIABLE.encode() + b"="):
                return int(item.split(b"=", 1)[1])
    except (OSError, ValueError):
        pass
    return None


NEVER = datetime.fromtimestamp(0).astimezone()
RESERVES = re.compile(r"^(\w+) (\S+): reserves a bounded ?(\d+) ?-?minute", re.MULTILINE)
DONE = re.compile(r"^(\w+) GPU done (\S+?):? ", re.MULTILINE)


def live_reservation(text: str, at: datetime) -> str | None:
    """A free-text reservation ("Codex <time>: reserves a bounded 45minute ...") still in force.

    It ends at its own time limit or at the same author's later "GPU done <time>".
    """
    done = {}
    for author, when in DONE.findall(text):
        try:
            done[author] = max(done.get(author, NEVER),
                               datetime.fromisoformat(when))  # fmt: skip
        except ValueError:
            continue
    for author, when, minutes in RESERVES.findall(text):
        try:
            start = datetime.fromisoformat(when)
        except ValueError:
            continue
        end = start + timedelta(minutes=int(minutes))
        if at < end and done.get(author, NEVER) < start:
            return f"{author} reserved the GPU until {end:%H:%M}"
    return None


def why_not_free(queue: dict) -> tuple[str | None, bool]:
    """Why no job can start now (None: free), and whether only this user is in the way."""
    hold = queue.get("hold")
    if hold and time.time() < hold["until"]:
        return f"held by {hold['by']}: {hold['reason']}", True
    others = gpu_processes()
    if others:
        names = ", ".join(f"{p['user']} pid {p['pid']} ({p['mib']} MiB)" for p in others)
        return f"in use by {names}", all(p["user"] == owner(os.getpid()) for p in others)
    text = COORDINATION.read_text() if COORDINATION.exists() else ""
    reservation = live_reservation(text, datetime.now().astimezone())
    if reservation:
        return reservation, True
    load = gpu_load_pct()
    if load > LOAD_LIMIT_PCT:  # e.g. graphics, or a process in a container we cannot see
        return f"load is {load:g}% with no visible process", False
    return None, True


# --- the dispatcher ---


class Dispatcher:
    def __init__(self):
        self.free_since: float | None = None

    def next_job(self) -> dict | None:
        """The oldest pending job whose --after job succeeded; fails those whose did not."""
        by_id = {j["id"]: j for j in jobs()}
        for job in by_id.values():
            if job["status"] != PENDING:
                continue
            before = by_id.get(job.get("after"))
            if before is None or before["status"] == SUCCEEDED:
                return job
            if before["status"] in FINISHED:
                update_job(job["id"], status=FAILED, ended=now(),
                           problem=f"job {before['id']} {before['status']}")  # fmt: skip
        return None

    def step(self) -> bool:
        """One look at the queue and the GPU. False when nothing is left to wait for."""
        queue = queue_state()
        job = None if queue.get("paused") else self.next_job()
        if job is None:
            update_queue(claim=None, waiting_for=None)
            return bool(queue.get("paused")) and any(j["status"] == PENDING for j in jobs())
        try:
            reason, only_us = why_not_free(queue)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            reason, only_us = f"nvidia-smi failed: {exc}", False
        if reason is not None:
            self.free_since = None
        elif self.free_since is None:
            self.free_since = time.monotonic()
        # Only our own processes (or nothing) stand between this job and the GPU: claim it.
        claim = {"job": job["id"], "why": f"job {job['id']} ({job['name']}) is next"}
        quiet = 0.0 if self.free_since is None else time.monotonic() - self.free_since
        update_queue(
            claim=claim if only_us else None,
            waiting_for=reason or f"free for {quiet:.0f} of {QUIET_S:.0f} s",
            looked=now(),
        )
        if reason is None and quiet >= QUIET_S:
            self.free_since = None
            run_job(job)
        return True


def dispatcher() -> None:
    """Run the queue until it is empty. A second dispatcher exits."""
    (STATE / "logs").mkdir(parents=True, exist_ok=True, mode=0o700)
    while True:
        with (STATE / "dispatcher.lock").open("a+") as f:
            if not lock_as_dispatcher(f):
                return
            for job in jobs():  # left over from a dispatcher that died, e.g. at a reboot
                if job["status"] == RUNNING:
                    kill_leftovers(job["id"])
                    problem = "the dispatcher died"
                    update_job(job["id"], status=FAILED, ended=now(), problem=problem)
            dispatch = Dispatcher()
            while dispatch.step():
                time.sleep(POLL_S)
        # A job queued after the last look found this dispatcher still holding the lock, so its
        # own dispatcher has exited: look once more without the lock.
        if queue_state().get("paused") or not any(j["status"] == PENDING for j in jobs()):
            return


def lock_as_dispatcher(f) -> bool:
    """Take the dispatcher's lock. Retries, as `dispatcher_alive` holds it for an instant."""
    for _ in range(20):
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            time.sleep(0.05)
    return False


def run_job(job: dict) -> None:
    job_id, minutes = job["id"], job["minutes"]
    log = STATE / "logs" / f"{job_id:05d}.log"
    env = {k: os.environ[k] for k in ("HOME", "USER", "PATH", "LANG") if k in os.environ}
    env |= job["env"] | {JOB_VARIABLE: str(job_id), "PYTHONUNBUFFERED": "1"}
    with log.open("a") as out:
        out.write(f"--- gpuq job {job_id} started {now()}: {shlex.join(job['command'])}\n")
        out.flush()
        try:
            process = subprocess.Popen(
                job["command"], cwd=job["cwd"], env=env, stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip
        except OSError as exc:
            update_job(job_id, status=FAILED, ended=now(), problem=str(exc))
            return
    started = time.monotonic()
    update_job(job_id, status=RUNNING, started=now(), pid=process.pid, log=str(log))
    update_queue(claim={"job": job_id, "why": f"job {job_id} ({job['name']}) is running"},
                 waiting_for=None)  # fmt: skip
    announce(
        f"job {job_id} ({job['name']}) has the whole GPU for up to {minutes:g} minutes. Do not "
        "start GPU work; queue it with `gpuq submit`. `gpuq status` shows the queue."
    )
    intruders: dict[str, dict] = {}
    status = None
    while process.poll() is None:
        time.sleep(min(POLL_S, 2))
        record_intruders(job_id, intruders)
        if read_json(job_path(job_id)).get("cancel"):
            status = CANCELLED
        elif time.monotonic() - started > minutes * 60:
            status = TIMED_OUT
        if status is not None:
            stop(process)
    kill_leftovers(job_id)
    if status is None and process.returncode == EXIT_BUSY and job.get("requeues", 0) > 0:
        # Keeps its place: jobs run in order of their number, once the GPU is free again.
        status, left = PENDING, job["requeues"] - 1
        update_job(job_id, status=status, requeues=left, returncode=EXIT_BUSY)
        update_queue(claim=None)
        announce(f"job {job_id} ({job['name']}) gave way to another user and waits again.")
        return
    status = status or (SUCCEEDED if process.returncode == 0 else FAILED)
    update_job(job_id, status=status, ended=now(), returncode=process.returncode)
    update_queue(claim=None)
    seen = f" {len(intruders)} other process(es) used the GPU meanwhile." if intruders else ""
    announce(f"job {job_id} ({job['name']}) {status}; the GPU is released.{seen}")


def record_intruders(job_id: int, seen: dict[str, dict]) -> None:
    try:
        found = [p for p in gpu_processes() if p["job"] != job_id]
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    new = [p for p in found if str(p["pid"]) not in seen]
    for process in new:
        seen[str(process["pid"])] = process | {"seen": now()}
    if new:
        update_job(job_id, intruders=list(seen.values()))


def stop(process: subprocess.Popen) -> None:
    """End a job. SIGINT first, so Python programs restore clocks and stop MPS on their way out."""
    for signum, grace in zip((signal.SIGINT, signal.SIGTERM), STOP_GRACE_S, strict=True):
        try:
            os.killpg(process.pid, signum)
            process.wait(timeout=grace)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def kill_leftovers(job_id: int) -> None:
    """Stop what the job left running: processes of this user that carry its GPUQ_JOB."""
    for signum in (signal.SIGTERM, signal.SIGKILL):
        left = [int(p.name) for p in Path("/proc").glob("[0-9]*") if job_of(int(p.name)) == job_id]
        for pid in left:
            try:
                os.kill(pid, signum)
            except (ProcessLookupError, PermissionError):
                pass
        if not left:
            return
        time.sleep(5)


def ensure_dispatcher() -> None:
    """Start the dispatcher in its own session, so it outlives the shell or agent that queued."""
    (STATE / "logs").mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / "logs/dispatcher.log").open("a") as log:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "dispatcher"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, cwd="/",
            env={k: v for k, v in os.environ.items() if k != JOB_VARIABLE},
        )  # fmt: skip


# --- who may use the GPU now ---


def blocked(job_id: int | None = None) -> str | None:
    """Why this process may not start GPU work now; None if it may.

    `job_id` is the job this process belongs to (default: from its environment).
    """
    if job_id is None and os.environ.get(JOB_VARIABLE, "").isdigit():
        job_id = int(os.environ[JOB_VARIABLE])
    queue = queue_state()
    hold = queue.get("hold")
    if hold and time.time() < hold["until"]:
        until = datetime.fromtimestamp(hold["until"])
        return f"{hold['by']} holds the GPU until {until:%H:%M}: {hold['reason']}"
    claim = queue.get("claim")
    if claim and claim["job"] != job_id and dispatcher_alive():
        return claim["why"]
    return None


def dispatcher_alive() -> bool:
    """Whether a dispatcher holds its lock. A claim left by a dead one blocks nobody."""
    try:
        with (STATE / "dispatcher.lock").open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
    except BlockingIOError:
        return True
    except OSError:
        return False


HOW = (
    "Queue it: `gpuq submit --name NAME --minutes N -- COMMAND` (it starts when the GPU is free), "
    "or `gpuq status` to see the queue."
)


def require_access() -> None:
    """For programs about to use the GPU (harness.controller, visualizer.capture)."""
    reason = blocked()
    if reason:
        raise SystemExit(f"gpuq: the GPU is taken: {reason}. {HOW}")


# --- the agents' hook ---

WRAPPERS = {"sudo", "nice", "nohup", "setsid", "time", "env", "exec", "command", "stdbuf",
            "timeout", "taskset", "ionice", "chrt", "numactl", "uv", "run"}  # fmt: skip
GPU_PROGRAMS = re.compile(
    r"^(nsys|ncu|nsight-.*|nvidia-cuda-mps-control|jetson_clocks|llama-(server|cli|bench|mtmd-cli"
    r"|perplexity|simple|batched.*)|vllm|sglang|ollama|trtexec|tensorrt_llm|torchrun|accelerate"
    r"|compute_neighbour.*|gpu_co_runner|thor_memory_speeds|lbi-campaign-nsys|dcgmproftester.*)$"
)
GPU_MODULES = re.compile(
    r"^(harness\.(controller|sweep|blocks|compute_neighbour|memory_curves|background)"
    r"|visualizer\.(capture|adr|lab|ncu)|vllm|sglang|lerobot)\b"
)
GPU_PYTHON = re.compile(r"/envs/[^/]+/bin/(python|torchrun|lerobot|accelerate|vllm)")
READ_ONLY = {"--check", "--plan", "--submit", "--help", "-h", "--version", "show", "dummy"}


def simple_commands(line: str) -> list[list[str]]:
    """The programs a shell line runs, one word list each, split at ; | & ( ) and newlines."""
    commands, words = [], []
    for part in line.split("\n"):
        lexer = shlex.shlex(part, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = "#"
        for word in lexer:
            if word and set(word) <= set("();<>|&"):
                if not set(word) & set("<>"):  # a redirect does not end the command
                    commands.append(words)
                    words = []
            else:
                words.append(word)
        commands.append(words)
        words = []
    return [c for c in commands if c]


def starts_gpu_work(words: list[str]) -> bool:
    words = list(words)
    while words:  # drop VAR=value, wrappers and their options
        word = words[0]
        if re.match(r"^\w+=", word) or word in ("do", "then", "else", "if", "while", "!", "{"):
            words.pop(0)
        elif os.path.basename(word) in WRAPPERS:
            words.pop(0)
            while words and (words[0].startswith("-") or re.match(r"^[\d.,]+[smh]?$", words[0])):
                words.pop(0)
        else:
            break
    if not words or READ_ONLY & set(words):
        return False
    program = os.path.basename(words[0])
    if program in ("bash", "sh", "zsh") and "-c" in words[1:-1]:
        return command_uses_gpu(words[words.index("-c") + 1])
    if program == "docker":
        return "run" in words and ("--gpus" in " ".join(words) or "nvidia" in words)
    if program == "nvpmodel":
        return "-m" in words
    if re.match(r"^python[\d.]*$", program):
        if "-m" in words and GPU_MODULES.match(words[words.index("-m") + 1 :][0:1][0] or ""):
            return True
        inline = "-c" in words or "-" in words[1:]
        return bool(GPU_PYTHON.search(words[0])) and not inline and len(words) > 1
    return bool(GPU_PROGRAMS.match(program) or GPU_PYTHON.search(words[0]))


def command_uses_gpu(line: str) -> bool:
    """Whether a shell line would start GPU work, as far as its text shows.

    A script that starts GPU work inside passes unseen: the checks inside the harness and the
    dispatcher's record of intruders cover that. Text gpuq cannot parse is let through.
    """
    try:
        return any(starts_gpu_work(words) for words in simple_commands(line))
    except (ValueError, IndexError):
        return False


def hook() -> None:
    """PreToolUse hook for Claude Code and Codex (same input and output format).

    Reads the tool call on stdin. Prints a denial if it would start GPU work while the GPU is
    claimed; otherwise prints nothing, which leaves the agent's normal permission rules in
    charge. Any failure here lets the command through: a broken queue must not stop an agent.
    """
    try:
        command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
        if isinstance(command, list):
            command = shlex.join(command)
        reason = blocked() if command_uses_gpu(command) else None
    except Exception:  # noqa: BLE001 - fail open, see above
        return
    if reason:
        decision = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": f"The GPU is taken: {reason}. Do not start GPU work now, "
            f"and do not work around this. {HOW}",
        }
        print(json.dumps({"hookSpecificOutput": decision}))


# --- the command line ---


def submit(args: argparse.Namespace) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("gpuq: no command given (put it after --)")
    if args.after is not None and not job_path(args.after).exists():
        raise SystemExit(f"gpuq: no job {args.after}")
    env = dict(item.split("=", 1) for item in args.env)
    with locked():
        job_id = max((j["id"] for j in jobs()), default=0) + 1
        write_json(
            job_path(job_id),
            {"id": job_id, "name": args.name, "status": PENDING, "command": command,
             "cwd": str(Path(args.cwd).resolve()), "env": env, "minutes": args.minutes,
             "after": args.after, "requeues": args.requeue, "submitted": now()},
        )  # fmt: skip
    ensure_dispatcher()
    print(f"gpuq: job {job_id} ({args.name}) queued", flush=True)
    return job_id


def wait_for(job_id: int) -> int:
    """Print a job's log as it grows; its exit status."""
    log = STATE / "logs" / f"{job_id:05d}.log"
    position, told = 0, None
    while True:
        job = read_json(job_path(job_id))
        waiting = queue_state().get("waiting_for")
        if job["status"] == PENDING and waiting and waiting != told and "free for" not in waiting:
            print(f"gpuq: waiting: {waiting}", flush=True)
            told = waiting
        if log.exists():
            with log.open() as f:
                f.seek(position)
                sys.stdout.write(f.read())
                sys.stdout.flush()
                position = f.tell()
        if job["status"] in FINISHED:
            print(f"gpuq: job {job_id} {job['status']}")
            return 0 if job["status"] == SUCCEEDED else job.get("returncode") or 1
        time.sleep(1)


def show_status() -> None:
    queue = queue_state()
    try:
        processes = gpu_processes()
        print(f"GPU: load {gpu_load_pct():g}%, {len(processes)} process(es) hold memory")
        for p in processes:
            whose = f"job {p['job']}" if p["job"] else p["user"]
            print(f"  pid {p['pid']}  {p['mib']} MiB  {whose}  {p['name']}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"GPU: nvidia-smi failed: {exc}")
    reason = blocked()
    print(f"claimed: {reason}" if reason else "claimed: no; agents may start GPU work")
    if queue.get("paused"):
        print("queue: paused (gpuq resume)")
    elif queue.get("waiting_for") and dispatcher_alive():
        print(f"next job waits: {queue['waiting_for']}")
    listed = [j for j in jobs() if j["status"] in (PENDING, RUNNING)]
    finished = [j for j in jobs() if j["status"] in FINISHED][-8:]
    for job in finished + listed:
        extra = f"  after {job['after']}" if job.get("after") and job["status"] == PENDING else ""
        extra += f"  exit {job['returncode']}" if job.get("returncode") else ""
        extra += f"  {job['problem']}" if job.get("problem") else ""
        extra += f"  {len(job['intruders'])} intruder(s)" if job.get("intruders") else ""
        print(f"{job['id']:5d}  {job['status']:<10} {job['minutes']:>5g} min  {job['name']}{extra}")
    if any(j["status"] == PENDING for j in listed) and not dispatcher_alive():
        print("the dispatcher is not running (reboot?): `gpuq resume` restarts it")


def main() -> int | None:
    parser = argparse.ArgumentParser(
        prog="gpuq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="verb", required=True)
    for verb in ("submit", "run"):
        p = sub.add_parser(verb)
        p.add_argument("--name", required=True)
        p.add_argument("--minutes", type=float, required=True, help="stop the job after this long")
        p.add_argument("--after", type=int, metavar="ID", help="only if this job succeeds")
        p.add_argument("--requeue", type=int, default=0, metavar="N",
                       help="wait again, up to N times, if it ends with status 3")  # fmt: skip
        p.add_argument("--cwd", default=".")
        p.add_argument("--env", "-e", action="append", default=[], metavar="NAME=VALUE")
        p.add_argument("command", nargs=argparse.REMAINDER)
    for verb in ("cancel", "retry"):
        sub.add_parser(verb).add_argument("id", type=int)
    p = sub.add_parser("log")
    p.add_argument("id", type=int)
    p.add_argument("-f", action="store_true", dest="follow")
    p = sub.add_parser("hold")
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--reason", required=True)
    for verb in ("status", "release", "pause", "resume", "check", "hook", "dispatcher"):
        sub.add_parser(verb)
    args = parser.parse_args()

    if args.verb == "submit":
        submit(args)
    elif args.verb == "run":
        job_id = submit(args)
        try:
            return wait_for(job_id)
        except KeyboardInterrupt:
            update_job(job_id, cancel=True)
            raise
    elif args.verb == "status":
        show_status()
    elif args.verb == "log":
        if args.follow:
            return wait_for(args.id)
        sys.stdout.write((STATE / "logs" / f"{args.id:05d}.log").read_text())
    elif args.verb in ("cancel", "retry"):
        job = read_json(job_path(args.id))
        if not job:
            raise SystemExit(f"gpuq: no job {args.id}")
        if args.verb == "cancel" and job["status"] == RUNNING:
            update_job(args.id, cancel=True)
        elif args.verb == "cancel" and job["status"] == PENDING:
            update_job(args.id, status=CANCELLED, ended=now())
        elif args.verb == "retry" and job["status"] in FINISHED:
            keep = ("id", "name", "command", "cwd", "env", "minutes", "after", "submitted")
            with locked():
                write_json(job_path(args.id), {k: job[k] for k in keep} | {"status": PENDING})
            ensure_dispatcher()
        else:
            raise SystemExit(f"gpuq: job {args.id} is {job['status']}")
    elif args.verb == "hold":
        by = owner(os.getpid())
        until = time.time() + args.minutes * 60
        update_queue(hold={"until": until, "reason": args.reason, "by": by})
        announce(f"{by} holds the GPU for up to {args.minutes:g} minutes: {args.reason}. "
                 "Do not start GPU work; queue it with `gpuq submit`.")  # fmt: skip
    elif args.verb == "release":
        update_queue(hold=None)
        announce("the hold is over.")
    elif args.verb in ("pause", "resume"):
        update_queue(paused=args.verb == "pause")
        ensure_dispatcher()
    elif args.verb == "check":
        reason = blocked()
        print(reason or "free to use")
        return 1 if reason else 0
    elif args.verb == "hook":
        hook()
    elif args.verb == "dispatcher":
        dispatcher()
    return None


if __name__ == "__main__":
    sys.exit(main())
