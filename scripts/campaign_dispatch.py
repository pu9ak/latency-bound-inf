"""Execute the frozen queue with live references and verified clock restoration."""

import argparse
import csv
import fcntl
import json
import os
import pwd
import signal
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from campaign_common import (
    BACKUP,
    CAMPAIGN,
    ENV,
    PYTHON,
    REPO,
    background_allowed,
    command,
    holders,
    identity,
    settings,
    sha,
    stop,
    write,
)


def belongs(pid, root):
    """Check current ancestry rather than signalling a process by a recycled PID."""
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        try:
            text = Path(f"/proc/{pid}/stat").read_text()
            pid = int(text[text.rfind(")") + 2 :].split()[1])
        except (FileNotFoundError, ProcessLookupError):
            return False
    return False


class References:
    def __init__(self, directory):
        self.directory = directory
        self.processes, self.threads = [], []
        self.stop_event = threading.Event()
        self.errors = []
        self.last = {}
        self.holders = {}

    def start(self):
        queries = {
            "gpu": [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,clocks.current.graphics,"
                "clocks.current.memory,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-lms=100",
            ],
            "processes": [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
                "-lms=1000",
            ],
        }
        for name, args in queries.items():
            stderr = (self.directory / f"reference-{name}.stderr").open("w")
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=stderr, text=True)
            self.processes.append((process, stderr))

            def read(name=name, process=process):
                try:
                    with (self.directory / f"reference-{name}.jsonl").open("w") as f:
                        for line in process.stdout:
                            now = time.monotonic()
                            self.last[name] = now
                            if name == "processes" and line.strip():
                                columns = next(csv.reader([line]))
                                pid = int(columns[0])
                                self.holders[pid] = (now, line.strip(), identity(pid))
                            f.write(json.dumps(dict(t=now, line=line.strip())) + "\n")
                            f.flush()
                except BaseException as exc:
                    self.errors.append(repr(exc))

            thread = threading.Thread(target=read, daemon=True)
            thread.start()
            self.threads.append(thread)

        def cpu():
            paths = {
                str(p): p
                for p in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/scaling_cur_freq")
            }
            paths |= {str(p): p for p in Path("/sys/class/devfreq").glob("*/cur_freq")}
            with (self.directory / "reference-platform.jsonl").open("w") as f:
                while not self.stop_event.wait(0.1):
                    begin = time.monotonic()
                    row = {name: path.read_text().strip() for name, path in paths.items()}
                    f.write(json.dumps(dict(start=begin, end=time.monotonic(), values=row)) + "\n")

        thread = threading.Thread(target=cpu, daemon=True)
        thread.start()
        self.threads.append(thread)

    def check(self):
        if self.errors or any(p.poll() is not None for p, _ in self.processes):
            raise RuntimeError(f"Reference monitoring failed: {self.errors}")
        if "gpu" in self.last and time.monotonic() - self.last["gpu"] > 2:
            raise RuntimeError("GPU reference stream stopped producing samples")

    def close(self):
        self.stop_event.set()
        for process, stream in self.processes:
            stop(process)
            stream.close()
        for thread in self.threads:
            thread.join(timeout=3)


def background_details(foreign):
    result = {}
    for pid, description in foreign.items():
        info = dict(description=description, identity=identity(pid), owner=None)
        try:
            info["owner"] = pwd.getpwuid(Path(f"/proc/{pid}").stat().st_uid).pw_name
        except (OSError, KeyError):
            pass
        result[str(pid)] = info
    return result


def wait_empty(root, timeout=600, allow_background=False):
    if allow_background:
        write(
            root / "background-admission.json",
            dict(t=time.monotonic(), policy="observe", holders=background_details(holders())),
        )
        return
    until = time.monotonic() + timeout
    observations = []
    while True:
        present = holders()
        if not present:
            return
        observations.append(dict(t=time.monotonic(), holders=present))
        write(root / "waiting-for-quiet.json", observations)
        if time.monotonic() >= until or (root / "STOP").exists():
            raise RuntimeError("No quiet device within the bounded wait")
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=94)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--conditions", nargs="+")
    args = parser.parse_args()
    root = args.root
    lock = (root / "dispatcher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue_path = root / "queue.json"
    queue = json.loads(queue_path.read_text())
    allow_background = background_allowed(queue)
    protocol_id = queue.get("protocol", {}).get("id", "strict-isolation-v1")
    queue.pop("error", None)
    inventory = root / "implementation.json"
    if inventory.exists():
        frozen = json.loads(inventory.read_text())
        for filename, digest in frozen["files"].items():
            if sha(REPO / filename) != digest:
                raise RuntimeError(f"Frozen implementation changed: {filename}")
    root.joinpath("attempts").mkdir(exist_ok=True)
    active = None
    started = time.monotonic()
    runner_state = dict(
        pid=os.getpid(),
        identity=identity(os.getpid()),
        started=datetime.now(UTC).isoformat(),
        active=None,
        finished=False,
        clock_change_attempted=False,
        protocol_id=protocol_id,
        background_policy="observe" if allow_background else "reject",
    )
    recovery = root / "recovery.json"

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    initial = settings()
    runner_state["initial_settings"] = initial
    write(recovery, runner_state)
    references = None
    try:
        queue["state"] = "waiting_for_device"
        write(queue_path, queue)
        wait_empty(root, allow_background=allow_background)
        previous_backup = BACKUP.read_bytes() if BACKUP.exists() else None
        if previous_backup is not None:
            (root / "previous-clock-backup.conf").write_bytes(previous_backup)
        answer = subprocess.run(
            ["sudo", "-n", "/usr/bin/jetson_clocks", "--store", str(BACKUP)],
            input="y\n",
            capture_output=True,
            text=True,
            timeout=30,
        )
        write(
            root / "clock-store.json",
            dict(
                returncode=answer.returncode,
                stdout=answer.stdout,
                stderr=answer.stderr,
                initial=initial,
            ),
        )
        write(
            root / f"clock-store-{os.getpid()}.json",
            json.loads((root / "clock-store.json").read_text()),
        )
        if answer.returncode:
            raise RuntimeError("Cannot store actual clock policy")
        runner_state["backup_sha256"] = sha(BACKUP)
        runner_state["clock_change_attempted"] = True
        write(recovery, runner_state)
        (root / "clock-restore.conf").write_bytes(BACKUP.read_bytes())
        (root / f"clock-restore-{os.getpid()}.conf").write_bytes(BACKUP.read_bytes())
        pin = command(["sudo", "-n", "/usr/bin/jetson_clocks"])
        pinned = settings()
        if (
            pinned["/sys/class/devfreq/gpu-gpc-0/min_freq"]
            != pinned["/sys/class/devfreq/gpu-gpc-0/max_freq"]
        ):
            raise RuntimeError("GPU policy not pinned")
        write(root / "clock-pinned.json", dict(output=pin, settings=pinned))
        write(root / f"clock-pinned-{os.getpid()}.json", dict(output=pin, settings=pinned))
        queue["state"] = "smoke_running" if args.smoke else "running"
        write(queue_path, queue)
        smoked = set()
        for row in queue["rows"]:
            number = int(row["order"])
            if not args.first <= number <= args.last or row["status"] == "complete":
                continue
            if allow_background and row["status"] == "blocked_runtime":
                continue
            if args.conditions and row["condition"] not in args.conditions:
                continue
            if args.smoke:
                key = (row["condition"], row["mode"])
                if key in smoked:
                    continue
                smoked.add(key)
            if (root / "STOP").exists():
                raise RuntimeError("STOP file present")
            if sha(row["job"]) != row["job_sha256"]:
                raise RuntimeError("Frozen job changed")
            job = json.loads(Path(row["job"]).read_text())
            job.update(
                protocol_id=protocol_id,
                background_policy="observe" if allow_background else "reject",
            )
            if sha(job["config"]) != job["config_sha256"]:
                raise RuntimeError("Frozen config changed")
            validation_key = row["condition"] + ":" + row["mode"]
            if not args.smoke and not queue.get("validation", {}).get(validation_key):
                row["status"] = "blocked_validation"
                write(queue_path, queue)
                continue
            wait_empty(root, allow_background=allow_background)
            attempt = root / "attempts" / f"{number:03}-{len(row['attempts']) + 1:02}"
            attempt.mkdir()
            entry = dict(
                directory=str(attempt),
                started=time.monotonic(),
                smoke=args.smoke,
                protocol_id=protocol_id,
                background_policy=job["background_policy"],
                implementation_sha256=sha(inventory) if inventory.exists() else None,
            )
            row["attempts"].append(entry)
            row["status"] = "smoke_running" if args.smoke else "running"
            write(queue_path, queue)
            if args.smoke:
                import re

                text = Path(job["config"]).read_text()
                text = re.sub(r"(?m)^warmup_frames\s*=.*", "warmup_frames = 2", text)
                text = re.sub(
                    r"(?m)^frames\s*=.*",
                    "frames = 75" if job["condition"].startswith("B") else "frames = 2",
                    text,
                )
                if not job["condition"].startswith("B"):
                    text = re.sub(r"(?m)^cadence_s\s*=.*", "cadence_s = 0.2", text)
                cfg = attempt / "smoke.toml"
                cfg.write_text(text)
                job.update(config=str(cfg), smoke=True)
            else:
                # The load is absent during each isolated preflight.
                from dataclasses import asdict

                from harness.preflight import check_gpu_load

                deadline = time.monotonic() + 600
                trial = 0
                while True:
                    trial += 1
                    wait_empty(root, allow_background=allow_background)
                    preflight = check_gpu_load(10, 20, False)
                    write(attempt / f"preflight-{trial:02}.json", asdict(preflight))
                    if allow_background or (preflight.verdict == "pass" and not holders()):
                        write(attempt / "preflight.json", asdict(preflight))
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError("Quiet-device preflight failed within bounded wait")
            command_line = [
                PYTHON,
                "-u",
                str(REPO / "scripts/campaign_row.py"),
                str(attempt / "job.json"),
            ]
            if row["mode"] == "nsys":
                session = f"four{os.getpid()}r{number}"
                job["nsys_session"] = session
                job["nsys_metrics"] = queue.get("nsys_metrics", [])
                command_line = [
                    "nsys",
                    "launch",
                    "--session-new=" + session,
                    "--trace=cuda-sw,nvtx,osrt",
                    *command_line,
                ]
            write(attempt / "job.json", job)
            row["status"] = "smoke_running" if args.smoke else "running"
            write(queue_path, queue)
            print(f"START {number} {row['condition']} {attempt}", flush=True)
            log = (attempt / "worker.log").open("w")
            references = References(attempt)
            references.start()
            active = subprocess.Popen(
                command_line,
                cwd=REPO,
                env=ENV,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            runner_state["active"] = dict(
                pid=active.pid,
                identity=identity(active.pid),
                attempt=str(attempt),
                command=command_line,
            )
            write(recovery, runner_state)
            timeout = 300 if args.smoke else 900
            began = time.monotonic()
            while active.poll() is None:
                if (root / "STOP").exists():
                    raise RuntimeError("STOP file present")
                references.check()
                observed = {
                    p: v
                    for p, (stamp, v, start) in list(references.holders.items())
                    if time.monotonic() - stamp <= 2 and start is not None and identity(p) == start
                }
                foreign = {
                    p: v
                    for p, v in observed.items()
                    if not belongs(p, active.pid)
                    and not ("nvidia-cuda-mps-server" in v and job["condition"].startswith("P"))
                }
                if allow_background:
                    # Retain empty samples too. Device-wide utilization is not a
                    # per-process compute measurement; memory holders may be idle.
                    with (attempt / "background-activity.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                dict(
                                    t=time.monotonic(),
                                    holders=background_details(foreign),
                                    mps_servers=[
                                        v
                                        for v in observed.values()
                                        if "nvidia-cuda-mps-server" in v
                                    ],
                                    process_sample_t=references.last.get("processes"),
                                    gpu_sample_t=references.last.get("gpu"),
                                )
                            )
                            + "\n"
                        )
                if foreign:
                    details = {}
                    for pid, description in foreign.items():
                        try:
                            cmd = (
                                Path(f"/proc/{pid}/cmdline")
                                .read_bytes()
                                .replace(b"\0", b" ")
                                .decode()
                            )
                        except FileNotFoundError:
                            cmd = None
                        details[pid] = dict(description=description, command=cmd)
                    write(attempt / "foreign-clients.json", details)
                    if not allow_background and (not args.smoke or row["mode"] == "nsys"):
                        raise RuntimeError("Foreign compute activity")
                if time.monotonic() - began > timeout:
                    raise TimeoutError("Row exceeded its bounded runtime")
                time.sleep(1)
            rc = active.returncode
            active = None
            references.close()
            references = None
            log.close()
            if not (attempt / "manifest.json").exists():
                entry.update(
                    ended=time.monotonic(),
                    returncode=rc,
                    complete=False,
                    error=(attempt / "worker.log").read_text()[-2000:],
                )
                row["status"] = "failed"
                write(queue_path, queue)
                raise RuntimeError(f"Row {number} failed before manifest: {entry['error']}")
            manifest = json.loads((attempt / "manifest.json").read_text())
            if rc == 0 and manifest["complete"] and row["mode"] == "nsys":
                from campaign_trace import export

                trace_audit = export(attempt)
                entry["diagnostic_gaps"] = trace_audit["gaps"]
            entry.update(
                ended=time.monotonic(), returncode=rc, complete=rc == 0 and manifest["complete"]
            )
            row["status"] = (
                ("smoke_complete" if args.smoke else "complete") if entry["complete"] else "failed"
            )
            write(queue_path, queue)
            owned = {item["pid"] for item in manifest["owned"]}
            until = time.monotonic() + 10
            while owned.intersection(holders()) and time.monotonic() < until:
                time.sleep(0.5)
            if owned.intersection(holders()):
                raise RuntimeError("Owned GPU allocation survived row cleanup")
            runner_state["active"] = None
            write(recovery, runner_state)
            print(f"DONE {number} {row['status']}", flush=True)
            if not entry["complete"]:
                raise RuntimeError(f"Row {number} failed; preserve attempt")
            if args.smoke:
                for tenant in range(len(manifest["tenants"])):
                    records = [
                        json.loads(line)
                        for line in (attempt / f"tenant-{tenant}/records.jsonl")
                        .read_text()
                        .splitlines()
                    ]
                    if any(r["outcome"] != "ok" or r["t_engine_ready"] is None for r in records):
                        raise RuntimeError("Smoke output or completion hook failed")
                    if row["condition"].startswith("B"):
                        from campaign_analyse import audit_dispatch

                        ticks = json.loads(
                            (attempt / f"tenant-{tenant}/control_ticks.json").read_text()
                        )
                        if audit_dispatch(records, ticks):
                            raise RuntimeError("Smoke dispatch oracle disagrees")
                if row["condition"] in ("BC", "BM"):
                    loads = [
                        json.loads(line)
                        for line in (attempt / "load.jsonl").read_text().splitlines()
                    ]
                    if len(loads) != 4 or any(r["cpu_s"] / r["wall_s"] < 0.9 for r in loads):
                        raise RuntimeError("CPU load duty below 90 percent")
                queue.setdefault("validation", {})[validation_key] = str(attempt)
                write(queue_path, queue)
        queue["state"] = "smoke_complete" if args.smoke else "collection_finished"
    except BaseException as exc:
        queue.update(state="stopped", error=repr(exc))
        raise
    finally:
        if active is not None:
            try:
                os.killpg(active.pid, signal.SIGINT)
                active.wait(timeout=40)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if active.poll() is None:
                    os.killpg(active.pid, signal.SIGKILL)
                    active.wait()
        if references is not None:
            references.close()
        if runner_state["clock_change_attempted"]:
            if sha(BACKUP) != runner_state["backup_sha256"]:
                raise RuntimeError("Clock backup changed; restore cannot be verified")
            answer = subprocess.run(
                ["sudo", "-n", "/usr/bin/jetson_clocks", "--restore", str(BACKUP)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            current = settings()
            runner_state["clock_restore"] = dict(
                returncode=answer.returncode,
                stdout=answer.stdout,
                stderr=answer.stderr,
                verified=answer.returncode == 0 and current == initial,
                settings=current,
            )
        else:
            runner_state["clock_restore"] = dict(
                verified=settings() == initial, note="No clock change attempted"
            )
        runner_state.update(finished=True, elapsed_s=time.monotonic() - started)
        write(recovery, runner_state)
        write(root / f"dispatcher-audit-{os.getpid()}.json", runner_state)
        write(queue_path, queue)
        if not runner_state.get("clock_restore", {}).get("verified"):
            raise RuntimeError("Clock restoration did not verify")


if __name__ == "__main__":
    main()
