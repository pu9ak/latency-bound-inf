"""Finish hardware qualification and drain the queue when the device is quiet."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from campaign_common import (
    CAMPAIGN,
    ENV,
    PYTHON,
    REPO,
    background_allowed,
    holders,
    identity,
    write,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN)
    args = parser.parse_args()
    root = args.root
    lock = (root / "service.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = dict(
        pid=os.getpid(),
        identity=identity(os.getpid()),
        state="starting",
        started=time.time(),
        events=[],
        active=None,
    )
    active = None

    def update(state, **extra):
        status.update(state=state, **extra)
        write(root / "service.json", status)

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"service signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def run(first, last, smoke=False, interruption=False):
        nonlocal active
        stamp = time.time_ns()
        logfile = root / f"service-step-{stamp}.log"
        log = logfile.open("w")
        cmd = [
            PYTHON,
            "-u",
            str(REPO / "scripts/campaign_dispatch.py"),
            "--root",
            str(root),
            "--first",
            str(first),
            "--last",
            str(last),
        ]
        if smoke:
            cmd.append("--smoke")
        active = subprocess.Popen(
            cmd, cwd=REPO, env=ENV, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        guardlog = (root / f"service-guard-{stamp}.log").open("w")
        guard = subprocess.Popen(
            [
                PYTHON,
                str(REPO / "scripts/campaign_guardian.py"),
                str(root),
                str(active.pid),
                identity(active.pid),
            ],
            cwd=REPO,
            env=ENV,
            stdout=guardlog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        update(
            "interrupt_check" if interruption else "qualifying" if smoke else "collecting",
            active=dict(
                pid=active.pid,
                first=first,
                last=last,
                smoke=smoke,
                guardian_pid=guard.pid,
                log=str(logfile),
            ),
        )
        triggered = False
        began = time.monotonic()
        while active.poll() is None:
            if (root / "STOP").exists():
                active.send_signal(signal.SIGTERM)
            if interruption and not triggered:
                recovery = json.loads((root / "recovery.json").read_text())
                if recovery.get("pid") == active.pid and recovery.get("active"):
                    ready = Path(recovery["active"]["attempt"]) / "load-ready.json"
                    if ready.exists():
                        active.send_signal(signal.SIGTERM)
                        triggered = True
                if time.monotonic() - began > 300:
                    active.send_signal(signal.SIGTERM)
                    raise RuntimeError("Interruption smoke never reached ready load")
            time.sleep(0.5)
        result = active.returncode
        active = None
        log.close()
        guardlog.close()
        event = dict(
            first=first,
            last=last,
            smoke=smoke,
            interruption=interruption,
            returncode=result,
            log=str(logfile),
            t=time.time(),
        )
        status["events"].append(event)
        recovery = json.loads((root / "recovery.json").read_text())
        if not recovery.get("clock_restore", {}).get("verified"):
            raise RuntimeError("Dispatcher did not verify restored clocks")
        if interruption:
            manifest = json.loads(
                (Path(recovery["active"]["attempt"]) / "manifest.json").read_text()
            )
            survivors = [p for p in manifest["owned"] if identity(p["pid"]) == p.get("identity")]
            if not triggered or result == 0 or survivors or manifest["complete"]:
                raise RuntimeError(f"Interruption check failed: {survivors}")
            write(
                root / "interruption-check.json",
                dict(
                    passed=True,
                    **event,
                    clock_restore=recovery["clock_restore"],
                    survivors=survivors,
                ),
            )
        update("step_finished", active=None)
        return result

    try:
        update("waiting_for_device")
        existing = json.loads((root / "queue.json").read_text())
        allow_background = background_allowed(existing)
        status["protocol_id"] = existing.get("protocol", {}).get("id", "strict-isolation-v1")
        status["background_policy"] = "observe" if allow_background else "reject"
        blocked = {
            r["condition"] + ":" + r["mode"]
            for r in existing["rows"]
            if r["status"] == "blocked_permissions"
        }
        if blocked:
            status["blocked_validation"] = {"E4": "ERR_NVGPUCTRPERM; privileged counters pending"}
        retries = {}
        while time.time() - status["started"] < 21600:
            if (root / "STOP").exists():
                update("stopped_by_request")
                return
            try:
                clients = holders()
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                update("waiting_for_device", device_error=repr(exc), active=None)
                time.sleep(30)
                continue
            if clients and not allow_background:
                update("waiting_for_device", gpu_holders=clients, active=None)
                time.sleep(10)
                continue
            if allow_background:
                status["background_holders"] = clients
            queue = json.loads((root / "queue.json").read_text())
            candidate = None
            for row in queue["rows"]:
                key = row["condition"] + ":" + row["mode"]
                if key not in queue.get("validation", {}) and key not in blocked:
                    candidate = row
                    break
            if candidate:
                key = candidate["condition"] + ":" + candidate["mode"]
                result = run(int(candidate["order"]), int(candidate["order"]), smoke=True)
                if result:
                    retries[key] = retries.get(key, 0) + 1
                    queue = json.loads((root / "queue.json").read_text())
                    error = queue.get("error", "")
                    attempt = (
                        Path(candidate["attempts"][-1]["directory"])
                        if candidate["attempts"]
                        else None
                    )
                    # Reload after the dispatcher appends its attempt.
                    current = next(r for r in queue["rows"] if r["order"] == candidate["order"])
                    if current["attempts"]:
                        attempt = Path(current["attempts"][-1]["directory"])
                    manifest_path = attempt / "manifest.json" if attempt else None
                    if manifest_path and manifest_path.exists():
                        capture = json.loads(manifest_path.read_text()).get("collector_start", {})
                        permission = "Insufficient privilege" in capture.get("stdout", "")
                    else:
                        permission = False
                    if permission:
                        for item in queue["rows"]:
                            if item["mode"] == "nsys":
                                blocked.add(item["condition"] + ":nsys")
                                item["status"] = "blocked_permissions"
                                item["blocker"] = (
                                    "Nsight GPU counters require root (ERR_NVGPUCTRPERM)"
                                )
                        status.setdefault("blocked_validation", {})["E4"] = (
                            "Nsight GPU counters require root (ERR_NVGPUCTRPERM)"
                        )
                        write(root / "queue.json", queue)
                        continue
                    transient = any(
                        term in error
                        for term in ("Foreign compute", "quiet", "timed out", "TimeoutExpired")
                    )
                    if not transient or retries[key] >= 3:
                        blocked.add(key)
                        status.setdefault("blocked_validation", {})[key] = error
                    else:
                        time.sleep(10)
                continue
            if not (root / "interruption-check.json").exists():
                run(41, 41, smoke=True, interruption=True)
                continue
            queue = json.loads((root / "queue.json").read_text())
            eligible = [
                r
                for r in queue["rows"]
                if r["status"] not in ("complete", "blocked_runtime")
                and r["condition"] + ":" + r["mode"] in queue.get("validation", {})
            ]
            if not eligible:
                update(
                    "finished_with_blockers"
                    if blocked or status.get("row_failures")
                    else "complete",
                    active=None,
                    blocked_validation=status.get("blocked_validation", {}),
                )
                break
            first = int(eligible[0]["order"])
            # Keep the original global order and let the dispatcher mark blocked rows.
            result = run(first, 94)
            if result:
                q = json.loads((root / "queue.json").read_text())
                if allow_background:
                    # Preserve infrastructure failures and continue other rows.
                    # Complete rows with failed requests are never retried here.
                    failed = next(
                        (
                            r
                            for r in q["rows"]
                            if r["status"] in ("running", "failed")
                            and r["attempts"]
                            and not r["attempts"][-1].get("smoke")
                        ),
                        None,
                    )
                    if failed is None or "STOP file" in q.get("error", ""):
                        update("blocked", error=q.get("error"))
                        return
                    failed.update(status="blocked_runtime", blocker=q.get("error"))
                    failed["attempts"][-1].update(
                        complete=False, ended=time.monotonic(), error=q.get("error")
                    )
                    status.setdefault("row_failures", {})[failed["order"]] = q.get("error")
                    write(root / "queue.json", q)
                    continue
                failed = next((r for r in q["rows"] if r["status"] == "running"), None)
                if failed is None:
                    update("blocked", error=q.get("error"))
                    return
                error = q.get("error", "")
                transient = any(
                    term in error
                    for term in ("Foreign compute", "quiet", "TimeoutExpired", "bounded")
                )
                if not transient:
                    update("blocked", error=error)
                    return
                # External activity invalidates the full matched block.
                block = failed["block"]
                experiment = failed["experiment"]
                for row in q["rows"]:
                    same_family = (
                        row["experiment"] in ("1", "3")
                        if experiment in ("1", "3")
                        else (row["experiment"] == experiment)
                    )
                    if row["block"] == block and same_family and row["mode"] == failed["mode"]:
                        for attempt in row["attempts"]:
                            if not attempt["smoke"] and attempt.get("complete"):
                                attempt.update(
                                    complete=False, exclusion="external-activity-in-block"
                                )
                        row["status"] = "pending_retry"
                write(root / "queue.json", q)
                time.sleep(10)
        else:
            update("bounded_wait_expired", active=None)
        subprocess.run(
            [PYTHON, str(REPO / "scripts/campaign_analyse.py"), "--root", str(root)],
            cwd=REPO,
            env=ENV,
            check=True,
        )
    except BaseException as exc:
        update("stopped", error=repr(exc))
        raise
    finally:
        if active is not None and active.poll() is None:
            active.send_signal(signal.SIGTERM)
            active.wait(timeout=60)
        status["finished"] = time.time()
        write(root / "service.json", status)


if __name__ == "__main__":
    main()
