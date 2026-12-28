"""Own the campaign after takeover, including retrying external-activity blockers."""

import fcntl
import json
import os
import signal
import subprocess
import time

from campaign_common import CAMPAIGN, ENV, PYTHON, REPO, background_allowed, identity, sha, write


def transient(error):
    return any(
        term in str(error).lower()
        for term in (
            "foreign compute",
            "quiet",
            "timeoutexpired",
            "timed out",
            "bounded wait",
        )
    )


def main():
    lock = (CAMPAIGN / "takeover.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    journal = dict(
        pid=os.getpid(),
        identity=identity(os.getpid()),
        started=started,
        state="following_service",
        restarts=[],
        active=None,
    )
    env = dict(ENV, PATH=str(CAMPAIGN / "profiler-bin") + ":" + os.environ["PATH"])
    current = None
    reset_pid = None

    def update(state, **extra):
        journal.update(state=state, updated=time.time(), **extra)
        write(CAMPAIGN / "takeover.json", journal)

    def interrupt(signum, frame):
        raise KeyboardInterrupt("Takeover supervisor interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        while time.time() - started < 28800:
            service = json.loads((CAMPAIGN / "service.json").read_text())
            queue = json.loads((CAMPAIGN / "queue.json").read_text())
            complete = sum(r["status"] == "complete" for r in queue["rows"])
            alive = identity(service["pid"]) == service.get("identity")
            if (CAMPAIGN / "STOP").exists():
                # The running service handles STOP and verifies its own cleanup.
                update("stop_requested", active=service if alive else None, complete_rows=complete)
                return
            if alive:
                blocked = list(service.get("blocked_validation", {}).values())
                if (
                    blocked
                    and all(transient(reason) for reason in blocked)
                    and service["state"] == "waiting_for_device"
                    and not service.get("active")
                ):
                    # Reset the service's per-condition retry budget only while
                    # it owns no dispatcher or measurement. No accepted row changes.
                    reset_pid = service["pid"]
                    os.kill(reset_pid, signal.SIGTERM)
                    update(
                        "resetting_transient_blockers",
                        active=None,
                        complete_rows=complete,
                        reset_reasons=blocked,
                    )
                    time.sleep(2)
                    continue
                update(
                    "following_service",
                    active=dict(
                        pid=service["pid"], state=service["state"], step=service.get("active")
                    ),
                    complete_rows=complete,
                )
                time.sleep(10)
                continue
            if complete == len(queue["rows"]) == 94:
                summary = json.loads((CAMPAIGN / "analysis/summary.json").read_text())
                if summary.get("complete_rows") != 94:
                    subprocess.run(
                        [
                            PYTHON,
                            str(REPO / "scripts/campaign_analyse.py"),
                            "--root",
                            str(CAMPAIGN),
                        ],
                        cwd=REPO,
                        env=env,
                        check=True,
                    )
                update(
                    "complete",
                    active=None,
                    complete_rows=94,
                    analysis=str(CAMPAIGN / "analysis/summary.json"),
                )
                return
            if background_allowed(queue) and service["state"] in (
                "complete",
                "finished_with_blockers",
            ):
                update(
                    "finished_with_blockers",
                    active=None,
                    complete_rows=complete,
                    evidence_scope="background-observational",
                    reasons=service.get("blocked_validation", {}),
                    row_failures=service.get("row_failures", {}),
                )
                return
            reasons = list(service.get("blocked_validation", {}).values())
            if service.get("error") and service["pid"] != reset_pid:
                reasons.append(service["error"])
            permanent = [reason for reason in reasons if not transient(reason)]
            if permanent:
                update("blocked", active=None, complete_rows=complete, reasons=permanent)
                return
            recovery = json.loads((CAMPAIGN / "recovery.json").read_text())
            if not recovery.get("finished") or not recovery.get("clock_restore", {}).get(
                "verified"
            ):
                update(
                    "blocked",
                    active=None,
                    complete_rows=complete,
                    reasons=["Previous dispatcher cleanup has not been verified"],
                )
                return
            subprocess.run(
                ["sudo", "-n", "/usr/local/sbin/lbi-campaign-nsys", "check"],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            if sha("/usr/local/sbin/lbi-campaign-nsys") != sha(
                REPO / "setup/campaign_nsys_root.py"
            ):
                raise RuntimeError("Installed profiler helper differs from recorded source")
            logpath = CAMPAIGN / f"service-continuation-{time.time_ns()}.log"
            with logpath.open("w") as log:
                current = subprocess.Popen(
                    [PYTHON, "-u", str(REPO / "scripts/campaign_service.py")],
                    cwd=REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            event = dict(
                pid=current.pid,
                identity=identity(current.pid),
                log=str(logpath),
                started=time.time(),
                previous_state=service["state"],
                reasons=reasons,
            )
            journal["restarts"].append(event)
            write(CAMPAIGN / "service-launch.json", event)
            update("restarting_service", active=event, complete_rows=complete)
            # Allow the replacement service to acquire its lock and publish its identity.
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if current.poll() is not None:
                    raise RuntimeError("Replacement service exited: " + logpath.read_text()[-2000:])
                if json.loads((CAMPAIGN / "service.json").read_text())["pid"] == current.pid:
                    break
                time.sleep(0.2)
            else:
                raise RuntimeError("Replacement service did not initialize")
        update("time_limit", active=None, reasons=["Eight-hour takeover supervision limit"])
    except BaseException as exc:
        update("supervisor_stopped", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
