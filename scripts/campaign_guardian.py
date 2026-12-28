"""Independent recovery if a dispatcher disappears or exceeds six hours."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from campaign_common import BACKUP, identity, settings, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("pid", type=int)
    parser.add_argument("start")
    args = parser.parse_args()
    began, state, known = time.monotonic(), {}, {}
    while identity(args.pid) == args.start and time.monotonic() - began < 21600:
        try:
            state = json.loads((args.root / "recovery.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(1)
            continue
        if state.get("pid") != args.pid:
            time.sleep(1)
            continue
        active = state.get("active")
        if active:
            known[active["pid"]] = active["identity"]
            manifest = Path(active["attempt"]) / "manifest.json"
            if manifest.exists():
                info = json.loads(manifest.read_text())
                for item in info.get("owned", []):
                    if item.get("identity"):
                        known[item["pid"]] = item["identity"]
        if state.get("finished") and state.get("clock_restore", {}).get("verified"):
            write(args.root / "guardian.json", dict(status="normal-completion"))
            return
        time.sleep(1)
    latest = json.loads((args.root / "recovery.json").read_text())
    if latest.get("pid") != args.pid:
        return
    if latest.get("finished") and latest.get("clock_restore", {}).get("verified"):
        write(args.root / "guardian.json", dict(status="normal-completion"))
        return
    state = latest
    report = dict(status="recovery", runner_pid=args.pid, killed=[])
    if state.get("pid") != args.pid:
        write(args.root / "guardian.json", dict(status="runner-ended-before-initialization"))
        return
    if identity(args.pid) == args.start:
        os.kill(args.pid, signal.SIGTERM)
        time.sleep(5)
    for pid, start in known.items():
        if identity(pid) == start:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    time.sleep(15)
    for pid, start in known.items():
        if identity(pid) == start:
            os.kill(pid, signal.SIGKILL)
            report["killed"].append(pid)
    if state.get("clock_change_attempted") and sha(BACKUP) == state.get("backup_sha256"):
        answer = subprocess.run(
            ["sudo", "-n", "/usr/bin/jetson_clocks", "--restore", str(BACKUP)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        report["clock_restore"] = dict(
            returncode=answer.returncode,
            stdout=answer.stdout,
            stderr=answer.stderr,
            verified=answer.returncode == 0 and settings() == state["initial_settings"],
        )
    write(args.root / "guardian.json", report)


if __name__ == "__main__":
    main()
