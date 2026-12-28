"""Start a dispatcher and an independent recovery process with persistent logs."""

import argparse
import subprocess
import time
from pathlib import Path

from campaign_common import CAMPAIGN, ENV, PYTHON, REPO, identity, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=94)
    args = parser.parse_args()
    log = (args.root / f"dispatcher-{time.time_ns()}.log").open("w")
    process = subprocess.Popen(
        [
            PYTHON,
            "-u",
            str(REPO / "scripts/campaign_dispatch.py"),
            "--root",
            str(args.root),
            "--first",
            str(args.first),
            "--last",
            str(args.last),
        ],
        cwd=REPO,
        env=ENV,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    start = identity(process.pid)
    guard_log = (args.root / f"guardian-{process.pid}.log").open("w")
    guard = subprocess.Popen(
        [
            PYTHON,
            "-u",
            str(REPO / "scripts/campaign_guardian.py"),
            str(args.root),
            str(process.pid),
            start,
        ],
        cwd=REPO,
        env=ENV,
        stdout=guard_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    report = dict(
        pid=process.pid,
        identity=start,
        guardian_pid=guard.pid,
        log=log.name,
        root=str(args.root),
        first=args.first,
        last=args.last,
    )
    write(args.root / "launch.json", report)
    print(report)


if __name__ == "__main__":
    main()
