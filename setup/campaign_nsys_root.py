#!/usr/bin/python3 -I
"""Privileged Nsight entry point; install root-owned before granting sudo access."""

import json
import os
import pwd
import re
import stat
import subprocess
import sys
from pathlib import Path

NSYS = "/opt/nvidia/nsight-systems/2026.3.1/target-linux-sbsa-armv8/nsys"
REPO = Path("/home/pulak/Desktop/thor-four-experiments")
ROOT = REPO.parent / "thor-four-experiments-campaign"
PYTHON = "/data/projects/pulak/envs/lerobot/bin/python"
SHIM = ROOT / "profiler-bin"
USER = "pulak"
SESSION = re.compile(r"four[0-9]+r(7[1-9]|8[0-9]|9[0-4])")
ATTEMPT = re.compile(r"(07[1-9]|08[0-9]|09[0-4])-[0-9]+")


def option(value, prefix):
    if not value.startswith(prefix):
        raise ValueError("Expected " + prefix)
    return value[len(prefix) :]


def session(value, prefix="--session="):
    name = option(value, prefix)
    if not SESSION.fullmatch(name):
        raise ValueError("Only E4 campaign sessions are allowed")
    return name


def attempt(path, filename):
    p = Path(path)
    if p.name != filename or not ATTEMPT.fullmatch(p.parent.name):
        raise ValueError("Expected an E4 attempt path")
    if p.parent.parent != ROOT / "attempts" or p.parent.resolve() != p.parent:
        raise ValueError("Attempt must be inside the campaign without symlinks")
    if p.is_symlink():
        raise ValueError("Symlink output is not allowed")
    return p.parent


def build(args):
    """Validate all arguments before any privileged operation."""
    if not args:
        raise ValueError("Missing action")
    action = args[0]
    if action == "check" and len(args) == 1:
        return [NSYS, "--version"], None, None
    if action == "launch" and len(args) == 7:
        name = session(args[1], "--session-new=")
        if args[2:6] != [
            "--trace=cuda-sw,nvtx,osrt",
            PYTHON,
            "-u",
            str(REPO / "scripts/campaign_row.py"),
        ]:
            raise ValueError("Only the fixed campaign worker may be launched")
        directory = attempt(args[6], "job.json")
        if int(directory.name.split("-")[0]) != int(SESSION.fullmatch(name)[1]):
            raise ValueError("Session row differs from job row")
        env = {
            "HOME": "/home/pulak",
            "USER": USER,
            "LOGNAME": USER,
            "PATH": str(SHIM) + ":/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
            "PYTHONPATH": str(REPO) + ":/home/pulak/Desktop/thor-harness-review/dataset-deps",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_XET": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        command = [
            NSYS,
            "launch",
            "--run-as=" + USER,
            "--env-var=" + ",".join(k + "=" + v for k, v in env.items()),
            *args[1:],
        ]
        return command, directory, name
    if action == "start" and len(args) == 8:
        name = session(args[1])
        directory = attempt(option(args[2], "--output="), "profile")
        if int(directory.name.split("-")[0]) != int(SESSION.fullmatch(name)[1]):
            raise ValueError("Session row differs from output row")
        if args[3:] != [
            "--sample=none",
            "--cpuctxsw=process-tree",
            "--gpuctxsw=true",
            "--gpu-metrics-devices=all",
            "--soc-metrics=true",
        ]:
            raise ValueError("Unexpected counter options")
        return [NSYS, *args], directory, name
    if action == "stop" and len(args) == 2:
        name = session(args[1])
        return [NSYS, *args], None, name
    raise ValueError("Unsupported profiler operation")


def main():
    command, directory, name = build(sys.argv[1:])
    if os.geteuid() != 0 or os.environ.get("SUDO_USER") != USER:
        raise SystemExit("Invoke this helper through sudo as pulak")
    account = pwd.getpwnam(USER)
    environment = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME="/root", LANG="C.UTF-8")
    action = sys.argv[1]
    if action == "launch":
        with (directory / "privileged-collector.json").open("x") as stream:
            json.dump(dict(command=command, collector_uid=0, workload_user=USER), stream, indent=2)
        os.chown(directory / "privileged-collector.json", account.pw_uid, account.pw_gid)
    try:
        result = subprocess.run(command, env=environment, cwd=REPO, check=False)
    finally:
        if action == "launch":
            subprocess.run(
                [NSYS, "shutdown", "--session=" + name],
                env=environment,
                cwd=REPO,
                timeout=60,
                check=False,
            )
            for file in directory.glob("profile.*"):
                try:
                    fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                except (FileNotFoundError, OSError):
                    continue
                try:
                    if stat.S_ISREG(os.fstat(fd).st_mode):
                        os.fchown(fd, account.pw_uid, account.pw_gid)
                finally:
                    os.close(fd)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
