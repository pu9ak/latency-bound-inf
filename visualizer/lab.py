"""LAB: pre-registered trials of one hypothesis about a captured frame (#17 "LAB", #43 step 9).

    uv run python -m visualizer.lab run lab/<trial>.toml       # runs only a committed trial
    uv run python -m visualizer.lab status lab/<trial>.toml
    uv run python -m visualizer.lab result lab/<trial>.toml

A trial file names a question, the evidence that raised it (captures, replays, results), the
conditions (cells of a config: the treatment and its controls), one measurement, the number
of independent repeats, the shuffle seed, and the predictions with their tolerances. Committing
the file is the pre-registration: `run` refuses a trial file that is not committed or has
uncommitted changes, and records the commit. It runs every (condition, repeat) pair once, in an
order shuffled with the seed, each as its own run with its own run ID; it resumes after an
interruption, and stops between runs when the GPU coordination file gets a new line starting
"Codex needs GPU". `result` computes the registered statistic (the mean over a condition's
repeats) and checks each prediction, also when it fails.

Measurement kinds:
  ncu-warm  one kernel group under Nsight Compute in a full-workload repeat of the cell, no
            cache flush (visualizer.capture --ncu-into, as root): the counter as the workload
            leaves the cache. metric: a column of visualizer.ncu (l2_hit_pct, time_ns, ...).

Trial records live in /data/projects/rohan/lab/<trial id>/: the trial file as run, plan.json
(the one group), runs.jsonl (one line per run: condition, repeat, order, run directory, exit,
times) and result.json.
"""

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

from visualizer.capture import REPO
from visualizer.ncu import read_group

LAB_DIR = Path("/data/projects/rohan/lab")
COORDINATION = Path("/home/pulak/Desktop/GPU_COORDINATION.md")
PYTHON = REPO / ".venv" / "bin" / "python"  # the interpreter the sudo rule allows


def load(path: Path) -> dict:
    trial = tomllib.loads(path.read_text())
    for key in ("id", "question", "config", "bundle", "measurement", "conditions", "predictions"):
        if key not in trial:
            raise SystemExit(f"{path}: missing {key!r}")
    names = [c["name"] for c in trial["conditions"]]
    for p in trial["predictions"]:
        for c in [p.get("condition"), p.get("a"), p.get("b")]:
            if c is not None and c not in names:
                raise SystemExit(f"{path}: prediction {p['name']!r} names unknown condition {c!r}")
    return trial


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


def registration(path: Path) -> str:
    """The commit that registered the trial file; refuses an uncommitted or changed file."""
    rel = path.resolve().relative_to(REPO)
    if git("ls-files", "--error-unmatch", str(rel)).returncode != 0:
        raise SystemExit(f"{rel}: not committed. Commit the trial (the pre-registration) first.")
    if git("diff", "--quiet", "HEAD", "--", str(rel)).returncode != 0:
        raise SystemExit(f"{rel}: has uncommitted changes. Commit them as an amendment first.")
    return git("log", "-1", "--format=%H", "--", str(rel)).stdout.strip()


def trial_dir(trial: dict) -> Path:
    return LAB_DIR / trial["id"]


def read_runs(trial: dict) -> list[dict]:
    path = trial_dir(trial) / "runs.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def schedule(trial: dict) -> list[tuple[str, int]]:
    pairs = [
        (c["name"], k)
        for c in trial["conditions"]
        for k in range(1, trial["measurement"]["repeats"] + 1)
    ]
    random.Random(trial["measurement"]["seed"]).shuffle(pairs)
    return pairs


def codex_asked(start_lines: int) -> bool:
    lines = COORDINATION.read_text().splitlines()[start_lines:]
    return any(line.startswith("Codex needs GPU") for line in lines)


def run_ncu_warm(trial: dict, condition: dict, repeat: int, plan: Path) -> tuple[int, str | None]:
    name = f"lab-{trial['id']}-{condition['name']}-r{repeat}"
    command = [
        "sudo", "-n", str(PYTHON), "-m", "visualizer.capture", trial["config"],
        "--cell", condition["cell"], "--name", name, "--ncu-into", trial["bundle"],
        "--ncu-mode", "warm", "--ncu-plan", str(plan),
        "--notes", f"lab trial {trial['id']}, condition {condition['name']}, repeat {repeat}",
    ]  # fmt: skip
    proc = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    subprocess.run(
        ["sudo", "-n", "/usr/bin/chown", "-R", "pulak:pulak", f"{trial['bundle']}"],
        capture_output=True,
    )
    out = None
    for line in proc.stdout.splitlines():
        if line.startswith("ncu repeat: "):
            out = line.removeprefix("ncu repeat: ").strip()
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-2000:] + proc.stderr[-2000:])
    return proc.returncode, out


def run(path: Path) -> None:
    trial = load(path)
    commit = registration(path)
    d = trial_dir(trial)
    d.mkdir(parents=True, exist_ok=True)
    (d / "trial.toml").write_text(path.read_text())
    m = trial["measurement"]
    if m["kind"] != "ncu-warm":
        raise SystemExit(f"measurement kind {m['kind']!r} is not implemented")
    plan_groups = json.loads(Path(m["plan"]).read_text())["groups"]
    group = next((g for g in plan_groups if g["group"] == m["group"]), None)
    if group is None:
        raise SystemExit(f"{m['plan']}: no group {m['group']!r}")
    plan = d / "plan.json"
    plan.write_text(json.dumps({"groups": [group], "from": m["plan"]}, indent=2) + "\n")
    done = {(r["condition"], r["repeat"]) for r in read_runs(trial) if r["exit"] == 0}
    conditions = {c["name"]: c for c in trial["conditions"]}
    start_lines = len(COORDINATION.read_text().splitlines())
    for order, (name, k) in enumerate(schedule(trial), start=1):
        if (name, k) in done:
            continue
        if codex_asked(start_lines):
            print("stopped: Codex asked for the GPU (coordination file)")
            return
        t0 = datetime.now().astimezone().isoformat(timespec="seconds")
        started = time.monotonic()
        print(f"[{t0}] {order}: {name} repeat {k}", flush=True)
        status, out = run_ncu_warm(trial, conditions[name], k, plan)
        record = {
            "condition": name, "cell": conditions[name]["cell"], "repeat": k, "order": order,
            "run_dir": out, "exit": status, "started": t0,
            "seconds": round(time.monotonic() - started, 1), "trial_commit": commit,
        }  # fmt: skip
        with (d / "runs.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"    exit {status}, {record['seconds']} s, {out}", flush=True)


def values(trial: dict) -> dict[str, list[dict]]:
    """The metric of each completed run, by condition (first profiled launch of the group)."""
    m = trial["measurement"]
    stem = "".join(c if c.isalnum() or c == "_" else "_" for c in m["group"])
    out: dict[str, list[dict]] = {c["name"]: [] for c in trial["conditions"]}
    for r in read_runs(trial):
        if r["exit"] != 0 or not r["run_dir"]:
            continue
        launches = read_group(Path(r["run_dir"]) / f"{stem}.raw.csv")
        value = launches[0].get(m["metric"]) if launches else None
        out[r["condition"]].append({"repeat": r["repeat"], "run": Path(r["run_dir"]).name,
                                    "value": value})  # fmt: skip
    return out


def result(path: Path, write: bool = True) -> dict:
    trial = load(path)
    m = trial["measurement"]
    by_condition = values(trial)
    means = {}
    for name, rows in by_condition.items():
        got = [r["value"] for r in rows if r["value"] is not None]
        means[name] = statistics.fmean(got) if len(got) == m["repeats"] else None
    checks = []
    for p in trial["predictions"]:
        if p["kind"] == "range":
            stat = means[p["condition"]]
            label = f"mean {p['condition']}"
        else:  # difference
            a, b = means[p["a"]], means[p["b"]]
            stat = a - b if a is not None and b is not None else None
            label = f"mean {p['a']} - mean {p['b']}"
        if stat is None:
            verdict = "incomplete"
        else:
            verdict = "met" if p["low"] <= stat <= p["high"] else "not met"
        checks.append({"name": p["name"], "statistic": label, "value": stat,
                       "low": p["low"], "high": p["high"], "verdict": verdict})  # fmt: skip
    out = {
        "trial": trial["id"], "metric": m["metric"], "group": m["group"],
        "registered_repeats": m["repeats"], "values": by_condition, "means": means,
        "predictions": checks,
        "runs": read_runs(trial),
    }  # fmt: skip
    if write:
        (trial_dir(trial) / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def print_result(path: Path) -> None:
    r = result(path)
    print(f"trial {r['trial']}: {r['metric']} of {r['group']}, {r['registered_repeats']} repeats")
    for name, rows in r["values"].items():
        vals = ", ".join(f"{x['value']:.2f}" for x in rows if x["value"] is not None)
        mean = r["means"][name]
        print(f"  {name:20} [{vals}]  mean {mean:.2f}" if mean is not None else
              f"  {name:20} [{vals}]  incomplete")  # fmt: skip
    for c in r["predictions"]:
        value = f"{c['value']:.2f}" if c["value"] is not None else "-"
        print(f"  {c['name']}: {c['statistic']} = {value} (registered {c['low']} to "
              f"{c['high']}): {c['verdict']}")  # fmt: skip


def status(path: Path) -> None:
    trial = load(path)
    runs = read_runs(trial)
    done = {(r["condition"], r["repeat"]) for r in runs if r["exit"] == 0}
    for order, (name, k) in enumerate(schedule(trial), start=1):
        mark = "done" if (name, k) in done else "to run"
        print(f"{order:2d}. {name} repeat {k}: {mark}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["run", "status", "result"])
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    {"run": run, "status": status, "result": print_result}[args.action](args.trial)


if __name__ == "__main__":
    main()
