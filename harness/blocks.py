"""Run the memory-isolation experiment step by step, in randomized blocks that can be resumed.

    uv run python -m harness.blocks CONFIG STEP --plan      # what would run, in order
    uv run python -m harness.blocks CONFIG STEP --submit    # queue it with gpuq, one job per part
    uv run python -m harness.blocks CONFIG STEP --part N    # run one part here (what the jobs do)

Steps (control-folder/plans/memory-isolation-motivation.md): g1 looks for an effect and measures
the machine, g2 repeats EdgePace's setting, caps tries traffic limits, g3 is the pilot, main is
the experiment. robots puts the VLAs next to a robot's own CPU work (control-folder/plans/
vla-robot-tests.md), and robots-check is one block of it. A block is every arm of one policy
once, in an order drawn from a fixed seed. A
part is what fits one queue job: some blocks of one policy, so that its model loads as rarely as
possible.

Running a part again runs only the cells that have no usable run yet: complete, not a
functional check, and with no foreign process on the GPU. When somebody else takes the GPU, a job
stops, and gpuq starts it again once the GPU is free (`--requeue`); `gpuq retry ID` does so by hand.
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

from harness import config as config_module
from harness.config import Config

PYTHON = [sys.executable, "-m"]
ARMS = ("A1", "A2", "A3", "A4", "A5", "A6")
POLICIES = ("llama", "pi05", "oft")
G1_BLOCKS = {"llama": 2, "pi05": 1, "oft": 1}
BLOCKS = {"g3": 2, "main": 10, "robots-check": 1, "robots": 10}
REQUEUES = 60  # how often a job may give way to somebody else
BLOCKS_PER_PART = 5
LOAD_MINUTES = {"pi05": 7.0, "oft": 2.0, "llama": 1.0}
CHANGEOVER_S = 30.0  # between two cells: preflight, samplers, warm-up
CURVES = "curves"


def in_random_order(items: list[str], *seed: object) -> list[str]:
    items = list(items)
    random.Random("-".join(map(str, seed))).shuffle(items)
    return items


def parts(config: Config, step: str) -> list[tuple[str, list[str]]]:
    """(policy, cells as ID@LABEL) of each part. The label says which block a run belongs to."""
    if step == "g1":
        by_policy = []
        for policy in POLICIES:
            ids = [c.id for c in config.cells if c.id.startswith("g1-") and c.policy == policy]
            cells = []
            for block in range(1, G1_BLOCKS[policy] + 1):  # there and back: drift cancels out
                order = ids if block % 2 else ids[::-1]
                cells += [f"{i}@b{block:02d}" for i in order]
            by_policy.append((policy, cells))
        return [*by_policy, (CURVES, [])]
    if step == "caps":
        return [("llama", [f"{c.id}@b01" for c in config.cells if c.id.startswith("caps-")])]
    if step == "g2":
        cells = []
        for block in range(1, 6):
            order = in_random_order(["g2-cameras", "g2-both"], step, block)
            cells += [f"{i}@b{block:02d}" for i in order]
        return [("llama", cells)]
    result = []
    robots = step.startswith("robots")
    for policy in POLICIES:
        kinds = "robot|perception|tracking"
        pattern = rf"{policy}-({kinds})-A\d" if robots else rf"{policy}-A\d.*"
        ids = [c.id for c in config.cells if re.fullmatch(pattern, c.id)]
        if not ids:
            continue
        blocks = []
        for n in range(1, BLOCKS[step] + 1):
            order = in_random_order(ids, step, policy, n)
            # One partition size after the other: changing it restarts the model.
            sizes = list(dict.fromkeys(config.cell(i).sms_per_tenant for i in order))
            order.sort(key=lambda i: sizes.index(config.cell(i).sms_per_tenant))
            blocks.append([f"{i}@b{n:02d}" for i in order])
        if step == "robots-check":
            blocks[0] += [f"{c.id}@b01" for c in config.cells
                          if c.id == f"{policy}-robot-capped-alone"]  # fmt: skip
        for first in range(0, len(blocks), BLOCKS_PER_PART):
            result.append((policy, sum(blocks[first : first + BLOCKS_PER_PART], [])))
    if robots:  # both models' first half before anyone's second: a short night still gives both
        halves = {p: [r for r in result if r[0] == p] for p in dict.fromkeys(p for p, _ in result)}
        result = [part for group in zip(*halves.values(), strict=True) for part in group]
    return result


def minutes(config: Config, policy: str, cells: list[str]) -> float:
    if policy == CURVES:
        return 30.0
    seconds = sum(
        cell.frames * cell.cadence_s + CHANGEOVER_S
        for cell in (config.cell(name.split("@")[0]) for name in cells)
    )
    sizes = [config.cell(name.split("@")[0]).sms_per_tenant for name in cells]
    loads = 1 + sum(a != b for a, b in pairwise(sizes))
    return seconds / 60 + loads * LOAD_MINUTES[policy]


def usable(manifest: dict, records: list[dict]) -> bool:
    """Whether a run counts: complete, on a GPU that nobody else used."""
    return bool(
        manifest.get("complete")
        and manifest.get("performance_eligible")
        and manifest.get("measurement_scope") == "screened"
        and not any(r["co_tenants"] for r in records)
        # Also between two requests, as harness.controller.others_used_gpu judges it.
        and not any(
            s.get("processes") for s in manifest.get("process_monitor", {}).get("samples", [])
        )
    )


def runs(folder: Path) -> dict[str, list[Path]]:
    """Every usable run under `folder`, by ID@LABEL, oldest first."""
    found: dict[str, list[Path]] = {}
    for path in sorted(folder.glob("*/manifest.json")):
        if not (path.parent / "records.jsonl").exists():  # g1's curves, or a skipped cell
            continue
        manifest = json.loads(path.read_text())
        records = [json.loads(line) for line in (path.parent / "records.jsonl").open()]
        if "label" in manifest and usable(manifest, records):
            found.setdefault(f"{manifest['cell_id']}@{manifest['label']}", []).append(path.parent)
    return found


def become(command: list[str]) -> None:
    """Run a module in place of this process.

    A stop signal then reaches the program that has clocks and MPS to restore. As a parent, this
    process would kill it a quarter of a second after Ctrl-C (subprocess.run does).
    """
    sys.stdout.flush()
    os.execv(sys.executable, [*PYTHON, *command])


def run_part(config_path: Path, folder: Path, policy: str, cells: list[str]) -> None:
    if policy == CURVES:
        out = folder / "curves"
        if list(folder.glob("curves*/complete")):
            print("curves: already measured")
            return
        attempt = 1 + len(list(folder.glob("curves*")))
        out = out if attempt == 1 else folder / f"curves-{attempt}"
        become(["harness.memory_curves", str(config_path), "--out", str(out)])
    done = runs(folder)
    todo = [cell for cell in cells if cell not in done]
    print(f"{policy}: {len(todo)} of {len(cells)} cells to run", flush=True)
    if todo:
        become(
            [
                "harness.controller",
                str(config_path),
                "--runs-dir",
                str(folder),
                "--stop-when-busy",
                "--cells",
                *todo,
            ]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("step", choices=["g1", "g2", "caps", *BLOCKS])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--submit", action="store_true")
    action.add_argument("--part", type=int)
    parser.add_argument("--policy", nargs="+", choices=[CURVES, *POLICIES], help="only these")
    args = parser.parse_args()
    config = config_module.load(args.config)
    folder = config.harness.runs_dir / args.step
    everything = parts(config, args.step)
    if args.part is not None:
        run_part(args.config, folder, *everything[args.part])
        return
    total = 0.0
    for number, (policy, cells) in enumerate(everything):
        if args.policy and policy not in args.policy:
            continue
        estimate = minutes(config, policy, cells)
        total += estimate
        print(f"part {number}: {policy}, about {estimate:.0f} min: {' '.join(cells)}")
        if args.submit:
            if cells:  # refuse now rather than when the GPU is free
                ids = sorted({name.split("@")[0] for name in cells})
                check = ["harness.controller", str(args.config), "--check", "--cells", *ids]
                subprocess.run([*PYTHON, *check], check=True)
            subprocess.run(
                [
                    sys.executable, str(Path(__file__).with_name("gpuq.py")), "submit",
                    "--name", f"memory-isolation-{args.step}-{policy}-{number}",
                    # The limit is there to stop a job that hangs, so leave room.
                    "--minutes", str(round(1.5 * estimate + 10)),
                    "--requeue", str(REQUEUES),
                    "--", *PYTHON, "harness.blocks", str(args.config.resolve()), args.step,
                    "--part", str(number),
                ],
                check=True,
            )  # fmt: skip
    print(f"total: about {total:.0f} min")


if __name__ == "__main__":
    main()
