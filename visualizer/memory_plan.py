"""ggml compute-buffer plans from an allocdebug llama-server log, for the #19 block map.

    uv run python -m visualizer.memory_plan RUN_DIR/server.log --out BUNDLE_DIR

The allocdebug llama.cpp copy (results/2026-12-18-memory-first-look/ggml-alloc-allocdebug.patch)
logs every allocation and free of the graph allocator, tagged with the buffer (`talloc=`),
and one `allocdebug_plan` line per buffer when a graph's plan is done. With
GGML_ALLOC_REPLAN=1 every graph of a frame gets its own plan.

Writes, next to a capture's other files:
- memory_events.csv: #19's raw event format, one row per allocation, free or in-place
  reuse: plan, t (event index inside the plan), block, bytes, op (alloc, free, reuse: the
  block "parent -> child" passes to an operation that writes in place), owner (buffer
  type), source, offset, chunk.
- memory_plan.json: the same plans for the viewer: per plan its context (start-up, which
  request, which batch), and per buffer the peak, the reserved size and every block's
  [name, offset, bytes, t_alloc, t_free or null].

What it is: the allocator's plan, measured from its own log, in a separate run of the same
model, tile and prompt. It says where each tensor lives and for how long, in plan order (the
order of the graph's nodes), not in wall time, and not which bytes the kernels touch.
"""

import argparse
import csv
import json
import re
from pathlib import Path

ALLOC = re.compile(
    r"\[talloc=(\S+)\] allocating (\S+) \((\d+) bytes\) - .*?block \d+, offset (\d+), chunk (\d+)"
)
FREE = re.compile(
    r"\[talloc=(\S+)\] freeing (\S+) at \{chunk=(\d+), offset=(\d+)\} \((\d+) bytes\)"
)
# an operation that writes its result into its input's memory: the block changes name
REUSE = re.compile(r"reusing (?:view )?parent (\S+)(?: \(\S+\))? for (\S+)")
PLAN = re.compile(
    r"allocdebug_plan: galloc=(\S+) nodes=(\d+) leafs=\d+ buffer=(\d+) type=(\S+) peak=(\d+) "
    r"no_alloc=\d+ talloc=(\S+)"
)
CONTEXT = [
    (re.compile(r"load_model: \[mtmd\]|clip_model_loader"), "start-up: vision encoder load"),
    (re.compile(r"sched_reserve: reserving"), "start-up: language model reserve"),
    (re.compile(r"get_dummy_batch"), "start-up: vision encoder warm-up"),
    (
        re.compile(r"task (\d+) \| cached n_tokens = (\d+)"),
        "request {0}: prompt batch after {1} tokens",
    ),
    (re.compile(r"task (\d+) \| encoding mtmd"), "request {0}: image through the vision encoder"),
    (re.compile(r"decoding image batch"), "{task}: image tokens through the language model"),
    (re.compile(r"image decoded"), "{task}: text after the image"),
]
TASK = re.compile(r"task (\d+) \|")
SOURCE = "ggml allocator plan (allocdebug log)"


def parse(log: Path) -> list[dict]:
    plans, pending, context, task = [], [], "start", None
    for line in log.read_text(errors="replace").splitlines():
        if m := ALLOC.search(line):
            talloc, name, size, offset, chunk = m.groups()
            pending.append(("alloc", talloc, name, int(size), int(offset), int(chunk), None))
            continue
        if m := FREE.search(line):
            talloc, name, chunk, offset, size = m.groups()
            pending.append(("free", talloc, name, int(size), int(offset), int(chunk), None))
            continue
        if m := REUSE.search(line):
            parent, child = m.groups()
            pending.append(("reuse", None, parent, 0, None, None, child))
            continue
        if m := PLAN.search(line):
            galloc, nodes, index, kind, peak, talloc = m.groups()
            if index == "0":
                plans.append({"galloc": galloc, "nodes": int(nodes), "context": context,
                              "task": task, "buffers": {}, "events": pending})  # fmt: skip
                pending = []
            plans[-1]["buffers"][talloc] = {"type": kind, "peak": int(peak)}
            continue
        if m := TASK.search(line):
            task = int(m.group(1))
        for pattern, label in CONTEXT:
            if m := pattern.search(line):
                context = label.format(*m.groups(), task=f"request {task}")
                break
    return plans


def blocks(events: list[tuple], talloc: str) -> tuple[list[list], int]:
    """Each block of one buffer as [names, offset, bytes, t_alloc, t_free or None].

    names is "a → b → c" when operations reused the block in place (a label, best effort);
    t_free is None for a block the plan never frees (graph inputs and outputs)."""
    # A block keeps its address until it is freed, also when an operation reuses it in place,
    # so frees match by address (chunk, offset). Names only label blocks: they repeat inside
    # a graph (two "norm-0" tensors), so a reuse names the most recent live block of that name.
    at: dict[tuple[int, int], int] = {}  # address -> index into out
    named: dict[str, list[int]] = {}  # name -> indices into out, live ones last
    out = []
    for t, (op, owner, name, size, offset, chunk, child) in enumerate(events):
        if op == "reuse":
            for i in reversed(named.get(name, [])):
                if out[i][4] is None:
                    out[i][0] += f" → {child}"
                    named.setdefault(child, []).append(i)
                    break
            continue
        if owner != talloc:
            continue
        if op == "alloc":
            at[(chunk, offset)] = len(out)
            named.setdefault(name, []).append(len(out))
            out.append([name, offset, size, t, None])
        elif (chunk, offset) in at:
            out[at.pop((chunk, offset))][4] = t
    return out, len(events)


def roles(plans: list[dict]) -> dict[str, str]:
    """Which graph allocator is the vision encoder and which the language model."""
    named = {}
    for p in plans:
        if "vision encoder" in p["context"] or "image through" in p["context"]:
            named.setdefault(p["galloc"], "vision encoder")
        elif "language model" in p["context"] or "prompt batch" in p["context"]:
            named.setdefault(p["galloc"], "language model")
    return named


def viewer_plans(plans: list[dict], run: str) -> dict:
    role = roles(plans)
    reserved: dict[str, int] = {}
    out = []
    for i, p in enumerate(plans):
        buffers = []
        for talloc, b in p["buffers"].items():
            reserved[talloc] = max(reserved.get(talloc, 0), b["peak"])
            rows, steps = blocks(p["events"], talloc)
            buffers.append({"type": b["type"], "peak": b["peak"], "reserved": reserved[talloc],
                            "blocks": rows})  # fmt: skip
        out.append({"id": i, "graph": role.get(p["galloc"], f"graph allocator {p['galloc']}"),
                    "nodes": p["nodes"], "context": p["context"], "task": p["task"],
                    "steps": len(p["events"]), "buffers": buffers})  # fmt: skip
    return {"source": SOURCE, "run": run, "time_axis": "plan step (graph node order)",
            "plans": out}  # fmt: skip


def write(plans: list[dict], out: Path, run: str) -> None:
    with (out / "memory_events.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plan", "t", "block", "bytes", "op", "owner", "source", "offset", "chunk"])
        for i, p in enumerate(plans):
            types = {t: b["type"] for t, b in p["buffers"].items()}
            for t, (op, talloc, name, size, offset, chunk, child) in enumerate(p["events"]):
                block = f"{name} -> {child}" if op == "reuse" else name
                owner = types.get(talloc, talloc) if talloc else ""
                w.writerow([i, t, block, size, op, owner, SOURCE, offset, chunk])
    (out / "memory_plan.json").write_text(json.dumps(viewer_plans(plans, run)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="a capture folder (bundle dir)")
    args = parser.parse_args()
    plans = parse(args.log)
    write(plans, args.out, str(args.log.parent))
    for i, p in enumerate(plans):
        sizes = ", ".join(f"{b['type']} {b['peak'] / 2**20:.2f} MiB" for b in p["buffers"].values())
        print(f"{i:>2} {p['context']}: {sizes}")


if __name__ == "__main__":
    main()
