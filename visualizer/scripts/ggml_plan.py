"""Each ggml compute-buffer plan in an allocdebug llama-server log: peaks and largest tensors.

    uv run python visualizer/scripts/ggml_plan.py <run dir>/server.log [--top 3]

Reads a log written by ggml_alloc_trace.py with the allocdebug llama.cpp copy
(results/2026-12-18-memory-first-look/ggml-alloc-allocdebug.patch). With
GGML_ALLOC_REPLAN=1 the copy plans every graph, so each graph of a frame has its own plan.

A plan is the allocator lines followed by one `allocdebug_plan` line per buffer. The peak
is the allocator's high-water mark for that graph (the bytes the buffer must hold); the
reserved size is the largest peak since the buffer was created. Each plan is labelled
with the last event before it (reserve, warm-up, prompt batch, image).
"""

import argparse
import re
from pathlib import Path

ALLOC = re.compile(r"allocating (\S+) \((\d+) bytes\)")
PLAN = re.compile(
    r"allocdebug_plan: galloc=(\S+) nodes=(\d+) leafs=\d+ buffer=(\d+) type=(\S+) peak=(\d+)"
)
EVENT = re.compile(
    r"(sched_reserve: reserving|warming up|get_dummy_batch|task \d+ \| new prompt|"
    r"task \d+ \| cached n_tokens = \d+|decoding image batch|image decoded|prompt processing)"
)
MIB = 2**20


def plans(log: Path) -> list[dict]:
    out, allocs, event = [], [], "start"
    for line in log.read_text(errors="replace").splitlines():
        if m := EVENT.search(line):
            event = m.group(1)
        elif m := ALLOC.search(line):
            allocs.append((int(m.group(2)), m.group(1)))
        elif m := PLAN.search(line):
            galloc, nodes, buffer, kind, peak = m.groups()
            if buffer == "0":
                out.append({"galloc": galloc, "nodes": int(nodes), "event": event,
                            "buffers": {}, "largest": sorted(allocs, reverse=True)})  # fmt: skip
                allocs = []
            out[-1]["buffers"][kind] = int(peak)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", type=Path)
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    names = {}
    for i, p in enumerate(plans(args.log)):
        graph = names.setdefault(p["galloc"], f"graph allocator {len(names) + 1}")
        sizes = ", ".join(f"{k} {v / MIB:.2f} MiB" for k, v in p["buffers"].items())
        top = ", ".join(f"{n} {b / MIB:.2f}" for b, n in p["largest"][: args.top])
        print(f"{i:>2}  {graph}, {p['nodes']} nodes, after '{p['event']}': {sizes}")
        print(f"    largest tensors (MiB): {top}")


if __name__ == "__main__":
    main()
