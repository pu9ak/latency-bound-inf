"""PyTorch caching-allocator history -> #19 memory files (the PyTorch adapter, #19 Step 4).

    uv run python -m visualizer.torch_memory <bundle dir>

The capture worker records `torch.cuda.memory._record_memory_history` from the end of the
warm-up to the end of the traced frames (`capture --memory-history`) and saves the snapshot as
memory_snapshot.pickle. This writes, next to it:

- memory_events.csv: one row per allocator event, the #19 format. Columns: t (seconds from the
  first traced frame's send, wall clock), frame (traced frame in flight, or empty), block
  (address), bytes, op (reserve, alloc, free, unreserve), owner (the first Python frame outside
  torch that asked for the memory), source, stream.
- memory_plan.json: one "plan" per traced frame for the viewer's block map: the blocks allocated
  while the frame was in flight, placed at their address inside the allocator's segments
  (segments laid end to end in address order), from allocation to free in allocator-event
  order. A block still held when the frame ends is "kept".

Raw input: memory_snapshot.pickle (pickle of torch's snapshot dict). Reading it needs no torch.
"""

import argparse
import csv
import json
import pickle
from pathlib import Path

SOURCE = "torch.cuda.memory._record_memory_history (PyTorch caching allocator)"
OPS = {"segment_alloc": "reserve", "alloc": "alloc", "free_completed": "free",
       "segment_free": "unreserve"}  # fmt: skip
TORCH_PATH = ("/torch/", "/site-packages/torch")


def owner(frames: list[dict]) -> str:
    for f in frames or []:
        name = f.get("filename", "")
        if not any(p in name for p in TORCH_PATH):
            return f"{name.split('/site-packages/')[-1]}:{f.get('line')}:{f.get('name')}"
    return ""


def frame_windows(bundle_dir: Path) -> list[tuple[int, float, float]]:
    out = []
    for line in (bundle_dir / "frames.jsonl").read_text().splitlines():
        f = json.loads(line)
        if f.get("t_send_wall_s") is not None and f.get("t_done_wall_s") is not None:
            out.append((f["i"], f["t_send_wall_s"], f["t_done_wall_s"]))
    return out


def segment_layout(snapshot: dict, events: list[dict]) -> list[tuple[int, int, int]]:
    """(address, size, compact offset) for every segment seen, in address order."""
    segments = {s["address"]: s["total_size"] for s in snapshot.get("segments", [])}
    for e in events:
        if e["action"] in ("segment_alloc", "segment_free"):
            segments.setdefault(e["addr"], e["size"])
    layout, offset = [], 0
    for address in sorted(segments):
        layout.append((address, segments[address], offset))
        offset += segments[address]
    return layout


def compact(layout: list[tuple[int, int, int]], address: int) -> int | None:
    for start, size, offset in layout:
        if start <= address < start + size:
            return offset + address - start
    return None


def convert(snapshot: dict, windows: list[tuple[int, float, float]]) -> tuple[list, dict]:
    events = [e for trace in snapshot["device_traces"] for e in trace]
    events.sort(key=lambda e: e["time_us"])
    t0 = windows[0][1] if windows else (events[0]["time_us"] / 1e6 if events else 0.0)

    def in_frame(t: float) -> int | None:
        return next((i for i, a, b in windows if a <= t <= b), None)

    rows = []
    for e in events:
        if e["action"] not in OPS:
            continue
        t = e["time_us"] / 1e6
        frame = in_frame(t)
        rows.append({
            "t": round(t - t0, 6), "frame": "" if frame is None else frame,
            "block": hex(e["addr"]), "bytes": e["size"], "op": OPS[e["action"]],
            "owner": owner(e.get("frames")), "source": SOURCE, "stream": e.get("stream"),
        })  # fmt: skip
    layout = segment_layout(snapshot, events)
    reserved = sum(size for _, size, _ in layout)
    plans = []
    for i, a, b in windows:
        inside = [e for e in events if a <= e["time_us"] / 1e6 <= b and e["action"] in OPS]
        live: dict[int, list] = {}
        blocks, held, peak = [], 0, 0
        for step, e in enumerate(inside):
            if e["action"] == "alloc":
                block = [owner(e.get("frames")) or "alloc", compact(layout, e["addr"]), e["size"],
                         step, None]  # fmt: skip
                live[e["addr"]] = block
                blocks.append(block)
                held += e["size"]
                peak = max(peak, held)
            elif e["action"] == "free_completed" and e["addr"] in live:
                live.pop(e["addr"])[4] = step
                held -= e["size"]
        plans.append({
            "id": i, "graph": "PyTorch caching allocator", "nodes": len(inside),
            "context": f"traced frame {i}: {len(blocks)} allocations while it was in flight",
            "task": None, "steps": len(inside),
            "buffers": [{"type": "CUDA", "peak": peak, "reserved": reserved,
                         "blocks": [b for b in blocks if b[1] is not None]}],
        })  # fmt: skip
    plan = {"source": SOURCE, "run": "this capture",
            "time_axis": "allocator event order within the frame", "plans": plans}  # fmt: skip
    return rows, plan


def write(bundle_dir: Path) -> tuple[int, int]:
    snapshot = pickle.loads((bundle_dir / "memory_snapshot.pickle").read_bytes())
    rows, plan = convert(snapshot, frame_windows(bundle_dir))
    with (bundle_dir / "memory_events.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["t", "frame", "block", "bytes", "op", "owner", "source", "stream"]
        )
        writer.writeheader()
        writer.writerows(rows)
    (bundle_dir / "memory_plan.json").write_text(json.dumps(plan) + "\n")
    return len(rows), len(plan["plans"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle_dir", type=Path)
    args = parser.parse_args()
    events, plans = write(args.bundle_dir)
    print(f"{events} allocator events, {plans} frame plans -> {args.bundle_dir}")


if __name__ == "__main__":
    main()
