"""Plan Nsight Compute launches for a bundle's top kernel groups (#19 Step 3). No root needed.

    uv run python visualizer/scripts/ncu_plan.py configs/frameglass_demo_20sm.toml <bundle dir> \
        [--top 10] [--out <bundle dir>/ncu/plan.json]

ncu selects launches by kernel name and launch number (--launch-skip), not by grid shape or
stream. A name like mul_mat_q runs at several shapes, first in the vision encoder and later
in the language model, so "the first two launches" would only ever give encoder launches.
This traces one llama-mtmd-cli frame (the program the ncu repeat runs) with nsys, lists the
launches of each name in order, and writes, for each of the bundle's top kernel groups
(name, grid, block; most time per frame first), the launch number of its first launch
in that program. `visualizer.capture --ncu-plan` then profiles exactly that launch.
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from harness import config as config_module  # noqa: E402
from harness.tiles import load_tiles  # noqa: E402
from visualizer.bundle import label_streams, read_kernels  # noqa: E402
from visualizer.capture import mtmd_command, nsys_environment  # noqa: E402


def top_groups(bundle_dir: Path, n: int) -> list[dict]:
    """The bundle's n kernel groups with the most time per traced frame."""
    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    k, names = bundle["kernels"], bundle["names"]
    frames = len({f for f in k["frame"] if f is not None}) or 1
    total: dict[str, float] = defaultdict(float)
    for i in range(len(k["name"])):
        if k["frame"][i] is None:  # launches outside the traced frames
            continue
        key = f"{names[k['name'][i]]['short']}|{k['blocks'][i]}|{k['threads'][i]}"
        total[key] += k["dur_us"][i]
    ranked = sorted(total.items(), key=lambda x: -x[1])[:n]
    return [{"group": key, "ms_per_frame": round(us / frames / 1e3, 2)} for key, us in ranked]


def trace_program(config, tile_png: bytes, work: Path) -> list[tuple]:
    image = work / "tile.png"
    image.write_bytes(tile_png)
    report = work / "plan"
    command = ["nsys", "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none",
               "--cpuctxsw=none", "--force-overwrite=true", f"--output={report}",
               *mtmd_command(config, image)]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True, env=os.environ)
    subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true",
                    f"--output={report}.sqlite", f"{report}.nsys-rep"],
                   check=True, capture_output=True)  # fmt: skip
    return read_kernels(sqlite3.connect(f"{report}.sqlite"))


def plan(groups: list[dict], kernels: list[tuple]) -> list[dict]:
    """For each group, the 0-based number of its first launch among launches of its name."""
    streams = label_streams(kernels)
    seen: dict[str, int] = defaultdict(int)
    first: dict[str, tuple[int, str, int]] = {}
    count: dict[str, int] = defaultdict(int)
    for k in kernels:
        name, blocks, threads = k[2], k[6], k[7]
        key = f"{name}|{blocks}|{threads}"
        if key not in first:
            first[key] = (seen[name], streams[k[4]], k[4])
        count[key] += 1
        seen[name] += 1
    out = []
    for g in groups:
        name = g["group"].split("|")[0]
        if g["group"] not in first:
            out.append(g | {"kernel": name, "skip": None, "why": "not launched by the program"})
            continue
        skip, label, stream = first[g["group"]]
        out.append(g | {"kernel": name, "skip": skip, "launches_in_program": count[g["group"]],
                        "stream": stream, "stream_label": label})  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--tile", default="00000")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = config_module.load(args.config)
    tiles, _ = load_tiles(config.tiles)
    tile = next((t for t in tiles if t.tile_id == args.tile), tiles[0])
    nsys_environment()
    with tempfile.TemporaryDirectory() as work:
        kernels = trace_program(config, tile.png, Path(work))
    rows = plan(top_groups(args.bundle, args.top), kernels)
    out = args.out or args.bundle / "ncu" / "plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tile": tile.tile_id, "groups": rows}, indent=2) + "\n")
    for r in rows:
        print(f"{r['group']:45s} {r['ms_per_frame']:9.2f} ms/frame  skip {r.get('skip')}  "
              f"{r.get('stream_label', r.get('why'))}")  # fmt: skip
    print(f"plan: {out}")


if __name__ == "__main__":
    main()
