"""Kernel order across traced runs (#17 perturbation check): one frame's launch sequence, overall
and within each stream, compared across bundles.

    uv run python visualizer/scripts/kernel_order.py --frame 2 <bundle dir> [<bundle dir> ...]

Each launch is name|grid|block; a sequence is printed as a short hash and a length. Launches on
different streams can interleave differently from run to run, so the overall start order and the
order within each stream are reported apart.
"""

import argparse
import hashlib
import json
from pathlib import Path


def digest(items: list[str]) -> str:
    return f"{hashlib.sha256(chr(10).join(items).encode()).hexdigest()[:12]} ({len(items)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--frame", type=int, default=2)
    args = parser.parse_args()
    overall, per_stream = {}, {}
    for d in args.bundles:
        b = json.loads((d / "bundle.json").read_text())
        k, names = b["kernels"], b["names"]
        rows = sorted(
            (k["start_us"][i], b["streams"].get(str(k["stream"][i]), str(k["stream"][i])),
             f"{names[k['name'][i]]['short']}|{k['blocks'][i]}|{k['threads'][i]}")
            for i in range(len(k["frame"])) if k["frame"][i] == args.frame
        )  # fmt: skip
        overall[d.name] = digest([n for _, _, n in rows])
        streams = sorted({s for _, s, _ in rows})
        per_stream[d.name] = {s: digest([n for _, t, n in rows if t == s]) for s in streams}
        print(f"{d.name}: overall {overall[d.name]}; " + "; ".join(
            f"{s} {h}" for s, h in per_stream[d.name].items()))  # fmt: skip
    print(f"overall start order identical across runs: {len(set(overall.values())) == 1}")
    same = len({json.dumps(v, sort_keys=True) for v in per_stream.values()}) == 1
    print(f"order within each stream identical across runs: {same}")


if __name__ == "__main__":
    main()
