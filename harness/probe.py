"""DESIGN.md section 2, tasks 2 and 3: a handful of requests by hand, before any cell.

    uv run python -m harness.probe configs/stack_a.toml [--n 10] [--tiles DIR]

Starts the engine from the config, sends each tile once with the config's
prompt with max_tokens = 1 (what the cells will do), then sends them all again
with 4 tokens (to see what the model wanted to say), and prints per request: the
one-token answer verbatim, whether it is one of the configured labels, the
client latency, and the engine's prompt_ms. Ends with the spread of
latencies after the first request and a verdict on the one-token rule.
"""

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path

from harness import config as config_module
from harness.config import TilesConfig
from harness.serving import ENGINES, make_client, make_engine, select
from harness.tiles import load_tiles
from harness.workload import label_problem


def expected_labels(tiles_dir: Path) -> dict[str, str]:
    """keep/drop per tile from the SCL fractions in index.csv, if present."""
    index = tiles_dir / "index.csv"
    if not index.exists():
        return {}
    with index.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or "cloud_fraction" not in rows[0]:
        return {}
    return {
        r["tile_id"]: (
            "drop"
            if float(r["cloud_fraction"]) > 0.5 or float(r["water_fraction"]) > 0.5
            else "keep"
        )
        for r in rows
    }


async def probe(args: argparse.Namespace) -> None:
    config = config_module.load(args.config)
    tiles_config = TilesConfig(args.tiles, config.tiles.synthetic_count, config.tiles.image_size)
    tiles, source = load_tiles(tiles_config)
    tiles = tiles[:: args.every][: args.n]
    labels = set(config.model.labels)  # for the SCL agreement check below
    expected = expected_labels(args.tiles) if args.tiles else {}
    print(f"tiles: {source}, {len(tiles)} used; prompt: {config.model.prompt!r}")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    serving = select(config, args.engine)  # refuses a pair that cannot talk, before any server
    client = make_client(serving, config)
    bodies_1 = [client.prepare(t.png, config.model.prompt, 1) for t in tiles]
    bodies_4 = [client.prepare(t.png, config.model.prompt, 4) for t in tiles]
    with make_engine(serving, config, log_dir) as engine:
        rows = []
        async with client.session(engine.endpoint) as send:
            # All the timed one-token requests first, back to back, as a cell sends them.
            # The four-token requests only show what the model wanted to say; sending
            # them in between would put a decode before every timed prefill.
            for tile, body_1 in zip(tiles, bodies_1, strict=True):
                t0 = time.monotonic()
                one = await send(body_1)
                rows.append(
                    {
                        "tile": tile.tile_id,
                        "one_token": one.text,
                        # The same rule the controller applies to every cell's replies.
                        "is_label": label_problem(one.text, config.model.labels) is None,
                        "expected": expected.get(tile.tile_id),
                        "latency_ms": round((one.t_last_token - t0) * 1000, 1),
                        "prompt_ms": one.engine_prompt_ms,
                        "n_prompt_tokens": one.n_prompt_tokens,
                    }
                )
            for row, body_4 in zip(rows, bodies_4, strict=True):
                row["four_tokens"] = (await send(body_4)).text
                print(json.dumps(row))

    (log_dir / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    after_warmup = [r["latency_ms"] for r in rows[1:]]
    if after_warmup:
        spread = max(after_warmup) / min(after_warmup)
        print(
            f"latency after the first request: min {min(after_warmup):.0f} ms, "
            f"max {max(after_warmup):.0f} ms, max/min {spread:.2f} "
            f"({'within' if spread < 2 else 'NOT within'} a factor of two)"
        )
    n_label = sum(r["is_label"] for r in rows)
    print(f"one-token answers that are a configured label: {n_label}/{len(rows)}")
    with_truth = [r for r in rows if r["expected"] is not None]
    if with_truth and labels == {"keep", "drop"}:
        agree = sum(r["one_token"].strip() == r["expected"] for r in with_truth)
        n_drop = sum(r["expected"] == "drop" for r in with_truth)
        print(
            f"agreement with SCL (drop if cloud or water > 50%): {agree}/{len(with_truth)} "
            f"= {agree / len(with_truth):.0%}; SCL says drop for {n_drop}"
        )
    print(f"log: {log_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--every", type=int, default=1, help="take every k-th tile, to mix scenes")
    parser.add_argument("--tiles", type=Path, help="tile directory (default: the config's)")
    parser.add_argument(
        "--engine", choices=list(ENGINES), help="default: the config's [serving] engine"
    )
    parser.add_argument("--log-dir", default="runs/probe-" + time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.tiles is None:
        args.tiles = config_module.load(args.config).tiles.dir
    asyncio.run(probe(args))


if __name__ == "__main__":
    main()
