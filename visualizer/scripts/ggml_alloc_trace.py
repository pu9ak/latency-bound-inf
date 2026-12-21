"""Log ggml's compute-buffer allocation plan for one frame of llama-server (#19, step 4).

    uv run python visualizer/scripts/ggml_alloc_trace.py CONFIG --server-bin BIN --out DIR

BIN is a llama-server built with ggml's allocator trace on (AT_PRINTF in
ggml/src/ggml-alloc.c; see /data/projects/rohan/src/llama.cpp-allocdebug/ALLOCDEBUG.md).
Starts it alone with the config's model and server flags plus `-lv 4` (debug log),
sends warm-up frames and one measured frame of the config's first tile, stops it,
and writes DIR/server.log (the trace), DIR/frames.jsonl and DIR/meta.json.
Not a timing run: the trace prints a line per tensor.
"""

import argparse
import asyncio
import json
import os
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from harness import config as config_module
from harness.device import device_snapshot
from harness.engines.llama_server import server_command, wait_until_healthy
from harness.engines.openai_chat import OpenAIChatClient
from harness.tenancy import server_config
from harness.tiles import load_tiles
from visualizer.capture import send_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18190)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--health-timeout", type=float, default=300, help="s to wait for the server to load"
    )
    args = parser.parse_args()

    config = config_module.load(args.config)
    tiles, tile_source = load_tiles(config.tiles)
    body = OpenAIChatClient().prepare(tiles[0].png, config.model.prompt, config.model.max_tokens)
    server = server_config(config, args.port, None, {})
    server = replace(server, server_bin=args.server_bin)
    command = server_command(server) + ["-lv", "4"]
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": str(args.config),
        "command": command,
        "tile": tiles[0].tile_id,
        "tiles": tile_source,
        "warmup_frames": args.warmup,
        "device": device_snapshot(),
    }
    with (args.out / "server.log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | server.env
        )
        try:
            wait_until_healthy(
                server.url, process, args.out / "server.log", timeout_s=args.health_timeout
            )
            asyncio.run(send_frames(server.url, body, args.warmup, 0))
            frames = asyncio.run(send_frames(server.url, body, 1, 0))
        finally:
            process.terminate()
            process.wait(timeout=60)
    (args.out / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"trace: {args.out / 'server.log'}")


if __name__ == "__main__":
    main()
