"""The traced process of a capture whose engine runs in process (Stack B, LeRobot policies).

    <stack's python> -m visualizer.capture_worker CONFIG --cell CELL --out BUNDLE_DIR
        [--frames 5] [--period 1] [--warmup 3] [--engine NAME]

visualizer.capture starts this under `nsys launch`, so the traced process is the one
that runs the policy on the GPU. It talks to capture through files in BUNDLE_DIR, so
library output on stdout cannot get in the way:

1. Start the engine the config's [serving] table selects (harness.serving), build the
   cell's inputs as the controller does, and send `--warmup` frames back to back.
2. Write `worker.ready` (the engine's describe() and the inputs' manifest, as JSON).
3. Wait for `worker.go`: capture writes it once tracing has started.
4. Send `--frames` frames, one every `--period` seconds, input i % pool size, then write
   `frames.jsonl` and `worker.done`. With `--arm-file`, that file exists only while frame
   `--arm-frame` is in flight (an ADR replay, visualizer.adr, traces only then).

An error at any step is written to `worker.error` and the worker exits 1.
"""

import argparse
import asyncio
import json
import sys
import time
import traceback
from pathlib import Path

from harness import config as config_module
from harness.controller import stack_a_inputs, stack_b_inputs
from harness.serving import make_client, make_engine, select
from harness.tiles import load_tiles

GO_POLL_S = 0.05


def frame_marker(i: int):
    """Open the NVTX range "frameglass frame <i>" (visualizer.bundle.MARKER) and return the
    function that closes it; a no-op when torch is not importable."""
    try:
        import torch

        torch.cuda.nvtx.range_push(f"frameglass frame {i}")
        return torch.cuda.nvtx.range_pop
    except Exception:  # noqa: BLE001 - markers are optional; the bundle falls back to time
        return lambda: None


def wall_at(monotonic_s: float) -> float:
    """time.time() at an earlier time.monotonic() reading."""
    return time.time() - (time.monotonic() - monotonic_s)


def frame_row(i: int, input_id: str, t_send: float, reply) -> dict:
    return {
        "i": i,
        "input": input_id,
        "t_send_monotonic_s": t_send,
        "t_done_monotonic_s": reply.t_last_token,
        # wall clock too: PyTorch's allocator history is stamped in wall-clock microseconds
        "t_send_wall_s": wall_at(t_send),
        "t_done_wall_s": None if reply.t_last_token is None else wall_at(reply.t_last_token),
        "latency_ms": None if reply.t_last_token is None else (reply.t_last_token - t_send) * 1e3,
        "prompt_ms": reply.engine_prompt_ms,
        "n_prompt_tokens": reply.n_prompt_tokens,
        "text": reply.text,
        "n_actions": reply.n_actions,
        "engine_stages_ms": reply.engine_stages_ms,
    }


def start_memory_history() -> None:
    """PyTorch allocator history from here on (#19 Step 4), saved by save_memory_history."""
    import torch

    torch.cuda.memory._record_memory_history(max_entries=1_000_000)


def save_memory_history(out: Path) -> None:
    import pickle

    import torch

    (out / "memory_snapshot.pickle").write_bytes(pickle.dumps(torch.cuda.memory._snapshot()))
    torch.cuda.memory._record_memory_history(enabled=None)


async def run(
    engine, client, inputs, out: Path, frames: int, period_s: float, warmup: int,
    memory_history: bool = False, arm_file: Path | None = None, arm_frame: int | None = None,
):  # fmt: skip
    async with client.session(engine.endpoint) as send:
        for i in range(warmup):
            await send(inputs.bodies[i % len(inputs.bodies)])
        ready = {"engine": engine.describe(), "inputs": inputs.manifest, "model": inputs.model}
        (out / "worker.ready").write_text(json.dumps(ready, indent=2) + "\n")
        if memory_history:
            start_memory_history()
        while not (out / "worker.go").exists():
            await asyncio.sleep(GO_POLL_S)
        rows, start = [], time.monotonic()
        for i in range(frames):
            await asyncio.sleep(max(0.0, start + i * period_s - time.monotonic()))
            k = i % len(inputs.bodies)
            t_send = time.monotonic()
            mark = frame_marker(i)  # NVTX range around the frame: the bundle matches by it
            armed = arm_file is not None and i == arm_frame
            if armed:  # an ADR replay traces the launches made while this file exists
                arm_file.touch()
            try:
                reply = await send(inputs.bodies[k])
            finally:
                mark()
                if armed:
                    arm_file.unlink(missing_ok=True)
            rows.append(frame_row(i, inputs.ids[k], t_send, reply))
    if memory_history:
        save_memory_history(out)
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "worker.done").write_text("")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--period", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--engine", help="replace the config's [serving] engine")
    parser.add_argument("--memory-history", action="store_true", help="PyTorch allocator history")
    parser.add_argument("--arm-file", type=Path, help="ADR replay: exists only during --arm-frame")
    parser.add_argument("--arm-frame", type=int, help="the frame index to arm")
    args = parser.parse_args()
    try:
        config = config_module.load(args.config)
        cell = config.cell(args.cell)
        selection = select(config, args.engine)
        client = make_client(selection, config)
        engine = make_engine(selection, config, args.out, cell=cell)
        with engine:
            if config.stack == "A":
                tiles, _ = load_tiles(config.tiles)
                inputs = stack_a_inputs(client, config, tiles[:1])
            else:
                inputs = stack_b_inputs(engine, client, config, cell)
            asyncio.run(
                run(
                    engine,
                    client,
                    inputs,
                    args.out,
                    args.frames,
                    args.period,
                    args.warmup,
                    args.memory_history,
                    args.arm_file,
                    args.arm_frame,
                )
            )
    except BaseException:
        (args.out / "worker.error").write_text(traceback.format_exc())
        raise SystemExit(1) from None
    sys.exit(0)


if __name__ == "__main__":
    main()
