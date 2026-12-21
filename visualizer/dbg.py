"""DBG: a CUDA-GDB repeat of one logical warp (#17 "DBG", the lab's debugger step).

    uv run python -m visualizer.dbg CONFIG --out DIR --kernel MANGLED \\
        --stop 0xc00:R22 --stop 0xcb0:R16 [--block 0,0,0] [--tile 00000]

Runs one llama-mtmd-cli frame (the program the Nsight Compute repeats use: same build, model,
image and prompt as the server) under cuda-gdb in batch mode, alone on the GPU: a debugger stop
halts the whole GPU, so it never runs next to other work (GPU coordination: book a window).
At the first launch of the kernel it focuses the block's first warp (threads 0-31) and steps
that warp one instruction at a time to each --stop offset (from the start of the kernel, as
cuobjdump -sass prints it). At each stop it records the instruction, the active lanes and, for
every active lane, the 64-bit value of the named register pair (REG and REG+1: the address the
load reads). The steps go to DIR/dbg.json with the cuda-gdb transcript in DIR/cuda-gdb.log.

The debugger serialises the warp and changes timing: the stops explain what one warp does at
those instructions; they measure nothing.
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from harness import config as config_module
from harness.device import harness_commit
from harness.tiles import load_tiles
from visualizer.capture import mtmd_command

CUDA_GDB = Path("/usr/local/cuda/bin/cuda-gdb")
MAX_STEPS = 20000  # stepi limit per stop

SCRIPT = r"""
import gdb, json
spec = json.load(open(SPEC))
out = {"kernel": spec["kernel"], "block": spec["block"], "stops": [], "notes": []}

def run(cmd):
    return gdb.execute(cmd, to_string=True)

def pc():
    return int(gdb.parse_and_eval("$pc")) & 0xFFFFFFFFFFFFFFFF

run("set pagination off")
run("set confirm off")
run("set cuda break_on_launch none")
gdb.Breakpoint(spec["kernel"])
run("run")
out["kernels"] = run("info cuda kernels")
b = spec["block"]
run(f"cuda block ({b[0]},{b[1]},{b[2]}) thread (0,0,0)")
entry = pc()
out["entry_pc"] = hex(entry)
for stop in spec["stops"]:
    target = entry + stop["offset"]
    steps = 0
    while pc() != target and steps < MAX_STEPS:
        run("stepi")
        steps += 1
    rec = {"offset": hex(stop["offset"]), "reg": stop["reg"], "steps": steps,
           "reached": pc() == target}
    if rec["reached"]:
        rec["instruction"] = run("x/i $pc").strip()
        rec["lanes"] = run("info cuda lanes")
        n = int(stop["reg"][1:])
        values = {}
        for lane in range(32):
            try:
                run(f"cuda lane {lane}")
                lo = int(gdb.parse_and_eval(f"$R{n}")) & 0xFFFFFFFF
                hi = int(gdb.parse_and_eval(f"$R{n + 1}")) & 0xFFFFFFFF
                values[lane] = hex((hi << 32) | lo)
            except gdb.error as e:  # an inactive lane
                values[lane] = None
        run("cuda lane 0")
        rec["addresses"] = values
    out["stops"].append(rec)
json.dump(out, open(OUT, "w"), indent=2)
run("kill")
""".replace("MAX_STEPS", str(MAX_STEPS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kernel", required=True, help="mangled kernel name")
    parser.add_argument("--stop", action="append", required=True, help="OFFSET:REG, e.g. 0xc00:R22")
    parser.add_argument("--block", default="0,0,0")
    parser.add_argument("--tile", default="00000")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    config = config_module.load(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    tiles, _ = load_tiles(config.tiles)
    tile = next((t for t in tiles if t.tile_id == args.tile), tiles[0])
    image = args.out / "tile.png"
    image.write_bytes(tile.png)
    stops = [{"offset": int(s.split(":")[0], 16), "reg": s.split(":")[1]} for s in args.stop]
    spec = {"kernel": args.kernel, "block": [int(x) for x in args.block.split(",")],
            "stops": stops}  # fmt: skip
    (args.out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    script = args.out / "dbg_script.py"
    script.write_text(
        f"SPEC = {str(args.out / 'spec.json')!r}\nOUT = {str(args.out / 'dbg.json')!r}\n" + SCRIPT
    )
    command = [str(CUDA_GDB), "--batch", "-x", str(script), "--args", *mtmd_command(config, image)]
    meta = {"command": command, "spec": spec, "tile": tile.tile_id,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "harness_commit": harness_commit(),
            "note": "debugger repeat: one warp, serialised; it measures nothing"}  # fmt: skip
    with (args.out / "cuda-gdb.log").open("w") as log:
        status = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
        ).returncode
    meta["exit"] = status
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"dbg: exit {status}, {args.out / 'dbg.json'}")


if __name__ == "__main__":
    main()
