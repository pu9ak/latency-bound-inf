"""A copy of a LeRobot checkpoint with torch.compile switched on (compile_model = true).

    python3 setup/make_compiled_checkpoint.py lerobot/smolvla_base \
        /data/projects/rohan/models/smolvla-450m-compiled [--mode max-autotune]

The weights and processor files are symlinks to the original (a Hugging Face cache snapshot or a
local folder); only config.json changes: compile_model = true and compile_mode as given (pi0.5
ships with max-autotune, the default here). LeRobot then wraps the policy's sample_actions in
torch.compile when it loads it, so the first calls compile (Stack B warm-up frames).
"""

import argparse
import glob
import json
import os
from pathlib import Path


def source_dir(checkpoint: str) -> Path:
    if Path(checkpoint).is_dir():
        return Path(checkpoint)
    repo = "models--" + checkpoint.replace("/", "--")
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snapshots = sorted(glob.glob(str(hub / repo / "snapshots" / "*")))
    if not snapshots:
        raise SystemExit(f"{checkpoint}: not downloaded (no snapshot in {hub / repo})")
    return Path(snapshots[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", default="max-autotune")
    args = parser.parse_args()
    src = source_dir(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    for f in src.iterdir():
        if f.name not in ("config.json", "README.md", ".gitattributes"):
            (args.out / f.name).symlink_to(f.resolve())
    config = json.loads((src / "config.json").read_text())
    config["compile_model"] = True
    config["compile_mode"] = args.mode
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.out / "MADE_BY.json").write_text(json.dumps({
        "made_by": "setup/make_compiled_checkpoint.py", "from": args.checkpoint,
        "source_dir": str(src), "changed": {"compile_model": True, "compile_mode": args.mode},
    }, indent=2) + "\n")  # fmt: skip
    print(f"{args.out}: {args.checkpoint} with torch.compile ({args.mode})")


if __name__ == "__main__":
    main()
