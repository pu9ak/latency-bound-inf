"""Build a SmolVLA variant on a larger SmolVLM2 backbone, for latency and deadline runs.

    /data/projects/pulak/envs/lerobot/bin/python setup/build_smolvla_variant.py \
        --backbone HuggingFaceTB/SmolVLM2-2.2B-Instruct --num-vlm-layers 16 \
        --out /data/projects/rohan/models/smolvla-2.2b-16l-untrained-expert
    ... --count-only     # print the parameter count for several layer counts; build nothing

LeRobot publishes only the 450M SmolVLA (lerobot/smolvla_base); the SmolVLA paper's 2.25B
variant has no released checkpoint. This takes smolvla_base's config (inputs, chunk size,
10 flow-matching steps, expert layout), swaps the backbone, loads the backbone's pretrained
weights, and saves the policy with smolvla_base's pre/post-processors. The action expert is
freshly initialised: the policy computes exactly what a trained one would (same shapes, same
kernels), so its latency is real, but its actions are meaningless: never use it for task
success. Runs on the CPU.
"""

import argparse
import glob
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

BASE = "lerobot/smolvla_base"


def build(backbone: str, layers: int, device: str = "cpu") -> SmolVLAPolicy:
    config = SmolVLAConfig.from_pretrained(BASE)
    config.vlm_model_name = backbone
    config.load_vlm_weights = True
    config.num_vlm_layers = layers
    config.device = device
    return SmolVLAPolicy(config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    parser.add_argument("--num-vlm-layers", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    if args.count_only:
        for layers in (8, 12, 16, 24):
            policy = build(args.backbone, layers)
            n = sum(p.numel() for p in policy.parameters())
            print(f"{args.backbone}, {layers} VLM layers: {n / 1e9:.3f} B parameters", flush=True)
            del policy
        return
    policy = build(args.backbone, args.num_vlm_layers)
    n = sum(p.numel() for p in policy.parameters())
    args.out.mkdir(parents=True, exist_ok=False)
    policy.save_pretrained(args.out)
    base = Path(snapshot_download(BASE))
    for f in glob.glob(str(base / "policy_*processor*")):
        shutil.copy(f, args.out)
    (args.out / "BUILD.json").write_text(json.dumps({
        "made_by": "setup/build_smolvla_variant.py", "base": BASE, "backbone": args.backbone,
        "num_vlm_layers": args.num_vlm_layers, "parameters": n,
        "action_expert": "freshly initialised: valid for latency, not for task success",
    }, indent=2) + "\n")  # fmt: skip
    print(f"{args.out}: {n / 1e9:.3f} B parameters")


if __name__ == "__main__":
    main()
