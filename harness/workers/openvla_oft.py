"""OpenVLA-OFT in its own environment (setup/openvla_oft.sh).

    /data/projects/pulak/envs/openvla-oft/bin/python -m harness.workers.openvla_oft CKPT SOURCE

Follows experiments/robot/openvla_utils.py of github.com/moojink/openvla-oft for a LIBERO
policy: two 224x224 views, the robot's state, L1 action head. Differences: images are resized
and cropped with Pillow instead of TensorFlow, and the worker waits for the GPU after every
transformer layer (in every arm), which is where a cap can pause it.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from harness.synthetic import synthetic_observation
from harness.workers.protocol import (
    Pacer,
    claim_stdout,
    observation_settings,
    serve,
    with_robot_pictures,
)

SIZE = 224
CROP = 0.9**0.5  # the training pipeline crops to 90% of the area
PROMPT = "In: What action should the robot take to {}?\nOut:"


def action_head(torch, dim: int, action_dim: int):
    """The L1 regression head, with the checkpoint's parameter names (model.*)."""
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU())

        def forward(self, x):
            return x + self.ffn(x)

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_norm1 = nn.LayerNorm(dim * action_dim)
            self.fc1 = nn.Linear(dim * action_dim, dim)
            self.mlp_resnet_blocks = nn.ModuleList([Block(), Block()])
            self.layer_norm2 = nn.LayerNorm(dim)
            self.fc2 = nn.Linear(dim, action_dim)

        def forward(self, x):
            x = torch.relu(self.fc1(self.layer_norm1(x)))
            for block in self.mlp_resnet_blocks:
                x = block(x)
            return self.fc2(self.layer_norm2(x))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Mlp()

        def predict_action(self, hidden):  # (1, chunk * action_dim, dim)
            return self.model(hidden.reshape(1, -1, dim * action_dim))

    return Head()


def main() -> None:
    channel = claim_stdout()
    checkpoint, source = Path(sys.argv[1]), sys.argv[2]
    sys.path.insert(0, source)
    import torch
    from PIL import Image
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.projectors import ProprioProjector
    from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM
    from transformers import AutoTokenizer

    dtype = torch.bfloat16

    def load(module, name: str):
        (path,) = checkpoint.glob(f"{name}--*_checkpoint.pt")
        state = torch.load(path, weights_only=True, map_location="cpu")
        module.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        return module.to(dtype).to("cuda").eval()

    config = OpenVLAConfig.from_pretrained(checkpoint)
    vla = OpenVLAForActionPrediction.from_pretrained(
        checkpoint, config=config, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    vla.vision_backbone.set_num_images_in_input(2)
    vla = vla.to("cuda").eval()
    vla.norm_stats = json.loads((checkpoint / "dataset_statistics.json").read_text())
    (unnorm_key,) = vla.norm_stats
    head = load(action_head(torch, vla.llm_dim, ACTION_DIM), "action_head")
    projector = load(ProprioProjector(vla.llm_dim, PROPRIO_DIM), "proprio_projector")
    processor = PrismaticProcessor(
        PrismaticImageProcessor.from_pretrained(checkpoint),
        AutoTokenizer.from_pretrained(checkpoint),
    )

    pacer = Pacer()

    def bytes_of(module) -> int:
        return sum(p.numel() * p.element_size() for p in module.parameters())

    def pause_after(n_bytes: int):
        def hook(*_):
            torch.cuda.synchronize()
            pacer.spend(n_bytes)

        return hook

    layers = vla.language_model.model.layers
    # The vision encoders run once per view, before the first layer.
    vision_bytes = 2 * bytes_of(vla.vision_backbone) + bytes_of(vla.projector)
    layers[0].register_forward_pre_hook(pause_after(vision_bytes))
    for layer in layers:
        layer.register_forward_hook(pause_after(bytes_of(layer)))

    q01, q99 = (np.array(vla.norm_stats[unnorm_key]["proprio"][k]) for k in ("q01", "q99"))
    views = {"primary": (3, 256, 256), "wrist": (3, 256, 256)}
    settings = observation_settings()
    observations = [
        synthetic_observation(settings["first_seed"] + i, views, PROPRIO_DIM)
        for i in range(settings["pool_size"])
    ]

    def image(pixels: np.ndarray) -> Image.Image:
        full = Image.fromarray(pixels).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        edge = SIZE * (1 - CROP) / 2
        box = (edge, edge, SIZE - edge, SIZE - edge)
        return full.resize((SIZE, SIZE), Image.Resampling.BILINEAR, box=box)

    @torch.inference_mode()
    def run(index: int, cap_gbps: float) -> dict:
        t0 = time.monotonic()
        pacer.start(cap_gbps)
        observation = with_robot_pictures(observations[index % len(observations)], sorted(views))
        keys = [k for k in observation if "state" not in k]
        (state_key,) = [k for k in observation if "state" in k]
        prompt = PROMPT.format(settings["task"].lower())
        inputs = [
            processor(prompt, image(observation[k])).to("cuda", dtype=dtype) for k in sorted(keys)
        ]
        pixels = torch.cat([i["pixel_values"] for i in inputs], dim=1)
        proprio = np.clip(2 * (observation[state_key] - q01) / (q99 - q01 + 1e-8) - 1, -1, 1)
        torch.cuda.synchronize()
        t1 = time.monotonic()
        actions, _ = vla.predict_action(
            input_ids=inputs[0]["input_ids"],
            attention_mask=inputs[0]["attention_mask"],
            pixel_values=pixels,
            unnorm_key=unnorm_key,
            proprio=proprio,
            proprio_projector=projector,
            action_head=head,
        )  # already on the CPU
        t2 = time.monotonic()
        if actions.shape != (NUM_ACTIONS_CHUNK, ACTION_DIM) or not np.isfinite(actions).all():
            raise ValueError(f"unusable actions, shape {actions.shape}")
        return {
            "n_actions": len(actions),
            "stages_ms": {
                "preprocess": (t1 - t0) * 1000,
                "inference": (t2 - t1) * 1000,
                "paused": pacer.paused_s * 1000,
            },
            "declared_bytes": pacer.bytes,
        }

    facts = {
        "engine": "openvla-oft",
        "model": "moojink/openvla-7b-oft-finetuned-libero-spatial",
        "quant": str(dtype).removeprefix("torch."),
        "attention": vla.language_model.config._attn_implementation,
        "parameters": sum(p.numel() for m in (vla, head, projector) for p in m.parameters()),
        "weight_bytes": bytes_of(vla) + bytes_of(head) + bytes_of(projector),
        "torch": torch.__version__,
    }
    serve(channel, facts, run, warmup=5)


if __name__ == "__main__":
    main()
