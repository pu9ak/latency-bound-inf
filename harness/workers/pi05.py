"""pi0.5, compiled, in the LeRobot environment.

    /data/projects/pulak/envs/lerobot/bin/python -m harness.workers.pi05 CHECKPOINT DENOISING_STEPS

It cannot be capped: one compiled graph has no points at which to pause.
"""

import sys

import numpy as np

from harness.synthetic import synthetic_observation
from harness.workers.protocol import (
    claim_stdout,
    observation_settings,
    real_views,
    serve,
    with_robot_pictures,
)


def main() -> None:
    channel = claim_stdout()
    checkpoint, steps = sys.argv[1], int(sys.argv[2])
    import torch

    from harness.engines.lerobot_policy import LeRobotPolicy

    policy = LeRobotPolicy(checkpoint, "pi05")
    # Read at every call, and fixed before the first, which compiles the graph.
    policy.policy.config.num_inference_steps = steps
    if policy.policy.model.config.num_inference_steps != steps:
        raise SystemExit("the model does not share the policy's config: steps not applied")
    inputs = observation_settings()
    observations = [
        synthetic_observation(inputs["first_seed"] + i, policy.camera_shapes(), policy.state_dim())
        for i in range(inputs["pool_size"])
    ]

    views = real_views(policy.camera_shapes())

    def run(index: int, cap_gbps: float) -> dict:
        if cap_gbps:
            raise ValueError("pi0.5 cannot be capped")
        observation = with_robot_pictures(observations[index % len(observations)], views)
        reply = policy.act(observation, inputs["task"])
        if not np.isfinite(reply.actions).all():
            raise ValueError("non-finite action")
        return {"n_actions": reply.n_actions, "stages_ms": reply.stages_ms}

    facts = {
        "engine": "lerobot",
        "model": checkpoint,
        "quant": policy.weight_dtype(),
        "denoising_steps": steps,
        "compiled": bool(policy.policy.config.compile_model),
        "parameters": sum(p.numel() for p in policy.policy.parameters()),
        "weight_bytes": sum(p.numel() * p.element_size() for p in policy.policy.parameters()),
        "torch": torch.__version__,
    }
    serve(channel, facts, run, warmup=4)


if __name__ == "__main__":
    main()
