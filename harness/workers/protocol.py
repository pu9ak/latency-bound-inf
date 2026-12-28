"""The pipe between a cell and its policy's process (engine `worker`): one JSON object per line.

The worker prints {"ready": true, ...facts about the model} once it has warmed up. Then, for
each request line {"id", "input", "cap_gbps"} it runs prepared input number `input` and answers
{"id", "t_start", "t_ready", "stages_ms", ...}, or {"id", "error"}. Times are CLOCK_MONOTONIC
seconds. It exits when its stdin closes. The C++ and CUDA workers in harness/native speak the
same lines.

`cap_gbps` is the traffic cap of arm A6; 0 means none. A worker that can be capped calls
`Pacer.spend` after each layer in every arm, so capped and uncapped runs wait for the GPU at
the same points and differ only in the sleeping.
"""

import json
import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

# The robot's newest camera pictures (SharedPictures in harness/native/robot_tasks.h).
PICTURES = Path(f"/dev/shm/lbi-robot-pictures-{os.getuid()}")
VIEWS, SIDE = 4, 256


class Pacer:
    """Holds a model's DRAM traffic to a cap by sleeping: each layer takes at least bytes / cap.

    Unused allowance is not saved up, as in harness/native/worker.h.
    """

    def __init__(self) -> None:
        self.start(0.0)

    def start(self, cap_gbps: float) -> None:
        self.rate = cap_gbps * 1e9
        self.last = time.monotonic()  # when the previous layer was due
        self.bytes = 0.0
        self.paused_s = 0.0

    def spend(self, n_bytes: float) -> None:
        """`n_bytes` have just been moved; sleep until the cap allows them."""
        self.bytes += n_bytes
        if self.rate <= 0:
            return
        now = time.monotonic()
        due = self.last + n_bytes / self.rate
        self.last = max(due, now)  # not the time we wake up: oversleeping does not add up
        if due > now:
            time.sleep(due - now)
            self.paused_s += time.monotonic() - now


def observation_settings() -> dict:
    """The config's [observations]: task, pool_size, first_seed. Request i uses number i."""
    given = json.loads(os.environ.get("LBI_OBSERVATIONS", "{}"))
    defaults = {"task": "pick up the black bowl and place it on the plate"}
    return defaults | {"pool_size": 16, "first_seed": 0} | given


def real_views(image_keys) -> list[str]:
    """A LeRobot policy's camera keys without the padding ones, which no camera fills."""
    return sorted(k for k in image_keys if "empty_camera" not in k)


def with_robot_pictures(observation: dict, image_keys: list[str], path: Path = PICTURES) -> dict:
    """The observation with its images replaced by the robot's newest ones, if a robot runs.

    The views are high, left wrist, right wrist, low; a policy takes as many as it has images.
    The shapes stay the same, so the model does the same work.
    """
    try:
        pictures = np.memmap(path, np.uint8, "r", offset=8, shape=(2, VIEWS, SIDE, SIDE, 3))
        sequence = np.memmap(path, np.uint64, "r", shape=(1,))
    except FileNotFoundError:
        return observation
    while True:  # a second try only if a new picture came in during the copy
        number = int(sequence[0])
        taken = np.array(pictures[number % 2, : len(image_keys)])
        if int(sequence[0]) == number:
            break
    changed = dict(observation)
    for key, picture in zip(image_keys, taken, strict=True):
        if observation[key].shape != picture.shape:
            raise ValueError(f"{key} is {observation[key].shape}, the cameras {picture.shape}")
        changed[key] = picture
    return changed


def claim_stdout():
    """This process's stdout for the protocol alone; anything a library prints goes to stderr."""
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    return channel


def serve(channel, facts: dict, run: Callable[[int, float], dict], warmup: int) -> None:
    """Warm up, say so, then answer requests until stdin closes.

    `run(input, cap_gbps)` returns the answer's own fields. It returns only when the answer is
    complete in CPU memory.
    """
    # Ctrl-C reaches the whole process group; the controller decides when a worker stops.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    warmup_ms = []
    for i in range(warmup):
        t = time.monotonic()
        run(i, 0.0)
        warmup_ms.append(round((time.monotonic() - t) * 1000, 3))
    print(json.dumps({"ready": True, "warmup_ms": warmup_ms, **facts}), file=channel)
    for line in sys.stdin:
        request = json.loads(line)
        reply = {"id": request["id"], "t_start": time.monotonic()}
        try:
            reply |= run(request["input"], request["cap_gbps"])
        except Exception as exc:  # noqa: BLE001 - reported as this request's error
            reply["error"] = repr(exc)
        reply["t_ready"] = time.monotonic()
        print(json.dumps(reply), file=channel)
