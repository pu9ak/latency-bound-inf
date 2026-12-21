"""Predecode one contiguous SO-100 episode before starting the measured clock."""

import numpy as np

DATASET = "lerobot/svla_so100_pickplace"
REVISION = "728583b5eaf9e739a7f119e2def466fa1d552402"
VIEWS = {
    "observation.images.camera1": "observation.images.top",
    "observation.images.camera2": "observation.images.wrist",
}


def load_so100(episode: int, frames: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(
        DATASET, revision=REVISION, episodes=[episode], return_uint8=True, video_backend="pyav"
    )
    return prepare_episode(data, episode, frames)


def prepare_episode(data, episode: int, frames: int):
    if data.fps != 30 or len(data) < frames:
        raise ValueError("SO-100 replay requires enough consecutive frames at 30 Hz")
    rows, ids, timestamps = [], [], []
    for index in range(frames):
        row = data[index]
        timestamp = float(row["timestamp"])
        if (
            int(row["episode_index"]) != episode
            or int(row["frame_index"]) != index
            or not np.isclose(timestamp, index / 30, atol=1e-4, rtol=0)
        ):
            raise ValueError("SO-100 episode has a missing or misaligned observation")
        state = np.asarray(row["observation.state"], dtype=np.float32)
        if state.shape != (6,) or not np.isfinite(state).all() or not row["task"].strip():
            raise ValueError("invalid SO-100 state or task")
        obs = {"observation.state": state}
        for key, source in VIEWS.items():
            image = np.asarray(row[source])
            if image.shape != (3, 480, 640) or image.dtype != np.uint8:
                raise ValueError(f"expected uint8 CHW 480x640 RGB for {source}")
            obs[key] = np.ascontiguousarray(image.transpose(1, 2, 0))
        rows.append((obs, row["task"]))
        timestamps.append(timestamp)
        ids.append(f"so100-{episode}-{index}")
    return (
        ids,
        rows,
        {
            "dataset": DATASET,
            "revision": REVISION,
            "episode": episode,
            "views": VIEWS,
            "timestamps": timestamps,
            "tasks": sorted({task for _, task in rows}),
        },
    )
