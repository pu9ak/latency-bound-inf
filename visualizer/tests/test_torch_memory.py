"""visualizer.torch_memory on a synthetic allocator snapshot (no torch, no GPU)."""

import csv
import json
import pickle

from visualizer import torch_memory


def event(action, addr, size, t_us, name="policy.py", line=10):
    torch_frame = {
        "filename": "/x/site-packages/torch/nn/modules/module.py",
        "line": 1,
        "name": "f",
    }
    ours = {"filename": f"/x/site-packages/lerobot/{name}", "line": line, "name": "forward"}
    frames = [torch_frame, ours]
    return {"action": action, "addr": addr, "size": size, "time_us": t_us, "stream": 0,
            "frames": frames}  # fmt: skip


def test_events_and_frame_plans(tmp_path):
    base, seg = 1_000_000, 4096
    trace = [
        event("segment_alloc", base, seg, 900_000),  # before the frame
        event("alloc", base, 1024, 1_000_100),  # frame 0
        event("alloc", base + 1024, 2048, 1_000_200, line=20),
        event("free_requested", base, 1024, 1_000_300),
        event("free_completed", base, 1024, 1_000_300),
        event("alloc", base, 512, 1_000_400),  # reuses the freed address, kept past the frame
    ]
    snapshot = {"segments": [{"address": base, "total_size": seg}], "device_traces": [trace]}
    (tmp_path / "memory_snapshot.pickle").write_bytes(pickle.dumps(snapshot))
    (tmp_path / "frames.jsonl").write_text(
        json.dumps({"i": 0, "t_send_wall_s": 1.0, "t_done_wall_s": 1.0005}) + "\n"
    )
    assert torch_memory.write(tmp_path) == (5, 1)  # free_requested is not an event row
    rows = list(csv.DictReader((tmp_path / "memory_events.csv").open()))
    assert [r["op"] for r in rows] == ["reserve", "alloc", "alloc", "free", "alloc"]
    assert rows[0]["frame"] == "" and rows[1]["frame"] == "0"
    assert float(rows[1]["t"]) == 0.0001  # seconds from the frame's send
    assert rows[1]["owner"] == "lerobot/policy.py:10:forward"  # first frame outside torch
    plan = json.loads((tmp_path / "memory_plan.json").read_text())["plans"][0]
    buffer = plan["buffers"][0]
    assert buffer["reserved"] == seg and buffer["peak"] == 3072  # 1024 + 2048 held at once
    blocks = buffer["blocks"]  # [name, offset, bytes, t_alloc, t_free]
    # steps count alloc and free_completed only: alloc 0, alloc 1, free 2, alloc 3
    assert blocks[0][1:] == [0, 1024, 0, 2] and blocks[1][4] is None  # freed at step 2 / kept
    assert blocks[2][1] == 0  # same address after the free
