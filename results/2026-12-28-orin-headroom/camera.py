import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from harness.config import load
from harness.isolation import read_columns
from harness.sensor import Sensor

root = Path(__file__).parent
cfg = load(Path("configs/memory_isolation.toml"))
settings = replace(cfg.sensor, cpus=tuple(range(4, 12)))
with Sensor(settings, cfg.cell("g1-cameras"), root) as cam:
    time.sleep(43)
f = read_columns(root / "cameras.csv")
epochs = np.unique(f["epoch"])[60:1260]
assert len(epochs) == 1200
times = []
for e in epochs:
    i = f["epoch"] == e
    assert i.sum() == 14
    times.append(
        max(f["t_done"][i] - f["t_release"][i]) if all(f["outcome"][i] == "ok") else np.inf
    )
data = dict(
    info=cam.info,
    epochs=len(times),
    misses=sum(int(t > 1 / 30) for t in times),
    ms=np.percentile(np.array(times) * 1000, [50, 99, 100]).tolist(),
)
print(data)
(root / "camera.json").write_text(json.dumps(data, indent=2))
