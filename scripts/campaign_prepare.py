"""Resolve and hash all planned inputs before collection."""

import argparse
import csv
import json
import os
import re
from pathlib import Path

from campaign_common import CAMPAIGN, REPO, sha, write

from harness.config import load


def replace_key(text, key, value):
    text, count = re.subn(r"(?m)^" + re.escape(key) + r"\s*=.*$", key + " = " + value, text)
    if count != 1:
        raise ValueError(f"Expected exactly one {key}, got {count}")
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN)
    args = parser.parse_args()
    root = args.root
    queue = json.loads((root / "queue.json").read_text())
    if any(r["attempts"] for r in queue["rows"]):
        raise RuntimeError("Preparation cannot overwrite a campaign with attempts")
    fingerprints = json.loads(
        (
            REPO / "results/2026-12-19-phase4-validation/input-checkpoint-fingerprints.json"
        ).read_text()
    )
    checks = {}
    for name, info in fingerprints["satellite_inputs"].items():
        actual = sha(name)
        if actual != info["sha256"]:
            raise RuntimeError(f"Tile hash mismatch: {name}")
        checks[name] = actual
    snapshot = (
        Path("/home/pulak/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots")
        / fingerprints["robot_checkpoint"]["offline_cached_revision"]
    )
    for name, info in fingerprints["robot_checkpoint"]["files"].items():
        actual = sha(snapshot / name)
        if actual != info["sha256"]:
            raise RuntimeError(f"Checkpoint hash mismatch: {name}")
        checks[str(snapshot / name)] = actual
    models = json.loads(
        (REPO / "results/2026-12-19-phase4-validation/model-sha256.json").read_text()
    )
    for name, info in models.items():
        actual = sha(name)
        if actual != info["sha256"]:
            raise RuntimeError(f"Model hash mismatch: {name}")
        checks[name] = actual
    online = sorted(os.sched_getaffinity(0))
    if len(online) < 6:
        raise RuntimeError("Need four load CPUs and at least two inference CPUs")
    load_cpus, inference_cpus = online[-4:], online[:-4]
    (root / "configs").mkdir(exist_ok=True)
    (root / "jobs").mkdir(exist_ok=True)
    templates = REPO / "results/2026-12-19-phase4-validation/pilot/configs"
    for row in queue["rows"]:
        number = int(row["order"])
        robot = row["condition"].startswith("B")
        block = int(row["input_block"])
        text = (templates / f"{'b' if robot else 'a'}-{block:02}-off.toml").read_text()
        text = replace_key(text, "runs_dir", json.dumps(str(root / "runs")))
        text = replace_key(text, "id", json.dumps(f"{number:03}-{row['condition']}"))
        text = replace_key(text, "frames", row["units_per_tenant"])
        if robot:
            text = replace_key(text, "checkpoint", json.dumps(str(snapshot)))
        else:
            text = replace_key(text, "port", str(18700))
        target = root / "configs" / f"{number:03}.toml"
        target.write_text(text)
        cfg = load(target)
        if not robot:
            index = cfg.tiles.dir / "index.csv"
            entries = list(csv.DictReader(index.open()))
            ids = [r["tile_id"] for r in entries]
            expected = [f"{(10 * block + i) % 83:05}" for i in range(10)]
            if ids != expected:
                raise RuntimeError(f"Input order mismatch: {ids}")
            for r in entries:
                p = cfg.tiles.dir / r["file"]
                if str(p) not in checks:
                    raise RuntimeError(f"Unhashed tile: {p}")
        job = dict(
            row,
            config=str(target),
            config_sha256=sha(target),
            base_port=18700,
            mps_dir=f"/tmp/lbi-four-{number}",
            inference_cpus=inference_cpus,
            load_cpus=load_cpus,
            seed=20261220 + block,
            dummy=False,
            smoke=False,
        )
        path = root / "jobs" / f"{number:03}.json"
        write(path, job)
        row.update(status="pending_validation", job=str(path), job_sha256=sha(path))
    binary = load(root / "configs/001.toml").llama_server.server_bin
    checks[str(binary)] = sha(binary)
    for path in sorted(binary.parent.parent.rglob("*.so*")):
        if path.is_file():
            checks[str(path)] = sha(path)
    for path in sorted((REPO / "build/campaign").iterdir()):
        checks[str(path)] = sha(path)
    write(root / "input-hashes.json", checks)
    queue.update(
        state="pending_validation",
        load_cpus=load_cpus,
        inference_cpus=inference_cpus,
        checkpoint=str(snapshot),
    )
    write(root / "queue.json", queue)
    print(f"Resolved {len(queue['rows'])} jobs, {len(checks)} hashes; load CPUs {load_cpus}")


if __name__ == "__main__":
    main()
