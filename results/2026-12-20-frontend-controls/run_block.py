"""One fresh native server, matched images, no per-request result-file writes."""
import argparse
import base64
import ctypes
import hashlib
import io
import json
import os
import struct
import time
from pathlib import Path

import httpx
from PIL import Image

from harness import config
from harness.engines.llama_server import LlamaServer, LlamaServerConfig
from harness.engines.openai_chat import encode_request, engine_events, parse_stream_line
from harness.tiles import load_tiles
from common import clocks


def process_clock(pid):
    libc = ctypes.CDLL(None, use_errno=True)
    ident = ctypes.c_int()
    function = libc.clock_getcpuclockid
    function.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    function.restype = ctypes.c_int
    status = function(pid, ctypes.byref(ident))
    if status:
        raise OSError(status, "clock_getcpuclockid failed")
    return ident.value


def make_body(png, prompt, mode, stage=True):
    body = json.loads(encode_request(png, prompt, 1))
    body["bench_stage_timing"] = stage
    if mode == "binary":
        body["messages"][0]["content"][0]["image_url"]["url"] = "bench:inline"
        raw = json.dumps(body).encode()
        return b"LBI1" + struct.pack("<I", len(raw)) + raw + png
    return json.dumps(body).encode()


def measured_send(client, endpoint, body, clock, request_id, due_ns=None):
    before = clocks()
    server_cpu_start = time.clock_gettime_ns(clock)
    client_cpu_start = time.process_time_ns()
    sent = time.monotonic_ns()
    chunks, first, last, parts = [], None, None, []
    failure = None
    try:
        with client.stream(
            "POST", endpoint + "/v1/chat/completions", content=body,
            headers={"Content-Type": "application/octet-stream" if body[:4] == b"LBI1" else "application/json"},
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                chunk = parse_stream_line(line)
                if chunk is None:
                    continue
                chunks.append(chunk)
                for choice in chunk.get("choices", []):
                    value = choice.get("delta", {}).get("content")
                    if value:
                        now = time.monotonic_ns()
                        first = now if first is None else first
                        last = now
                        parts.append(value)
    except Exception as exc:
        failure = repr(exc)
    end = time.monotonic_ns()
    client_cpu_end = time.process_time_ns()
    server_cpu_end = time.clock_gettime_ns(clock)
    result = dict(
        request_id=request_id, due_ns=due_ns, sent_ns=sent, end_ns=end,
        first_token_ns=first, last_token_ns=last, text="".join(parts),
        client_process_cpu_ns=client_cpu_end - client_cpu_start,
        server_process_cpu_ns=server_cpu_end - server_cpu_start,
        cpu_reference_scope="client request interval; server clock read immediately before and after",
        server_cpu_reads_end_ns=time.monotonic_ns(),
        body_bytes=len(body), body_sha256=hashlib.sha256(body).hexdigest(),
        before=before, after=clocks(), chunks=chunks, error=failure,
    )
    if failure is None and (last is None or not result["text"].strip()):
        result["error"] = "empty response"
    for chunk in chunks:
        for key in ("bench_stages", "engine_boundary", "usage", "timings"):
            if key in chunk:
                result[key] = chunk[key]
    return result


def validate(record, stage=True):
    if record["error"]:
        raise RuntimeError(record["error"])
    if record["text"].strip().lower() not in ("keep", "drop"):
        raise RuntimeError("invalid one-token workload label")
    engine_events(record.get("engine_boundary"), record["sent_ns"] / 1e9, record["end_ns"] / 1e9)
    if "engine_boundary" not in record:
        raise RuntimeError("missing engine boundary")
    if stage:
        data = record.get("bench_stages", {})
        if data.get("version") != "frontend-stages-v1" or data.get("clock") != "CLOCK_MONOTONIC":
            raise RuntimeError("missing stage clock or version")
        e = data["events"]
        names = ["route_entry", "json_begin", "json_end", "chat_begin", "chat_end", "image_decode_begin", "image_decode_end"]
        times = [e[name + "_wall_ns"] for name in names]
        if not record["sent_ns"] <= min(times) <= max(times) <= record["engine_boundary"]["submit_ns"]:
            raise RuntimeError("stage event outside expected frontend interval")
        if times != sorted(times):
            raise RuntimeError("stage events are not ordered")
        cpu = [e[name + "_thread_cpu_ns"] for name in names]
        if cpu != sorted(cpu):
            raise RuntimeError("frontend thread CPU events are not ordered")
    elif "bench_stages" in record:
        raise RuntimeError("disabled stage instrumentation still produced metadata")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    cfg = config.load(Path(job["config"]))
    tiles, source = load_tiles(cfg.tiles)
    pool, inputs = {}, []
    for index in job["input_indices"]:
        tile = tiles[index % len(tiles)]
        image = Image.open(io.BytesIO(tile.png)).convert("RGB")
        out = io.BytesIO()
        image.save(out, format="PNG", compress_level=0)
        uncompressed = out.getvalue()
        if Image.open(io.BytesIO(uncompressed)).convert("RGB").tobytes() != image.tobytes():
            raise RuntimeError("pixel mismatch after PNG format change")
        pool[index] = {
            "compressed-base64": make_body(tile.png, cfg.model.prompt, "base64"),
            "uncompressed-base64": make_body(uncompressed, cfg.model.prompt, "base64"),
            "uncompressed-binary": make_body(uncompressed, cfg.model.prompt, "binary"),
            "instrumentation-off": make_body(uncompressed, cfg.model.prompt, "base64", stage=False),
        }
        inputs.append(dict(index=index, tile_id=tile.tile_id, source=source,
                           width=image.width, height=image.height,
                           compressed_sha256=hashlib.sha256(tile.png).hexdigest(),
                           uncompressed_sha256=hashlib.sha256(uncompressed).hexdigest(),
                           rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                           compressed_bytes=len(tile.png), uncompressed_bytes=len(uncompressed)))
    server_cfg = LlamaServerConfig(
        model=cfg.llama_server.model, mmproj=cfg.llama_server.mmproj,
        server_bin=Path(job["server_bin"]), port=job["port"],
        env={"LLAMA_BENCH_BINARY": "1"},
    )
    output = dict(job=job, inputs=inputs, arms=[], warmups=[], complete=False)
    error = None
    try:
        with LlamaServer(server_cfg, args.job.with_suffix(".server.log")) as server:
            output["server"] = server.describe()
            output["server_pid"] = server.process.pid
            clock = process_clock(server.process.pid)
            with httpx.Client(timeout=120) as client:
                for arm in job["arms"]:
                    stage = arm != "instrumentation-off"
                    for warmup in range(job["warmups"]):
                        index = job["input_indices"][warmup % len(job["input_indices"])]
                        row = measured_send(client, server.endpoint, pool[index][arm], clock, f"warmup-{arm}-{warmup}")
                        output["warmups"].append(dict(arm=arm, record=row))
                        validate(row, stage)
                    begin = time.monotonic_ns() + int(job["cadence_s"] * 1e9)
                    records = []
                    output["arms"].append(dict(name=arm, records=records))
                    for i, index in enumerate(job["input_indices"]):
                        due = begin + int(i * job["cadence_s"] * 1e9)
                        delay = (due - time.monotonic_ns()) / 1e9
                        if delay > 0:
                            time.sleep(delay)
                        row = measured_send(client, server.endpoint, pool[index][arm], clock,
                                            f"b{job['block']:02d}-{arm}-i{index:03d}", due)
                        row.update(input_index=index, arm=arm, deadline_ns=due + int(job["deadline_s"] * 1e9))
                        records.append(row)
                        validate(row, stage)
                # Every matched transport/format request must preserve the workload.
                lookup = {arm["name"]: {r["input_index"]: r for r in arm["records"]} for arm in output["arms"]}
                for index in job["input_indices"]:
                    matched = [rows[index] for rows in lookup.values()]
                    if len({r["usage"]["prompt_tokens"] for r in matched}) != 1:
                        raise RuntimeError("prompt-token mismatch between control arms")
                    if len({r["text"] for r in matched}) != 1:
                        raise RuntimeError("label mismatch between matched control arms")
                    prompts = [r["bench_stages"]["formatted_prompt"] for r in matched if "bench_stages" in r]
                    if len(set(prompts)) > 1:
                        raise RuntimeError("formatted-prompt mismatch between matched controls")
        output["complete"] = True
    except BaseException as exc:
        error = exc
        output["error"] = repr(exc)
    finally:
        args.job.with_suffix(".records.json").write_text(json.dumps(output, indent=2) + "\n")
    if error:
        raise error


if __name__ == "__main__":
    main()
