import json
import sqlite3
from pathlib import Path

from visualizer.bundle import (
    blocks_per_sm,
    build,
    family,
    frame_line,
    idle_ns,
    label_streams,
    split_frames,
)

THOR = {
    "sms": 20,
    "max_warps_per_sm": 48,
    "max_registers_per_sm": 65536,
    "max_shmem_per_sm": 233472,
    "max_blocks_per_sm": 32,
    "threads_per_warp": 32,
}


def kernel(start, end, name="k", stream=1):
    # (start, end, short, full, stream, graph, blocks, threads, regs, smem)
    return (start, end, name, name, stream, None, 1, 32, 32, 0)


def test_kernel_families_follow_the_name():
    assert family("flash_attn_tile") == "attention"
    assert family("soft_max_f32") == "attention"
    assert family("mul_mat_q") == "matmul"
    assert family("cutlass3x_sm100_tensorop_h256x") == "matmul"
    assert family("rms_norm_mul_rope_f32") == "normalization"
    assert family("convert_unary_cont_vec4") == "copy / convert"
    assert family("quantize_q8_1") == "quantize"
    assert family("k_bin_bcast") == "elementwise"
    assert family("something_new") == "other"


def test_blocks_per_sm_takes_the_tightest_limit():
    # flash_attn_tile on the Thor: 256 threads, 106 registers, 19 KB shared memory.
    # Registers allow 2 blocks (8 warps x 3584 registers each), the tightest limit.
    assert blocks_per_sm(THOR, threads=256, regs=106, smem=19168) == 2
    # A tiny kernel is limited by the 32-blocks-per-SM cap.
    assert blocks_per_sm(THOR, threads=32, regs=16, smem=0) == 32


def test_frames_split_on_long_gaps_and_idle_counts_only_when_nothing_runs():
    ms = 1_000_000
    kernels = [kernel(0, 10 * ms), kernel(5 * ms, 12 * ms, stream=2), kernel(20 * ms, 30 * ms),
               kernel(2000 * ms, 2010 * ms)]  # fmt: skip
    frames = split_frames(kernels)
    assert [len(f) for f in frames] == [3, 1]
    # 0-12 ms busy (two streams overlap), 12-20 ms idle, 20-30 ms busy.
    assert idle_ns(frames[0]) == 8 * ms


def test_the_stream_that_embeds_patches_is_the_vision_encoder():
    kernels = [kernel(0, 1, "mul_mat_q", stream=17), kernel(2, 3, "im2col_kernel", stream=18)]
    assert label_streams(kernels) == {17: "language model", 18: "vision encoder"}


def test_ncu_summary_averages_launches_and_turns_stall_samples_into_shares():
    from visualizer.bundle import summarize_ncu

    header = [
        "Kernel Name", "gpu__time_duration.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle",
        "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle_not_issued",
        "smsp__pcsamp_warps_issue_stalled_long_scoreboard",
        "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
    ]  # fmt: skip
    units = ["", "msecond", "%", "", "", "", "%"]
    data = [["k", "40", "80", "30", "99", "10", "50"], ["k", "50", "90", "30", "99", "30", "60"]]
    summary = summarize_ncu(header, units, data)
    assert summary["launches"] == 2
    assert summary["time_us"] == 45_000  # mean of 40 and 50 ms
    assert summary["sm_pct"] == 85
    # the _not_issued counters are a different view of the same samples and are left out
    assert summary["stalls_pct"] == {"math_pipe_throttle": 60.0, "long_scoreboard": 40.0}
    assert summary["pipes_pct"] == {"fma": 55.0}


def test_assigned_sms_come_from_mps_and_are_checked_against_nsys():
    from visualizer.bundle import sms_assigned

    # Inside a partition nsys reports only the partition's SMs: the tenant's own view.
    meta = {"sharing": "mps-partitioned", "tenancy": {"sms_verified": [6], "gpu_sms": 12}}
    assert sms_assigned(meta, THOR | {"sms": 6}) == {
        "sms": 6, "of": 12, "source": "MPS partition, MPS lspart; nsys agrees", "agrees": True
    }  # fmt: skip
    # MPS's accounting and the CUDA context disagree: the partition may not hold.
    assert sms_assigned(meta, THOR)["agrees"] is False
    assert sms_assigned(meta, THOR)["source"].endswith("nsys saw 20 SMs")
    # An older partitioned capture has no read-back; the old manifest's size is labelled as such.
    # Its whole-GPU total is unknown: nsys reports only the partition's SMs.
    old = {"sharing": "mps-partitioned", "tenancy": {"sms_per_tenant": 6}}
    assert sms_assigned(old, THOR | {"sms": 6}) == {
        "sms": 6, "of": None, "agrees": True,
        "source": "MPS partition, from config (not read back); nsys agrees",
    }  # fmt: skip
    # Neither the read-back nor the old field: unknown, not guessed.
    assert sms_assigned({"sharing": "mps-partitioned", "tenancy": {}}, THOR)["sms"] is None
    timeslice = sms_assigned({"sharing": "timeslice"}, THOR)
    assert timeslice["sms"] == 20 and timeslice["agrees"] is None


def test_the_saved_6_sm_capture_agrees_with_nsys():
    # Thor, 2026-11-30: MPS said 6 SMs; nsys inside the partition also saw 6.
    import json

    from visualizer.bundle import sms_assigned

    folder = Path(__file__).parents[2] / "results/2026-11-30-preflight-and-partition-checks"
    bundle = json.loads((folder / "profile-s4-n1-6sm/bundle.json").read_text())
    assert sms_assigned(bundle["meta"], bundle["gpu"])["agrees"] is True


def test_mps_captures_use_the_software_cuda_trace():
    import pytest

    from visualizer.capture import cuda_trace_args

    # The hardware trace records no kernels for an MPS client on the Thor.
    for sharing in ("mps", "mps-partitioned"):
        args, kind = cuda_trace_args(sharing)
        assert "--trace=cuda-sw,nvtx" in args and kind == "software"
    args, kind = cuda_trace_args("timeslice")
    assert "--trace=cuda,nvtx" in args and kind == "hardware"
    # Forcing the software trace on a timeslice capture makes it comparable with an MPS one.
    args, kind = cuda_trace_args("timeslice", "software")
    assert "--trace=cuda-sw,nvtx" in args and kind == "software"
    with pytest.raises(ValueError, match="no kernels under MPS"):
        cuda_trace_args("mps-partitioned", "hardware")


def test_a_report_without_kernels_fails_with_a_clear_message():
    import sqlite3

    import pytest

    from visualizer.bundle import read_kernels

    with pytest.raises(ValueError, match="no kernels"):
        read_kernels(sqlite3.connect(":memory:"))


def test_a_refused_trace_starts_nothing(tmp_path, monkeypatch):
    # --cuda-trace hardware on an MPS cell: refused before any folder, daemon or tenant.
    import argparse

    import pytest

    from harness.tests.test_preflight import CELL, CONFIG
    from visualizer import capture

    config = tmp_path / "c.toml"
    config.write_text(
        CONFIG.format(runs=tmp_path / "runs", wait=0)
        + f'[tenancy]\nmps_dir = "{tmp_path / "mps"}"\n'
        + CELL.format(id="m")
        + 'sharing = "mps"\n'
    )

    def must_not_start(*args, **kwargs):
        raise AssertionError("started before the trace was checked")

    monkeypatch.setattr(capture, "Tenants", must_not_start)
    monkeypatch.setattr(capture, "nsys", must_not_start)
    args = argparse.Namespace(
        config=config, cell="m", name="x", period=1.0, frames=1, out=tmp_path / "out",
        cuda_trace="hardware", gpu_metrics=False,
    )  # fmt: skip
    with pytest.raises(capture.TraceRefused, match="sharing = 'mps'"):
        capture.capture(args)
    assert not (tmp_path / "out").exists()


def write_profile(
    folder: Path, kernels: list[tuple[int, int, str, int]], client_frames: list[dict]
):
    """A capture folder as the harness leaves it: nsys export, client frames, meta."""
    folder.mkdir()
    db = sqlite3.connect(folder / "profile.sqlite")
    db.executescript(
        """
        create table TARGET_INFO_GPU (name, smCount, clockRate, memoryBandwidth, l2CacheSize,
            maxWarpsPerSm, maxRegistersPerSm, maxShmemPerSm, maxBlocksPerSm, threadsPerWarp,
            computeMajor, computeMinor);
        create table StringIds (id integer primary key, value text);
        create table CUPTI_ACTIVITY_KIND_KERNEL (start, end, shortName, demangledName, streamId,
            graphId, gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread,
            staticSharedMemory, dynamicSharedMemory);
        create table CUPTI_ACTIVITY_KIND_MEMCPY (start, end, bytes, copyKind, streamId);
        insert into TARGET_INFO_GPU values ('Thor', 20, 1e9, 1e11, 1e6, 48, 65536, 233472, 32, 32,
            11, 0);
        """
    )
    ids: dict[str, int] = {}
    for start, end, name, stream in kernels:
        ids.setdefault(name, len(ids) + 1)
        db.execute(
            "insert into CUPTI_ACTIVITY_KIND_KERNEL values "
            "(?, ?, ?, ?, ?, NULL, 1, 1, 1, 32, 1, 1, 32, 0, 0)",
            (start, end, ids[name], ids[name], stream),
        )
    db.executemany("insert into StringIds values (?, ?)", [(i, n) for n, i in ids.items()])
    db.commit()
    db.close()
    (folder / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in client_frames))
    (folder / "meta.json").write_text("{}")


def test_no_kernels_means_no_frames():
    assert split_frames([]) == []


def test_a_trace_with_no_kernels_builds_with_no_frames_and_says_so(tmp_path):
    folder = tmp_path / "empty"
    write_profile(folder, kernels=[], client_frames=[{"latency_ms": 900.0}, {"latency_ms": 880.0}])

    bundle = build(folder)

    assert bundle["frames"] == []
    assert "0 frames in the trace, 2 sent by the client" in bundle["warnings"]
    assert "no kernels in the trace: nothing to chart" in bundle["warnings"]
    assert json.loads((folder / "bundle.json").read_text())["frames"] == []
    assert not (folder / "bundle.json.partial").exists()  # the write replaces the file whole


def test_a_frame_count_that_disagrees_with_the_client_is_a_warning(tmp_path):
    ms = 1_000_000
    folder = tmp_path / "mismatch"
    kernels = [(0, 10 * ms, "k", 1), (2000 * ms, 2010 * ms, "k", 1)]  # two frames in the trace
    client = [{"latency_ms": 900.0}, {"latency_ms": 880.0}, {"latency_ms": 870.0}]
    write_profile(folder, kernels, client)

    bundle = build(folder)

    assert len(bundle["frames"]) == 2
    assert "2 frames in the trace, 3 sent by the client" in bundle["warnings"]
    assert "no kernels in the trace: nothing to chart" not in bundle["warnings"]


def test_the_frame_line_says_when_the_client_latency_is_missing():
    frame = {
        "index": 3,
        "kernels": 7,
        "gpu_span_ms": 12.5,
        "idle_ms": 1.0,
        "client_latency_ms": None,
    }
    assert frame_line(frame) == (
        "frame 3: 7 kernels, GPU span 12.5 ms, idle 1.0 ms, client latency unknown"
    )
    assert frame_line(frame | {"client_latency_ms": 1000.4}).endswith("client 1000 ms")
