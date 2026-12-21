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
    # (start, end, short, full, stream, graph, blocks, threads, regs, smem, correlation ID)
    return (start, end, name, name, stream, None, 1, 32, 32, 0, 0)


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
    # PyTorch (Stack B) names
    assert family("nvjet_sm110_tst_168x128_64x5_1_1") == "matmul"
    assert family("splitKreduce_kernel") == "matmul"
    assert family("flash_fwd_kernel") == "attention"
    assert family("vectorized_elementwise_kernel") == "elementwise"
    assert family("vectorized_layer_norm_kernel") == "normalization"
    assert family("CatArrayBatchedCopy") == "copy / convert"
    assert family("reduce_kernel") == "other"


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


def test_streams_of_other_engines_keep_their_number():
    kernels = [kernel(0, 1, "im2col", stream=3), kernel(1, 2, "gemm", stream=7)]
    assert label_streams(kernels, "lerobot") == {3: "stream 3", 7: "stream 7"}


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
    # nsys launch refuses collection options; they go to nsys start
    assert not any(a.startswith(("--gpuctxsw", "--gpu-metrics")) for a in args)


def test_collection_options_go_to_nsys_start():
    from visualizer.capture import collection_args

    assert collection_args(False) == ["--gpuctxsw=true"]
    assert collection_args(True) == ["--gpuctxsw=true", "--gpu-metrics-devices=all"]
    assert collection_args(False, soc_metrics=True) == [
        "--gpuctxsw=true", "--soc-metrics=true", "--soc-metrics-set=t264",
    ]  # fmt: skip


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
        cuda_trace="hardware", gpu_metrics=False, soc_metrics=False,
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
            staticSharedMemory, dynamicSharedMemory, correlationId);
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
            "(?, ?, ?, ?, ?, NULL, 1, 1, 1, 32, 1, 1, 32, 0, 0, 0)",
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


def test_gpu_slices_run_from_restore_to_save_and_name_their_process():
    # nsys --gpuctxsw is system-wide: tenant 0 (pid 10, ran the traced kernels) and a
    # neighbour (pid 20) take turns; each process can have several contexts.
    import sqlite3

    from visualizer.bundle import read_gpu_slices, slice_owners, union_ns

    def gpid(pid):
        return (1 << 56) | (pid << 24)

    db = sqlite3.connect(":memory:")
    db.execute(
        "create table GPU_CONTEXT_SWITCH_EVENTS (tag, contextId, globalPid, timestamp, seqNo)"
    )
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (globalPid)")
    db.execute("create table PROCESSES (pid, name)")
    restore, save = 8, 7
    events = [
        (restore, 1, gpid(10), 0), (save, 1, gpid(10), 2),    # tenant 0 runs 0-2
        (restore, 5, gpid(20), 2), (save, 5, gpid(20), 4),    # neighbour runs 2-4
        (restore, 2, gpid(10), 4), (save, 2, gpid(10), 6),    # tenant 0, another context
        (save, 9, gpid(20), 7),                               # a save with no restore: ignored
    ]  # fmt: skip
    db.executemany("insert into GPU_CONTEXT_SWITCH_EVENTS values (?, ?, ?, ?, ?)",
                   [(*e, i) for i, e in enumerate(events)])  # fmt: skip
    db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?)", (gpid(10),))
    db.executemany(
        "insert into PROCESSES values (?, ?)", [(10, "/x/llama-server"), (20, "llama-server")]
    )

    slices = read_gpu_slices(db)
    assert slices == [(0, 2, 10), (2, 4, 20), (4, 6, 10)]
    assert slice_owners(db, slices) == [
        {"pid": 10, "name": "llama-server", "tenant0": True},
        {"pid": 20, "name": "llama-server", "tenant0": False},
    ]
    assert union_ns([(0, 2), (1, 3), (5, 6)]) == 4
    assert read_gpu_slices(sqlite3.connect(":memory:")) is None  # not recorded


def test_under_sudo_the_traced_server_stays_root_like_mps_and_the_neighbours():
    from visualizer.capture import run_as_args

    assert run_as_args(euid=0) == ["--run-as=root"]
    assert run_as_args(euid=1001) == []


def test_dram_means_per_window_count_only_samples_inside_and_never_invent_zero():
    import numpy as np

    from visualizer.bundle import inside, window_means

    ts = np.array([0, 10, 20, 30, 40, 50])
    values = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    # windows [0, 25) -> 10, 20, 30; [35, 45) -> 50; [100, 200) -> nothing
    means, counts = window_means(ts, values, np.array([0, 35, 100]), np.array([25, 45, 200]))
    assert means == [20.0, 50.0, None] and counts == [3, 1, 0]
    # only samples inside tenant 0's slices [5, 15) and [28, 45): 10, 30 and 40 ms
    own = inside(ts, [(28, 45), (5, 15)])
    assert own.tolist() == [0, 1, 0, 1, 1, 0]
    means, counts = window_means(ts, values, np.array([0]), np.array([60]), own)
    assert means == [round((20 + 40 + 50) / 3, 2)] and counts == [3]


def test_the_dummy_engine_is_refused_before_anything_starts(tmp_path, monkeypatch):
    import argparse

    import pytest

    from harness.tests.test_preflight import CELL, CONFIG
    from visualizer import capture

    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(runs=tmp_path / "runs", wait=0) + CELL.format(id="m"))

    def must_not_start(*args, **kwargs):
        raise AssertionError("started before the engine was checked")

    monkeypatch.setattr(capture, "Tenants", must_not_start)
    monkeypatch.setattr(capture, "check_gpu_load", must_not_start)
    args = argparse.Namespace(
        config=config, cell="m", name="x", period=1.0, frames=1, out=tmp_path / "out",
        cuda_trace="auto", gpu_metrics=False, soc_metrics=False, engine="dummy",
    )  # fmt: skip
    with pytest.raises(capture.TraceRefused, match="dummy engine"):
        capture.capture(args)
    assert not (tmp_path / "out").exists()


def test_a_capped_or_moving_gpu_clock_is_a_warning():
    from visualizer.bundle import clock_warnings

    usual = {"governor": "nvhost_podgov", "min_freq": 54.0, "max_freq": 1575.0, "cur_freq": 1386.0}
    capped = usual | {"min_freq": 315.0, "max_freq": 315.0, "cur_freq": 315.0}
    steady = {"gpu_clock_mhz_before": 1386.0, "gpu_clock_mhz_after": 1386.0}
    assert (
        clock_warnings(steady | {"gpu_clock_limits_before": usual, "gpu_clock_limits_after": usual})
        == []
    )
    assert clock_warnings({}) == []  # captures from before the limits were recorded
    found = clock_warnings(
        {"gpu_clock_mhz_before": 1386.0, "gpu_clock_mhz_after": 315.0,
         "gpu_clock_limits_before": usual, "gpu_clock_limits_after": capped}
    )  # fmt: skip
    assert len(found) == 3 and "capped at 315 MHz" in found[2]


def test_the_clock_check_uses_only_samples_taken_while_frames_ran(tmp_path):
    from visualizer.bundle import clock_warnings, frame_clock

    usual = {"governor": "nvhost_podgov", "min_freq": 315.0, "max_freq": 1386.0, "cur_freq": 1386.0}
    idle_after = usual | {"cur_freq": 315.0}  # the governor drops the clock once the GPU idles
    csv = tmp_path / "gpu_clock.csv"
    csv.write_text("t_monotonic_s,gpu_clock_mhz\n1.0,315\n2.0,1386\n3.0,1386\n4.0,315\n")
    frames = [{"t_send_monotonic_s": 1.5, "t_done_monotonic_s": 3.5}]
    during = frame_clock(csv, frames)
    assert during == [1386.0, 1386.0]
    meta = {
        "gpu_clock_mhz_before": 1386.0,
        "gpu_clock_mhz_after": 315.0,
        "gpu_clock_limits_before": usual,
        "gpu_clock_limits_after": idle_after,
    }
    assert clock_warnings(meta, during) == []
    slow = clock_warnings(
        meta, frame_clock(csv, [{"t_send_monotonic_s": 0.5, "t_done_monotonic_s": 2.5}])
    )
    assert len(slow) == 1 and "fell to 315 MHz" in slow[0]
    assert frame_clock(tmp_path / "missing.csv", frames) is None
    assert frame_clock(csv, [{"i": 0}]) is None  # frames from before the monotonic times


def test_ncu_commands_select_one_exact_launch_and_respect_mps():
    from pathlib import Path

    from visualizer.capture import kernel_regex, ncu_command

    assert kernel_regex("flash_attn_tile") == "regex:^flash_attn_tile$"
    assert (
        kernel_regex("cutlass3x_sm100_tensorop_h256x_1...")
        == "regex:^cutlass3x_sm100_tensorop_h256x_1"
    )
    alone = ncu_command("warm", "mul_mat_q", 1, Path("x"), mps=False, skip=239)
    assert alone[alone.index("--launch-skip") + 1] == "239"
    assert "application" in alone and "--graph-profiling" in alone
    shared = ncu_command("warm", "mul_mat_q", 2, Path("x"), mps=True, skip=4)
    assert shared[1:3] == ["--mps", "control"] and "--graph-profiling" not in shared
    assert "application" not in shared  # ncu supports kernel and range replay only under MPS
    assert shared[shared.index("--launch-count") + 1] == "1"  # one launch per MPS client


def test_ncu_counters_outside_their_range_become_unknown():
    from visualizer.ncu import inconsistent, summary

    base = {"time_ns": 2e6, "clock_hz": 1.386e9, "sm_count": 6, "l1_hit_pct": 48.0,
            "l2_sectors": 7e6, "l2_miss_sectors": None, "stall_long_scoreboard": 3.0,
            "stall_selected": 1.0}  # fmt: skip
    assert inconsistent(base | {"l2_hit_pct": 77.8}) is None
    bad = summary(base | {"l2_hit_pct": 215.2})  # seen 2026-12-19 under MPS, busy neighbours
    assert bad["l2_hit_pct"] is None and bad["l2_invalid"].startswith("L2 hit rate 215.2%")
    good = summary(base | {"l2_hit_pct": 50.0})
    assert good["miss_mb"] == round(7e6 * 32 * 0.5 / 1e6, 2) and good["memory_stall_pct"] == 75.0


def test_cuda_memory_usage_gives_bytes_held_per_frame():
    import sqlite3

    from visualizer.bundle import read_cuda_memory

    db = sqlite3.connect(":memory:")
    db.execute(
        "create table CUDA_GPU_MEMORY_USAGE_EVENTS (start, bytes, memoryOperationType, memKind)"
    )
    db.execute("create table ENUM_CUDA_DEV_MEM_EVENT_OPER (id, name)")
    db.execute("create table ENUM_CUDA_MEM_KIND (id, label)")
    db.executemany("insert into ENUM_CUDA_DEV_MEM_EVENT_OPER values (?, ?)",
                   [(0, "CUDA_DEV_MEM_EVENT_OPR_ALLOCATION"),
                    (1, "CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION")])  # fmt: skip
    db.executemany("insert into ENUM_CUDA_MEM_KIND values (?, ?)", [(1, "Pinned"), (2, "Device")])
    db.executemany("insert into CUDA_GPU_MEMORY_USAGE_EVENTS values (?, ?, ?, ?)",
                   [(-50, 1000, 0, 2),  # weights, before the trace session: absolute levels
                    (2000, 500, 0, 2), (2200, 64, 0, 1),
                    (2500, 1000, 1, 2), (2600, 64, 1, 1)])  # fmt: skip
    frames = [{"index": 0, "t0_ns": 1000}]
    out = read_cuda_memory(db, frames, [3000])
    assert out["covers_start"] and out["held_bytes_end"]["device"] == 500
    assert out["held_bytes_end"]["pinned host"] == 0  # pinned host memory kept apart
    assert out["frames"]["0"] == [[0.0, 1000, 0], [1.0, 1500, 0], [1.2, 1500, 64],
                                  [1.5, 500, 64], [1.6, 500, 0]]  # fmt: skip


def test_expected_memory_time_uses_bandwidth_measured_for_the_sm_count():
    from visualizer.ncu import read_bandwidth

    assert read_bandwidth(20) == (1418.7, 256.0)
    assert read_bandwidth(6) == (594.7, 194.7)  # not 6/20 of the 20-SM value (425.6)
    l2, dram = read_bandwidth(13)  # halfway: linear between the two measurements
    assert abs(l2 - (594.7 + 1418.7) / 2) < 1e-6 and abs(dram - (194.7 + 256.0) / 2) < 1e-6
    assert read_bandwidth(1) == (594.7, 194.7)  # below the range: the nearest measurement


def test_frames_match_by_time_window_and_count_leftovers():
    from visualizer.bundle import match_frames

    # (start, end, ...) rows; windows on the trace clock: frame 0 [100, 200], frame 1 [500, 600]
    kernels = [(90, 95), (120, 130), (150, 160), (300, 310), (510, 520), (590, 650)]
    frames, outside = match_frames(kernels, {1: (500, 600), 0: (100, 200)})
    assert [len(f) for f in frames] == [2, 2] and outside == 2  # 90 and 300 start outside
    assert frames[1][-1][0] == 590  # a kernel that starts inside belongs, even if it ends later


def test_os_scheduler_gives_each_threads_on_cpu_intervals_per_frame():
    import sqlite3

    from visualizer.bundle import read_os_scheduler

    db = sqlite3.connect(":memory:")
    db.execute("create table SCHED_EVENTS (start, cpu, isSchedIn, globalTid)")
    tid_a, tid_b = (7 << 24) | 101, (7 << 24) | 102
    db.executemany("insert into SCHED_EVENTS values (?, ?, ?, ?)",
                   [(900, 0, 1, tid_a), (1500, 0, 0, tid_a),   # starts before the frame
                    (1200, 3, 1, tid_b), (1300, 3, 0, tid_b),
                    (5000, 1, 1, tid_a), (6000, 1, 0, tid_a)])  # fmt: skip
    out = read_os_scheduler(db, [{"index": 0, "t0_ns": 1000}], [2000])
    assert out["threads"] == [101, 102] and out["switches"] == 6
    assert out["frames"]["0"] == [[0.0, 0.5, 0, 0], [0.2, 0.1, 1, 3]]  # clipped to the frame


def test_overlapping_launches_count_once_as_an_interval_union():
    from visualizer.compare import union_us

    # two launches overlapping by 2 us and one inside another: 0-10, 8-15, 20-30, 22-25
    assert union_us([(0, 10), (8, 15), (20, 30), (22, 25)]) == 25  # not the 35 a sum would give
    assert union_us([]) == 0


def test_a_hung_nsys_shutdown_still_ends_the_traced_process(monkeypatch):
    import subprocess

    from visualizer import capture

    def hung(command, **kwargs):
        assert kwargs["timeout"] is not None
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    process = subprocess.Popen(["sleep", "60"])
    monkeypatch.setattr(capture.subprocess, "run", hung)
    capture.shutdown_session("lbi-test", process, wait_s=0.1)
    assert process.poll() is not None
