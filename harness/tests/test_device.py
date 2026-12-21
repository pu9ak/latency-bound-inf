import threading
import time

from harness import device
from harness.device import DeviceSample, read_device_samples


def test_final_sample_brackets_measurement_end_without_waiting_for_next_interval(monkeypatch):
    sampler = device.DeviceSampler(interval_s=60)
    read = threading.Event()

    def sample():
        value = DeviceSample(t=time.monotonic(), gpu_w=10, board_w=20)
        read.set()
        return value

    monkeypatch.setattr(sampler, "_read_once", sample)
    with sampler:
        assert read.wait(timeout=1)
        end = time.monotonic()
    assert len(sampler.samples) == 2
    assert sampler.samples[0].t <= end <= sampler.samples[-1].t


def test_snapshot_keeps_the_boot_sm_mask_and_the_next_boot_one(tmp_path, monkeypatch):
    # The mask sets the SM count and is fixed at boot, so nvpmodel alone does not describe the GPU.
    in_force = tmp_path / "gpu_pg_mask_param"
    in_force.write_text("17353\n")
    monkeypatch.setattr(device, "GPU_PG_MASK", in_force)
    monkeypatch.setattr(device, "GPU_PG_MASK_NEXT_BOOT", tmp_path / "missing")
    snapshot = device.device_snapshot()
    assert snapshot["gpu_pg_mask"] == "17353\n"  # raw text, not parsed
    assert snapshot["gpu_pg_mask_next_boot"] is None  # off a Jetson: missing, not an error


def test_old_cells_without_clock_columns_still_load(tmp_path):
    (tmp_path / "power.csv").write_text("t,gpu_w,board_w\n1.0,20.0,40.0\n")
    assert read_device_samples(tmp_path) == [DeviceSample(t=1.0, gpu_w=20.0, board_w=40.0)]


def test_cells_with_the_memory_clock_column_load_it(tmp_path):
    (tmp_path / "power.csv").write_text(
        "t,gpu_w,board_w,gpu_mhz,memory_mhz\n1.0,20.0,40.0,1386.0,3200.0\n2.0,20.0,40.0,1386.0,\n"
    )
    first, second = read_device_samples(tmp_path)
    assert (first.gpu_mhz, first.memory_mhz) == (1386.0, 3200.0)
    assert second.memory_mhz is None  # not read in this sample


def fake_sysfs(tmp_path, monkeypatch, gpu_hz="1575000000\n", memory_hz="3200000000\n"):
    """Clock files in Hz, as devfreq reports them; no power sensors."""
    gpu_clock, memory_clock = tmp_path / "gpu_freq", tmp_path / "emc_freq"
    gpu_clock.write_text(gpu_hz)
    memory_clock.write_text(memory_hz)
    monkeypatch.setattr(device, "HWMON", tmp_path / "no-hwmon")
    monkeypatch.setattr(device, "GPU_CLOCK_FILE", gpu_clock)
    monkeypatch.setattr(device, "MEMORY_CLOCK_FILE", memory_clock)
    return gpu_clock, memory_clock


def sample_at(sampler, monkeypatch, times):
    """Take one sample at each of `times` (monotonic seconds)."""
    for t in times:
        monkeypatch.setattr(device.time, "monotonic", lambda t=t: t)
        sampler.samples.append(sampler._read_once())


def test_the_memory_clock_is_off_by_default(tmp_path, monkeypatch):
    fake_sysfs(tmp_path, monkeypatch)
    sampler = device.DeviceSampler()
    sample_at(sampler, monkeypatch, [0.0, 0.01])
    assert sampler.sensors["memory_clock"] is False
    assert [s.memory_mhz for s in sampler.samples] == [None, None]
    assert [s.gpu_mhz for s in sampler.samples] == [1575.0, 1575.0]


def test_the_memory_clock_is_read_at_its_own_interval(tmp_path, monkeypatch):
    fake_sysfs(tmp_path, monkeypatch)
    sampler = device.DeviceSampler(interval_s=0.01, memory_clock_interval_s=0.097)
    sample_at(sampler, monkeypatch, [0.005 + i * 0.01 for i in range(26)])
    sampler.write_csv(tmp_path / device.POWER_CSV)

    assert sampler.sensors == {
        "gpu_power": False,
        "board_power": False,
        "gpu_clock": True,
        "memory_clock": True,
        "memory_clock_interval_s": 0.097,
    }
    samples = read_device_samples(tmp_path)
    read_at = [i for i, s in enumerate(samples) if s.memory_mhz is not None]
    assert read_at == [0, 10, 20]  # t = 0.005, then the first samples at or after 0.102 and 0.199
    assert samples[0].memory_mhz == 3200.0
    assert all(s.gpu_mhz == 1575.0 for s in samples)  # every row has the GPU clock


def test_a_failed_read_is_counted_and_sampling_goes_on(tmp_path, monkeypatch):
    gpu_clock, memory_clock = fake_sysfs(tmp_path, monkeypatch, gpu_hz="busy\n")
    sampler = device.DeviceSampler(interval_s=0.005, memory_clock_interval_s=0.005)
    memory_clock.unlink()  # gone after start: OSError on every read
    with sampler:
        time.sleep(0.05)
    sampler.write_csv(tmp_path / device.POWER_CSV)

    n = len(sampler.samples)
    assert n > 2  # the thread did not die on the first bad read
    assert sampler.read_failures["gpu_clock"] == n  # ValueError from "busy"
    assert 0 < sampler.read_failures["memory_clock"] <= n
    assert all(s.gpu_mhz is None and s.memory_mhz is None for s in read_device_samples(tmp_path))


def test_gpu_co_tenants_handles_blank_lines_and_commas_in_names(monkeypatch):
    import subprocess

    out = "\n101, /usr/bin/my,app, 512\n\n202, /bin/ours, 128\n303, python3, [N/A]\n"
    monkeypatch.setattr(
        device.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=out, stderr=""),
    )
    assert device.gpu_co_tenants({202}) == [
        {"pid": 101, "name": "/usr/bin/my,app", "used_mib": "512"},
        {"pid": 303, "name": "python3", "used_mib": "[N/A]"},
    ]


def test_stop_process_kills_child_that_ignores_sigterm():
    import subprocess
    import sys

    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "ready"
    device.stop_process(proc, timeout_s=0.1)
    assert proc.poll() is not None


def test_process_sampler_is_daemon_and_keeps_fixed_cadence(monkeypatch):
    times = []

    def slow_query(pids):
        times.append(time.monotonic())
        time.sleep(0.02)
        return []

    monkeypatch.setattr(device, "gpu_co_tenants", slow_query)
    sampler = device.ProcessSampler(set(), interval_s=0.04)
    with sampler:
        assert sampler.thread.daemon is True
        time.sleep(0.11)
    assert len(times) >= 3
    # Fixed-cadence spacing (~40 ms), not interval + query duration (~60 ms).
    assert times[2] - times[0] < 0.105
