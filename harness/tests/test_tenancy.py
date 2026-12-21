import subprocess
from itertools import islice
from pathlib import Path

import pytest

from harness import config as config_module
from harness import tenancy
from harness.background import send_times
from harness.engines.llama_server import Container, LlamaServerConfig, docker_command
from harness.mps import LspartGpu, Mps, read_lspart
from harness.tenancy import Tenants, container_name, server_config, server_config_problems

LSPART = """\
GPU                  Partition                            free     used     free   used   clients
                                                          chunks   chunks   SM     SM
GPU-a7                                                    10       0        20     0
"""

BASE = """
[harness]
runs_dir = "runs"
[model]
name = "m"
quant = "q"
prompt = "p"
max_tokens = 1
[container]
image = "lbi-llama-server:v1"
cuda_dir = "/usr/local/cuda-13.2"
[tenancy]
mps_dir = "~/.lbi-mps"
"""


def load(tmp_path: Path, text: str):
    path = tmp_path / "c.toml"
    path.write_text(text)
    return config_module.load(path)


def test_steady_and_bursty_send_at_the_same_mean_rate():
    n = 20_000
    steady = list(islice(send_times("steady", 0.0, 3.0, 5, seed=1), n))
    bursty = list(islice(send_times("bursty", 0.0, 3.0, 5, seed=1), n))
    # Same mean rate: about one request per 3 s for both.
    assert abs(steady[-1] / n - 3.0) < 0.1
    starts = [t for t in bursty if t is not None]
    assert len(starts) == n // 5
    assert abs(starts[-1] / n - 3.0) < 0.15
    # Bursty: only the first request of each burst has a time; the other four go at once.
    assert bursty[1:5] == [None] * 4 and bursty[5] is not None
    assert list(islice(send_times("saturating", 0.0, 3.0, 5, seed=1), 3)) == [None] * 3
    # Seeded, so a cell's background load can be replayed.
    assert list(islice(send_times("steady", 0.0, 3.0, 5, seed=1), 5)) == steady[:5]


def test_lspart_gives_chunks_and_sms():
    assert read_lspart(LSPART) == LspartGpu(free_chunks=10, used_chunks=0, free_sms=20, used_sms=0)


def test_timeslice_needs_no_mps_environment():
    mps = Mps("timeslice", 3, Path("/x"))
    with mps:
        assert mps.env(0) == {}


def test_container_mounts_build_cuda_and_model_and_passes_mps_env():
    config = LlamaServerConfig(
        model=Path("/models/g/model.gguf"),
        mmproj=Path("/models/g/mmproj.gguf"),
        server_bin=Path("/src/llama.cpp/build/bin/llama-server"),
        container=Container("img", "t1", Path("/usr/local/cuda-13.2"), writable=(Path("/m"),)),
        env={"CUDA_MPS_PIPE_DIRECTORY": "/m/pipe"},
    )
    command = docker_command(config, ["llama-server", "--port", "1"])
    joined = " ".join(command)
    assert command[:2] == ["docker", "run"] and command[-3:] == ["llama-server", "--port", "1"]
    for mount in [
        "/src/llama.cpp/build:/src/llama.cpp/build:ro",
        "/models/g:/models/g:ro",
        "/usr/local/cuda-13.2:/usr/local/cuda-13.2:ro",
        "/m:/m ",
    ]:
        assert mount in joined + " "
    assert "CUDA_MPS_PIPE_DIRECTORY=/m/pipe" in joined
    assert "--ipc host" in joined and "--network host" in joined


def test_cells_with_tenants_need_a_load_and_known_sharing(tmp_path):
    good = load(
        tmp_path,
        BASE + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\n'
        'tenants = 3\nload = "bursty"\nsharing = "mps-partitioned"\nplacement = "container"\n',
    )
    cell = good.cell("a")
    assert (cell.tenants, cell.load, cell.sharing) == (3, "bursty", "mps-partitioned")
    assert good.tenancy.mps_dir == Path("~/.lbi-mps").expanduser()

    with pytest.raises(ValueError, match="need a load"):
        load(tmp_path, BASE + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\ntenants = 2\n')
    with pytest.raises(ValueError, match="sharing"):
        load(tmp_path, BASE + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\nsharing = "mig"\n')


def test_alone_host_cells_need_no_container_or_tenancy_sections(tmp_path):
    plain = BASE.split("[container]")[0]
    config = load(tmp_path, plain + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\n')
    assert config.container is None and config.tenancy is None
    with pytest.raises(ValueError, match="no \\[container\\]"):
        load(
            tmp_path,
            plain + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\nplacement = "container"\n',
        )


class FakeMpsControl:
    """Answers `lspart` and `sm_partition add` like an MPS daemon in static partitioning mode.

    The default is the Thor: 10 chunks of 2 SMs. `sms_per_chunk_given` lets a
    test make MPS hand out a different size than asked for.
    """

    def __init__(self, chunks: int = 10, sms_per_chunk: int = 2, sms_per_chunk_given=None):
        self.chunks = chunks
        self.sms_per_chunk = sms_per_chunk
        self.sms_per_chunk_given = sms_per_chunk_given or sms_per_chunk
        self.chunks_requested: list[int] = []
        self.used_chunks = 0
        self.used_sms = 0

    def __call__(self, command: str, check: bool = True) -> str:
        if command == "lspart":
            free_sms = self.chunks * self.sms_per_chunk - self.used_sms
            gpu = f"GPU-a7  {self.chunks - self.used_chunks}  {self.used_chunks}  "
            return "\n".join([*LSPART.splitlines()[:2], gpu + f"{free_sms}  {self.used_sms}", ""])
        if not command.startswith("sm_partition add "):
            return ""  # quit, get_server_list: nothing the tests read
        uuid, chunks = command.removeprefix("sm_partition add ").split()
        self.chunks_requested.append(int(chunks))
        self.used_chunks += int(chunks)
        self.used_sms += int(chunks) * self.sms_per_chunk_given
        return f"Partition {uuid}/p{len(self.chunks_requested)} created\n"


def partitioned(monkeypatch, tenants: int, sms, control: FakeMpsControl) -> Mps:
    monkeypatch.setattr("harness.mps.gpu_uuid", lambda: "GPU-a7")
    mps = Mps("mps-partitioned", tenants, Path("/x"), sms)
    mps._control = control
    mps._partition()
    return mps


def test_a_6_sm_partition_asks_mps_for_3_chunks_and_records_what_lspart_reports(monkeypatch):
    control = FakeMpsControl()
    mps = partitioned(monkeypatch, 1, (6,), control)
    assert control.chunks_requested == [3]
    assert mps.env(0)["CUDA_MPS_SM_PARTITION"] == "GPU-a7/p1"
    described = mps.describe()
    assert described["sms_verified"] == [6] and described["sms_per_tenant"] == 6
    assert described["sms_requested"] == [6]
    assert "14" in described["lspart"]  # 20 - 6 SMs free, the raw MPS text is kept
    assert (described["gpu_sms"], described["sms_per_chunk"]) == (20, 2)  # from lspart


def test_partition_sizes_can_differ_per_tenant(monkeypatch):
    control = FakeMpsControl()
    mps = partitioned(monkeypatch, 3, (10, 4, 2), control)
    assert control.chunks_requested == [5, 2, 1]
    assert mps.describe()["sms_verified"] == [10, 4, 2]


def test_without_a_size_the_split_stays_equal(monkeypatch):
    control = FakeMpsControl()
    mps = partitioned(monkeypatch, 3, None, control)
    assert control.chunks_requested == [3, 3, 3]
    described = mps.describe()
    assert described["sms_verified"] == [6, 6, 6]
    # The config asked for no size: the split is recorded as planned, not as requested.
    assert described["sms_requested"] is None and described["sms_planned"] == [6, 6, 6]


def test_a_partition_of_another_size_than_asked_is_an_error(monkeypatch):
    with pytest.raises(RuntimeError, match=r"lspart reports \[12\]"):
        partitioned(monkeypatch, 1, (6,), FakeMpsControl(sms_per_chunk_given=4))


def test_the_gpu_size_and_chunk_come_from_lspart_not_from_constants(monkeypatch):
    # A GPU that is not the Thor: 8 chunks of 4 SMs.
    control = FakeMpsControl(chunks=8, sms_per_chunk=4)
    mps = partitioned(monkeypatch, 2, (12, 20), control)
    assert control.chunks_requested == [3, 5]
    described = mps.describe()
    assert (described["gpu_sms"], described["sms_per_chunk"]) == (32, 4)
    assert described["sms_verified"] == [12, 20]
    assert partitioned(monkeypatch, 3, None, FakeMpsControl(8, 4)).sms_verified == [8, 8, 8]


@pytest.mark.parametrize(
    ("tenants", "sms", "error"),
    [
        (1, (5,), r"\[5\] is not a whole number of chunks: this GPU has 20 SMs in chunks of 2"),
        (1, (22,), "needs 22 SMs, 20 are free"),
        (3, (8, 8, 8), "needs 24 SMs, 20 are free"),
    ],
)
def test_sizes_that_do_not_fit_this_gpu_fail_before_any_partition_is_made(
    monkeypatch, tenants, sms, error
):
    control = FakeMpsControl()
    with pytest.raises(ValueError, match=error):
        partitioned(monkeypatch, tenants, sms, control)
    assert control.chunks_requested == []


def cell(extra: str) -> str:
    return (
        BASE + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\nplacement = "container"\n' + extra
    )


def test_sms_per_tenant_is_one_size_or_one_per_tenant(tmp_path):
    one = load(tmp_path, cell('sharing = "mps-partitioned"\nsms_per_tenant = 6\n'))
    assert one.cell("a").sms_per_tenant == (6,)
    three = load(
        tmp_path,
        cell('tenants = 3\nload = "idle"\nsharing = "mps-partitioned"\nsms_per_tenant = 4\n'),
    )
    assert three.cell("a").sms_per_tenant == (4, 4, 4)
    mixed = load(
        tmp_path,
        cell('tenants = 2\nload = "idle"\nsharing = "mps-partitioned"\nsms_per_tenant = [10, 6]\n'),
    )
    assert mixed.cell("a").sms_per_tenant == (10, 6)
    # Absent: None, and Mps splits equally (as before).
    assert load(tmp_path, cell('sharing = "mps-partitioned"\n')).cell("a").sms_per_tenant is None


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        ('sharing = "mps-partitioned"\nsms_per_tenant = 0\n', "not a positive whole number"),
        ('sharing = "mps-partitioned"\nsms_per_tenant = 2.5\n', "not a positive whole number"),
        ('sharing = "mps-partitioned"\nsms_per_tenant = true\n', "not a positive whole number"),
        (
            'tenants = 2\nload = "idle"\nsharing = "mps-partitioned"\nsms_per_tenant = [6]\n',
            "1 sizes for 2 tenants",
        ),
        ('sharing = "mps"\nsms_per_tenant = 6\n', "needs sharing = 'mps-partitioned'"),
        ("sms_per_tenant = 6\n", "needs sharing = 'mps-partitioned'"),
    ],
)
def test_bad_partition_sizes_are_refused_at_load(tmp_path, extra, error):
    with pytest.raises(ValueError, match=error):
        load(tmp_path, cell(extra))


S4_SWEEP = {"s4-n1-20sm": 20, "s4-n1-12sm": 12, "s4-n1-10sm": 10, "s4-n1-6sm": 6, "s4-n1-4sm": 4}


def test_the_s4_sweep_differs_only_in_the_partition_size():
    config = config_module.load(Path(__file__).parents[2] / "configs/space_multitenancy.toml")
    sweep = [config.cell(cell_id) for cell_id in S4_SWEEP]
    for s4, sms in zip(sweep, S4_SWEEP.values(), strict=True):
        # The 20-SM baseline is an MPS partition too, so MPS is not the difference.
        assert (s4.tenants, s4.sharing, s4.sms_per_tenant) == (1, "mps-partitioned", (sms,))
    assert len({(c.cadence_s, c.frames, c.placement, c.load) for c in sweep}) == 1
    # Every other partitioned cell pins the 20-SM equal split, so a smaller boot skips
    # it instead of quietly giving each tenant fewer SMs.
    for c in config.cells:
        if c.sharing == "mps-partitioned" and c.id not in S4_SWEEP:
            assert c.sms_per_tenant == (2 * (10 // c.tenants),) * c.tenants, c.id


def test_device_limits_are_not_checked_at_config_load(tmp_path):
    # An odd size or one larger than the Thor is not refused here: another GPU may take it.
    # Mps checks it against lspart when the cell starts (see the tests above).
    odd = load(tmp_path, cell('sharing = "mps-partitioned"\nsms_per_tenant = 5\n'))
    assert odd.cell("a").sms_per_tenant == (5,)
    big = load(tmp_path, cell('sharing = "mps-partitioned"\nsms_per_tenant = 64\n'))
    assert big.cell("a").sms_per_tenant == (64,)


def test_a_size_that_does_not_fit_stops_the_daemon_it_started(monkeypatch):
    monkeypatch.setattr("harness.mps.subprocess.run", lambda *a, **k: None)  # daemon start
    monkeypatch.setattr("harness.mps.mps_processes", lambda: "")
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: None)
    monkeypatch.setattr("harness.mps.time.sleep", lambda s: None)
    monkeypatch.setattr("harness.mps.gpu_uuid", lambda: "GPU-a7")
    control = FakeMpsControl()
    commands = []
    mps = Mps("mps-partitioned", 1, Path("/x"), (22,))
    mps._control = lambda command, check=True: commands.append(command) or control(command)
    with pytest.raises(ValueError, match="needs 22 SMs"):
        with mps:
            pass
    assert commands[-1] == "quit" and control.chunks_requested == []


def test_alone_cell_without_tenancy_section_can_be_described(tmp_path):
    plain = BASE.split("[container]")[0]
    config = load(tmp_path, plain + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\n')
    described = Tenants(config, config.cells[0], tmp_path).describe()
    assert described["tenants"] == 1
    assert described["background_period_s"] is None and described["burst_size"] is None
    assert described["image"] is None


def test_a_failed_mps_control_command_raises_with_its_stderr(monkeypatch):
    def failed(*args, **kwargs):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="cannot connect")

    monkeypatch.setattr("harness.mps.subprocess.run", failed)
    mps = Mps("mps-partitioned", 1, Path("/x"))
    with pytest.raises(RuntimeError, match="'lspart' exited 1: .*stderr 'cannot connect'"):
        mps._control("lspart")
    assert mps._control("quit", check=False) == ""  # stopping a daemon that never started


def test_other_mps_processes_are_recorded_and_warned_about(monkeypatch, capsys):
    ps = (
        "  PID USER ARGS\n 41 pulak nvidia-cuda-mps-control -d\n 42 rohan python run.py\n"
        " 43 root /usr/bin/nvidia-cuda-mps-server -force-tegra\n"
        " 44 rohan grep nvidia-cuda-mps\n"  # names MPS but is not MPS
        " 45 rohan bash -c ps | grep nvidia-cuda-mps-control\n"
    )

    def run(command, **kwargs):  # `ps`, then the daemon start
        return subprocess.CompletedProcess(command, 0, stdout=ps, stderr="")

    monkeypatch.setattr("harness.mps.subprocess.run", run)
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: None)
    monkeypatch.setattr("harness.mps.time.sleep", lambda s: None)
    mps = Mps("mps-partitioned", 1, Path("/x"))
    mps._start_daemon()
    assert mps.describe()["other_mps_at_start"] == (
        " 41 pulak nvidia-cuda-mps-control -d\n"
        " 43 root /usr/bin/nvidia-cuda-mps-server -force-tegra\n"
    )
    assert "other MPS processes are running" in capsys.readouterr().err


LLAMA_SERVER = """
[llama_server]
server_bin = "/src/llama.cpp/build/bin/llama-server"
model = "/models/g/model.gguf"
mmproj = "/models/g/mmproj.gguf"
"""


def test_an_alone_container_cell_needs_no_tenancy_section(tmp_path):
    # Issue #35: server_config() read config.tenancy.mps_dir, and a plain alone cell has no
    # [tenancy] section, so the cell stopped at server start.
    no_tenancy = BASE.replace('[tenancy]\nmps_dir = "~/.lbi-mps"\n', "")
    config = load(
        tmp_path,
        no_tenancy
        + LLAMA_SERVER
        + '[[cells]]\nid = "alone"\ncadence_s = 3\nframes = 5\nplacement = "container"\n',
    )
    assert config.tenancy is None
    server = server_config(config, 8081, "lbi-alone-tenant0", {})
    assert server.container.name == "lbi-alone-tenant0"
    assert server.container.writable == ()  # no MPS directory to share
    # With a [tenancy] section the container still gets the MPS directory, writable.
    with_tenancy = load(tmp_path, BASE + LLAMA_SERVER)
    writable = server_config(with_tenancy, 8081, "t0", {}).container.writable
    assert writable == (with_tenancy.tenancy.mps_dir,)


def test_check_builds_the_container_names_a_run_uses(tmp_path, monkeypatch):
    # The check and the run (controller.run_cell, Tenants) both name containers with
    # container_name(), so a check finds the settings that a cell will start with.
    config = load(
        tmp_path,
        BASE + LLAMA_SERVER + '[[cells]]\nid = "host"\ncadence_s = 3\nframes = 5\n'
        'tenants = 2\nload = "idle"\nsharing = "timeslice"\n'
        '[[cells]]\nid = "box"\ncadence_s = 3\nframes = 5\nplacement = "container"\n',
    )
    built = []
    monkeypatch.setattr(tenancy, "server_config", lambda c, port, name, env: built.append(name))
    assert server_config_problems(config, config.cells) == []
    # Tenant 0 of a host cell has no container; every other tenant has one.
    assert built == [None, "lbi-host-tenant1", "lbi-box-tenant0"]
    assert container_name(config.cell("box"), 0) == "lbi-box-tenant0"


def test_mps_detects_running_idle_daemon_without_starting_a_second(tmp_path, monkeypatch):
    (tmp_path / "pipe").mkdir()
    (tmp_path / "pipe" / "control").write_text("")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs.get("input")))
        # `get_server_list` succeeds (exit 0) with empty stdout when idle.
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("harness.mps.subprocess.run", fake_run)
    mps = Mps("mps", 2, tmp_path)
    with pytest.raises(RuntimeError, match="already running"):
        mps._start_daemon()
    assert calls == [(["nvidia-cuda-mps-control"], "get_server_list\n")]


def test_background_run_cancels_pending_waiters_and_logs_value_errors(tmp_path, monkeypatch):
    import argparse
    import asyncio
    import json
    from contextlib import asynccontextmanager

    from harness import background
    from harness.engines.base import Reply
    from harness.engines.openai_chat import OpenAIChatClient

    cfg_path = tmp_path / "c.toml"
    cfg_path.write_text(BASE + LLAMA_SERVER + '[[cells]]\nid = "a"\ncadence_s = 1\nframes = 1\n')
    out_path = tmp_path / "bg.jsonl"
    stop = asyncio.Event()
    calls = 0
    observed_tasks = []

    async def fast_sleep(target):
        await asyncio.sleep(0)

    @asynccontextmanager
    async def fake_session(self, url):
        async def send(body):
            nonlocal calls
            calls += 1
            observed_tasks.append(len(asyncio.all_tasks()))
            if calls == 2:
                raise ValueError("empty stream")
            if calls == 4:
                stop.set()
            return Reply(1.0, 1.1, "keep", 10, 1, 5.0, 0.5)

        yield send

    monkeypatch.setattr(background, "sleep_until", fast_sleep)
    monkeypatch.setattr(OpenAIChatClient, "session", fake_session)
    args = argparse.Namespace(
        config=cfg_path,
        port=8082,
        load="steady",
        period_s=0.01,
        burst_size=1,
        seed=1,
        tile_offset=0,
        out=out_path,
    )
    asyncio.run(background.run(args, stop))
    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert len(rows) == 4
    assert "empty stream" in rows[1]["error"]
    # Task count stays bounded (no leaked stop.wait() tasks per iteration).
    assert max(observed_tasks) == min(observed_tasks)


def test_stop_generators_warns_when_background_exited_early(tmp_path, capsys):
    import sys

    plain = BASE.split("[container]")[0]
    cfg = load(tmp_path, plain + '[[cells]]\nid = "a"\ncadence_s = 3\nframes = 5\n')
    group = Tenants(cfg, cfg.cells[0], tmp_path)
    exited = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(7)"])
    exited.wait(timeout=5)
    group._generators.append(exited)
    group._stop_generators()
    assert "exited early with status 7" in capsys.readouterr().err


def test_compute_neighbours_run_one_program_each_and_no_server(tmp_path, monkeypatch):
    config = load(
        tmp_path,
        BASE + '[[cells]]\nid = "c"\ncadence_s = 1\nframes = 1\ntenants = 3\n'
        'load = "compute"\nsharing = "timeslice"\n',
    )
    started = []

    class FakeProcess:
        def __init__(self, command, **kwargs):
            started.append(command)

        def poll(self):
            return None  # still running

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def no_server(*args, **kwargs):
        raise AssertionError("a compute cell starts no llama-server")

    monkeypatch.setattr(tenancy.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(tenancy.llama_server, "LlamaServer", no_server)
    monkeypatch.setattr(tenancy.compute_neighbour, "binary", lambda: Path("/bin/neighbour"))
    with Tenants(config, config.cell("c"), tmp_path):
        pass
    assert [c[0] for c in started] == ["/bin/neighbour", "/bin/neighbour"]
    assert [Path(c[1]).name for c in started] == ["background-1.jsonl", "background-2.jsonl"]
