from itertools import islice
from pathlib import Path

import pytest

from harness import config as config_module
from harness.background import send_times
from harness.engines.llama_server import Container, LlamaServerConfig, docker_command
from harness.mps import Mps, free_chunks_and_sms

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


def test_lspart_gives_free_chunks_and_sms():
    assert free_chunks_and_sms(LSPART) == (10, 20)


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
    """Answers `lspart` and `sm_partition add` like the Thor's MPS daemon: 10 chunks of 2 SMs.

    `sms_per_chunk_given` lets a test make MPS hand out a different size than asked for.
    """

    def __init__(self, sms_per_chunk_given: int = 2):
        self.chunks_requested: list[int] = []
        self.used_chunks = 0
        self.used_sms = 0
        self.sms_per_chunk_given = sms_per_chunk_given

    def __call__(self, command: str) -> str:
        if command == "lspart":
            return LSPART.replace(
                "10       0        20     0",
                f"{10 - self.used_chunks}       {self.used_chunks}        "
                f"{20 - self.used_sms}     {self.used_sms}",
            )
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


def test_partition_sizes_can_differ_per_tenant(monkeypatch):
    control = FakeMpsControl()
    mps = partitioned(monkeypatch, 3, (10, 4, 2), control)
    assert control.chunks_requested == [5, 2, 1]
    assert mps.describe()["sms_verified"] == [10, 4, 2]


def test_without_a_size_the_split_stays_equal(monkeypatch):
    control = FakeMpsControl()
    mps = partitioned(monkeypatch, 3, None, control)
    assert control.chunks_requested == [3, 3, 3]
    assert mps.describe()["sms_verified"] == [6, 6, 6]


def test_a_partition_of_another_size_than_asked_is_an_error(monkeypatch):
    with pytest.raises(RuntimeError, match=r"lspart reports \[12\]"):
        partitioned(monkeypatch, 1, (6,), FakeMpsControl(sms_per_chunk_given=4))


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
        ('sharing = "mps-partitioned"\nsms_per_tenant = 5\n', "multiple of 2"),
        ('sharing = "mps-partitioned"\nsms_per_tenant = 0\n', "multiple of 2"),
        ('sharing = "mps-partitioned"\nsms_per_tenant = 22\n', "the GPU has 20"),
        (
            'tenants = 3\nload = "idle"\nsharing = "mps-partitioned"\nsms_per_tenant = 8\n',
            "24 SMs in all",
        ),
        (
            'tenants = 2\nload = "idle"\nsharing = "mps-partitioned"\nsms_per_tenant = [6]\n',
            "1 sizes for 2 tenants",
        ),
        ('sharing = "mps"\nsms_per_tenant = 6\n', "needs sharing = 'mps-partitioned'"),
        ("sms_per_tenant = 6\n", "needs sharing = 'mps-partitioned'"),
    ],
)
def test_bad_partition_sizes_are_refused(tmp_path, extra, error):
    with pytest.raises(ValueError, match=error):
        load(tmp_path, cell(extra))


S4_SWEEP = {"s4-n1-20sm": 20, "s4-n1-10sm": 10, "s4-n1-6sm": 6, "s4-n1-4sm": 4}


def test_the_s4_sweep_differs_only_in_the_partition_size():
    config = config_module.load(Path(__file__).parents[2] / "configs/space_multitenancy.toml")
    sweep = [config.cell(cell_id) for cell_id in S4_SWEEP]
    for s4, sms in zip(sweep, S4_SWEEP.values(), strict=True):
        # The 20-SM baseline is an MPS partition too, so MPS is not the difference.
        assert (s4.tenants, s4.sharing, s4.sms_per_tenant) == (1, "mps-partitioned", (sms,))
    assert len({(c.cadence_s, c.frames, c.placement, c.load) for c in sweep}) == 1
    assert all(
        c.sms_per_tenant is None for c in config.cells if c.id not in S4_SWEEP
    )  # the other cells keep the equal split
