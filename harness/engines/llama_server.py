"""llama.cpp's llama-server as a serving engine: start it, wait for it, stop it.

The server runs one slot with continuous batching off, so each request is
served alone and the latency we record is the engine's, not a batch's.

It runs either as a host process or, with a `Container`, inside its own Docker
container. A container mounts the same binary, CUDA libraries and model from
the host, so the only difference between the two is the container itself.

Requests go through harness.engines.openai_chat, the client for the protocol
this server speaks.
"""

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from harness.device import stop_process
from harness.engines.openai_chat import PROTOCOL

LLAMA_CPP = Path("/data/projects/pulak/src/llama.cpp")
SERVER_BIN = LLAMA_CPP / "build/bin/llama-server"


@dataclass
class Container:
    """Run the server in a container of this image, under this name."""

    image: str
    name: str
    cuda_dir: Path  # the host's CUDA toolkit, mounted read-only

    # Directories mounted read-write at the same path, e.g. the MPS pipe directory.
    writable: tuple[Path, ...] = ()


@dataclass
class LlamaServerConfig:
    model: Path
    mmproj: Path
    port: int = 8081
    server_bin: Path = SERVER_BIN
    request_timeout_s: float = 300.0
    container: Container | None = None

    # Extra environment for the server, e.g. CUDA_MPS_PIPE_DIRECTORY.
    env: dict[str, str] = field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def wait_until_healthy(
    url: str, process: subprocess.Popen, logfile: Path, timeout_s: float = 120
) -> None:
    """Poll the server's /health until it answers 200. Raises if it exits first or times out."""
    give_up_at = time.monotonic() + timeout_s
    while time.monotonic() < give_up_at:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited early; see {logfile}")
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server not healthy after {timeout_s} s; see {logfile}")


def server_command(config: LlamaServerConfig) -> list[str]:
    """The llama-server command line: one slot, no continuous batching, all layers on the GPU."""
    return [
        str(config.server_bin),
        "--model",
        str(config.model),
        "--mmproj",
        str(config.mmproj),
        "--n-gpu-layers",
        "99",
        "--port",
        str(config.port),
        "--parallel",
        "1",
        "--no-cont-batching",
    ]


def docker_command(config: LlamaServerConfig, command: list[str]) -> list[str]:
    """`command` wrapped in `docker run`, with the build, CUDA and model mounted from the host.

    Host network (no port mapping in the request path), host IPC and the
    caller's user id (both needed for MPS clients to reach a host MPS daemon).
    """
    container = config.container
    build_dir = config.server_bin.parent.parent
    read_only = {build_dir, container.cuda_dir, config.model.parent, config.mmproj.parent}
    libraries = [config.server_bin.parent, container.cuda_dir / "targets/sbsa-linux/lib"]
    env = config.env | {"LD_LIBRARY_PATH": ":".join(str(p) for p in libraries)}
    args = ["docker", "run", "--rm", "--name", container.name, "--runtime", "nvidia"]
    args += ["--gpus", "all", "--network", "host", "--ipc", "host"]
    args += ["--user", f"{os.getuid()}:{os.getgid()}"]
    for path in sorted(read_only):
        args += ["-v", f"{path}:{path}:ro"]
    for path in container.writable:
        args += ["-v", f"{path}:{path}"]
    for key, value in sorted(env.items()):
        args += ["-e", f"{key}={value}"]
    return [*args, container.image, *command]


def container_pid(name: str) -> int | None:
    """Host PID of the container's main process, or None if docker cannot say.

    The image has no entrypoint, so the main process is llama-server itself.
    nvidia-smi reports this PID, not the PID of the `docker run` client.
    """
    result = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Pid}}", name], capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    try:
        pid = int(result.stdout.strip())
    except ValueError:
        return None
    return pid or None  # docker reports 0 for a container that is not running


class LlamaServer:
    """Starts llama-server for a `with` block and stops it afterwards."""

    name = "llama.cpp"
    protocol = PROTOCOL  # OpenAI-style chat completions, streamed as server-sent events

    def __init__(self, config: LlamaServerConfig, logfile: Path):
        self.config = config
        self.logfile = logfile
        self.process: subprocess.Popen | None = None
        self.container_pid: int | None = None  # host PID of the server in the container

    def __enter__(self) -> "LlamaServer":
        command = server_command(self.config)
        if self.config.container is not None:
            command = docker_command(self.config, command)
            env = None  # the container gets its environment through `docker run -e`
        else:
            env = os.environ | self.config.env
        self._log = self.logfile.open("w")
        try:
            self.process = subprocess.Popen(
                command, stdout=self._log, stderr=subprocess.STDOUT, env=env
            )
            self._wait_until_healthy()
        except BaseException:
            self.__exit__()
            raise
        if self.config.container is not None:
            self.container_pid = container_pid(self.config.container.name)
            if self.container_pid is None:
                print(
                    f"warning: no host PID for container {self.config.container.name}; "
                    "co_tenants will list our own server",
                    file=sys.stderr,
                )
        return self

    def __exit__(self, *exc) -> None:
        try:
            if self.process is not None:
                if self.config.container is not None:
                    # Stopping the `docker run` client would leave the container running.
                    subprocess.run(
                        ["docker", "stop", "--time", "10", self.config.container.name],
                        capture_output=True,
                        timeout=30,
                    )
                    try:
                        self.process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        stop_process(self.process, timeout_s=5)
                else:
                    stop_process(self.process)
        finally:
            self._log.close()

    def _wait_until_healthy(self, timeout_s: float = 120) -> None:
        wait_until_healthy(self.config.url, self.process, self.logfile, timeout_s)

    def commit(self) -> str:
        """The llama.cpp git commit the binary was built from (setup/a1_llamacpp.sh writes it)."""
        commit_file = self.config.server_bin.parent.parent / "COMMIT"
        return commit_file.read_text().strip() if commit_file.exists() else "unknown"

    @property
    def version(self) -> str:
        return self.commit()

    def pids(self) -> set[int]:
        """The server process; in a container, also its host PID, which nvidia-smi shows."""
        if self.process is None:
            return set()
        return {self.process.pid} | ({self.container_pid} if self.container_pid else set())

    @property
    def endpoint(self) -> str:
        """The base URL a client sends to."""
        return self.config.url

    def prepare_cell(self, cell) -> None:
        """Nothing per cell: the server is configured once, from the config's [llama_server]."""

    def describe(self) -> dict:
        """Effective settings: the server command line (inside the container, if any),
        the environment it adds (MPS settings, for example), and where it runs."""
        container = self.config.container
        return {
            "name": self.name,
            "version": self.version,
            "protocol": self.protocol,
            "endpoint": self.endpoint,
            "command": server_command(self.config),
            "env": dict(sorted(self.config.env.items())),
            "container": (
                None if container is None else {"image": container.image, "name": container.name}
            ),
        }
