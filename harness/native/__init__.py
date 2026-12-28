"""Programs in C++ and CUDA, built on first use.

A binary goes to ~/.cache/lbi-native/, named by the hash of its sources and its build command,
so a changed source never runs an old binary.
"""

import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
BUILD_DIR = Path.home() / ".cache/lbi-native"
FFMPEG = Path("/data/projects/pulak/opt/ffmpeg-sw")  # setup/software_h264.sh
LLAMA = Path("/data/projects/pulak/src/llama.cpp")  # setup/a1_llamacpp.sh
MUJOCO = Path(  # setup/robot_inputs.sh
    "/data/projects/pulak/opt/mujoco/venv/lib/python3.12/site-packages/mujoco"
)
CXX = ["g++", "-O3", "-mcpu=native", "-std=c++20", "-Wall"]
GSTREAMER_INCLUDES = [
    "-I/usr/include/gstreamer-1.0",
    "-I/usr/include/glib-2.0",
    "-I/usr/lib/aarch64-linux-gnu/glib-2.0/include",
]
CUDA_ARCH = os.environ.get("CUDA_ARCH", "sm_110")  # Thor; AGX Orin is sm_87
NVCC = ["/usr/local/cuda/bin/nvcc", f"-arch={CUDA_ARCH}", "-O3", "-std=c++17"]

PROGRAMS: dict[str, tuple[list[str], list[str]]] = {  # name -> (command, what follows the source)
    "cameras.cpp": (
        [*CXX, f"-I{FFMPEG}/include", *GSTREAMER_INCLUDES, "-I/usr/include/opencv4"],
        [f"{FFMPEG}/lib/lib{n}.a" for n in ("avformat", "avcodec", "avutil")]
        + ["-lopencv_imgproc", "-lopencv_core", "-lgstapp-1.0", "-lgstreamer-1.0"]
        + ["-lgobject-2.0", "-lglib-2.0", "-lpthread"],
    ),
    "robot.cpp": (
        [*CXX, "-ffast-math", f"-I{MUJOCO}/include", "-I/usr/include/opencv4"],
        [f"{MUJOCO}/libmujoco.so.4.2.0", f"-Wl,-rpath,{MUJOCO}"]
        + ["-lopencv_calib3d", "-lopencv_imgproc", "-lopencv_core", "-lpthread"],
    ),
    "llama_worker.cpp": (
        [*CXX, f"-I{LLAMA}/include", f"-I{LLAMA}/ggml/include"],
        [f"-L{LLAMA}/build/bin", f"-Wl,-rpath,{LLAMA}/build/bin", "-lllama", "-lggml-base"],
    ),
    "arithmetic_worker.cu": (NVCC, []),
    "cpu_memory.cpp": (CXX, ["-lpthread"]),
    "gpu_memory.cu": (NVCC, []),
}


def binary(source: str) -> Path:
    """The built program for harness/native/<source>; built here if missing."""
    command, libraries = PROGRAMS[source]
    digest = hashlib.sha256(" ".join(command + libraries).encode())
    for path in [HERE / source, *sorted(HERE.glob("*.h"))]:
        digest.update(path.read_bytes())
    path = BUILD_DIR / f"{Path(source).stem}-{digest.hexdigest()[:12]}"
    if not path.exists():
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")  # an interrupted build leaves no half-written binary
        build = [*command, "-o", str(part), str(HERE / source), *libraries]
        result = subprocess.run(build, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"cannot build {source}:\n{result.stderr[-4000:]}")
        part.rename(path)
    return path
