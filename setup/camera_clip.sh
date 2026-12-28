#!/bin/bash
# The clip that every camera stream decodes (configs/memory_isolation.toml): NVIDIA's sample
# outdoor footage, native 1080p, re-encoded as a surveillance camera sends it: 30 fps, 5 Mbit/s,
# a keyframe every 2 s, no B-frames (they add latency), and a rate buffer of 0.1 s, which keeps
# keyframes small enough for a live link. On a Thor core at 2.6 GHz a frame takes 5.7 ms to decode
# and 10.6 ms at most. NVIDIA's original has about 12 Mbit/s at 30 fps and frames of 35 ms.
set -euo pipefail
IN=/usr/src/jetson_multimedia_api/data/Video/sample_outdoor_car_1080p_10fps.h264
OUT=${1:-/data/projects/pulak/clips/outdoor-car-1080p30-5mbps.mp4}
mkdir -p "$(dirname "$OUT")"
ENCODER=$(uv run --with imageio-ffmpeg==0.6.0 python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())")
nice "$ENCODER" -v error -y -r 30 -i "$IN" -an -c:v libx264 -preset medium -threads 4 -bf 0 -g 60 \
  -keyint_min 60 -sc_threshold 0 -b:v 5M -maxrate 5M -bufsize 500k -pix_fmt yuv420p "$OUT"
sha256sum "$OUT"
