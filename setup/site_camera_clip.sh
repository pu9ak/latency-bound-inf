#!/bin/bash
# The recording that every camera stream plays (configs/memory_isolation.toml, sensor = "cameras"):
# four minutes from one camera of a real site, MEVA's G424 (https://mevadata.org, CC BY 4.0).
# 1080p30 H.264, 2.7 Mbit/s, a keyframe of about 480 KB every 2 s. Copied, not re-encoded.
set -euo pipefail
URL=https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/09
NAME=2018-03-07.09-11-05.09-15-05.school.G424.r13.avi
OUT=${1:-/data/projects/pulak/clips/meva-g424-1080p30.mp4}
mkdir -p "$(dirname "$OUT")"
FFMPEG=$(uv run --with imageio-ffmpeg==0.6.0 python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())")
curl -fsS -o "$OUT.avi" "$URL/$NAME"
"$FFMPEG" -v error -y -i "$OUT.avi" -an -c:v copy "$OUT"
rm "$OUT.avi"
sha256sum "$OUT"
