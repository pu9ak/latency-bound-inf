#!/bin/bash
# Build static FFmpeg libraries with only a software H.264 decoder, for harness/native/cameras.cpp.
# The Jetson's own ffmpeg package decodes H.264 in hardware only (cuvid, nvv4l2dec).
#   setup/software_h264.sh   -> $PREFIX/{include,lib}; about 1 minute on 4 cores, 25 MB
set -euo pipefail
SRC=${SRC:-/data/projects/pulak/src/ffmpeg-sw}
PREFIX=${PREFIX:-/data/projects/pulak/opt/ffmpeg-sw}
SHA=733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1  # ffmpeg-7.1.1.tar.xz
mkdir -p "$SRC" && cd "$SRC"
[ -f f.tar.xz ] || curl -sSL --max-time 300 -o f.tar.xz https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz
echo "$SHA  f.tar.xz" | sha256sum -c -
tar xf f.tar.xz && cd ffmpeg-7.1.1
# hevc: the h264 decoder links against a film-grain file that only the hevc decoder pulls in.
./configure --prefix="$PREFIX" --disable-everything --disable-autodetect --disable-programs \
  --disable-doc --disable-network --disable-avdevice --disable-avfilter --disable-swscale \
  --disable-swresample --disable-postproc --enable-decoder=h264,hevc --enable-parser=h264 \
  --enable-demuxer=h264,mov --enable-protocol=file --enable-bsf=h264_mp4toannexb > configure.log
nice make -j4 > make.log 2>&1
make install > /dev/null
