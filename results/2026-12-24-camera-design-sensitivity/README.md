# Do our camera settings decide whether the cameras meet their deadline?

**Yes. Decoding a large keyframe on one CPU core takes longer than a camera period.** With a real site camera's recording, 30 software-decoded streams miss half of all 33.3 ms periods with nothing else running. With our own clip, whose keyframes are a ninth of the size, they miss almost none.

This supports [the design-decision audit](../../control-folder/notes/design-decisions.md). It is a functional check: the machine was shared, CPU clocks were not pinned, and each case ran for about 4 s. Two rounds were run; the raw files are from the second. Use it for large differences only.

| Case (10 cores, no model) | CPU traffic | Per frame | CPU time per frame, p99 | Periods missed, round 1 / 2 |
|---|---|---|---|---|
| Our clip, 30 streams (the config) | 21 GB/s | 23 MB | 13 ms | 0.8% / 0% |
| Same at 2 Mbit/s | 20–23 GB/s | 22–26 MB | 12 ms | 0% / 0% |
| Same at 10 Mbit/s | 22 GB/s | 24 MB | 15 ms | 46% / 47% |
| Same at 20 Mbit/s | 19 GB/s | 27 MB | 26 ms | 100% / 100% |
| **Real camera (MEVA G424), 2.7 Mbit/s, 30 streams** | 21 GB/s | 23–24 MB | **38 ms** | **53% / 53%** |
| Real camera, 14 streams | 8–10 GB/s | 23 MB | 40 ms | 23% / 24% |
| Our clip, 30 streams, with colour | 30–33 GB/s | 33–37 MB | 14 ms | 87% / 88% |
| **OpenCV in colour, 14 streams, our clip** | 23–24 GB/s | 53–58 MB | 24 ms | 0% / 0% |
| OpenCV in colour, 14 streams, real camera | 23–24 GB/s | – | 35 ms | 24% / 24% |

Mean keyframe size: 18, 54, 107 and 216 KB in our clips at 2, 4, 10 and 20 Mbit/s, and 481 KB in the real one. Our bitrate cases change both at once, because the rate buffer is always 0.1 s. At 20 Mbit/s the program drops late frames, so its traffic falls.

## The hardware decoder removes the keyframe problem

One stream of the real recording decodes at about 700 frames/s (590 in round 1) while a labmate used the GPU. Fourteen streams at 30 fps ran with no dropped frames: about 1 GB/s of CPU traffic if the frames stay in GPU memory, 6 GB/s if they are copied to the CPU.

## But the hardware decoder uses the GPU

A trace of 14 streams shows one GPU kernel per picture, `ConvertNV12BLtoNV12`, 46 µs on average (`raw/decoder-gpu-kernels.csv`). At 420 pictures/s that is about 2% of GPU time. It runs in the decoder's own GPU context, which an MPS partition for the model does not contain. The next table compares it with replaying pictures that were decoded before the run. A labmate's job was using the GPU.

| 14 real streams, OpenCV in colour (two runs each) | CPU traffic per frame | Slowest frame | Periods missed |
|---|---|---|---|
| Decoded before the run | 44, 41 MB | 22, 23 ms | 0%, 0% |
| Hardware decoder running | 48, 47 MB | 123, 84 ms | 25%, 6% |

So the replay keeps the CPU traffic within about 15% and leaves the GPU alone. With the live decoder, cameras can miss because of GPU sharing, without any memory effect.

## What heavy CPU memory traffic does to other CPU work

Six cores copied memory at 144 GB/s, about half of the chip's peak.

| Work | Without the copies | With them |
|---|---|---|
| Camera frame (our program, 4 streams) | 9.8–9.9 ms | 9.6–9.8 ms |
| Memory latency, one core | 198–208 ns | 209–211 ns |
| Robot tracking step, 656×656 colour and depth (our stand-in) | 6.3–6.4 ms | 7.3–7.9 ms (+15–26%; +11% in round 1) |
| Stereo depth, 3 cores (OpenCV) | 55.6–55.8 ms | 57.7–58.8 ms (+3–6%; +8% in round 1) |

So the CPU alone cannot push memory hard enough here to threaten these deadlines. The GPU runs have to show whether CPU and GPU traffic together can.

## Files

- `raw/frames-*.csv`: one row per stream and frame. `raw/dram-*.csv`: cumulative bytes from the memory counters every 5 ms. `raw/windows-*.csv`: which files belong to which case, and the time window to read.
- `code/`: the scripts as run. They read the harness's compiled programs from `~/.cache/lbi-native` and clips from a scratch folder, so the paths in `lib2.py` need changing on another machine.
- `code/staggered_release.patch`: the change to the harness's camera program for the staggered case. The colour cases used an earlier build of that program, which still had a colour option.
- The 2, 10 and 20 Mbit/s clips are re-encodings of our clip's source with `setup/camera_clip.sh`'s other settings. The real recording is from the public MEVA dataset (`mevadata-public-01`, `drops-123-r13`).
