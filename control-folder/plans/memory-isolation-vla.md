# AGX Orin experiment runbook v2

**Hold all board runs until Pulak confirms sudo access.** This is an execution and recording protocol. Leave analysis, exclusions, thresholds, conclusions and plots to the offline LLM. Preserve every run, including overloaded configurations. Only use the Orin. Keep OpenVLA, Thor, caps, controller development, GR00T and Fast-WAM out of this campaign.

## Deliverables and order

1. Implement the drivers, collector and logging below. Test their schemas with mock data. Use the existing harness mailbox, scheduled releases and worker protocol. Use open-source applications without changing their algorithms. Record all adapters and build patches.
2. After access is confirmed, run Step 0 first. Then run the CPU setup trials, GPU setup trials and fixed matrix. Do not adjust the matrix based on latency, misses or bandwidth. Unavailable dependencies get a recorded status and their original row IDs remain pending. Continue independent work. Resume pending rows in original order when available.
3. Save results and the offline handoff described below. Do not interpret them or send anything externally.

[CSV run order](orin-matrix.csv) is authoritative. Regenerate with `python3 control-folder/plans/orin-matrix.py` from repo root. Row ID is the one-based data row excluding the header. Run five randomized blocks per model. π₀.₅ is primary and covers all 22 configurations × 5 arms × 5 blocks = 550 rows. Llama is a reference only. Run A4, V14, R1 and R4 with cpu, gpu and both × 5 blocks = 60 rows. No Llama arithmetic controls or mixed trials. These four points cover the recorded camera count, the prior video baseline, stereo and the full mapping plus costmap stack. No SmolVLA substitution. The 610 rows require 10 h 10 min capture and 3 h 23 min 20 s warmup before setup, calibration, drain and restart overhead.

## Step 0 — capture board state, counters and scheduling

The [access probe](../../results/2026-12-28-orin-step0/probe.c) failed without privileges. Orin exposes scf_pmu, while harness/native/dram_counters.c expects Thor UCF devices. Sudo alone does not establish which events count DRAM bytes.

- Save board model, kernel, JetPack/L4T packages, device tree model, memory size, nvpmodel query, clock limits, fan policy, thermal zones, online CPUs, cache topology, governors, scheduler policy, affinity, cgroup limits, perf permissions and event descriptors. Record tool versions and all actual read commands. Use existing MAXN mode with dynamic clocks as in the [pilot](../../results/2026-12-28-orin-headroom/README.md). Record deviations. No global scheduler, permission, power or clock changes. Use authorized privileged access only for read-only telemetry.
- Inventory hardware memory controller counters and privileged tegrastats. Prefer documented system-wide DRAM read and write byte counters. Record raw counts at 10 ms intervals, event IDs, units, width, scope, time enabled/running, wraps and exact timestamps. Capture SCF bus read/write events separately if available. Save raw tegrastats at 100 ms including EMC activity/frequency when available. Preserve missing fields as null plus a reason. Never label bus transactions, EMC clock or logical copies as measured DRAM bytes. If direct counters are missing, save available telemetry and the failed probe logs with each affected series.
- Before applications, record 60 s idle. Then run this fixed calibration order three times, rotating the first case by one each repeat. Cases are CPU-only with 1, 2, 4, 8 workers, GPU-only with one stream, then each CPU count alongside that GPU stream. Use independent 64 MiB source and destination per worker, preallocated and touched. Use pinned CPU worker threads starting at core 4 and CUDA device-to-device copies with explicit completion. For each case run continuous copies and 5 ms active / 5 ms idle, each 5 s warmup + 20 s recorded. Repeat the continuous cases with 128 MiB buffers, then a one-worker 32 KiB CPU cache control. Save actual completed bytes, iterations and timestamps per worker every 100 ms. Count copy payload once and record reads/writes separately. Repeat the continuous 64 MiB eight-worker CPU + GPU case with collectors off once per repeat to record measurement overhead.
- Launch each role separately with [orin-schedule.sh](../../scripts/orin-schedule.sh). Kernel SCHED_OTHER, nice 0, cores 0–1 for harness and logging, 2–3 for the GPU host worker, 4–11 shared by CPU applications and their replay processes. Verify inherited affinity, priority and actual CPU per thread. Let the kernel distribute application threads. Do not set FIFO or global real-time policy. Record two 10 s scheduler checks with two busy threads, first both on core 4, then on cores 4 and 5. Save per-thread schedstat before and after. Record scheduler wait throughout the campaign.

## Inputs and CPU configurations

Freeze all inputs, upstream revisions and settings before timed runs. Record repository URLs, exact commits, package versions, build flags, dependency lockfiles and SHA-256 hashes. Use installed GStreamer 1.24.2 and Ubuntu 24.04 arm64 ROS 2 Jazzy binary packages. For upstream source builds use the latest default-branch commit dated no later than 2026-12-28 UTC, resolve once and save the hash. Use CPU implementations, no CUDA preprocessing, visualization, RViz or GUI. Log each implementation's effective parameters. Never tune settings to reproduce Ripple traffic.

### Horizontal scaling

Use one independent GStreamer process per stream. Play timestamped raw input at 30 Hz from distinct preloaded buffers, reuse each recording from its start on wrap, pace before processing, and align stream releases. Keep a depth-one latest-frame queue per stream. Instrument source, queue, processing output and sink with sequence IDs. Use an unsynchronized dummy sink. Retain missing releases and overwrite events. Capture and decoding are outside these trials.

| IDs | Exact work |
|---|---|
| A1, A2, A4, A8, A12, A16 | Use the first N views of the repeating sequence high, left wrist, right wrist, low from /data/projects/pulak/clips/robot/cam_*.rgb. Each has 60 RGB frames at 640×480. GStreamer videoscale to 256×256 square pixels with borders, RGB output. Above four views label as replicated capacity trials. |
| V1, V2, V4, V8, V12, V14, V16 | Use /data/projects/pulak/clips/meva-g424-1080p30.mp4. Predecode the first 60 frames to NV12. Use GStreamer videoconvert to BGR then videoconvert to GRAY8 at 1920×1080. Stream i starts at frame (7 × i) mod 60, zero-based. This is a new capacity series, separate from the pilot's OpenCV motion processing. |

### Application scaling

Use EuRoC MAV MH_01_easy, original 752×480 grayscale stereo, timestamps and factory calibration. Use the same first 80 s of data for every row, 20 s warmup then 60 s measured. Preload inputs. Publish each pair once with matching ROS stamps and CameraInfo. Use a private ROS domain for the run, a common monotonic time origin and the same transforms. Recreate state from scratch for each row. Use stock settings except those below. Keep output consumers attached so lazy nodes actually run. Save the topic graph, transforms, synchronization flags and queue settings.

| ID | Active work on CPUs 4–11 |
|---|---|
| R0 | ROS image_pipeline stereo replay and image_proc rectification of both views at 20 Hz. |
| R1 | R0 plus stereo_image_proc disparity and PointCloud2 output with exact stereo synchronization. |
| R2 | R1 plus RTAB-Map stereo_odometry on the shared rectified pair at input rate. Keep the cloud consumer. |
| R3 | R2 plus RTAB-Map graph mapping at 1 Hz using odometry, rectified stereo and calibration. New empty database per row. Disable internal odometry in mapping. |
| R4 | R3 plus Nav2 local costmap at 5 Hz, rolling 3 m square, 0.05 m cells, obstacle and inflation layers, odom frame, base_link robot frame, stereo cloud for marking and clearing. Use calibrated camera-to-body transform and estimated odometry. No planner, controller or actuation. This is a component replay on flight data, not a mobile robot deployment. |
| O1 | Independent alternative. Use upstream ORB-SLAM3 stereo EuRoC example with its EuRoC YAML and vocabulary, viewer disabled, same recording, timestamps and replay window. No RTAB-Map or Nav2. |
| M1, M2, M4 | R3 plus respectively A1, A2, A4 as independent concurrent applications. The ALOHA views never enter the mapping stack. Label as mixed capacity trials. |

Use [ROS image_pipeline](https://github.com/ros-perception/image_pipeline), [RTAB-Map ROS](https://github.com/introlab/rtabmap_ros), [Nav2](https://github.com/ros-navigation/navigation2) and [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3). No alternate datasets, duplicate SLAM systems, invented poses or synthetic application replacements. Record compatibility failures with launch logs. Pin resolved dependencies before the first setup trial.

## Setup trials and GPU work

Run each unique CPU configuration once in table order alone, then π₀.₅ and Llama alone once each. Smoke test the four-view ALOHA cell (A4) paired with each model once. Run the control checks below before the matrix. Use 20 s warmup and 60 s capture for each. Save these separately under setup/. Record actual CPU time by process in 10 ms bins including warmup and GPU activity at the fastest supported cadence up to 10 ms. Use these solo traces to drive controls, with no manual tuning.

- Llama uses the existing memory_isolation.toml Llama 3.1 8B Q4_0 worker, 246 input tokens, 16 generated, period and budget 1,600 ms. Use the whole GPU without MPS. Keep the original prompt sequence and log prompt IDs.
- π₀.₅ is conditional on authorized tokenizer access. Use the configured LeRobot checkpoint, five denoising steps, full GPU, 500 ms period, 200 ms budget, also save the 500 ms horizon. Use one recorded successful LIBERO Spatial task 0 trajectory, lowest successful seed of 0–9 with upstream OpenPI evaluator, initial state 0. Save the task, action chunks, state and both views. Replay successive recorded dispatch observations in order and wrap, with the harness clock independent of inference completion. Use that identical trace for every π₀.₅ row. Record wrap points. No synthetic fallback. Keep recording and simulator work outside timed runs.
- For each CPU application use the source period as a freshness reference, with separate 1 s mapping and 200 ms costmap update references. Label these as experimental budgets. Keep all raw timestamps even where a task has no independent deadline.

## Verify control fidelity in setup

Keep the 610 timed rows unchanged. Store these additional setup captures in setup/controls/. Use the same collectors, clock policy, CPU placement, 20 s warmup and 60 s capture as the matrix. These checks describe how well the controls worked. Never tune against model latency or deadline misses.

1. **Check the real work first.** Record per-stage input and output counts, unique source IDs, queue losses, actual cadence, and first, middle and final output samples. Check image dimensions and nonempty buffers, finite valid depth counts, tracking state, map updates and costmap publications as applicable. Record π₀.₅ action shape, finiteness, denoising count and completion on the host. Flag missing stages or empty outputs. Preserve dropped work under overload. A launched process alone does not verify useful work.
2. **Capture the target load.** For each CPU solo trace sample cumulative CPU time by thread at 10 ms boundaries, including replay and child threads. Keep thread IDs, wakeups when available and runnable delay. For π₀.₅ use timestamped GPU kernel intervals, counting overlapping kernels once, or sampled GPU busy fractions with the actual sampling interval. Save collection method and overhead. Do not interpolate coarse observations into 10 ms targets.
3. **Run controls alone.** Record one idle reference, one CPU arithmetic replay for each of 22 CPU traces and one GPU arithmetic replay for the π₀.₅ trace. Total 24 setup captures, 32 min including warmup before overhead. Use the fixed warmup and measured segments of each source trace. Keep the worker count and burst timing instructions below. Save the exact target file and hash for every replay. Freeze the same targets across all five blocks.
4. **Check the loaded end of the range.** Include A16, V16, R4 and M4 even if their solo applications drop frames. Save a synchronized timeline of scheduled work, delivered outputs, per-thread runtime, CPU wait, GPU activity, raw memory events, clocks, thermals and power for every real and control row. Preserve Step 0's idle, cache and streaming-copy traces as independent low- and high-traffic references. Never increase arithmetic duty beyond the observed target to generate a larger difference.

### Instrumentation flags for offline review

Write control_check.json alongside each setup replay and each matrix control. Save target and achieved values, raw trace paths, units, coverage, and individual flags. The following are proposed engineering tolerances for recording quality only. Do not use flags to filter, retry or change the matrix.

- Compare total active time over the measured window and the shape of the load in aligned 100 ms windows. Use summed thread CPU seconds for CPU and busy seconds for GPU. Flag total absolute error above 5% of target or sum of absolute window errors above 15% of total target. Flag unavailable timing when target is zero, samples are missing or sampling is too coarse. Preserve actual per-bin errors.
- For isolated controls only, save the idle, real and arithmetic DRAM byte rates from the same validated system-wide collector. Flag weak traffic separation if arithmetic minus idle exceeds 20% of real minus idle. Mark unknown if the collector lacks byte units or real traffic does not exceed idle by more than three idle one-second standard deviations. Never estimate one participant's traffic by subtracting its neighbour in a paired run.
- Record worker concurrency, GPU occupancy when available, host launch CPU time and any throttling. Equal busy time does not establish equal computation, occupancy or power. Leave performance comparisons to the offline analysis.

## Five arms for π₀.₅ and first three only for Llama

Read the CSV top to bottom. The CPU configuration and model columns identify the pair even when one is absent. Keep the same CPU placement, timing, inputs and collectors in every arm.

| CSV arm | Run |
|---|---|
| cpu | CPU configuration alone. No model worker. |
| gpu | Model alone. No CPU replay. |
| both | Real CPU configuration and model together. |
| cpu_math_gpu | Model plus register arithmetic on CPU cores 4–11. Replay one arithmetic thread per active source thread on the shared CPU set. Use that thread's observed CPU time per 10 ms bin as its budget, measured with thread CPU clocks. Sleep for zero budgets. End each bin at its wall deadline and log unmet work without carrying it forward. Preserve a checksum of register arithmetic to prevent elimination. |
| cpu_gpu_math | Real CPU configuration plus register arithmetic CUDA kernels on the model schedule. Replay GPU solo busy time per bin on sm_87. Extend harness/native/arithmetic_worker.cu to accept the trace instead of a single fixed duration. Use register kernels up to 2 ms, shorten the last kernel to the remaining budget, skip zero bins and log overruns. Record CUDA event times and independent GPU activity. Save kernel times and GPU utilization. |

For GPU arms load and warm the model before the timed window. Use a common barrier for the 20 s workload warmup and 60 s capture. Align the first measured releases. Record every release in the half-open measurement interval. Stop generating new work at the end and allow 10 s for pending answers, logging outstanding IDs. Never reset a stateful pipeline at the warmup boundary. Anchor the model grid at measurement time zero and extend it backwards in whole periods through warmup. First scheduled Llama warmup is at −19.2 s and π₀.₅ at −20 s. Keep any in-flight request across zero. Expect 38 measured Llama releases or 120 π₀.₅ releases per active model row. Save actual offsets. For controls replay the corresponding warmup and capture segments. If a required trace is unavailable mark the control pending. Do not infer GPU busy time from wall-clock inference latency.

## Raw data contract and handoff

Use /data/projects/pulak/runs/orin-bandwidth-v2/CAMPAIGN_ID/ with UTC campaign ID. Create step0/, setup/, matrix/ROW_ID/attempt-NNN/ and inventory/. Never overwrite an attempt. Keep large files there. Save the runbook, matrix, scripts, resolved input paths, repository revision and local patch in inventory/. Snapshot available disk before each block. Store recordings once by content hash. Do not duplicate raw video or model weights per trial.

- manifest.json — exact command, row ID, arm, block, hostname, versions, environment allowlist, input hashes, affinities, governor, power mode, all relevant settings, timestamps and exit codes. Exclude secrets.
- releases.jsonl — per application and stage, scheduled ID, source frame IDs, stream, epoch, intended release, actual arrival, dispatch, completion, usable time, budget, outcome and error. Include drops, overwrites, failures and unanswered requests. Use integer CLOCK_MONOTONIC nanoseconds plus UTC anchor. Store measurement_start_ns and measurement_end_ns in the manifest. Join within campaign, row and attempt by timestamp. Treat each counter delta as covering the interval between consecutive sample timestamps. Save raw samples bracketing the full window and drain. Preserve original harness records.jsonl and ROS source timestamps. Track model submission, engine ready and usable action separately.
- counters.csv, tegrastats.log, scheduler.csv, processes.csv — original counter samples, per-thread CPU time and runnable delay every 100 ms, thread placement, outside processes each second, temperatures, frequencies, power, GPU activity and memory usage. Save sampling overhead and missing intervals. Record counter units and null reasons in schema.json.
- outputs/ — frame sizes and sampled hashes, odometry trajectories, tracking state, map and costmap publication IDs, output counts, model token or action counts, ROS diagnostics and per-process stdout/stderr. Avoid synchronous disk writes on the release path.
- Save a completion record after files close, including row status, actual durations, artifact sizes and SHA-256 checksums. Append a campaign index entry for every attempt. On interruption resume the original CSV, skip completed rows and retain partial attempts. Retry launch or process failures once in a fresh attempt. Never retry because of measured performance. Keep unresolved rows in pending.csv with exact error and dependency.
- Deliver index.csv, pending.csv, schema.json, checksums, setup and calibration records, raw trial folders and a README explaining units, joins, missing data and commands. Check file readability, unique row IDs, release accounting and checksums. Record discrepancies as data-quality flags. No performance filtering, summary statistics, figures or conclusions.
