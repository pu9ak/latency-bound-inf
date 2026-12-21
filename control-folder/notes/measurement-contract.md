# Measurement contract for the approved workloads

Prepared 18 December 2026. This records the current implementation and the remaining gaps. Approved numerical soft targets are recorded in [engineering-error-budget.md](engineering-error-budget.md). Workload approval does not establish measurement accuracy.

The primary question is whether independently scheduled inference workloads meet their deadlines when they share Thor, and whether CPU work or the apparatus changes that answer. Count application CPU processing even when it is variable. Measure additional work introduced by the benchmark independently.

| Quantity | Stack A | Stack B action replay |
| --- | --- | --- |
| Input | 83 Sentinel-2 RGB PNG crops, 896 × 896 | Consecutive SO-100 observations, two RGB views at 640 × 480, six joint values and recorded task |
| Arrival | Scheduled prepared-image availability | Observations indexed at 30 Hz. Inference requests follow queue state |
| Model | Gemma 3 4B Q4_0, fixed prompt and one output token | SmolVLA base, BF16, 50 actions and ten denoising steps |
| Primary interval | Scheduled image release through validated decision availability | Scheduled refill observation through usable action installation |
| Deadline | Scheduled release + 20 s, an experimental next-capture cutoff. Separate stress case at 1.5 s | Absolute scheduled dispatch of the last contiguous buffered action |
| Consumption | Decision published for a simulated prioritizer. Downlink service is outside the experiment | A simulated consumer dispatches a command at each 30 Hz tick |
| Additional outcomes | Overwrites, invalid answers, failures and carryover | Refill misses, empty ticks, dispatch lateness and observation age |

The robot continues requesting chunks during an episode whenever its contiguous action buffer has at most 25 commands and no prediction is outstanding. It can wait between predictions while the robot consumes commands. This queue policy does not keep inference continuously busy. A saturation workload would answer a separate capacity question. Stop refilling once existing actions cover the end of the episode.

| Operation | Current timed path | Interpretation |
| --- | --- | --- |
| Dataset download and disk reads | Excluded in both stacks | Replay preparation |
| AV1 video encoding | Absent | The public dataset was encoded when recorded |
| AV1 video decoding | Excluded from current inference path | Planned concurrent CPU interference workload in issue #36 |
| Camera capture or compressed-video reception | Absent from current replay | Planned CPU interference workload in issue #36. Distinguish physical capture, network reception and local replay |
| PNG creation/compression | Excluded | Satellite PNGs already exist |
| Base64 and JSON request construction | Excluded | Stack A prepares request bodies before release |
| HTTP transfer, server JSON parsing and image decoding | Included for A | Application serving path after prepared request availability |
| Policy conversion, resize, normalization, tokenization and device transfer | Included for B where performed by the policy preprocessor | Application processing of the decoded observation |
| Model execution and synchronization | Included | GPU and CPU work, blocking and contention all spend time |
| Response parsing and validation | Included | A valid label or numeric action array is required |
| Action validation and insertion | Included for B | Output must be finite and have the configured dimensions |
| Command dispatch | Separate recorded event | Refill completion and actual consumption are distinct |
| Request logging | Memory updates during the run, file writes afterwards | Apparatus cost to validate |
| Device monitoring and process discovery | Concurrent during the run | Apparatus cost to validate, including contention from its thread |

The current result is latency from a prepared input boundary. It cannot support a capture-to-action or compressed-video-to-action claim. If compressed video is the intended deployed input, decoding must run at the stream cadence and capture or receipt timestamps must become the observation origin. Interframe codecs require ordered decoder state. Decoding only selected refill frames would misrepresent that pipeline. If encoding is part of the deployed producer, measure it from the producer's raw frame availability too. Moving the dataset's archival codec into the application without a deployment requirement would change the workload.

My recommended initial scope retains decoded robot observations and prepared satellite PNG requests. This keeps the current experiment interpretable while exposing its exclusions. Including live codecs is a user decision about the represented system, and requires implementation before claiming that broader boundary.

The user selected capture or compressed-video reception and AV1 decoding as future CPU interference workloads in [issue #36](https://github.com/pu9ak/latency-bound-inf/issues/36#issuecomment-7858797734). First compare identical inference inputs with and without this concurrent CPU work. Keep decoder state and stream cadence independent of inference requests. A later pipeline experiment can feed the decoded observations into the policy and include delivery delay in observation age.

The user approved an inference-only boundary. The selected engine metric starts when decoded RGB input is submitted to the engine and ends when its complete host-visible output is available. Client validation and consumer installation remain separate application events. It includes engine queueing, model input processing, the vision encoder, inference and synchronization. Report subsequent validation and publication separately. Report HTTP and JSON costs separately in the full serving interval. Image codec decoding can run in a separately measured producer. The LeRobot adapter now records decoded submission, worker start and CPU output readiness on the host monotonic clock. This separates worker queueing and return-to-loop delay. Both adapters passed real-model functional and GPU-completion trace checks. See [the validation results](../../results/2026-12-19-phase4-validation/README.md). An unmodified HTTP server still cannot supply this interval. The private [single-PNG server hook](../../patches/llama-server-engine-boundary/README.md) has passed its private build and four real functional requests. CPU delay consistency and host-to-trace mapping checks are recorded. Individual-source observer controls and a full uncertainty assessment remain pending. Subtracting server-reported compute time from request latency does not establish the proposed interval. Preserve both intervals and name the one used for each deadline claim. Existing scheduled-release and robot-queue deadlines remain absolute application cutoffs. A short engine service interval must not turn a late wake or late installation into a pass. The primary-interval row above describes this retained application score; report the selected engine interval alongside it. No inference-only deadline result is available until a scheduled decoded-input release and its completion hooks have been validated.

Use one monotonic host clock for schedule, wake, send, response and installation. Preserve each field instead of replacing an earlier timestamp with a later one. A recorded nanosecond or floating-point resolution does not establish clock accuracy. All instruments must use the same clock or record a measured clock mapping.

| Event | Current evidence | Remaining gap |
| --- | --- | --- |
| Scheduled release | t_scheduled | Fixed for each item even if Python wakes late |
| Actual release | t_arrival | Actual feeder wake, not physical sensor capture |
| Queue residence | t_send minus t_arrival | Includes handoff on the controller event loop |
| Request preparation | Outside current interval | No per-request preparation timestamps |
| Worker preprocessing, inference and postprocessing | engine_stages_ms for B | Durations are synchronized host intervals, not pure GPU execution |
| Response receipt | t_last_token | For A this marks the last content token, before final stream cleanup |
| Result available | t_usable | Label validation or action insertion. Includes stream cleanup and worker-to-loop handoff |
| Consumer execution | B control_ticks | Records nominal tick, actual dispatch, command and source observation |
| Consumer free to take next request | Implicit controller return | Add an explicit event if attributing post-publication bookkeeping |

For A, deadline slack equals deadline minus usable completion. An overwrite or invalid answer counts as a miss even if a later frame finishes. A model's wrong valid label is a quality failure, separate from timing. Keep SCL-based quality results and build changes visible.

For B, startup primes the queue and is reported separately. A prediction sourced at observation i supplies actions for ticks i+1 through i+50. Retain unexpired slots, replace overlapping future commands with the newest prediction and reject invalid arrays. Expired actions cannot retrospectively cover a missed dispatch. An empty tick advances the episode clock and counts as starvation. Report nominal stall duration as empty ticks divided by 30, alongside actual dispatch lateness.

With 25 commands remaining, the conservative refill target is 25/30 s away. The first uncovered command is needed at 26/30 s. A late refill can still avoid a stall. Check both events. At equal represented times, a completed installation can supply the tick if it runs before dispatch. Nanosecond comparison rounding is the numerical tie rule. A Python event loop still determines actual execution order.

Current observation age is computed from the nominal observation tick through actual dispatch. It includes the replay's startup and subsequent elapsed time. Physical exposure time and sensor delivery delay are absent. The consumer shares the controller event loop, so a stall in that loop delays its simulated dispatch too. Report missed scheduled ticks and lateness rather than treating delayed replay as continuous physical control. Independent consumer validation remains part of stage 4.

Every planned release or control tick needs an explicit outcome. Preserve errors, overwrites and expired outputs. Keep both measured partial results and an incomplete flag after interruption. Exclude incomplete cells from comparative performance claims. An emitter fault remains in the raw data and spends deadline slack. No source establishes an acceptable application miss rate or safe observation age for these exact configurations.

Thor may be busy during functional validation. Such runs can establish successful model loading, preprocessing, output shape, finite actions, queue integration, record integrity and recovery. Tag their provenance as shared-host functional checks. They cannot establish isolated latency. Correctness and known-delay recovery can be checked under contention. Randomized matched observer on/off trials can estimate conditional overhead when background phase, clocks and temporal dependence are recorded. A functional run alone does not establish CPU tails, observer overhead or error-budget compliance. An uncontended reference is needed to quantify the effect of introducing contention. A functional failure under shared load still warrants investigation.

Stage 2 is specified by this document. Gaps above remain explicit implementation or validation work. In particular, no physical capture, codec streaming, downlink consumer or independent robot controller is currently measured.

A future asynchronous inference engine can preserve the same timing contract. Keep an identifier, source observation, absolute cutoff and target action ticks for every request. Timestamp submission, engine queueing, completed GPU work, host response and usable installation separately. The end-to-end completion event remains actual usable installation. Returning from a CUDA launch is submission rather than completion. A future or callback must resolve only after the returned actions are available to the consumer.

The current worker already lets inference overlap action consumption, with one request outstanding. Multiple outstanding predictions would need an explicit limit, queue policy and stale-result rule. An older result must never replace commands from a newer observation. Use request-specific GPU events or completion signals for component timing. The current device-wide synchronization would wait for unrelated work in a concurrent engine and needs review before enabling overlap. Host installation and dispatch times remain the authoritative application events. Validate completion and out-of-order replies with injected events before drawing timing conclusions.
