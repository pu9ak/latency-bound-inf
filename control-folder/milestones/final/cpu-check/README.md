# SmolVLA CPU interference follow-up

This is a post-hoc analysis of the accepted CPU copy (BM) and arithmetic (BC) runs. It uses no new GPU runs. Reproduce it with Python 3.11 or later from this directory using `python3 check.py /path/to/thor-four-experiments-campaign`. Keep assertions enabled. It reads the frozen timing table, the campaign queue, timing call records and original trace databases. The run produced [timing.csv](timing.csv) and [traces.csv](traces.csv).

## What changed during the untraced calls?

The campaign wrapper recorded wall time and thread CPU time around the same policy call, before hashing the result. The [analysis](check.py) joins by attempt and containment within the engine timestamps. It checks one call per refill and identical episode, input and source tick across arms. All 90 non-priming pairs over ten episodes matched. The action arrays had equal SHA-256 digests in all 90 pairs.

| Mean per refill | Arithmetic | Copies | Paired change | Episodes with higher mean |
|---|---:|---:|---:|---:|
| Policy call elapsed time | 183.44 ms | 200.50 ms | +17.06 ms | 10/10 |
| CPU time of the policy thread | 172.72 ms | 188.42 ms | +15.70 ms | 10/10 |
| Elapsed time minus thread CPU time | 10.72 ms | 12.08 ms | +1.36 ms | 8/10 |
| Synchronized prediction stage | 180.69 ms | 196.96 ms | +16.27 ms | 10/10 |

The first three rows give an additive accounting using means, with rounding. The prediction stage is a separate view of the same calls. It includes host execution, kernel submission and GPU synchronization. The paper's engine interval is slightly wider than the policy call. Mean engine latency increased by 17.12 ms. The planned median paired refill ratio increased by 8.7%.

Most of the increase in elapsed time appeared as additional CPU time charged to the policy thread. Time spent off the CPU alone cannot account for it. Running time includes memory stalls, driver work and possible polling for the GPU. A thread can accumulate CPU time while its kernels run. Dividing 15.70 by 17.06 would **not** estimate the fraction caused by host memory contention.

In the copy condition the first use of a refill was one tick later in 43 pairs, two ticks later in one, unchanged in 45 and one tick earlier in one. Thus identical action arrays became available for use at different control ticks. The net change was 44 ticks over ten episodes. Neither arm missed a refill deadline. Replay cannot establish closed-loop action quality.

## Did the launch thread itself change in the traces?

All six original BC/BM traces passed validation. Three rounds repeat episode 0, with nine matched refills per round. Each refill had 14,345 recorded stream operations, including 13,631 kernels. Each operation maps by correlation ID to a CUDA API on one submitting thread.

For each refill, use the time from the first associated API entry to the last associated API exit. Exclude the union of recorded CUDA API spans on the submitting thread and use scheduler events to retain only time that thread ran. The result is `host_on` in [traces.csv](traces.csv). This interval can include framework and profiler work and overlap GPU execution. The separate kernel metric is the union of recorded kernel spans, including possible descheduling. Each row below gives a difference of means in ms, copies minus arithmetic.

| Round | Request wall | Kernel spans | Launch thread running outside CUDA APIs | Background context overlap |
|---|---:|---:|---:|---:|
| 1 | +11.51 | +9.75 | +7.97 | −7.79 |
| 2 | +25.41 | +7.89 | +20.14 | −13.27 |
| 3 | +5.29 | +3.98 | +10.26 | −84.42 |
| All 27 pairs | +14.07 | +7.21 | +12.79 | −35.16 |

Both kernel time and the host measure increased in 27/27 pairs. These are repeated observations from three paired runs of one episode. The columns cannot be added. There was substantial background imbalance, especially in round 3. As an exploratory sensitivity check, among the six pairs with zero recorded background context overlap on both sides, the increases were +8.54 ms for kernels and +20.58 ms for the host measure. All six came from round 2. Zero observed GPU context overlap does not establish an idle machine.

A second diagnostic, `running_outside_api`, counts only the subset of inter-operation gaps when prior recorded GPU operations have ended and the next CUDA submission has yet to begin. This changes sharply with competing GPU activity. A slower GPU can hide the launch thread's work. The pooled +44.15 ms change in this metric exceeds the whole observed slowdown and should not be used for causal attribution.

### Suggested text for the paper

> We paired 90 untraced SmolVLA refills by episode and observation. Relative to four arithmetic workers, four copy workers increased mean policy-call duration by 17.1 ms and the policy thread's CPU time by 15.7 ms. Both increased in all ten episodes. In three traced repeats of one episode, the launch thread spent 8.0–20.1 ms more per refill running outside recorded CUDA calls, while GPU kernel spans also increased. The two intervals overlap, so these measurements do not determine how much of the end-to-end delay originated on each processor.

## Follow-up pilot completed

All 16 groups in the design below ran on the Thor. See [pilot results in the review](../../final/REVIEW.md#L88), [measurements and reproduction](pilot/README.md) and the [comparison figure](pilot/pilot.pdf). The following text records the proposed design before collection.

Keep the target on the same 10-SM static partition and five fixed CPU cores. Reserve five disjoint cores for a second policy on the other 10 SMs and four for the synthetic workers. Keep the second partition reserved even when the peer is absent. Preserve the 30 Hz cadence, 50-action chunks, 25-action refill point, BF16 build, clocks, checkpoint, dispatch origins and inputs. Use fresh starts and no profiler.

| Arm | Four workers | Second policy |
|---|---|---|
| A | Arithmetic | Absent |
| B | Copies | Absent |
| C | Arithmetic | Running |
| D | Copies | Running |

Use four paired episodes for an exploratory pilot. Balance order with A B D C, B C A D, C D B A, D A C B. Lock the episode mapping before running. At the prior MPS campaign's 57–58 seconds per group, 16 groups take about 15–16 minutes of collection. This excludes implementing the combined launcher, verifying CPU affinity and partition IDs, qualifying cleanup and clock control, and retries. A minimum two-arm A/B check takes about eight minutes of collection and cannot rank the peer effect.

Predeclare the primary comparison. For each episode, compare the median matched refill ratio B/A against C/A and report B/C directly on matched inputs. D/C tests whether the CPU effect persists with an active peer. A peer includes its CPU activity. It is a second policy process, not a pure GPU traffic generator. Record thread CPU time, logical copy rate, observed clocks, competing processes, old and empty ticks and misses. Preserve unmatched identities. Report all episode effects, even reversals. Keep the current buffer and count actual misses. No population tail estimate or missed-deadline claim follows from the pilot alone.
