# Evidence and writing review of final.tex

Line numbers refer to the reviewed [manuscript](final.tex). I checked the local results, figure code, adjacent campaign records and [FENCE](osdi27-fence-final.pdf). The CPU diagnostics and follow-up pilot are separate from the data in the draft. I did not independently audit the external literature. The manuscript is unchanged.

## What I would defend

**Gemma.** Giving the priority classifier six SMs met the five-second cutoff in one 12-SM sweep. Keeping those six SMs and adding two busy peers changed its median by only 6.8 ms. Taking two SMs away from a neighbour nearly doubled that neighbour's median service time. This is a useful scheduling tradeoff with a measured cost.

**SmolVLA.** With the full GPU, copies slowed refills relative to arithmetic in all ten episodes. The new [four-episode pilot](cpu-check/pilot/README.md) held the target at 10 SMs. The median copy penalty was 2.3% without a peer and 16.5% with one. In the direct comparison, the second policy under arithmetic slowed the target more than copies alone in every episode. The controller used older observations more often under combined load and retained enough buffered actions to avoid starvation.

**What remains open.** The observed CPU effect depends on the setup. No test here shows CPU copies causing a deadline miss, establishes the fraction of latency attributable to host code, or evaluates an OS bandwidth regulator. Present regulation as a hypothesis. Replace the general CPU-versus-GPU ranking with the direct measurements in section 4.

## Fix before submission

### 1. Show the price of the deadline result and explain when the deadline was applied

Lines 51–66, 179–190, 345–359, 425–433, 519–553. I recomputed the classifier counts from [S4 requests](../../../results/2026-12-05-s4-partition-size/requests.csv). The [run report](../../../results/2026-12-05-s4-partition-size/README.md) says one repeat, 60 scheduled frames at a 10 s period, with deadline thresholds applied afterwards. The [S4 prediction sheet](../../../results/2026-12-05-s4-partition-size/predictions.csv) is blank. The six-SM layout agrees with the fitted rule. The sweep does not demonstrate prospective admission control.

| Layout with busy neighbours | Classifier median | Misses at 5 s | Misses at 7 s | Tenant 2 median service time |
|---|---:|---:|---:|---:|
| MPS 6/4/2 | 4.444 s | 0/60 | 0/60 | 12.872 s, 49 requests |
| MPS 4/4/4 | 6.538 s | 60/60 | 0/60 | 6.515 s, 99 requests |
| Time slicing | 7.126 s | 60/60 | 47/60 | 6.229 s, 104 requests |

Classifier time runs from arrival to answer. Saturating neighbours have no recorded arrival timestamp, so their column uses send to last token. Their request counts differ. Do not assign them the classifier's deadline. At 7 s, equal partitioning already suffices for the measured classifier. That is useful guidance on when to give up the neighbour's capacity.

The five one-tenant medians at four distinct sizes support the fit for this Gemma build and input shape. Say **median** throughout. For D > a, rounding b/(D − a) up to a supported partition size gives a candidate. It supplies no tail guarantee. The ± values are fit standard errors with three residual degrees of freedom. A single run cannot establish a repeatability tolerance of tenths of a percent.

**Fix the algebra at lines 352–357.** A static N/k partition predicts t(N/k) = a + kb/N. The separate time-slicing approximation k·t(N) = ka + kb/N is larger by (k − 1)a. For three tenants on 12 SMs the predictions are 6.51 and 7.10 s. The observed 6.54 and 7.13 s make this distinction worth explaining. Present the second formula as an empirical approximation for saturated peers. The fit does not explain why the fixed term should scale with k.

**Keep the genuine prediction.** The [20-SM prediction](../../../results/2026-12-10-build-ab-20sm/prediction.md) was written before the build comparison. It specifies 1,538 ms with a ±5% acceptance band. The two old-build medians were 1,534.3 and 1,536.9 ms, about 0.24% and 0.07% below the rounded prediction. Figure 4 pools 120 requests and reports 1,535.9 ms, about 0.2% below the fit. Say which statistic you mean. Those cells used T = 5 s. The 10 s caption applies to the 12-SM sweep. The S4 notes already mention an earlier 20-SM pilot. Use “held out of the fit” and “before this build comparison” at lines 469–472. The old runs started at 03:15 and 03:27, so correct “an hour apart” at line 439 if these are the intended repeats. The prediction names send-to-last-byte timing while the figure uses arrival-to-last-token. Align the definitions.

### 2. Use the measured CPU times to explain where the delay appeared

Lines 151–160, 644–661, 807–811. This is the most consequential unsupported inference. The 22.2 ms difference is between pooled **untraced** engine medians over ten episodes. The traced comparison repeats **episode 0** three times. Its request ranges and kernel spans are different measures. Even within the untraced episode 0, medians were 185.1 ms for arithmetic and 188.3 ms for copies, a 3.1 ms difference.

I recomputed the following from [the 54 traced refills](generated/e4_split.csv). Each entry compares copies with arithmetic, nine refills per arm per round. The last column first subtracts kernel union from request duration for each refill, then compares the two medians.

| Round | Change in median request duration | Change in median kernel union | Change in median time outside kernel spans |
|---|---:|---:|---:|
| 1 | +4.35 ms | +8.60 ms | −3.88 ms |
| 2 | +27.31 ms | +8.52 ms | +19.40 ms |
| 3 | +6.81 ms | +2.64 ms | +5.19 ms |

Medians need not add. The residual changes sign and can include launch gaps, transfers, waits, scheduling and tracing overhead. A kernel span can also include preemption. Neither a 9 ms upper bound on the untraced GPU contribution nor a majority CPU share follows.

**Stronger evidence from the original calls.** The wrapper recorded both elapsed time and CPU time for the same policy thread. Across 90 paired refills, the mean call grew by 17.06 ms. Thread CPU time grew by 15.70 ms, and the difference between elapsed and thread CPU time grew by 1.36 ms. Both mean call duration and thread CPU time rose in all ten episodes. This makes scheduling delay alone an unlikely explanation. CPU time can include GPU polling.

The [launch analysis](cpu-check/README.md) matched each recorded GPU operation to the submitting thread. In 27/27 pairs the thread ran longer outside recorded CUDA calls between the first and last submissions. The three round means increased by 8.0, 20.1 and 10.3 ms. Kernel spans also increased in 27/27 pairs. The arithmetic condition had 84.4 ms more background GPU context overlap per request in round three. Treat these as repeated observations of one episode. CPU and GPU intervals can overlap, and tracing can add host work.

**Suggested replacement for lines 644–661 and 807–811**

> CPU copies increased both the policy thread’s CPU time and the duration of GPU kernels. Across 90 paired refills, policy calls took 17.1 ms longer on average than with CPU arithmetic. The calling thread accumulated 15.7 ms more CPU time. In three traced repeats of one episode, it also spent 8.0–20.1 ms longer per refill running outside recorded CUDA calls. Large matrix multiplications took 50%, 45% and 30% longer per refill, while element-wise time changed by less than 3% in each round. Host execution and GPU kernels overlap, so we cannot assign a fraction of the delay to either processor.

The [kernel table](generated/e4_kernels.csv) supports the family pattern. Weight reads are a plausible explanation. They were not isolated by these counters. The [SoC samples](generated/e4_soc.csv) average about 4–6% of peak with arithmetic and 49–50% with copies over the capture. This average cannot exclude short periods of saturation. The 127 GB/s value is logical read plus write traffic over the workers' lifetime. Keep it separate from physical DRAM throughput.

All six BC/BM captures passed original validation. The [full E4 audit](../../../../thor-four-experiments-campaign/analysis/e4-completion.md) records 15/24 original passes, seven alignment rejections and two missing captures. The failed rows do not invalidate this subset. Avoid implying full trace coverage for partitioned Gemma.

### 3. Report the planned control and the statistic actually computed

Lines 128–136, 185–190, 406–410, 474–485, 603–610, 626–642. The [plan](../../plans/exp-list/plan.md#L53) pairs individual inputs before taking medians. The [figure script](figures/make_figures.py#L636) divides each arm's median within a start and then takes the median across starts. Both summaries are reproducible from the [frozen timing rows](data/matched_runs_requests.csv). They answer different questions.

| Tenant 0 engine time | Current figure, ratio of medians within start | Planned, median of paired ratios within start |
|---|---:|---:|
| Gemma time-sliced pair vs single | 2.144× | 2.139× |
| Gemma single 10 SMs vs full device | 1.908× | 1.915× |
| Gemma second 10-SM tenant vs single 10 SMs | +3.06% | +2.73% |
| SmolVLA copies vs no worker | +11.23% | +12.50% |
| SmolVLA arithmetic vs no worker | +1.73% | +2.30% |
| SmolVLA copies vs arithmetic | +8.57% | +8.66% |

Prefer the planned estimator for the headline, with the current calculation as a sensitivity check. If keeping the current figure, name the change. State the sign count separately from the magnitude. For example, the figure's copy versus idle effect ranges from +1.8% to +18.0% across ten episodes. Arithmetic was slower in six. “11% in all ten” obscures that range.

The [primary freshness test](../../plans/exp-list/plan.md#L96) compares copies with arithmetic. Relative to arithmetic, copies added **4.4 older-command ticks per episode**, below the proposed nine-tick threshold on average. Three episodes reached nine. The 4.8 figure uses the idle reference. Nine is a research threshold with no established safety interpretation.

| E2 condition | Engine median / sample p99 | Older-command ticks | Refill misses | Empty ticks |
|---|---:|---:|---:|---:|
| No added worker | 179.0 / 198.6 ms | 451/2,250 | 0/90 | 0/2,750 |
| Four arithmetic workers | 182.2 / 202.0 ms | 455/2,250 | 0/90 | 0/2,750 |
| Four copying workers | 204.4 / 230.8 ms | 499/2,250 | 0/90 | 0/2,750 |

Each episode has one prime and nine scored refills. At 30 Hz the policy requests a new chunk with 25 actions left, giving about 833 ms of coverage. Freshness uses 225 scored ticks per episode. An older command uses an observation preceding the current 25-tick window. That is distinct from exhausting the buffer. All 90 refill identities match in the control comparison. See [dispatch scores](../../../../thor-four-experiments-campaign/analysis/dispatch_scores.csv) and [selection audit](../../../../thor-four-experiments-campaign/analysis/dispatch-audit.json).

All 90 matched pairs produced identical action-array hashes. The controller first used the new chunk one tick later under copies in 43 pairs, two ticks later in one, one tick earlier in one and at the same tick in 45. The resulting 44 extra ticks agree with the dispatch score. This links the slowdown to the timing of the command the controller actually selected.

Describe the workers in one sentence. Both loads pre-touch the same buffers on four reserved cores. One runs dependent integer arithmetic, the other repeatedly copies and swaps two 256 MiB buffers per worker. A real sensor pipeline has pacing, reuse and synchronization. There is no measured camera workload or closed-loop robot outcome here.

### 4. Replace the CPU-versus-peer claim with the direct comparison

**The new pilot changes the conclusion at lines 200–203 and 859–865.** On the same 10-SM allocation, SmolVLA refilled faster with copies alone than with a peer plus arithmetic in all four episodes. CPU copies had a larger median effect when the peer was present. This supports reporting joint load sensitivity. The data contradict the draft's claim that CPU copies cost more than a separately partitioned neighbour.

All 16 measured groups completed. Both 10-SM partitions were reserved throughout. The target used five CPU cores, the optional second policy used five others, and four workers ran either arithmetic or continuous copies. Each episode ran in all four conditions in counterbalanced order. The same 36 target refill identities and output hashes matched across all four arms. The peer was another full policy process with its own CPU activity. In all 72 target refills with a peer the engine intervals overlapped, by 96% on average. This measures concurrent requests, not simultaneous GPU execution.

| Target condition | Engine median | Sample p99 | Older commands / 900 ticks | Refills missed |
|---|---:|---:|---:|---:|
| A · Arithmetic | 200.0 ms | 254.3 ms | 200 | 0/36 |
| B · Copies | 204.7 ms | 227.0 ms | 216 | 0/36 |
| C · Arithmetic with peer | 222.4 ms | 304.8 ms | 230 | 0/36 |
| D · Copies with peer | 241.8 ms | 283.8 ms | 260 | 0/36 |

![Paired changes in SmolVLA refill latency at a fixed 10-SM allocation](cpu-check/pilot/pilot.png)

The figure shows the change relative to each control. Each point is the median of nine matched refill ratios in an episode. The diamond is the median of four episode estimates. The pooled arm medians above answer a different question.

| Change in target engine time | Episode 0 | Episode 1 | Episode 2 | Episode 3 | Median |
|---|---:|---:|---:|---:|---:|
| Copies vs arithmetic, no peer (B/A) | +7.3% | −5.7% | +6.2% | −1.7% | **+2.3%** |
| Copies vs arithmetic, peer present (D/C) | +16.4% | +16.6% | −0.2% | +21.5% | **+16.5%** |
| Add peer under arithmetic (C/A) | +10.2% | +2.3% | +21.9% | +2.6% | **+6.4%** |
| Add peer under copies (D/B) | +19.1% | +28.6% | +16.0% | +25.3% | **+22.2%** |
| Copies alone vs peer plus arithmetic (B/C) | −2.9% | −7.8% | −14.7% | −2.7% | **−5.3%** |

**What changed in practice.** In an additional comparison, copies plus a peer versus arithmetic alone (D/A) increased typical refill latency by 22.7% and added 15 older-command ticks per episode. Replacing arithmetic with copies while keeping the peer (D/C) added 7.5 older ticks per episode. Across both tenants there were 24 primes, 216 refills, zero refill misses and zero empty slots in 6,600 ticks. Minimum observed refill slack was 520.6 ms. The target sample p99 fell under copies in both comparisons. These 36-refill samples cannot resolve a population tail effect.

**Why the conclusion needs both conditions.** Without the peer, copies slowed two episodes and sped up two. With the peer they slowed three of four. Mean policy-thread CPU time increased in all four episodes under copies, by 7.4 ms without a peer and 25.1 ms with one. The thread can accumulate time while polling the GPU. Four episodes and uncontrolled background activity leave open whether the peer reliably amplifies the effect and what mechanism would explain it. Avoid extrapolating the original full-device E2 percentage to a smaller partition or to Gemma.

**Suggested replacement for contribution three**

> With SmolVLA fixed at 10 SMs, replacing CPU arithmetic with memory copies increased typical refill latency by 2.3% without a second policy and 16.5% with one. With both policies running, copies added 7.5 ticks per episode on which the controller used an older observation. All refills met their deadlines in the four replay episodes.

**Reporting limits and checks.** The median copy rate across groups was 124.9 GB/s, measured as logical read plus write bytes over their lifetimes. Worker CPU time fractions were at least 97.8% across the replay intervals. All sampled CPU, GPU and memory clocks were fixed. Another GPU process was resident in all 2,896 background samples. Its activity was uncontrolled. The harness flagged 38 late controller wakeups, up to 7.82 ms. No dispatch was a full 33.3 ms period late. All action selections passed the independent timing check. The pilot adds 240 predictions to the artifact accounting, separate from the original matched runs.

[Protocol, raw data locations and reproduction](cpu-check/pilot/README.md) · [Per-episode comparisons](cpu-check/pilot/episodes.csv) · [Both tenants](cpu-check/pilot/arms.csv) · [Figure PDF](cpu-check/pilot/pilot.pdf)

### 5. Explain why Gemma's sharing results do not generalize to SmolVLA

Lines 140–149, 195–203, 474–485 and 744–757. The original E2, E3 and E6 runs compare different workloads, GPU allocations and peer schedules. Use the pilot above for the CPU versus peer question. Use the full-device follow-up below for the cost of partitioning itself.

The [planned SmolVLA follow-up](../../plans/exp-list/plan.md#L190) is material. Its [results](../../../../thor-smolvla-sharing-campaign/analysis/combined-e2-smolvla.md) and [requests](../../../../thor-smolvla-sharing-campaign/analysis/requests.csv) live outside this checkout. Include a short row or paragraph with the supporting data, or explicitly scope the sharing claim to Gemma. If included, add its 600 predictions to the accounting separately.

| Tenant 0 comparison over ten episodes | Planned paired-refill estimate |
|---|---:|
| Two full-device policies vs one | +16.3% |
| One 10-SM policy vs one full-device policy | +6.8% |
| Two 10-SM policies vs one 10-SM policy | +9.7% |
| Two partitions vs two time-sliced policies | −4.3% |

The worse tenant's sample p99 was 245.3 ms under time slicing and 247.0 ms under partitioning. There were 0/540 refill misses. SmolVLA sees a much smaller penalty from halving the SMs than Gemma and a larger incremental peer cost. Its small typical gain from partitioning came with no observed improvement in the worse tenant's p99. This follow-up used five CPU cores per policy and E2 used ten. Both had uncontrolled background activity. Avoid ranking their effect sizes head to head.

For Gemma, include the [direct P1 versus A1 comparison](../../../../thor-four-experiments-campaign/analysis/e1-e3-results.md). On nine common starts, the partitioned pair had about 8% lower typical engine latency and a roughly 581 ms higher sample p99. Omitting start 02 reverses the p99 comparison. A small incremental cost on a partition says little about which sharing mode gives better tails. In E1 the absolute sample p99 **rose** from about 2.00 to 3.22 s. Relative spread shrank. “Scaled the tail down” invites the opposite reading.

### 6. Preserve the informative negative results

- **Clocks, lines 678–696.** The [confirmation](../../../results/2026-12-19-smolvla-idle-gap/README.md) found 78.42 ms of additional engine time at 1 Hz under default clocks and 0.98 ms with platform clocks pinned. This is a strong result. The intervention changed several clocks. The 2.9% comparison does not isolate the memory clock. Time to reach peak frequency is not equal to added request latency.
- **Build, lines 698–704.** Keep the [failed 58/60 agreement gate](../../../results/2026-12-10-build-ab-20sm/README.md) directly beside the speedup to 788 ms. The observed 57/60 measures agreement with the old build. It says nothing about which build was more accurate. A single new-build SM count cannot identify a change in the fitted slope b.
- **Cache and CPU copies, lines 582–624.** Keep the missed cache prediction. Treat overlap as a possible explanation. The [E5 measure](../../../../latency-bound-inf-frameglass/results/2026-12-19-memory-e5-e6-overhead/README.md) rose from 2.25% to 9.21% of peak GPU DRAM read throughput inside the selected turns. That ratio describes throughput. Estimating bytes requires accounting for duration. Partial cache loss does not imply a cold L2 after every turn. E6's +6% is descriptive, with one four-frame trace per condition and 0/4 misses in each at 4.5 s. The ten kernel groups are not ten independent runs. The +0.72 rank correlation motivates a hypothesis about sensitivity. It does not validate an admission predictor.
- **Queueing, lines 706–711.** The [period sweep](../../../results/2026-12-05-s2-period/README.md) set D = T. All 60 missed at 2 and 1.5 s. That statement needs the deadline assumption. Preserve the split between late and overwritten frames.
- **Small effects, lines 714–757.** Replace “What Did Not Slow It” with “Small or inconsistent effects in the tested configurations.” A 1.7% estimate permits a small effect. Fitting five copies in memory addresses capacity only. The measured tracing overhead applies to a particular Gemma configuration. The SmolVLA trace timings deserve a separate caveat.

## Bring the reporting closer to FENCE

The most useful thing to copy from FENCE is the way the figures carry the argument. Its Figure 5 names the failures it contains and the failures it cannot contain in the same caption. Figure 6 pairs throughput and latency costs. Figure 7 identifies the worst tenant and explains what happens when another tenant goes idle. This draft already does that well for the build's label disagreement. Do it for the two headline results too.

1. **Lead with the decision.** A more specific title would be *GPU Sharing and Inference Deadlines on Jetson Thor*. Open with the choice between equal shares and giving one tenant more SMs. Put the neighbour cost next to the deadline count. Then ask how much the controller's action buffer absorbs.
2. **Shorten the introduction.** Lines 140–203 tell the story several times under Key Insight, Our Study, Overview of Results and Contributions. Keep two questions and the numerical answers. Move implementation detail to Study Design. Replace the overlapping Takeaways and Conclusion at lines 851–865 with one paragraph.
3. **Split Figure 2 by measurement.** It mixes frame latency, engine latency, within-start ratios and pooled medians on a hybrid scale. Separate the Gemma sizing results from the SmolVLA refill results, or group by measurement with a named baseline in each row. Label the build, SM count, sample unit and timing boundary wherever they change. The 20 s periodic matched peers are not continuously busy like S4's saturating peers.
4. **Make the primary outcome visible in Figure 7.** The current caption says arithmetic has no effect. Show the direct arithmetic-versus-copy comparison and add the three freshness counts and refill misses. The traced panel uses one episode, repeated three times. The untraced panel uses ten episodes. A reader should learn this without hunting through methods.
5. **Keep one concrete surprise.** The Gemma and SmolVLA kernel families reacted differently. In the SmolVLA traces, large matrix multiplies slowed most and element-wise kernels barely changed. That observation earns more space than a general statement that memory matters.

**Possible Figure 4 caption**

> Giving Gemma six of 12 SMs eliminated observed misses at a 5 s cutoff in this sweep. With two saturated neighbours, the classifier missed 0/60 frames on 6/4/2 and 60/60 on both 4/4/4 and time slicing. Moving two SMs from the third tenant to the classifier increased that tenant's median service time from 6.52 to 12.87 s. At 7 s both static layouts met the cutoff on every measured frame.

## Phrases I would flag

These are editing judgments. They cannot identify who wrote a sentence. FENCE itself uses stock headings. The problem here is usually repetition or a stronger claim than the measurements justify.

| Lines | Phrase | Suggested edit |
|---|---|---|
| 56, 140 | “Our key insight …” / “Key Insight. The core insight …” | Start with the six-SM result. Use the heading once at most. |
| 146–151 | “This is not what we expected” / “The second layer only became visible once the first was predictable” | Give the failed prediction and the measurement that changed it, or delete the origin story. |
| 162–168 | “We turn this insight into a study” / “the outcome of the main ones” / “Three pieces make these comparisons possible” | Start with “We replayed the same ten episodes under three CPU loads.” |
| 311–312 | “Four rules make a cell's numbers mean what they would mean to an application” | “We count a frame as missed if its answer arrives late, the frame is overwritten or no valid answer arrives.” Specify the timestamp used. |
| 437–438 | “almost deterministic” / “have to come from somewhere else” | “Within one 100-request run, the prefill p99 was 1.005 times the median.” Add the between-start variation. |
| 460, 551 | “costs nothing here” / “MPS already isolates it” | “The two 12-SM medians differed by 2.3 ms.” |
| 644, 656 | “Where the traffic lands” / “The remaining slowdown is outside the GPU's kernels” | “Which SmolVLA kernels slowed down?” Report the three rounds. |
| 744, 754 | “The nulls matter as much as the effects” / “tracing was safe” | State the measured overhead and the workload. Drop the slogan. |
| 760, 799 | “Memory Isolation Belongs in the OS” / “eats the margin” | “Could limiting CPU traffic reduce misses?” Give the measured Gemma margin and omit the projected SmolVLA percentage on Gemma. |
| 813–829 | “Our results suggest three things” / “What the full study will test” | Name one unresolved test. Fix “EdgePace's runs” to “EdgePace runs.” |
| 834, 851–865 | “Our evidence is thin in places” / two consecutive summaries | “We collected one four-frame Gemma trace per CPU condition.” End with the unanswered question. |
| 874 | “wrote a good amount” | Name the implemented components if known. |

## Methods and artifact corrections

- **Lines 195, 382–392.** Gemma uses Q4_0. SmolVLA uses BF16. Name both formats instead of describing both models as quantized.
- **Lines 230–232, 305–328, 394–404.** Figure 4 intentionally compares boots. Separate the 12-SM fit and 20-SM check. Document early quiet checks and the later observational protocol separately. Optional monitors were off for the matched campaign. The matched Gemma data have nine successful A1 starts after a waived warmup failure. No experimental arm guarantees an otherwise idle machine.
- **Lines 287–288, 406–410.** Exact binomial intervals assume independent trials with a common miss probability. Consecutive frames share process state, queues and background traffic. Lead with empirical counts. If retaining the 6% upper endpoint for 0/60, label the two-sided 95% interval and its assumptions. Call p99 a sample percentile throughout.
- **Lines 330–341, 500–506.** GPU context residency does not establish continuous execution. Under MPS, client attribution is limited by the shared server context. The displayed times account for 1,454 + 2,779 = 4,233 ms of 4,577 ms. Label the remaining 344 ms as unassigned by these totals until the records identify it. Delete “the other 2,779 ms.”
- **Lines 891–949, 973–990.** [make_figures.py](figures/make_figures.py#L28) hard-codes a sibling Frameglass checkout and reads prepared results. [e4_split.py](figures/e4_split.py#L15) needs a separate campaign directory. The [paper README](README.md) also points to main.tex. Document the actual multi-step workflow and provide the external inputs before promising a standalone rebuild. S4 documents an empty commit field in individual manifests, with the commit in a separate run log. A committed hash lets readers check a dated prediction. It cannot prevent subsequent edits.
