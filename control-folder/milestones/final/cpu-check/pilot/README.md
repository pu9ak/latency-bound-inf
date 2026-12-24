# SmolVLA CPU loads under MPS

The [review](../../REVIEW.md) discusses the results. This pilot tests the CPU copy effect and the effect of adding a peer under the same allocation on one Jetson AGX Thor. The original [plan](../../../../../../thor-cpu-mps-pilot/PLAN.md), [frozen inputs](../../../../../../thor-cpu-mps-pilot/READY.json) and [attempt log](../../../../../../thor-cpu-mps-pilot/queue.json) are in the adjacent campaign directory.

## Design

Both 10-SM partitions were created in every group. The target ran on the first with CPU cores 0–4. In the two-policy groups the peer ran in a separate process on the second partition with CPU cores 5–9. Each policy used BF16 SmolVLA with the same observations, warmups, seed, 30 Hz control schedule and prime and dispatch origins. Each requested 50 actions and refilled at 25 remaining. The CPU workers on cores 10–13 pre-touched two 256 MiB buffers each. Arithmetic workers executed dependent integer operations. Copy workers streamed between the buffers and reversed direction after each copy.

| Arm | Four CPU workers | Second 10-SM partition |
|---|---|---|
| A | Arithmetic | Reserved, unused by pilot |
| B | Copies | Reserved, unused by pilot |
| C | Arithmetic | Second policy |
| D | Copies | Second policy |

Each arm ran once per recorded SO-100 episode. The fixed orders for episodes 0–3 were ABDC, BCAD, CDBA and DACB. Each arm occupied each order position once. Each group started fresh processes. No profiling was enabled. There was a five-second preflight sample per group. We recorded other users' GPU presence without excluding runs on that basis. The qualification and interruption runs did not enter the measurements.

## Reading the comparisons

The target is tenant 0. Match each refill by episode, source tick and input identity. Compute treatment engine time divided by control engine time per pair. Take the median ratio within each episode, then the median across four episodes. Report the percentage change from 1. The arm medians pool individual refills and their ratios can differ from the paired estimates.

- B/A measures copies versus arithmetic without a peer. D/C asks the same question with a peer.
- C/A measures adding a peer under arithmetic. D/B measures adding a peer during copies. The peer consumes both CPU and GPU resources.
- B/C directly compares copies alone with a peer plus arithmetic. It changes two factors. Interpret the result together with B/A and C/A.
- D/A is a supplementary comparison of the combined load against arithmetic alone. It was added after collection and is listed separately from the five comparisons in the figure.
- The age score examines ticks 26 through 250. An observation counts as older if it precedes the start of the current 25-tick window. An empty tick has no action. Deadline slack compares the refill's usable time to the end of the currently covered buffer. A refill can lose freshness while retaining ample deadline slack.

This is an exploratory test on four replay episodes with background activity. Keep episode variation visible. The observations cannot establish a general ordering, a population tail, real sensor traffic, a closed-loop robot outcome or the effectiveness of a bandwidth regulator.

## Reproduction

In this directory run `python3 analyze.py` to rebuild the tables with the Python standard library. Use `python3 plot.py` with Matplotlib to render the figure. No device is needed. To rebuild the three compact input tables from the original campaign records, give `analyze.py` the campaign directory as an argument.

| File | Unit and checks |
|---|---|
| [groups.csv](groups.csv) | One row per group. CPU time fractions from four worker scheduler counters bracketing replay, logical read-plus-write GB/s over the worker lifetime, clock samples and background presence. Peer overlap uses concurrent engine intervals, which can include CPU work and waiting. |
| [dispatch.csv](dispatch.csv) | One policy process per row. Each dispatch is checked against the newest unexpired eligible request. Controller wake-up flags and late dispatches are separate from refill misses. |
| [predictions.csv](predictions.csv) | One response per row. Priming uses tick zero and has no deadline. Engine time spans submission to ready. Application time spans scheduled release to usable result. |
| [episodes.csv](episodes.csv) | Matched target comparisons by episode. Engine, policy-call and thread CPU differences are paired means in ms. Change in percent uses the paired median ratio. |
| [arms.csv](arms.csv) | Distributions by arm and tenant. All latency and slack values are ms. Percentiles interpolate between ordered observations. |
| [unmatched.json](unmatched.json) | Identities missing from either arm of a target comparison. An incomplete match withholds the overall estimate. |
