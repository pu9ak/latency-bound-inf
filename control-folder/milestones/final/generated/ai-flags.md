# Sentences that read as AI-written (main.tex, 2026-12-20 draft)

**Status (2026-12-20, evening):** every flagged sentence below has been rewritten in `main.tex`. Line numbers refer to the earlier draft, which is saved as `/tmp/claude-1001/s/692334741315/scratchpad/main-before-voice.tex` until the scratchpad is cleared. Decisions from Pulak: the paper's capacity finding supersedes the SoP hypothesis, and the Key Insight now tells it as a change of mind. Rohan Timmaraju is the student who worked on the project. The "papers paused the simulator" motivation is now in Current Limitations, with VLASH, Jetson-PI and the maritime UAV study as examples. Prose semicolons: 0.

## Your style, from the Princeton SoP, PHS, Horizon and teaching statements

- **Plain verbs and plain nouns.** "I built", "I measured", "ran into", "worked out", "caught me off guard". No "comprises", "establishes", "consequence".
- **Causal sentences.** Most sentences explain why with "because" or "so": "the twin could not keep up with real time, because the industry-standard channel model was too expensive to compute".
- **Concrete discovery first, then the lesson.** "We were measuring token throughput ... and a kernel I wrote made a bad memory access. What caught me off guard was ..." The lesson comes once, at the end of a paragraph, and is marked as a lesson ("The lesson I keep coming back to is ...").
- **Almost no semicolons, few colons, no em dashes.** The SoP has no semicolons across two pages. Colons appear about four times, each to introduce a single explanation.
- **"First, ... Second, ..." for lists**, not a colon followed by a triad.
- **Numbers carry the claim.** "only 1.5% of the kernels", "within 0.6% of MPS's throughput", "every frame misses a 3-second deadline".
- **Sparing "not X but Y".** You use it once per document, for the main lesson ("not the one you were pitched, but the one you discover on the way").
- **Honest scoping.** "I wrote almost all of the code ... while my co-author ... wrote most of the paper."
- British spelling (organised, optimise, neighbours), which the paper already uses.

The draft breaks these patterns mostly in three ways: too many aphoristic contrasts, clever or personified phrasing, and 46 semicolons in the body.

## Content that conflicts with your statements (fix these first)

1. **The headline contradicts your SoP.** Your SoP says your hypothesis is that "these systems fail from interference and contention at the interfaces between layers", and that "the biggest problem is interference between work on the CPU and the GPU, along with the GPU finishing the parallel parts of a kernel in a different order on every run". The paper's key insight is "a capacity problem rather than an interference problem" (lines 52-53, 116-124, 683-689, 872-880). E2 (CPU memory traffic) and E4 (kernel jitter) test your SoP claims directly. Choose the framing after those runs. One option that fits both: "the median is a capacity problem; what is left in the tail is interference."
2. **Your strongest motivation is missing.** The SoP and teaching statement open on "every paper I read evaluated this by pausing the simulator while the model ran and adding latency back as a fixed number". The paper never says this. It belongs in Current Limitations (around line 86) and is the reason the harness exists.
3. **Individual Contributions is wrong** (line 892). Your statements say you lead two undergraduates who own parts of the project ("rewriting kernels and building parts of the deadline harness"), and that the thesis is advised by Prof. Asaf Cidon **and Prof. Zishen Wan**, who is also this course's instructor. The paper says "single-member project ... carried out all of it" and names only Asaf. It should list what the students built and name both advisors.
4. **"The harness and Frameglass are Python packages"** (line 437). Teaching example 2 says a student rewrote their part of the harness in C, with no system calls in the timed path. Native code in the repo: `setup/gpu_co_runner.cu` (the CUDA compute and memory co-runners), `results/2026-12-20-controller-capture/nvtx_bridge.cpp`, and `visualizer/scripts/cpu_memory_hog.c` on the `frameglass` branch. Check which part the student rewrote in C, and describe the timed path accurately.
5. **"fitted in an hour"** (line 874) is not true. The S4 sweep took about 1.5 h.

## Sentence flags

Tell types: **C** = aphoristic "not X but Y" contrast · **P** = personified or clever phrasing · **O** = overclaim · **R** = stock phrase, repeated · **L** = colon followed by a list or triad · **S** = semicolon splice.

| Line | Text | Tell | Note |
|---|---|---|---|
| 52-53 | "a deadline miss on a shared GPU is a capacity problem rather than an interference problem:" | C, L | Conflicts with the SoP (item 1). |
| 58, 407 | "Inverting the model gives ..." | R | Same phrase twice. |
| 60, 427, 885 | "with vendor tools alone" | R | Three times. Use it once. |
| 78-80 | "In both settings a late answer is not a slow answer: it is a stale decision, or no decision at all." | C, P | The most AI-sounding line in the paper. You would say what happens: the robot acts on an old observation, or the satellite downlinks a cloudy frame. |
| 84-85 | "Deployed systems report how fast a model runs alone, not how often it misses a deadline on a shared GPU." | C | Acceptable as the paragraph's one contrast, but it is the third in two paragraphs. |
| 90-91 | "each solve one problem and hand the operator another" | P | Wordplay. Say plainly: time-slicing does not isolate, and MPS isolates but gives no size. |
| 96-97 | "restores isolation; it does not say what partition ..." | S | |
| 119-121 | "Real-time CPU systems have long admitted a task only when ..." | (keep) | Fits your "ideas developed for CPUs, applied to GPUs" framing. Keep, but say it in your words, and check `liu1973`. |
| 121-122, 873-874 | "Two numbers measured once on one tenant then predict every sharing configuration" | O | We tested five layouts on two boots, not every configuration. |
| 123-124 | "Figure 1 shows the consequence: equal partitions miss not because they are shared but because they are too small." | C, R | Second "not X but Y" in one paragraph. |
| 174-175 | "A deadline turns latency into a yes-or-no outcome for every frame, so how a miss is counted decides what a miss rate means." | P | Clever framing. Plainer: "A miss rate depends on what counts as a miss, so we define it first." |
| 188-189 | "Two properties ... make its latency harder to reason about than a datacenter GPU's: its SM count ..., and its clock ..." | L | Colon plus a pair. "First, ... Second, ..." is your pattern. |
| 201, 223, 426, 512, 519, 691, 752, 773, 777, 813, 864 | semicolon splices in prose | S | 46 semicolons in the body (some in captions and lists). Split most into two sentences. |
| 212-213 | "do so by controlling the scheduler, which an edge operator using vendor runtimes cannot." | (minor) | Fine; the dangling "cannot" is slightly mannered. |
| 223 | "we instead count measured misses and bound them without assuming a distribution" | S | |
| 306 | "Alone, the model is predictable; shared, it misses." | C, S | A slogan. |
| 317-318 | "Our design has three parts: a measurement contract ..., a profiler ..., and a capacity model ..." | L | Triad after a colon. |
| 361-362 | "Frameglass turns a traced frame into a saved bundle that records both what the frame's kernels did and which tenant held the GPU while they did it." | P | Rhythmic "both what ... and which ... while they did it". |
| 370-371 | "Bundles answer three questions that timing data cannot: what ..., where ..., and whether ..." | L | Another colon triad. |
| 416-417 | "which is safe only while the tail stays close to the median" | (minor) | Fine. |
| 423 | "The rule sizes a static partition and nothing more:" | P, L | |
| 439, 462 | "comprises" | R | Not a word you use. Use "has" or list the parts in a sentence. |
| 602 | "fits a+b/n almost exactly" | O | Say "within 10 ms at every point". |
| 684-685 | "the rule says so and points to the kernel rather than the partition" | P, C | The rule doesn't point anywhere. Say that no layout fits at 3 s, so a faster kernel or fewer tenants is needed. |
| 691 | "The rule moves capacity to the tenant with the deadline; it does not create any." | C, S | A slogan. State the cost with the numbers: tenant 0's SMs idle between frames, and the neighbours slow down. |
| 708 | "A kernel's span in a time-sliced trace is not its compute time, and only context-switch records tell the two apart." | C | Better told as your discovery: "The time-sliced kernel looked faster than the partitioned one, which made no sense until we added context-switch records." That is how your SoP tells the Fence rewriter story. |
| 751 | "and the cost matters most for short frames" | (minor) | Fine. |
| 767 | "Neighbour memory traffic is the first channel through which a neighbour reaches a partitioned tenant." | O, P | "First channel" is unmeasured. Say "is one way a neighbour can still slow a partitioned tenant". |
| 785-786 | "every frame misses, exactly as a model of the mailbox predicts" | O | "as we predicted before the run" is accurate and stronger. |
| 852-853, 857, 863 | "Our evidence is thin ...", "Our neighbours and deadlines are narrower than a deployment's.", "Our measurement conditions were imperfect, and we report where they could bias results." | (meta) | Three openings in a row with the same shape. Your style would name the limitation and its number directly: "Each cell ran once, with 60 frames, so a cell with no misses only bounds the miss rate to 6%." |
| 872-873 | "the useful question is how many SMs, not which sharing mechanism" | C | Fine as the paper's one big lesson, if the headline survives E1-E4. Otherwise drop it. |
| 878 | "Each of these appears as a measurable change in a or b" | (minor) | Slightly abstract. |
| 882-883 | "Shared edge GPUs make latency-bound inference miss its deadlines, and on the Thor those misses come from capacity." | O | Depends on E1-E4 (item 1). |
| 884-886 | "together let an operator size ... with vendor tools alone" | R | Third use. |
| 892 | "This is a single-member project, and Pulak Mehrotra carried out all of it." | (factual) | See item 3. |

## Counts

- "not X but Y" or "X, not Y" contrasts: about 9 in the body. Your statements use about 1 per document.
- Semicolons: 46 in the body. Your statements use 0.
- Colons in prose: about 35. Your statements use about 4 per page.
