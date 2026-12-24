
## Abstract
- Vision-language models now run on the small GPUs inside satellites and robots, where an answer is only useful if it arrives before a deadline.

## Introduction
- **Motivation.** Vision-language models are moving out of the datacenter and onto small GPUs that have to answer on time.
- **Current Limitations.** NVIDIA provides three mechanisms for sharing a GPU, but each isolates only part of what a model depends on, as Figure \ref{fig:takeaway} illustrates.
- Published latency numbers do not show this problem, because the model is usually measured alone or with a delay chosen in advance.
- Isolating one side of the memory is not enough either.
- **Key Insight.** How to share a GPU depends on what the model waits for, and our two models wait for different things.
- **Overview of Results.** We replay satellite images and robot episodes at a fixed rate, count every late or dropped answer, and change one resource at a time against a matched control.
- \needspace{4\baselineskip} \head{Contributions.} \begin{itemize} \item We measure what a deadline costs on a shared Jetson Thor.

## Background

### Frames, Deadlines and Misses
- A miss rate depends on what counts as a miss, so we define our terms first.

### The Jetson AGX Thor
- The Thor's GPU and CPU share one memory, and two of its settings change between runs.
- Because the CPU and the GPU share one DRAM, a program on the CPU can slow the GPU down without ever touching it.

### Sharing Mechanisms and Related Systems
- **Context time-slicing.** Time-slicing shares the whole GPU by taking turns, so how fast a tenant runs depends on how many of its neighbours are busy.
- **MPS partitions.** MPS partitions protect a tenant's SMs, but not the L2 cache or the DRAM bandwidth it shares with its neighbours.
- **Memory isolation.** Isolating the memory side takes a separate set of mechanisms, and on an integrated SoC none of them covers both the GPU and the CPU.
- **Predictable inference systems.** The systems that make GPU inference predictable all control the scheduler, which an edge operator running vendor runtimes cannot do.

## Study Design

### Measurement Contract
- Figure \ref{fig:method} follows one frame through the harness.

### Frameglass: Seeing Who Holds the GPU
- Frameglass saves each traced frame as a bundle that records the frame's kernels and which tenant held the GPU at every moment.

### Capacity Model
- We model a tenant's median frame time as a fixed part plus GPU work divided by the SMs it gets:
- Here $b$, in SM$\cdot$ms, is the GPU work that spreads across SMs, and $a$, in ms, is everything that does not, such as the host path and gaps between kernels.

### Perturbations and Controls
- We changed one resource at a time and paired each change with a control that keeps everything else the same.

### Experimental Setup
- **Testbed.** We ran every experiment on one Jetson AGX Thor developer kit, which we share with other users in our lab.
- **Workloads.** Gemma 3 4B QAT Q4\_0, served by llama-server from llama.cpp, labels each $896{\times}896$ Sentinel-2 tile keep or drop with a single token, so every request is one 301-token prefill.
- **Kinds of runs.** Our single runs measure one setup with 60 frames, 10 s apart, after five warm-up frames.
- **Statistics.** We report miss counts, and every p99 is a sample percentile.
- **Implementation.** The harness and Frameglass are mostly Python, with native CUDA and C load generators, and have 379 tests.

## How Large a Share Does Gemma Need?
- **Alone, latency is steady.** Within one run of 100 requests, Gemma's p99 prefill was 1.005 times its median, and two runs of the same cell agreed within 0.2\%.
- **Sharing made every frame miss.** Two busy neighbours were enough to make every frame miss a deadline that the classifier met easily on its own.
- **One tenant follows $t(n)$.** On its own, the classifier's frame time follows $a+b/n$ closely.
- **The same two numbers predict shared cells.** The one-tenant fit also predicts the cells with neighbours, which we did not use for the fit.
- **The fit predicts a boot it was not fitted to.** Before the build comparison on the 20-SM boot, we wrote down a prediction of $t(20) = 1538$ ms with a $\pm$5\% band.
- **Two tenants, matched starts.** With one neighbour that gets a frame whenever the classifier does, sharing again cost Gemma about its share.
- **A time-sliced frame is mostly waiting.** Under time-slicing, the classifier holds the GPU for only about a third of each frame.
- The time-sliced trace also misled us at first, because a kernel paused for a neighbour's turn still looks like it is running.
- **Six SMs meet a 5\,s deadline, and a neighbour pays.** For $D=5$ s, $b/(D-a)$ gives 5.3 SMs, so the rule asks for 6, which leaves 4 and 2 for the neighbours.

## What Slows a Fixed Share
- **Which kernels can memory slow?** Whether memory traffic slows a frame depends on how much of the frame waits on memory, and for Gemma that is a small part.
- **GPU neighbours, through the L2.** A neighbour's time-slice turn pushes the classifier's data out of the L2, but for Gemma this costs little time.
- **CPU copies next to Gemma.** In one trace of four frames, CPU copies slowed Gemma's frame by 6.0\% (1,420.7 to 1,505.8 ms).
- **CPU copies next to SmolVLA.** Copying memory slowed SmolVLA more than arithmetic on the same four cores did, in all ten episodes.
- The controller absorbed this delay, but used older observations.
- **Which SmolVLA kernels slowed down?** The large matrix multiplies slowed most, and the many small element-wise kernels barely changed.
- **Both processors took longer.** CPU copies increased the policy thread's CPU time as well as the duration of its GPU kernels.
- **A second policy, with the share fixed.** When we held SmolVLA at 10 SMs, CPU copies cost little on their own and more next to a second policy (Fig. \ref{fig:pilot}).
- This pilot is small, so we treat it as a reason to run more.
- **Partitioning SmolVLA.** SmolVLA lost much less than Gemma when we halved its SMs, and more when a neighbour joined on the other half.
- **Clocks.** An idle clock slowed a robot policy that ran once a second by 42\%.
- Pinning changes several clocks at once, so this test does not say which one matters.
- **Kernel build.** A newer kernel halved Gemma's frame, but failed our check on its labels.
- **Queueing.** Once frames arrive faster than the model can serve them, every frame misses, and the counts matched a prediction we committed before the run.

## Small or Inconsistent Effects
- Some changes made little difference in the setups we tested, which does not mean that their effect is zero (Table \ref{tab:null}).
- Tracing and monitoring have to be checked for each model.

## Could Limiting CPU Traffic Help?
- No GPU sharing mechanism limits the CPU's memory traffic, so if it has to be limited, the operating system is the natural place to do it.
- **Why it is worth testing.** Our pilot suggests that CPU traffic matters most when the GPU is already shared, which is when a deadline has the least room.
- **The test we would run next.** A regulator that limits CPU memory bandwidth only while a frame is on the GPU should reduce misses, if CPU traffic causes any.

## Discussion and Conclusions
- **Limitations.** We measured two models on one Thor that other people were also using, so our effects are observations and may not carry over to other models or partition sizes.
- **Conclusion.** On a shared Jetson Thor, the right way to share the GPU depended on the model.

## Individual Contributions
- This course project has one registered member, Pulak Mehrotra, and two people outside the course helped with it.
