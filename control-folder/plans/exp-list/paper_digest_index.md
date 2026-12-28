# Paper digest index: GPU systems & latency-bound physical-AI inference
Compiled 2026-12-19 from 22 "Paper digest" emails in pm3371@columbia.edu (Oct 12 – Dec 17, 2026).

## Conventions (for the reading agent)
- **IDs:** `2612.19616` → https://arxiv.org/abs/2612.19616 · `OR:abc123` → https://openreview.net/forum?id=abc123
- **(Dec 17)** = digest the paper appeared in. ★ = was in that digest's TOP 3.
- Notes after "—" are the digest's own one-line takeaways (mostly from abstracts, not full papers).
- Duplicates across digests are merged (both IDs given where an OpenReview version preceded the arXiv one).
- Sections mirror the digests' own sections. "Also noted" items were title/abstract-level mentions only.
- Gap: the Oct 12 digest references an Oct 9 digest that is not in the mailbox.

---

## A. LATENCY-BOUND INFERENCE & PHYSICAL AI

### A1. Physical AI — VLAs, world models, robots, edge & space (main entries)
- Kairos: A Scalable Serving System for Physical AI — 2605.11381 (added by P, not from a digest; May 2026, cs.RO/cs.DC; Dai, Ananthanarayanan, Cox, …, Netravali) — multi-robot serving built around the generate→execute loop of action chunks; −31.8–66.5% avg end-to-end task latency vs digital-AI serving, gains grow with fleet size
- ★ WM4VLA: Real-Time VLAs with World Model Foresight — 2612.17132 (Dec 14) — world model forecasts execution-time observation to fix staleness
- Edge-Expert VLA — 2612.15996 (Dec 14) — GR00T N1.7 latency on Orin/Thor vs camera count
- Realtime-VLA TURBO — 2612.24127 (Dec 17) — once async hides latency, execution pacing matters more than faster inference
- BitVLA on an Edge FPGA — 2612.23092 (Dec 17) — 2.82B ternary VLA on KV260; 15 s/chunk lower bound
- PULSE — 2612.23636 (Dec 17) — 5G L1 + video inference on one DGX Spark; bandwidth contention across SMs
- Multi-Node Performance Evaluation of Shared Edge AI Inference — 2612.24451 (Dec 17) — server queueing dominates, not network
- Real-Time Full-Duplex Omni-Modal Inference on Smartphones — 2612.21977 (Dec 17) — on-device latency breakdown (contention, critical path)
- ★ TeleServe — 2612.08979 (Dec 10) — serving action-conditioned world models; "action-blind serving"
- ★ LAGEN — 2612.08038 (Dec 10) — real-time (unpaused) VLA eval keeps 6.6% of return; delay-profile replay. Likely same work as "Are Vision-Language Agents Latency-Aware?" OR:GPew52YVie (Oct 15)
- vla-hip — 2612.13120 (Dec 10) — HIP kernels for VLAs on AMD APU; GEMM shapes, not launch overhead
- VLA-HIL — 2612.13613 (Dec 10) — Isaac Sim closed loop with real Orin NX running SmolVLA, DVFS sweep
- GlanceDrive — 2612.12009 (Dec 10) — driving VLAs; real-time AlpaSim protocol (don't pause the world)
- End-edge-cloud split computing survey — 2612.10434 (Dec 10) — taxonomy incl. VLAs and embodied execution
- ★ Reflex (interactive world-model serving) — 2612.05223 (Dec 7) — rollback of stale buffered frames; 32×H800
- ★ SpecWAM — 2612.05210 (Dec 7) — draft-and-correct decoding for world action models, up to 23.7×
- Operator-level CPU/NPU placement on edge SoCs — 2612.05714 (Dec 7) — DATE'27; per-op placement under memory budget
- ★ Feed the Hungriest Robot First — 2612.03963 (Dec 3) — 8 GR00T robots on shared Wi-Fi + edge GPU; transport starvation
- ★ RONDO — 2612.00673 (Dec 3) — segment-level continuous batching for multi-tenant flow VLAs (π0.5)
- AstraLLM — 2611.40049 (Dec 3) — multi-turn serving on orbital data-center satellites
- CAR-KV — 2612.01105 (Dec 3) — edge VLM PD-disaggregated, incremental visual KV transfer
- ★ SmolVLA on Jetson Orin Nano: Do Inference Optimisations Survive the Closed Loop? — 2611.36267 (Nov 30) — quantization never beat FP16 on Jetson
- ★ Real-time WCET on Tenstorrent Blackhole — 2611.31556 (Nov 30) — analyzable accelerator; bound held in 12,567 configs
- Autoware NDT scan matcher timing — 2611.33159 (Nov 30) — worst case 988 ms C++ vs 610 ms Rust
- uMPC — 2611.34597 (Nov 30) — 23 µs MPC on CPU; 0.4 ms world-model planning
- ★ MotionServe — 2611.30083 (Nov 26) — shared-GPU VLA serving budgeting action-chunk slack; 96 robots/H200
- ★ ShowNow — 2611.34693 (Nov 26) — speculative streaming for interactive world models; 620→208 ms
- ★ Multi-client VLA inference analysis — 2611.26944 (Nov 23) — batching vs co-execution (Pekhimenko group)
- ★ AceVLN — 2611.27255 (Nov 23) — async cloud-edge VLN with stale-latent compensation
- FastRoverVLA — 2611.26242 (Nov 23) — plan reuse; VLA called on ~5% of steps
- SpecWM — 2611.26211 (Nov 23) — draft/target world models, 1.63×
- ★ HETEROVLM — 2611.23878 (Nov 19) — deadline-aware preemptive VLM serving on Versal AIE+FPGA vs Orin Nano
- VLA action-head accelerator — 2611.24234 (Nov 19) — rising 2→4-bit precision across flow steps; 8 ms GR00T head
- FastFrames — 2611.23226 (Nov 19) — VAE decode + KV updates dominate AR video-diffusion latency
- ★ XInfer — 2611.14969 (Nov 16) — production VLA serving for hundreds of robots
- LazyWeights (Sanyal, Chinchali) — no ID in digest (Nov 16) — up to 36% lower latency/token on Orin, FPGA decoder
- ★ Zora — 2611.11098 (Nov 12) — retrieval-based speculative decoding for AR VLAs + custom core
- ★ DASH: Latency-Agnostic Scaling of VLAs for Humanoid Manipulation — 2611.11854 (Nov 12); earlier OR:H6FXQjTrrX (Oct 12) — backbone and action head as separate async processes
- Where Should Models Run? Collaborative Inference for Embodied Intelligence in 6G — 2611.11023 (Nov 12) — split points on Jetson↔Thor over WiFi/5G
- APS-VLA — 2611.13030 (Nov 12) — learned token pruning; 137→93 ms
- ★ Where Is VLA Inference Time Spent? — 2611.06710 (Nov 9) — 7 VLAs × 4 GPUs × 7 optimizations vs control deadlines
- ★ VLA Handover — 2611.08987 (Nov 9) — on-robot SmolVLA, hand off to server π0.5 on predicted failure
- Kinematic Hypothesis Context — 2611.07411 (Nov 9) — learned video codec for bandwidth-limited policy uplinks
- ★ VLALagBench — 2611.03103 (Nov 5) — when VLA latency matters; latency→success model
- ★ Serving Agentic Robot Fleets — 2611.01404 (Nov 5) — KV thrashing at 20→32 robots; admission control
- Ripple — 2611.01067 (Nov 5) — deadline-aware CPU-GPU sharing on unified-memory edge (DGX Spark)
- Same Path, Less Time — 2611.01390 (Nov 5) — faster execution of the same path during inference
- LoopQ — 2611.05093 (Nov 5) — closed-loop eval of quantized VLAs; bf16 often wins on H100
- ★ Utility-WAM — 2610.39367 (Nov 2) — gate skips future-video generation on 75% of queries
- ★ How Far Are We From On-Device VLM Inference? — 2610.40039 (Nov 2) — 6 VLMs × 3 edge NPUs measurement study
- REA: Routed Embodied Agent Runtime — 2610.42053 (Nov 2) — async slow reasoner / fast control
- RTPolicy — 2610.41625 (Nov 2) — 32.9 Hz multi-view policy on edge
- ★ EdgePace — 2610.37307 (Oct 29) — deadline/freshness-aware LLM scheduling on unified memory (Jetsons, phone)
- ★ VLA-HWBench — 2610.34717 (Oct 29); earlier OR:nKphW3JJe3 ★ (Oct 12) — 18 VLAs on Thor and Ryzen AI; 7-stage breakdown
- TRIAGE — 2610.34519 (Oct 29) — VLA visual-token reuse/prune/recompute; −48% prefill on AGX Orin
- WorldPager — 2610.35529 (Oct 29) — int4 tiered world-model KV on one RTX 4090
- ★ Coupling Execution Horizon and Sampling Depth in Flow-Matching VLAs — 2610.32102 (Oct 26)
- When One Step Is Enough (Euler integration in flow-matching policies) — 2610.30735 (Oct 26)
- Delay Randomization Widens the Delay Margin of Humanoid Motion Trackers — 2610.32277 (Oct 26)
- Know When to Escalate (critic-guided cloud-local embodied agents) — 2610.30587 (Oct 26)
- SAKURA — 2610.29733 (Oct 26) — cloud streams DiT KV to phone under bandwidth budget
- FlashVLA: Streaming Action Decoding — OR:05nE8s5e7I (Oct 26) — CoRL'26; 30 Hz on consumer GPU
- ★ PACT-VLA — 2610.28019 (Oct 22); earlier OR:UF86Kl5V5s (Oct 12) — async chunks as speculative drafts verified pre-commit
- ★ LIBERO-Dynamic — 2610.24579 (Oct 22) — sim advances by calibrated inference latency
- OrbitWeaver — 2610.29183 (Oct 22) — resumable VLM inference across power interruptions on LEO satellites
- Which Depth Estimator for Jetson AGX Orin? — 2610.27199 (Oct 22) — 9 depth families on Orin
- DualVLN on Jetson Thor — OR:Ei1Wgdo2I0 (Oct 19) — latency vs observation freshness vs nav quality
- When Delay Meets Distribution Shift: Evaluating Async VLA Policies — OR:5ji7QDSgJK (Oct 19) — π0.5 +200 ms delay protocol
- FALCON — 2610.22143 (Oct 19) — FPGA latency-certifiable occupancy networks; Orin tail comparison
- ★ Where Edge VLA Latency Actually Goes (450M VLA) — OR:akbJwJE2wo (Oct 15) — scaling laws, staleness admissibility
- Latency-Tolerant Cloud-Edge VLA Models — OR:vh50wiftCa (Oct 15)
- RESYNC — OR:OmYvPEkR7Y (Oct 15) — fast path corrects stale latent of async large model
- FirmVLA — OR:lW9ZhfLCOK (Oct 15) — (m,k) firm-deadline serving for VLA fleets on shared GPU
- GPU-resident Execution for Timing-predictable Sensor Processing — 2610.13809 (Oct 15) — NVIDIA Holoscan; RTSS'26
- SAVE-WAM — OR:jvM6vXIZmm (Oct 15) — speculative action verification for async world-action models
- Chronos Policy — 2610.13929 (Oct 12 suppl.) — timestamp-conditioned policy tolerant to 200 ms delay
- PLaW-VLA — 2610.12285 (Oct 12 suppl.) — latent world model at ~1/19 the latency of generative WAMs
- VLA-ULAP — OR:zFXMdbr5BX (Oct 12) — Orin Nano local predictor replaces 45–77% of cloud GR00T calls
- PICES — OR:y5tu2f3qLD (Oct 12) — training-free chunk/horizon choice, 2.3× on Orin/Thor
- Urgent Actions Go First — OR:d58coGzl6c (Oct 12) — urgency-aware denoising for real-time VLA

### A2. Latency/SLO-bound serving & split inference (non-robot)
- ★ Hybrid Inference / Nimbus: SLO-aware remote offloading from local GPUs — 2612.26123 (Dec 17)
- ★ Unison: SLO-Driven Bandwidth Scheduling for Elastic LLM Serving — 2612.16457 (Dec 14) — not the BFT Unison
- EdgeVisor — 2612.08632 (Dec 10) — split LLM inference on flaky mobile cluster; shadow KV
- Lightning Context Parallel — 2612.04363 (Dec 7) — CP comms inside FA4 kernel; streaming video
- ★ PipeAxes — 2611.34615 (Nov 30) — latency-slack PP serving over heterogeneous links
- Spade — 2611.32881 (Nov 30) — PD placement on heterogeneous edge fleets
- Stint — 2611.20106 (Nov 19) — KV thrashing under preemption; p99 TPOT −50%
- LEDGE — 2611.24085 (Nov 19) — simulator for distributed serving on Jetson/RPi with link contention
- ★ VelServe — 2611.18392 (Nov 16) — prefill budget from measured tail latency under PD
- One Megakernel is Not Enough — 2610.35336 (Oct 29) — where to cut fusion for streaming inference tail latency
- ★ InferSlice — 2610.32638 (Oct 26) — SLO serving over telco WAN; TP/PD break beyond one hop
- StreamAhead — 2610.25551 (Oct 22) — adaptive precompute for streaming video QA
- GraphTok — 2610.13325 (Oct 12 suppl.) — GPU-side tokenization for agentic serving
- ByteExpress (RDMA for large-scale inference) — 2610.12815 (Oct 12 suppl.)

### A3. Also noted — latency / VLA / world models / edge / space
- FedVLA (INFOCOM'27) 2612.16070 · PyRUA-Coder 1.0 2612.17172 · EfficientStream 2612.17232 (Dec 14)
- RH-H3 Infinite 2612.24571 · FlowMatch-Parallel 2612.25258 · Orbital AI over Space Computing 2612.25218 (Dec 17)
- LiteVA 2612.07734 · GPS-VLA 2612.14078 (Dec 10)
- SmolVLA on AMD XDNA 2 2612.04387 · Robot pipeline architectures survey 2612.04953 · WBench-Long 2612.05396 (Dec 7)
- CodecMem 2612.04174 · 6G split computing for drones 2611.40723 (Dec 3)
- Late but Valuable 2611.11910 · Hibana 2611.10469 · Control-aware command gen for async ACT/OpenVLA-OFT 2611.11089 · GEdgeBot 2611.11698 · MetaWAM 2611.14365 · Elastic-WAM 2611.14257 · Euler steps for π0.5 2611.13311 · Dithered low-bit world models 2611.11780 · One-step world model 2611.11887 · World-model planning accelerator 2611.10316 · EmbodiedIntentBench 2611.10498 · Multi-node transformer on Orin/RPi 2611.11291 · BEHAVIOR'26 2nd place 2611.13818 (Nov 12)
- Time-indexed skill success under latency (UR5e) 2611.07964 · UniExit 2611.09159 · SCALE 2611.08390 · T3R 2611.08413 · CucumberVision 2611.09490 · Energy-aware detection on Orin Nano 2611.07663 · cuRoboV2-Fast 2611.06913 · VFlash 2611.08449 · ODEAction 2611.09672 · PlayGen2 2611.07867 · MobiInfer 2611.08496 · CPU microarch sensitivity of agent latency 2611.08697 · Confidence-gated device/cloud cascade 2611.05394 · SEU-hardened spintronic FPGA 2611.08738 (Nov 9)
- Reflex (action-chunk reuse; different from Dec 7 Reflex) 2611.00524 · Asynchronous Robot Policies 2611.05155 · Leap-VLA 2611.01011 · W2A 2611.02600 · Imagination-free WAM 2611.04527 · HiLo-WAM 2611.05023 · Wave Forcing 2611.00859 · Runway Characters 2611.05642 · NanoKV 2611.06377 · GPU HJ reachability on Thor 2611.04096 · Clockwork (LEO data centers) 2611.00909 · STLT satellite–ground split 2611.01233 · Hardwired FPGA inference at the sensor 2611.06436 · BitLLM 2611.00547 · UMLoad 2611.04253 (Nov 5)
- OpenFlyV2 2610.39287 · Any Forcing 2610.42031 · L3G-World 2610.40614 · LaWAM 2606.15768 · SACQ 2610.41408 · Quantize by Doing 2610.38661 · HERON 2610.38233 · Smooth action chunking vs RTC 2610.39451 · HIPC 2610.41334 · SatOps-Decision 2610.38697 · RetryRoute 2610.41460 · π0.5 inference settings on BEHAVIOR-1K 2610.37917 (Nov 2)
- Queuing for Inference (MLPT) 2610.33923 · Thermal-Headroom Routing 2610.35231 · Shared Context, Separate Engines (RK3588) 2610.35309 · TAPESTRY 2610.36823 · OSWAM 2610.35850 · TOPS 2610.36694 · ASPEN 2610.36285 · TurboWAM 2610.33941 · AGQ 2610.33074 · Mix Forcing 2610.33589 · Leta 2610.34092 · Predictable latents for video WMs 2610.34663 · Triage attention tiles for video DiTs 2610.35706 · CrowdCC 2610.36340 · InferScale 2610.34006 (Oct 29)
- FocusVLA 2610.31423 · Progress Probes P² 2610.31613 · Direct Forcing 2610.30861 · UniWorld 2610.32381 · TileShare 2610.32233 · ViT-H humanoid teleop 2610.32966 · VLA on a legged manipulator 2610.32271 · AstroBench 2610.31064 · SpaceWPT 2610.30923 · LEO live migration 2610.32720 · Frame-skip compensation 2610.31228 (Oct 26)
- AeroDASH 2610.25407 · VLA-Rolling 2610.25043 · Industrial ReMEmbR 2610.28624 · Matrix-Game 4.0 2610.27999 · TriTD 2610.26165 · DirectWAM 2610.28122 · SPAR 2610.26487 · AutoPruner 2610.23880 · T-WLA 2610.28814 · LENS 2610.25068 · QSelect 2610.29302 · On-board EO AI on Versal 2610.26340 · Hard/soft RT DNN scheduling 2610.29503 · DS-Net 2610.23949 · Heartbeat Thinking 2610.26233 · YUTELA 2610.26468 · EC2-Bench 2610.17816 (Oct 22)
- MambaAct 2610.22951 · Speculative Forcing 2610.22347 · Velox 2610.22311 · Speculative sampling for interactive video 2610.20556 · Fast-VLA 2610.21389 · When to ask for help 2610.21160 · FastVLA 2610.22146 · VLM energy Pi5+Hailo vs Orin Nano 2610.20136 · Segmentation decoders on Orin Nano 2610.22377 · TRACE (VQ split edge) 2610.22435 · PriorityFEC 2610.21390 · EdgeFlow 2610.22172 · LLM inference in Dataflow streaming 2610.22731 · DAM-VLA OR:8U9drou6yq · Refinement vs refresh OR:D6cwRiFvHY · Staircase Policy OR:zrg4OHauXt · TurboVLA OR:u7wNpVJxrX · ActionCache OR:mwmpOWQ6eV · ElasticInfer OR:JqMwrLoK5i · PHASEGATE OR:WMWuZwnJQi · On-device speech agent on XR OR:1fDeM1Z6Ua · Satellite VLM on Orin OR:cG3DEWgcLs · GoodServe OR:y78yKcPacF · SAGE (split VLM on glasses) OR:ECMhMhrx4X (Oct 19)
- TrackRT OR:sLqFhBNQAI · PhyAI OR:KeOQ4l14XN · When to launch inference for action chunking OR:hw20pP3FXS · FreeBar 2610.14997 · TacitVLA 2610.17540 · ARP OR:nmCXOYd50J · LPA-Cache OR:mnLJ2CG0ub · CF-Prune 2610.19957 · LeWAM 2610.12818 · TurboServe OR:Re9Lamu9w3 · Space AI infrastructure 2610.16395 (Oct 15)
- CARE 2610.08917 · F2S-VLA OR:NTCUG0BWka · RTA (stale-chunk correction) OR:3Hw3MjMyHM · Bandit DVFS under latency SLOs OR:bpCTQ4wi9N · DynaTE 2610.11284 (Oct 12)

---

## B. GPU SYSTEMS

### B1. GPU sharing, isolation & interference (Fence-related)
- ★ LegoMPS — 2612.19616 (Dec 17) — "closest competitor to Fence so far"; CUDA-fault isolation + elastic SMs via SASS sealing / nvidia-uvm
- PACE: PCIe Arbitration for Co-located GPU Execution — 2612.23957 (Dec 17) — MPS/MIG don't control PCIe
- ★ Edro — 2612.16178 (Dec 14) — µs-scale memory-bandwidth control via injected gates; cooperative kernels
- dLLMSlice — 2612.13541 (Dec 10) — Green Contexts SM partitions for diffusion-LLM serving
- PD-Flow — 2612.10676 (Dec 10) — kernel co-execution with intra-SM / L2 interference modeling
- SiblingAttention — 2612.05716 (Dec 7) — prefill+decode attention in one SM (tensor vs CUDA cores)
- ModelLess — 2611.32634 (Nov 30) — per-tier eviction on shared GPUs
- GC-MoE K3 — 2611.30542 (Nov 26) — two Green Contexts as comm/compute roles (GB200)
- ★ Berth — 2611.25091 (Nov 23) — SLO-preserving sharing from user space via built-in time-slicer
- Isonomy — 2611.27596 (Nov 23) — prefix-cache timing side channels
- CAFEML — 2611.26840 (Nov 23) — concurrent-kernel interference on MI300X
- ★ GPCPlace — 2611.24458 (Nov 19) — GPC crossbar-port contention under Green Contexts
- SASS control-code field — 2611.24437 (Nov 19) — undocumented warp-priority bits; SASS rewriter
- BubbleTea — 2611.24496 (Nov 19) — fine-tuning in EP bubbles vs MPS co-location
- SubGPU Pipelining — 2611.14904 (Nov 16) — decode segments on disjoint SM pools (B200)
- Starscream — 2611.15951 (Nov 16) — MI300X/MI355X logical partitioning (AMD)
- PACER (power excursions) — 2611.17206 (Nov 16) — intra-GPU performance variability; not the HBF PACER
- Firepool — 2611.10832 (Nov 12) — LinkedIn warm GPU pools with tenant isolation
- ★ The GPU Needs an Operating System — 2611.08720 (Nov 9) — position paper; priority sharing
- SuperGuard: Where Did the GPU Time Go? (HPCA'27, Minjia Zhang group) — no public PDF yet (Nov 9)
- GHOST Driver — 2611.03649 (Nov 5) — eBPF per-tenant GPU driver latency attribution (SR-IOV/MIG)
- GC-MoE (EP dispatch via Green Contexts) — 2611.04222 (Nov 5)
- PhOSv1 — 2610.39999 (Nov 2) — GPU-context dedup for model sleeping
- Plenty of Room in the Middle — 2610.36329 (Oct 29) — cluster utilization numbers for motivation
- ★ gKSM — 2610.25219 (Oct 22) — GPU memory dedup with copy-on-write via page-fault hook + CUDA VMM
- PAGE404 — 2610.20962 (Oct 19) — MIG isolation broken via page migration (GH200)
- PairSight — 2610.23086 (Oct 19) — operator-level interference under SM partitioning
- ScaleRAN — 2610.23072 (Oct 19) — green-context partitions at RAN slot granularity
- JointServe — 2610.19822 (Oct 15) — multi-model agents on memory-constrained GPUs
- Characterizing CPU-GPU Memory Sharing over Unified Memory Architecture — 2610.13125 (Oct 12 + suppl.)

### B2. Speculative decoding (distributed, multi-tenant, edge)
- ★ SpecSched — 2612.19820 (Dec 17) — speculation budget across concurrent calls on one edge GPU
- BASIL — 2612.19859 (Dec 17) — block drafting on edge FPGA to hide memory latency
- Tokens in Orbit (SAGE-SD) — 2612.02465 (Dec 17) — space-air-ground speculative decoding vision
- LightSpec — 2612.17465 (Dec 14) — feedback-loop draft/verify sizing in batches
- ★ ELIAS — 2612.13901 (Dec 10) — INFOCOM'27 edge-draft/cloud-verify with draft placement
- Unison (BFT inference, cross-node draft/verify) — 2612.08359 (Dec 10)
- ★ DStreamer — 2612.04814 (Dec 7); earlier OR:FSBDGqCv9R (Oct 19) — Apple diffusion drafter reads target KV
- LOON — 2612.05572 (Dec 7) — self-speculation for looped LMs on mobile NPUs
- ★ Cadence — 2612.04294 (Dec 3); earlier OR:e9RG7RBDSX ★ (Oct 19) — speculation as an externality in batches
- Glimpse — 2611.39994 (Dec 3) — HPCA'27; edge NPU verification KV loading
- SplitVerify — 2611.39543 (Dec 3) — CPU/GPU split verification attention
- AdaTree — 2611.38572 (Dec 3) — NeurIPS'26 load-aware tree shape
- Tree spec on static-graph NPU — 2611.35587 (Nov 30)
- AsymSpec — 2611.34010 (Nov 30)
- ★ CGSpec — 2611.30455 (Nov 26) — multi-client edge-draft / shared cloud verifier
- Pando — 2611.32269 (Nov 26) — parallel drafters for memory-bound edge decoding
- CCAMoE — 2611.28550 (Nov 26) — speculation hides expert-offload latency
- DFly2 — 2611.34776 (Nov 26)
- VSpark — 2611.22666 (Nov 23) — spec decoding for AR VLAs
- NarrowSpec — 2611.23835 (Nov 23) — NVIDIA narrow drafters
- ★ SpecRelay — 2611.18963 (Nov 19); earlier OR:QSXyR3A1OU ★ (Oct 12) — edge-cloud spec decoding with async verification
- ★ Callo — 2611.18459 (Nov 16) — speculative decoding + PD disaggregation
- ★ ForeSpark — 2611.13442 (Nov 12) — joint draft/verify budgets in batched vLLM
- D3Tree — 2611.11371 (Nov 12)
- BridgeKV — 2611.11761 (Nov 12) — large-model prefill, small-model decode via KV translation
- Channel- and Entropy-Adaptive SD for Edge-Cloud Inference — OR:BOQZCfbuAj (Nov 12) — abstract not read
- FlashOffloading — 2611.07542 (Nov 9) — MTP + PD + host KV on Ascend under TPOT SLO
- FastAFD — 2611.07149 (Nov 9) — attention-FFN disaggregation incl. speculation
- HyFlash — 2611.07263 (Nov 9) — bounded draft-side KV for on-device drafters
- ★ CoordSpec (CoNEXT'26 Student Workshop) — https://doi.org/10.1145/3843179.3858057 (Nov 5; also Dec 7)
- D3D — 2611.06425 (Nov 5) — async decoupled diffusion drafting
- SpecPilot — 2611.02501 (Nov 5) — batched verification halves the speedup
- ★ Only Accepted Tokens Count — 2610.40287 (Nov 2) — SD energy vs batch size in SGLang
- TraceSpec — 2610.41177 (Nov 2) — drafters for agent turns
- Why SD Works Better Than Predicted on Sparse MoE — 2610.38981 (Nov 2)
- ★ DISCO — 2610.35957 (Oct 29) — device-draft/server-verify with draft replica on server
- T2D — 2610.34103 (Oct 29) — prune target into device-sized draft
- SD for MoE: Expert Bytes, Kernel Bandwidth, Best Draft Length — 2610.34440 (Oct 29)
- ★ RIFT — 2610.31098 (Oct 26) — draft-model KV compression
- Evaluating LLM Inference Optimizations on Apple Silicon — 2610.31479 (Oct 26) — SD lowered throughput on unified memory
- DScout — 2610.23935 (Oct 22) — concurrency-conditioned diffusion drafting config
- PolyGraph — 2610.23861 (Oct 22) — CUDA graphs for adaptive speculation
- ★ HyCo — 2610.21436 (Oct 19) — mobile-cloud hybrid drafting (Samsung)
- VerifyLocal — OR:CcRZDmX7eK (Oct 19) — expert-residency-conditioned drafts
- SpecAgent — 2610.21463 (Oct 19) — trajectory-level edge/cloud agent speculation
- ★ Speculative Decoding on Tenstorrent Galaxy — OR:kpkfBGtDDY (Oct 15) — TP/EP/PP speculation, 87–93% of ideal
- SAS: Scaling Speculative Drafting for 1T LLM Serving — ICLR'27 #19549, no direct link (Oct 15) — cross-node drafting
- StrataSpec — OR:dvlzRyzEqP (Oct 15) — multi-tenant speculation under SLOs
- Exit-Guided Speculative Decoding (Where Draft Trees Lose Target Mass) — 2610.11750 (Oct 12 suppl.)
- ★ NebulaSD: Many-for-Many SD — OR:8SZkaiC1UC / 2609.29364 (Oct 12) — spec + disaggregated pools
- SDPS (queue-aware bandit scheduling, cloud-edge) — OR:nZ8sDQf0dN (Oct 12)
- Speculative Pipeline Decoding — OR:PWQduIpR01 (Oct 12)
- D-cut — OR:CacgTMv4l5 (Oct 12) — batched verification depth pruning
- Janus (local agent inference, spec under KV offload) — OR:YRpiRnJeC8 (Oct 12)

### B3. KV cache
- CoKV — 2612.23532 (Dec 17) — one owner per KV page across DP ranks
- BraidKV — 2612.16196 (Dec 14) — agentic KV tiering by load urgency
- StateTier ("Run Exact, Rest Compressed") — 2612.07603 (Dec 10) — hybrid-model recurrent state precision
- MFlashKV — 2612.09588 (Dec 10) — lookahead KV selection + SSD prefetch (MiniMax)
- SALT — 2612.11196 (Dec 10) — session-level admission vs metastable collapse
- UnifiedSparse (v1 "UnifiedKV") — 2612.15197 (Dec 10/17)
- XPool — 2612.05921 (Dec 7) — HBM as capacity tier for PD sparse attention
- Dovetail — 2612.04377 (Dec 7) — FP4 KV, FP8 attention on H100
- KVSeal — 2611.40469 (Dec 3) — lossless page-local KV compression
- KV memory for multi-user CPU servers — 2612.02487 (Dec 3)
- IndexServe — 2611.41127 (Dec 3) — sparse-attention indexer as a shared service
- Norn — 2611.32295 (Nov 26)
- IndexerStage — 2611.28625 (Nov 26)
- TripleKV — 2611.25112 (Nov 23)
- Aggron — 2611.26435 (Nov 23)
- Contexture — 2611.26980 (Nov 23)
- Gemma 4 K=V cache — 2611.23035 (Nov 19)
- Recompute or Restore? — 2611.15126 (Nov 16)
- Evolving Infra: Agent-Adaptive LLM Serving at Scale — 2611.12304 (Nov 12)
- Bursts That Outlast Themselves — 2611.13412 (Nov 12) — prefix-cache collapse
- PACE: Keeping the Right Tokens Is Not Enough for Long-Horizon Agents — 2611.10240 (Nov 12)
- ReKV — 2611.08770 (Nov 9)
- MORTIS — 2611.08638 (Nov 9) — compiler-guided KV for agent programs
- Inside the Trap: A Renewal Law for Prefix-Cache Collapse — 2611.08902 (Nov 9)
- Penelope (Rethinking KV Eviction for Agentic Serving) — 2611.00391 (Nov 5)
- Basin (When Cache Pressure Becomes a Trap) — 2611.02543 (Nov 5)
- Beyond Compression Ratio (KV compression for PD) — 2611.04382 (Nov 5)
- HiState — 2610.41508 (Nov 2)
- DolphinRouting — 2610.40292 (Nov 2)
- FlatCake — 2610.38355 (Nov 2)
- Folding Attention Biases into Keys — 2610.36520 (Oct 29)
- DCKV — 2610.36950 (Oct 29)
- SARIA — 2610.31169 (Oct 26)
- KVStream — 2610.31827 (Oct 26)
- Gandalf (flash lifetime for KV offload) — 2610.30791 (Oct 26)
- KVLearn — 2610.28637 (Oct 22)
- Cache Engineering for Agents — 2610.28577 (Oct 22)
- HAWK (GPU-NPU PD KV transfer) — 2610.29873 (Oct 22)
- ★ When the KV Cache Is Slower Than the GPU — 2610.21500 (Oct 19) — remote KV tier blows up p99 TTFT
- Understanding KV Residency in Production-Scale Agentic Workloads (M365) — 2610.22863 (Oct 19)
- Range — 2610.21241 (Oct 19)
- Progressive KV Cache Migration — OR:voFUHVlESb (Oct 15)
- EfficientAgent (KV offloading for concurrent agents) — OR:JownBpNOLT (Oct 15)
- Attic-KV — 2610.12133 (Oct 12 suppl.)
- CORAL-KV (AR video / world-model KV) — 2610.12514 (Oct 12 suppl.)
- CargpKV (Rethinking KV Offloading) — OR:aAHpUuExVo (Oct 12)
- ReadKV — 2610.11245 (Oct 12)

### B4. Serving engines & other systems
- TimelyRT — 2612.14413 (Dec 14) — compiling serving engines with explicit time
- SamePath — 2612.11575 (Dec 10) — bit-identical inference across GPU vendors
- GPU-initiated CPU expert offload on Intel GPUs — 2612.10247 (Dec 10)
- RSInfer — 2612.05815 (Dec 7) — hot-reload engine; contains bad kernels (Fence-relevant)
- RankCast — 2611.33542 (Nov 30)
- When Does Decomposition Help? (5 SGLang organizations) — 2611.29104 (Nov 26)
- Duru — 2611.23558 (Nov 19) — agent-level fairness
- Polymorph — 2611.23644 (Nov 19) — AI-written eBPF kernel policies (with Kaffes and Cidon)
- TKNP (Decode Token Parallelism) — 2611.13293 (Nov 12)
- Should You Split Decode? — 2611.08299 (Nov 9)
- Controlled evaluation of config & cache architecture in serving engines — 2611.05991 (Nov 5)
- ConfluxServe — 2610.37810 (Nov 2)
- DualPace — 2610.33501 (Oct 29)
- UlaCache — 2610.29820 (Oct 22)
- BLIS (Simulate Before You Scale) — 2610.14255 (Oct 15) — SIGMETRICS'27
- SUN (shared decode GPUs, multi-LLM PD) — OR:DX9dhk8rzq (Oct 12)
- Presage (PD scheduler with length prediction) — OR:8UtITubGZH (Oct 12); also listed as 2611.36851 (Dec 3)

### B5. Also noted — GPU systems
**GPU sharing / measurement / memory**
- Dissecting NVIDIA Blackwell: Tensor Memory 2612.19167 · Dédale (per-SM-group DVFS) 2612.19598 (Dec 17)
- ForeSight 2611.13762 · Detent 2611.10611 · Deterministic split-K LoRA 2611.10334 · StepSplit 2611.13802 (Nov 12)
- CUDA locality domains on B300 2611.07535 · MIG placement for AI-RAN 2611.08739 · MI300A FP8/sparsity under sharing 2611.07198 · KVGuard 2611.06138 · Isolation and risk in GenAI serving fleets 2611.08999 (Nov 9)
- Rose (MPS SM quotas) 2611.02705 · Understanding GPU megakernels 2611.00495 · Token-as-a-Utility 2611.01371 · LayerLoom 2611.00652 · Apto 2611.01859 (Nov 5)
- Energy of quantized agents on shared A100s 2610.41672 · B200 vs B300 benchmarking 2610.41919 · LLM-PowerTrace 2610.38315 (Nov 2)
- TMA characterization on Hopper 2610.34907 · OS support for accelerators 2610.33380 · Callosal (CXL) 2610.36347 (Oct 29)
- Beyond Hotness (tiered memory) 2610.32711 (Oct 26)
- DuoPD 2610.26131 · HEL 2610.24830 · ATEST 2610.25519 · CXLResume 2610.27636 (Oct 22)
- Ember (UVM) 2610.13408 · Grace–Blackwell unified memory microbenchmarks 2610.20354 · Unified KV/expert memory for MoE OR:qAzSm8ARYL (Oct 15)
- VortexSynth 2610.12661 (Oct 12 suppl.)

**Speculative decoding**
- Zero Entropy SD 2612.25280 · Ocyroe 2612.26162 · DSpruce 2612.25909 · SpeCo 2612.23918 · CoPI 2612.23679 (Dec 17)
- LoopMax 2612.11533 (Dec 10) · Native draft architectures for coding 2612.05048 (Dec 7) · SpecGUI 2611.36290 (Dec 3)
- Draft calibration 2611.33111 · Hidden-state mixing for drafters 2611.34092 (Nov 26)
- VisHead-Spec 2611.21839 · Quantized draft KV 2611.20565 (Nov 19)
- Multi-Future Drafting 2611.13017 · Phrase-level drafting 2611.12464 · REAL loss 2611.14399 (Nov 12)
- ChainFlow 2611.08669 · Speculative Listening 2611.06982 · SpecCompact 2611.06876 · SpecCTMC 2611.08362 (Nov 9)
- Load-adaptive SD for VLMs 2611.01617 · HybridSpec 2611.04055 · Weights That Stay 2611.00506 · SpecOPD 2611.02846 · Hybrid Spark 2611.05611 · Parallel Reconsideration 2611.05724 · RECAP 2611.05894 · FactorSpec 2611.02297 · TVP 2611.00588 · Processor-contract bugs in spec engines 2611.04042 (Nov 5)
- Nemotron 3.5 MTP 2610.38095 · CopyLoop 2610.38822 · MDraft 2610.37778 · Soft-MTP 2610.38331 (Nov 2)
- One Call Ahead 2610.33379 · RIPE caching 2610.34436 · GUIFlow 2610.34959 · LOCUS 2610.35053 · MIS for guided speculative inference 2610.33368 (Oct 29)
- SPECMEM 2610.31840 · Speculative Diffusion: two trade-offs 2610.31819 (Oct 26)
- BitMTP 2610.28500 · Adaptive MTP horizon 2610.28619 · When does better acceptance pay? 2610.24993 · Target probability reuse 2610.29210 · RCSD 2610.29527 · ProVe 2610.27815 · DStill 2610.27379 · CPU spec runtime (SubTernary) 2610.28671 (Oct 22)
- WA-SpecDec (VLA) OR:3mB16cLZTo · Spec² (VLA) OR:M4lxTHfZHj · CurveK OR:DbrIPMhiWP · CATS OR:KolakFzUpK · Conjugate Compilation OR:IuKihTs9rn · CUDA-graph tree allocation OR:Qfw1AYkLLt · DLite 2610.23787 · JetSpec++ 2610.19792 · Short-context drafters for long context 2610.20865 · Acceptance is not speed 2610.23818 · BS-Spec 2610.22877 (Oct 19)
- SpecSys OR:QBdP6DyGVr · VERGE OR:VlaOSoLEV1 · CPU spec runtime OR:6sCxk9eUlw · Windowed-MTP OR:xbMfrKXaOq · ReplaySSM 2610.13778 · TreeSpark 2610.20175 · FOLD 2610.20392 (Oct 15)
- Speedbumps (rejection attacks on SD) 2610.10929 · Expected-decoding-rounds training 2610.10411 · EAGLE-ASR 2610.13506 (Oct 12 suppl.)
- PipeSD (cloud-edge pipeline SD) OR:1ebAvNphi7 · StarSD OR:5gIVPLuW7C (2601.21622) (Oct 12)

**KV cache**
- Simulating KV-cache management 2612.22271 (Dec 17)
- Coordinated KV residency & adaptive prefix eviction 2612.16206 · KVCC 2612.16243 · AuthorityKV 2612.14376 (Dec 14)
- Sieve 2612.11674 · What a KV-cache trace must preserve for replay 2612.07778 (Dec 10)
- Layer-first prefix KV loading on CloudMatrix 2612.05370 (Dec 7)
- PrefixChain 2611.40264 · EviCastKV 2611.36649 (Dec 3)
- The Storage View of KV Cache 2611.10178 · Translating KV caches between hybrid models 2611.12062 · KV reuse across model updates 2611.14051 · Host KV offload in llama.cpp 2611.10141 · Coverage-verified sparse attention 2611.10634 · SlackTier 2611.13413 · SinkState 2611.14246 · EASE-KV 2611.11299 · Think or Remember 2611.10982 · CoMixKV & CALFA-KV (no IDs; papers.cool cs.LG 2026-11-10) (Nov 12)
- Nebula 2611.09474 · DARIC 2611.09109 · Non-prefix KV reuse failure study 2611.06397 · BitDecoding-FP4 2611.09825 · Transformer-FSQ 2611.09598 · LowRAM 2611.07025 · Learned eviction gate 2611.07605 · TwinHash 2611.09254 · Intent-aware prefix caching 2611.09715 · RidgeFill 2611.09709 · Cross-model state handoff in hybrid LLMs 2611.08133 · StrataFlux 2611.08363 · RecSA 2611.07232 (Nov 9)
- Fairway 2611.02082 · CacheWeave 2611.01735 · LeanSparse 2611.04671 · AnchorKV 2611.00117 · LoopKV 2611.04137 · LoopVQ 2611.05304 · FlagRot 2611.03992 · Jet-QSparse 2611.01022 (Nov 5)
- Agentic soft tokens 2610.41291 · FAD-KV 2610.37921 · KV quantization error in looped LMs 2610.41825 · Flide 2610.42148 (Nov 2)
- BellowsKV 2610.35023 · RAQ-MLA 2610.33625 · ZipFusion 2610.33719 · Double KV on Apple Silicon 2610.33076 · INTRA sparse attention 2610.34056 · MCF long-context co-design 2610.34731 (Oct 29)
- uGDS 2610.30868 · BeNice! 2610.31633 · OpenAttention 2610.30951 · Stratified Sparse Attention 2610.28441 · MoEZip 2610.30206 · Rate-controlled KV re-selection 2610.31433 (Oct 26)
- KVCompass 2610.24179 · TideKV (128K prefill on Jetson) 2610.24499 · VisMemo 2610.25136 · RISK-KV 2610.29544 · PeekKV 2610.23939 · KV-Surgeon 2610.25933 · KPage 2610.28096 (Oct 22)
- LMCache SSD offload predictability 2610.21249 · AbridgeKV 2610.20641 · RoLaQ 2610.20686 · PN-Mix 2610.19605 · PrefillShare OR:TLTZxmmu0G · AttuneKV OR:PfxIWVHXl0 (Oct 19)
- HarmonyTransfer OR:K8qmVP2B8Q · AlignPred 2610.17970 · Vesta 2610.14686 · FastEPD OR:3brJ7sJOzD · Optical KV network for PD 2610.18444 · Prorsa 2610.16592 · Hit Rate Is Not Value OR:fNZgt0DOZq · Duet OR:L3MfygNX2E · PagePrune OR:ESg5Fwf7kZ · Hybrid-model memory pools in vLLM 2610.15755 · CacheSmith 2610.18925 (Oct 15)
- SVD KV-compression adaptation 2610.10552 · ResidualQuant 2610.10381 (Oct 12 suppl.)
- UMAO OR:qXSQKMA9CQ · DeSKV OR:OKtrN1LHwH · CoMixKV OR:x9qK9ehqNi · SparseEngine 2609.39068 · SparseDecoding 2610.12327 (Oct 12)

**Serving**
- Estimating LLM serving latency beyond training data 2612.25078 · PD Next 2612.26609 · EvoDP 2612.26085 · Which vLLM? 2612.25800 · LoopServe 2612.20507 (Dec 17)
- GC-ECO 2612.16465 · SwiftReboot 2612.16000 · HeteroLLM 2612.15731 · Heterogeneous E/PD in Dynamo 2612.15515 · ServiceDebt 2612.15521 · Refit 2612.15982 · A Fast Kernel Is Not a Ship 2612.15505 · MixLoop 2612.15467 (Dec 14)
- DepthPivot 2612.07221 · Prism 2612.14893 · Sillage 2612.10463 · FACT 2612.09790 · RegLUT 2612.08817 · WattGPU+ 2612.11374 · BitAcc 2612.09494 (Dec 10)
- TensorLean 2612.05654 · Is HBF cost-effective? 2612.03685 · PACER (MoE on HBF) 2612.02987 · xInfer 2612.05145 · Adaptive optimizer for generative inference 2612.05420 (Dec 7)
- SHADOWPREFILL 2611.13176 · OverlapAdvisor 2611.11857 · NVLinkOneSided 2611.13188 · NCCL-EP dispatch offload 2611.12362 · Ostinato 2611.11533 · HBF as weight tier 2611.11036 (Nov 12)
- HELIX 2611.06513 · MeshRT 2611.08508 · SEED 2611.06084 · ISER-MoE 2611.09008 · MINE 2611.09424 · ServerBench 2611.06841 · Memory Fit 2611.07506 (Nov 9)
- LADS 2611.00881 · RTP-LLM 2611.00967 · EpiLoRA 2611.03899 · LiquidCP 2611.04401 · flash-comm 2611.06634 · vExpert 2611.06057 (Nov 5)
- ARK 2610.41160 · Rimuru 2610.40305 · PDScope 2610.39216 · Raincheck 2610.39562 · DWISE 2610.39852 · CACPU 2610.38809 · LEAP 2610.41359 · Limits of prefill-based length prediction 2610.40541 · GearUp 2610.38196 (Nov 2)
- Morph 2610.37432 · LinkedIn prefill-only scoring 2610.36383 · TAO 2610.37230 · INC-MoE 2610.36339 · COPE 2610.33404 · DeepInfer-Mac 2610.36564 · GateRQ 2610.35985 (Oct 29)
- 2:4 sparsity vs quantization in vLLM 2610.28947 (Oct 26)
- TokenGate 2610.26754 · MLIPS 2610.27438 (Oct 22)
- HBFSim 2610.23503 · Heterogeneous pipeline makespan bounds 2610.21815 (Oct 19)
- Delta Tokenizer 2610.19801 · SLOPE OR:Fup8NAqPx1 · HexAGenT OR:SxUE2HOIa0 · Quota-based aging 2610.17795 · TP vs PP TTFT/ITL (Dell) 2610.19405 (Oct 15)
- RAMP 2610.13041 (Oct 12 suppl.)

---

## C. Venue program titles (no paper links in digests)
- RTSS'26: Transformer-based Performance Attribution for GPU Kernel Interference at PTX Level (Boukhetala) ★ · GPU-Aware Response-Time Analysis for Holoscan under CUDA Green Contexts (Schowitz, UBC) ★ · Proactive Routing and Elastic Scheduling for VLA Models (PKU) · Deadline-Aware Token Scheduling for Physical-I/O LLM Agents · RT-MoE · TiMoE (Oct 15, Nov 5)
- MICRO'26: SpecVLA · Deltoris (real-time VLA with speculative inference) · HeteroReason (FPGA-GPU disaggregated speculative reasoning) · EdgeXpert · CrossSpec · Beyond Prefill-Decode Disaggregation · Gossamer (KV) · C2P-Cache (GPU L1 sharing) · GhostAccess (multi-tenant GPU side channel) · ShareMMU (Oct 15, Nov 5)

## D. Unsorted also-noted (digest listed titles only, no section)
- (Dec 3) Mind the Gap: bubbles in PP serving 2611.36722 · AdaptShift (GPU DVFS for serving) 2611.41045 · Fused CPU/GPU MoE experts 2611.40668 · ServeCast 2611.37708 · MiniMesh (Apple Silicon distributed inference) 2612.03838 · muSmith (agent-built serving engines) 2612.02898 · AttnEx 2612.01233 · HBFWeave 2611.39751 · TAMER (HBF for serving) 2611.40457 · CXL for real-time QEC 2612.00193
- (Nov 30) LiveVAE 2611.34912 · RePace 2611.34864 · MERLoc 2611.34932 · Ternix 2611.36480 · RePrism 2611.32545 · RankServe 2611.31869 · CoordRoute 2611.34161 · Libtt 2611.34273 · Ambar 2611.35212 · FlexEngram 2611.37738 · Upright DRAM 2611.35524
- (Nov 26) MixMoMo 2611.33981 · ACAP 2611.31205 · Residual guidance real-time video 2611.32820 · LoopedWAM 2611.25595 · WADJET 2611.33406 · L2C2 2611.33691 · Zarc 2611.29252 · Loop-PP 2611.30581 · CXL coherence flushes 2611.29335
- (Nov 23) Streaming-AAA 2611.26040 · BitPrefill 2611.26657 · CarrierKV 2611.26857 · Cruella 2611.27323 · ROS 2 deterministic execution 2611.26676 · Embedded hypervisor schedulers 2611.27827 · Cannot Wait to Verify 2611.27477 · FOREST 2611.27701 · CTRL 2611.27119 · Held While Waiting 2611.26480 · TideCache 2611.26619 · Twindex 2611.25078 · AscMLA 2611.26106 · GDN live migration 2611.26153 · Weave 2611.27765 · IsoMoE 2611.27604
- (Nov 19) DNeo 2611.21925 · VLA edge latent reasoning 2611.19131 · Code World Model 2.0 2611.22925 · Nemotron serving 2611.20095 · EPD energy 2611.21165 · cgroups/SCHED_IDLE 2611.23655 · GNoF 2611.21288 · NVFP4-MLA 2611.18972 · DGX Spark TP vs PP 2611.20289 · KIWI 2611.23848 · TileCache 2611.20246 · eFAIR 2611.24119 · Overseer 2611.23857
- (Nov 16) MMFlash 2611.18482 · Olifant 2611.16714 · Tideway 2611.14848 · VLA survey 2611.18372 · Metal Sandbox 2611.17294 · GPU memory reuse 2611.14741 · MegaOps 2611.16248 · SBA 2611.16189 · Serverless cold starts 2611.16180 · Agent makespan 2611.16661 · MoE expert eviction 2611.15842 · Read Once Answer Many 2611.15130 · SlipStream (HPCA'27) 2611.14776 · Broadcast Don't Replicate 2611.17097
