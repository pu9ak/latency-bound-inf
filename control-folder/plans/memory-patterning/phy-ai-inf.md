# Physical AI Inference Runtime — Fail-Fast Research Spec (v1)

## 1. Research Hypothesis & Falsifiability
* **Thesis:** Physical AI workloads (VLAs, WAMs, VAMs) exhibit *repeatable temporal and hardware-level structure*—periodic control horizons, cross-chunk feature/KV reuse, multi-rate phase transitions, and unified-memory/DMA contention—that general-purpose LLM serving runtimes (e.g., vLLM/PagedAttention) and static graph optimizations (quantization, fusion, basic caching) do not exploit.
* **Claim Boundary:** Commercial deployments (e.g., OpenPI policy servers, Helix multi-rate processes, Applied Intuition orchestration) are treated as **context/baselines**, not verified internals. Any claim of a "general-purpose systems abstraction" requires **cross-model and cross-runtime invariance** on edge hardware (Thor).
* **Null / Refutation Condition:** Reject the "new general-purpose abstraction" hypothesis if:
  1. Tail latency and deadline misses are dominated by non-repeating host/serialization/IPC jitter rather than GPU compute/memory structure, **or**
  2. Observed inefficiencies do not recur across at least two distinct model–runtime pairings after controlling for chunking and reset semantics.

---

## 2. Support & Parity Matrix (Artifact 0)
Log this matrix verbatim from actual runs before making cross-system claims; mark unsupported cells `N/A` (never extrapolate).

| Model | FlashRT | OpenPI | LeRobot | Required Controls (Fixed Across Comparands) |
| :--- | :--- | :--- | :--- | :--- |
| **SmolVLA** | *Probe* | *Probe* | *Baseline (Thor)* | Identical LIBERO observation stream, camera views, state vector, task text, action-chunk length, stride/receding-horizon policy, reset boundaries, precision/quantization mode |
| **π₀.₅** | *Probe* | *Probe* | *Probe* | Same as above + log diffusion/flow step count & vision-encoder reuse policy |
| **GR00T N1.7** | *Probe* | *Probe* | *Probe* | Same as above + log denoising schedule & async/sync execution mode |

* **Isolation Rule:** Compare **within-model across runtimes** to isolate serving/transport/scheduling effects; compare **within-runtime across models** to isolate architectural/compute effects.

---

## 3. Telemetry Schema (Per-Tick & Per-Run)
Align all clocks (or record monotonic offsets) before correlating software deadlines with hardware captures.

### A. Control-Loop & Request Timestamps (JSONL, 1 record / tick)
```json
{
  "run_id": "string",
  "model": "smolvla|pi0_5|groot_n1_7",
  "runtime": "lerobot|openpi|flashrt",
  "episode_id": "string",
  "tick_idx": 0,
  "chunk_len": 0,
  "stride": 0,
  "session_reset": false,
  "t_obs_ready_ns": 0,
  "t_serialize_end_ns": 0,
  "t_server_recv_ns": 0,
  "t_compute_start_ns": 0,
  "t_compute_end_ns": 0,
  "t_action_return_ns": 0,
  "deadline_ms": 0.0,
  "deadline_miss": false,
  "nvtx_range_id": "string"
}
```

### B. Hardware & Drift Telemetry (Time-series + Nsight/FrameGlass linkage)
* **FrameGlass + Nsight:** `capture_id`, `nvtx_range_id`, kernel duration/launch gaps, SM occupancy/stall reasons, HBM/unified-memory read/write bytes, copy-engine overlap.
* **Host/SoC State:** GPU/CPU/EMC clocks, rail power/temp (to separate thermal/DVFS drift from allocator fragmentation or episode-phase shifts), allocator RSS/pool fragmentation counters, replay determinism hash across two identical runs.

---

## 4. Go / No-Go Decision Criteria (Kill Switch)
Execute **Phase 0 (SmolVLA/LeRobot replay + timestamp/Nsight alignment check)** first; abort if replay determinism or NVTX alignment fails.

| Gate | Signal Required | Next Action |
| :--- | :--- | :--- |
| **GO (New Abstraction)** | Repeatable stall/memory/bandwidth pattern across **≥ 2 models or ≥ 2 runtimes** accounts for a material share of p99 latency or deadline misses, and **> 50%** of excess latency sits inside compute/memory/scheduling rather than wire serialization. | Scope a systems paper around the concrete primitive (e.g., deadline-aware chunk scheduling, KV/feature lifetime management, or contention-aware runtime). |
| **PIVOT (Narrow Systems)** | Inefficiencies are **runtime/host-bound** (IPC, copies, multi-rate contention, reset/warmup stalls) with weak cross-architecture GPU invariance. | Pivot to a runtime/transport/scheduler engineering contribution (drop "PagedAttention for Physical AI" framing). |
| **NO-GO / STOP** | Findings are strictly single-checkpoint, wrapper-specific, or drowned by unfixable harness variance. | Archive the support matrix + failure log; do not invest in a custom inference runtime. |