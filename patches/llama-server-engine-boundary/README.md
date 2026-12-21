# Candidate single-PNG engine timing hook

Status: private native build and real satellite requests passed. Two diagnostic CUDA traces verify completion and boundary coverage. The 100-request pilot records the explicit engine interval. Full timing uncertainty and individual-source observer effects remain unresolved. See [Phase 4 results](../../results/2026-12-19-phase4-validation/README.md).

Apply `decoded-rgb-v1.patch` to the llama.cpp revision in `source.json`.
The source checkout, build directory and executable must be private. Do not
patch or rebuild another experiment's checkout.

The approved input is one RGB PNG. In `process_mtmd_prompt`, the start event
follows eager PNG decoding into `mtmd_bitmap` and precedes `mtmd_tokenize`.
Thus model image processing, vision encoding, server queue residence,
prefill, generation and synchronization remain inside the interval. HTTP,
JSON, base64 decoding and PNG decoding precede it. Earlier chat templating also precedes the hook. Other media paths do not
produce this hook. This patch does not change the input transport.

The end event is entry to `send_final_response`, after output generation.
The complete model output already exists in the slot at this event. SSE
formatting, transport, client validation and publication remain separately
visible through the existing client and application timestamps. Validate the
completion hook against an actual CUDA trace before accepting its accuracy.

The final streaming chat chunk carries `engine_boundary`, version
`decoded-rgb-v1`, on Linux `CLOCK_MONOTONIC`. Submission and start coincide:
model input processing starts on the HTTP worker immediately after decoding.
This start event is not GPU slot admission. Queue residence later in the
pipeline stays inside the total interval. A future adapter can add that event.

Only a server on the same host clock is supported. The client verifies event
order and containment inside its request interval. This check can detect a
gross clock mismatch; it does not calibrate clock accuracy. No hook means no
inference-only measurement. Prompt/decode timing is never substituted.

Build in the private source directory:

```sh
git apply /absolute/path/to/decoded-rgb-v1.patch
cmake -S . -B build-phase4 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF
cmake --build build-phase4 --target llama-server -j 2
```

Record source revision, patch hash, executable hash, actual build options and
shared-host clock check in each validation artifact. A different server
revision is a different workload build; do not combine it with older latency
results as though only instrumentation changed.

Before acceptance, test a real approved tile and valid label, clock containment,
vision-encoder coverage, output completion, and delay recovery before and after
the boundary. Check pixel identity and the unchanged prompt/output settings.
Run overhead comparisons using the same private source/build in all arms.

The hook also reports its process ID and `CLOCK_PROCESS_CPUTIME_ID` delta over the engine interval. This counts scheduled CPU execution across server threads, not GPU time or elapsed waiting. Fixed reference meters preserve these values in pilot sidecars.
