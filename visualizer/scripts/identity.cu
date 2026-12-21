// Identity workload (#17 "Identity", #43): can Frameglass tell same-name launches apart?
//
//   identity <tag> [--drop-marker STEP] > manifest.json
//
// Steps, each inside an NVTX range "identity <tag> step <k>" (unless dropped):
//   1 producer: fill X (stream A), record event E
//   2 consumer on stream B after waiting for E: consume(X + 0)        \  same kernel name,
//   3 consumer on stream A:                      consume(Y + 1 MiB)    /  same grid and block
//   4 free X; allocate Z of the same size (the allocator may hand back X's address)
//   5 consumer on stream B: consume(Z + 0)
// Prints a JSON manifest: process id, streams, buffer addresses and every expected launch
// (step, kernel, stream, buffer, offset). The verifier (identity_check.py) matches the trace to it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#define CHECK(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err_)); exit(1); } } while (0)

const size_t BYTES = 8u << 20, OFFSET = 1u << 20, N = (BYTES - OFFSET) / sizeof(float);

__global__ void produce(float *x, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = 1.0f;
}
__global__ void consume(const float *x, size_t n, float *out) {
  float acc = 0.f;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) acc += x[i];
  if (acc == -1.f) *out = acc;
}

int main(int argc, char **argv) {
  std::string tag = argc > 1 ? argv[1] : "p";
  int drop = (argc > 3 && !strcmp(argv[2], "--drop-marker")) ? atoi(argv[3]) : 0;
  auto range = [&](int step) {
    if (step == drop) return false;
    nvtxRangePushA(("identity " + tag + " step " + std::to_string(step)).c_str());
    return true;
  };
  cudaStream_t a, b; CHECK(cudaStreamCreate(&a)); CHECK(cudaStreamCreate(&b));
  cudaEvent_t ev; CHECK(cudaEventCreate(&ev));
  float *x, *y, *z, *out;
  CHECK(cudaMalloc(&x, BYTES)); CHECK(cudaMalloc(&y, BYTES)); CHECK(cudaMalloc(&out, 4));
  CHECK(cudaMemset(y, 0, BYTES));
  dim3 g(64), t(256);
  bool r;
  r = range(1); produce<<<g, t, 0, a>>>(x, BYTES / 4); CHECK(cudaEventRecord(ev, a)); CHECK(cudaStreamSynchronize(a)); if (r) nvtxRangePop();
  r = range(2); CHECK(cudaStreamWaitEvent(b, ev)); consume<<<g, t, 0, b>>>(x, N, out); CHECK(cudaStreamSynchronize(b)); if (r) nvtxRangePop();
  r = range(3); consume<<<g, t, 0, a>>>(y + OFFSET / 4, N, out); CHECK(cudaStreamSynchronize(a)); if (r) nvtxRangePop();
  r = range(4); CHECK(cudaFree(x)); CHECK(cudaMalloc(&z, BYTES)); if (r) nvtxRangePop();
  r = range(5); consume<<<g, t, 0, b>>>(z, N, out); CHECK(cudaStreamSynchronize(b)); if (r) nvtxRangePop();
  CHECK(cudaDeviceSynchronize());
  printf("{\"tag\": \"%s\", \"pid\": %d, \"dropped_marker\": %d, \"bytes\": %zu,\n", tag.c_str(), getpid(), drop, BYTES);
  printf(" \"x\": %llu, \"y\": %llu, \"z\": %llu, \"z_reuses_x\": %s,\n", (unsigned long long)x,
         (unsigned long long)y, (unsigned long long)z, x == z ? "true" : "false");
  printf(" \"launches\": [\n");
  printf("  {\"step\": 1, \"kernel\": \"produce\", \"stream\": \"A\", \"buffer\": \"x\", \"offset\": 0},\n");
  printf("  {\"step\": 2, \"kernel\": \"consume\", \"stream\": \"B\", \"buffer\": \"x\", \"offset\": 0},\n");
  printf("  {\"step\": 3, \"kernel\": \"consume\", \"stream\": \"A\", \"buffer\": \"y\", \"offset\": %zu},\n", OFFSET);
  printf("  {\"step\": 5, \"kernel\": \"consume\", \"stream\": \"B\", \"buffer\": \"z\", \"offset\": 0}]}\n");
  return 0;
}
