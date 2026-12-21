// Cache history test for #19 ("buffer footprint and consumer time") and #17 ("cache history").
//
//   cache_history <reps> <consumer_bytes> <n_bytes>... > trials.csv
//   CACHE_HISTORY_MARK=1 cache_history ...   also wraps each timed consumer in an NVTX range
//     "timed <target> <n_bytes>" (for Nsight Compute; off for the timing runs)
//
// One trial: flush L2 (read a 256 MiB scratch buffer), the consumer reads buffer A once (A is now
// in L2), a producer reads the first N bytes of either A ("same") or of B ("alternate", a
// separate buffer of the same size with the same access pattern), then the consumer reads A
// again: that read is timed (CUDA events around the kernel, and clock64 inside it).
// Consumer kernel, shape, input, allocation size and order are fixed; only N and the target
// change. Trials run in a shuffled order (fixed seed) so drift does not line up with N.
// Output: one CSV row per trial (raw): rep, target, n_bytes, consumer_bytes, ns, cycles,
// gpu_clock_mhz_before, gpu_clock_mhz_after.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

__device__ unsigned long long sink;

// Every thread reads float4s with a grid stride; the sum goes to `sink` so nothing is optimised out.
__global__ void read_kernel(const float4 *p, size_t n, unsigned long long *cycles) {
  long long t0 = clock64();
  float acc = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float4 v = __ldcg(p + i);  // through L2 only, as a streaming consumer
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc == 12345.678f) sink = (unsigned long long)acc;
  if (cycles && threadIdx.x == 0 && blockIdx.x == 0) *cycles = clock64() - t0;
}

static int gpu_clock_mhz() {
  FILE *f = fopen("/sys/class/devfreq/gpu-gpc-0/cur_freq", "r");
  long hz = 0;
  if (f) { if (fscanf(f, "%ld", &hz) != 1) hz = 0; fclose(f); }
  return (int)(hz / 1000000);
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s <reps> <consumer_bytes> <n_bytes>...\n", argv[0]); return 2; }
  int reps = atoi(argv[1]);
  const bool mark = getenv("CACHE_HISTORY_MARK") != nullptr;
  size_t consumer = strtoull(argv[2], nullptr, 10);
  std::vector<size_t> sizes;
  for (int i = 3; i < argc; i++) sizes.push_back(strtoull(argv[i], nullptr, 10));
  size_t biggest = consumer;
  for (size_t s : sizes) biggest = std::max(biggest, s);
  const size_t flush_bytes = 256ull << 20;
  float4 *a, *b, *flush;
  unsigned long long *cycles;
  CHECK(cudaMalloc(&a, biggest)); CHECK(cudaMalloc(&b, biggest)); CHECK(cudaMalloc(&flush, flush_bytes));
  CHECK(cudaMalloc(&cycles, sizeof(unsigned long long)));
  CHECK(cudaMemset(a, 1, biggest)); CHECK(cudaMemset(b, 2, biggest)); CHECK(cudaMemset(flush, 3, flush_bytes));
  int sms; CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  dim3 grid(sms * 8), block(256);
  cudaEvent_t e0, e1; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
  struct Trial { int rep; int target; size_t n; };
  std::vector<Trial> trials;
  for (int r = -1; r < reps; r++)  // rep -1: warm-up, not printed
    for (int t = 0; t < 2; t++)
      for (size_t n : sizes) trials.push_back({r, t, n});
  std::mt19937 rng(20261219);
  std::shuffle(trials.begin() + 2 * sizes.size(), trials.end(), rng);
  printf("rep,target,n_bytes,consumer_bytes,ns,cycles,gpu_clock_mhz_before,gpu_clock_mhz_after\n");
  for (const Trial &tr : trials) {
    read_kernel<<<grid, block>>>(flush, flush_bytes / 16, nullptr);           // flush L2
    read_kernel<<<grid, block>>>(a, consumer / 16, nullptr);                  // A into L2
    if (tr.n) read_kernel<<<grid, block>>>(tr.target ? b : a, tr.n / 16, nullptr);  // producer
    CHECK(cudaDeviceSynchronize());
    int mhz0 = gpu_clock_mhz();
    CHECK(cudaEventRecord(e0));
    if (mark && tr.rep >= 0)
      nvtxRangePushA(("timed " + std::string(tr.target ? "alternate " : "same ") + std::to_string(tr.n)).c_str());
    read_kernel<<<grid, block>>>(a, consumer / 16, cycles);                   // timed consumer
    if (mark && tr.rep >= 0) { CHECK(cudaDeviceSynchronize()); nvtxRangePop(); }
    CHECK(cudaEventRecord(e1));
    CHECK(cudaEventSynchronize(e1));
    float ms; CHECK(cudaEventElapsedTime(&ms, e0, e1));
    unsigned long long cyc; CHECK(cudaMemcpy(&cyc, cycles, sizeof cyc, cudaMemcpyDeviceToHost));
    if (tr.rep >= 0)
      printf("%d,%s,%zu,%zu,%.0f,%llu,%d,%d\n", tr.rep, tr.target ? "alternate" : "same", tr.n,
             consumer, ms * 1e6, cyc, mhz0, gpu_clock_mhz());
  }
  return 0;
}
