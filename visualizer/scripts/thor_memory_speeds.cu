// Thor memory speeds for #19 Step 1: load latency (pointer chase) and bandwidth (read, copy).
//
//   thor_memory_speeds chase <reps> <size_bytes>...   one thread follows a random cycle of
//                                                     128-byte lines; prints cycles per load
//   thor_memory_speeds stream <reps> <size_bytes>...  all SMs read, then copy, a buffer
//
// Prints one CSV row per repeat (raw values, no statistics), with the GPU clock read from
// /sys before and after the repeat, because the clock is not pinned unless jetson_clocks ran:
//   test,variant,size_bytes,rep,count,cycles,ns,gpu_clock_mhz_before,gpu_clock_mhz_after
// count is loads (chase) or bytes moved (stream: read bytes, or read + written bytes).
//
// chase variants: "ca" loads through L1 and L2 (__ldca), "cg" through L2 only (__ldcg).
// A random cycle defeats the prefetchers; one thread and dependent loads give latency.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHECK(call)                                                              \
  do {                                                                           \
    cudaError_t e = (call);                                                      \
    if (e != cudaSuccess) {                                                      \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

static const size_t LINE = 128;  // bytes between chased elements: one cache line

static double gpu_clock_mhz() {
  std::ifstream f("/sys/class/devfreq/gpu-gpc-0/cur_freq");
  double hz = -1;
  if (f >> hz) return hz / 1e6;
  return -1;
}

template <bool L1>
__global__ void chase(const unsigned *next, unsigned start, long long steps, unsigned *sink,
                      long long *cycles) {
  unsigned j = start;
  long long t0 = clock64();
  for (long long i = 0; i < steps; i++) j = L1 ? __ldca(next + j) : __ldcg(next + j);
  long long t1 = clock64();
  *sink = j;  // keeps the loads
  *cycles = t1 - t0;
}

__global__ void read_kernel(const float4 *src, size_t n, int passes, float *sink) {
  float acc = 0;
  for (int p = 0; p < passes; p++)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
      float4 v = __ldcg(src + i);
      acc += v.x + v.y + v.z + v.w;
    }
  if (acc == 12345.678f) *sink = acc;  // never true; stops the compiler dropping the loads
}

__global__ void copy_kernel(const float4 *src, float4 *dst, size_t n, int passes) {
  for (int p = 0; p < passes; p++)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
      dst[i] = __ldcg(src + i);
}

static void row(const char *test, const char *variant, size_t size, int rep, double count,
                long long cycles, double ns, double mhz0, double mhz1) {
  printf("%s,%s,%zu,%d,%.0f,%lld,%.1f,%.0f,%.0f\n", test, variant, size, rep, count, cycles, ns,
         mhz0, mhz1);
  fflush(stdout);
}

static void run_chase(int reps, size_t size) {
  size_t lines = size / LINE, stride = LINE / sizeof(unsigned);
  std::vector<unsigned> order(lines), next(lines * stride, 0);
  std::iota(order.begin(), order.end(), 0u);
  std::shuffle(order.begin() + 1, order.end(), std::mt19937(12345));
  for (size_t k = 0; k < lines; k++)
    next[order[k] * stride] = (unsigned)(order[(k + 1) % lines] * stride);
  unsigned *d_next, *d_sink;
  long long *d_cycles;
  CHECK(cudaMalloc(&d_next, next.size() * sizeof(unsigned)));
  CHECK(cudaMalloc(&d_sink, sizeof(unsigned)));
  CHECK(cudaMalloc(&d_cycles, sizeof(long long)));
  CHECK(cudaMemcpy(d_next, next.data(), next.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
  long long steps = std::max<long long>(lines, 100000);
  steps = std::min<long long>(steps, 2000000);  // DRAM: about 1 s per repeat
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  for (int l1 = 1; l1 >= 0; l1--) {
    const char *variant = l1 ? "ca" : "cg";
    // warm-up: one pass over the whole cycle (fills the caches the size fits in)
    if (l1) chase<true><<<1, 1>>>(d_next, 0, lines, d_sink, d_cycles);
    else chase<false><<<1, 1>>>(d_next, 0, lines, d_sink, d_cycles);
    CHECK(cudaDeviceSynchronize());
    for (int r = 0; r < reps; r++) {
      double mhz0 = gpu_clock_mhz();
      CHECK(cudaEventRecord(a));
      if (l1) chase<true><<<1, 1>>>(d_next, 0, steps, d_sink, d_cycles);
      else chase<false><<<1, 1>>>(d_next, 0, steps, d_sink, d_cycles);
      CHECK(cudaEventRecord(b));
      CHECK(cudaEventSynchronize(b));
      float ms;
      long long cycles;
      CHECK(cudaEventElapsedTime(&ms, a, b));
      CHECK(cudaMemcpy(&cycles, d_cycles, sizeof(cycles), cudaMemcpyDeviceToHost));
      row("chase", variant, size, r, (double)steps, cycles, ms * 1e6, mhz0, gpu_clock_mhz());
    }
  }
  CHECK(cudaFree(d_next));
  CHECK(cudaFree(d_sink));
  CHECK(cudaFree(d_cycles));
}

static void run_stream(int reps, size_t size) {
  int sms;
  CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  size_t n = size / sizeof(float4);
  // small buffers: several passes per launch, so launch overhead is small against the work
  int passes = (int)std::max<size_t>(1, (size_t)(256u << 20) / size);
  float4 *src, *dst;
  float *sink;
  CHECK(cudaMalloc(&src, size));
  CHECK(cudaMalloc(&dst, size));
  CHECK(cudaMalloc(&sink, sizeof(float)));
  CHECK(cudaMemset(src, 1, size));
  CHECK(cudaMemset(dst, 0, size));
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  dim3 grid(sms * 16), block(256);
  for (int copy = 0; copy <= 1; copy++) {
    const char *variant = copy ? "copy" : "read";
    for (int r = -1; r < reps; r++) {  // r = -1: warm-up, not printed
      double mhz0 = gpu_clock_mhz();
      CHECK(cudaEventRecord(a));
      if (copy) copy_kernel<<<grid, block>>>(src, dst, n, passes);
      else read_kernel<<<grid, block>>>(src, n, passes, sink);
      CHECK(cudaEventRecord(b));
      CHECK(cudaEventSynchronize(b));
      CHECK(cudaGetLastError());
      float ms;
      CHECK(cudaEventElapsedTime(&ms, a, b));
      double bytes = (double)size * passes * (copy ? 2 : 1);
      if (r >= 0) row("stream", variant, size, r, bytes, -1, ms * 1e6, mhz0, gpu_clock_mhz());
    }
  }
  CHECK(cudaFree(src));
  CHECK(cudaFree(dst));
  CHECK(cudaFree(sink));
}

int main(int argc, char **argv) {
  if (argc < 4 || (strcmp(argv[1], "chase") && strcmp(argv[1], "stream"))) {
    fprintf(stderr, "usage: %s chase|stream <reps> <size_bytes>...\n", argv[0]);
    return 2;
  }
  int reps = atoi(argv[2]);
  printf("test,variant,size_bytes,rep,count,cycles,ns,gpu_clock_mhz_before,gpu_clock_mhz_after\n");
  for (int i = 3; i < argc; i++) {
    size_t size = strtoull(argv[i], nullptr, 10);
    if (!strcmp(argv[1], "chase")) run_chase(reps, size);
    else run_stream(reps, size);
  }
  return 0;
}
