// GPU memory latency and load for the bandwidth-latency curves (harness.memory_curves).
//
//   gpu_memory --seconds S [--chase 1] [--kind none|read|copy --work K]
//
// The chase is one thread following a random cycle of 128-byte lines through 256 MB with loads
// that skip L1, so each one goes to DRAM. The load streams through 1 GB on every SM, with K
// multiply-adds after every 16 bytes, which sets how much traffic it makes. Both run at once
// in two streams. Prints CSV like cpu_memory.cpp; a chase row is one kernel, a load row too.
//   kind,cpu,t_start,t_end,count
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(call)                                                                       \
  do {                                                                                    \
    cudaError_t e = (call);                                                               \
    if (e != cudaSuccess) fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e)), exit(1); \
  } while (0)

static double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

__global__ void chase_kernel(const unsigned* next, unsigned start, int steps, unsigned* last,
                             unsigned long long* ns) {
  unsigned j = start;
  unsigned long long a, b;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
  for (int i = 0; i < steps; i++) j = __ldcg(next + j);
  *last = j;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b));
  *ns = b - a;
}

__global__ void load_kernel(const float4* src, float4* dst, size_t n, int work, float* never) {
  float acc = 0, x = threadIdx.x;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    const float4 v = __ldcg(src + i);
    if (dst) dst[i] = v;
    acc += v.x + v.y + v.z + v.w;
    for (int k = 0; k < work; k++) x = x * 0.99f + 1.5f;
  }
  if (acc + x == 12345.678f) *never = acc;  // never true: keeps the loads
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> o{{"kind", "none"}, {"work", "0"}, {"chase", "0"}};
  for (int i = 1; i + 1 < argc; i += 2) o[argv[i] + 2] = argv[i + 1];
  const double seconds = atof(o["seconds"].c_str());
  const int work = atoi(o["work"].c_str());
  const bool copy = o["kind"] == "copy", chase = o["chase"] == "1", load = o["kind"] != "none";
  if (seconds <= 0) return fprintf(stderr, "need --seconds\n"), 2;

  const size_t lines = (256u << 20) / 128, stride = 32;
  unsigned *next, *last;
  unsigned long long* ns;
  CHECK(cudaMalloc(&next, lines * 128));
  CHECK(cudaMallocHost(&last, sizeof *last));
  CHECK(cudaMallocHost(&ns, sizeof *ns));
  {
    std::vector<unsigned> order(lines), cycle(lines * stride, 0);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(1));
    for (size_t i = 0; i < lines; i++)
      cycle[order[i] * stride] = order[(i + 1) % lines] * stride;
    CHECK(cudaMemcpy(next, cycle.data(), lines * 128, cudaMemcpyHostToDevice));
  }
  const size_t bytes = 1u << 30, n = bytes / sizeof(float4);
  float4 *src = nullptr, *dst = nullptr;
  float* never;
  CHECK(cudaMalloc(&never, sizeof(float)));
  if (load) CHECK(cudaMalloc(&src, bytes));
  if (load) CHECK(cudaMemset(src, 1, bytes));
  if (copy) CHECK(cudaMalloc(&dst, bytes));
  int sms;
  CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));

  puts("kind,cpu,t_start,t_end,count");
  const double end = now() + seconds;
  std::thread loader([&] {
    if (!load) return;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    while (now() < end) {
      const double t = now();
      load_kernel<<<sms * 6, 256, 0, stream>>>(src, dst, n, work, never);
      CHECK(cudaStreamSynchronize(stream));
      printf("load,-1,%.6f,%.6f,%.0f\n", t, now(), (double)bytes * (copy ? 2 : 1));
    }
  });
  if (chase) {
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    const int steps = 5000;
    *last = 0;
    while (now() < end) {
      const double t = now();
      chase_kernel<<<1, 1, 0, stream>>>(next, *last, steps, last, ns);
      CHECK(cudaStreamSynchronize(stream));
      printf("chase,-1,%.6f,%.6f,%d\n", t, t + *ns * 1e-9, steps);  // GPU time, not launch time
    }
  }
  loader.join();
}
