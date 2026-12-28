// GPU arithmetic that stands in for a model: the model's partition and busy time, almost no traffic.
//
//   arithmetic_worker BUSY_MS                                 (protocol: worker.h)
//
// Each request keeps every SM of the partition busy for BUSY_MS, in kernels of 2 ms that spin on
// multiply-adds in registers (as harness/compute_neighbour.cu does).
#include "worker.h"

static const double KERNEL_MS = 2;

__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void spin(unsigned long long ns, float* never) {
  float a = threadIdx.x, b = 1.0000001f;
  const unsigned long long end = global_ns() + ns;
  while (global_ns() < end)
    for (int k = 0; k < 256; k++) a = a * b + 0.5f;
  if (a == -1.0f) never[blockIdx.x] = a;  // never true: keeps the loop, adds no traffic
}

int main(int argc, char** argv) {
  if (argc != 2 || atof(argv[1]) <= 0) return fprintf(stderr, "need BUSY_MS\n"), 2;
  FILE* channel = claim_stdout();
  const double busy_ms = atof(argv[1]);
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, spin, 256, 0);
  const int blocks = sms * per_sm;
  float* never = nullptr;
  if (blocks == 0 || cudaMalloc(&never, sizeof(float) * blocks) != cudaSuccess) return 1;
  auto run = [&](int, double) {
    const double end = now_s() + busy_ms * 1e-3;
    int kernels = 0;
    while (now_s() < end) {
      spin<<<blocks, 256>>>((unsigned long long)(KERNEL_MS * 1e6), never);
      if (cudaDeviceSynchronize() != cudaSuccess) throw std::string("kernel failed");
      kernels++;
    }
    return ", \"stages_ms\": {\"kernels\": " + std::to_string(kernels * KERNEL_MS) + "}";
  };
  return serve(channel,
               "\"engine\": \"arithmetic\", \"model\": \"arithmetic\", \"quant\": \"n/a\", "
               "\"busy_ms\": " + std::to_string(busy_ms) + ", \"sms\": " + std::to_string(sms),
               5, run);
}
