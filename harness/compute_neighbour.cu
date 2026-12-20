// A busy neighbour that touches almost no memory (the "compute" load, harness.tenancy).
//
//   compute_neighbour <out.jsonl> [kernel_ms] [kernels]
//
// Launches an arithmetic-only kernel back to back until it is stopped (or `kernels` times).
// The grid is one wave (as many blocks as fit on the GPU at once), and every block spins on
// fused multiply-adds in registers for kernel_ms (default 50) of GPU time, read from the
// global timer. Its only store is guarded by a condition that is never true, so the kernel
// takes its time slices without reading or writing global memory. One JSON line per kernel,
// in the format of harness.background (t_send and t_done in CLOCK_MONOTONIC seconds), so the
// cell's neighbour checks read it unchanged.
#include <cstdio>
#include <cstdlib>
#include <ctime>

static double monotonic_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void spin(unsigned long long ns, float* never) {
    float a = threadIdx.x, b = 1.0000001f;
    const unsigned long long end = global_ns() + ns;
    while (global_ns() < end) {
        for (int k = 0; k < 256; k++) a = a * b + 0.5f;
    }
    if (a == -1.0f) never[blockIdx.x] = a;  // never true: keeps the loop, adds no traffic
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: compute_neighbour <out.jsonl> [kernel_ms] [kernels]\n");
        return 2;
    }
    FILE* out = fopen(argv[1], "w");
    const double kernel_ms = argc > 2 ? atof(argv[2]) : 50.0;
    const long kernels = argc > 3 ? atol(argv[3]) : 0;  // 0: until stopped
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, spin, 256, 0);
    const int blocks = sms * (per_sm > 0 ? per_sm : 1);
    float* never = nullptr;
    cudaMalloc(&never, sizeof(float) * blocks);
    for (long i = 0; kernels == 0 || i < kernels; i++) {
        const double t_send = monotonic_s();
        spin<<<blocks, 256>>>((unsigned long long)(kernel_ms * 1e6), never);
        const cudaError_t err = cudaDeviceSynchronize();
        const double t_done = monotonic_s();
        if (err != cudaSuccess) {
            fprintf(out, "{\"i\": %ld, \"t_send\": %.9f, \"t_done\": null, \"error\": \"%s\"}\n", i,
                    t_send, cudaGetErrorString(err));
            fflush(out);
            return 1;
        }
        fprintf(out, "{\"i\": %ld, \"t_send\": %.9f, \"t_done\": %.9f, \"error\": null}\n", i,
                t_send, t_done);
        fflush(out);
    }
    fclose(out);
    return 0;
}
