// ADR arm-window test: 6 launches of one kernel; the arm file exists only around launch 2.
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
__global__ void touch(float* p, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1.0f; }
int main(int argc, char** argv) {
  const char* arm = argv[1]; int n = 1 << 20; float* p; cudaMalloc(&p, n * sizeof(float));
  for (int k = 0; k < 6; k++) {
    if (k == 2) { FILE* f = fopen(arm, "w"); fclose(f); }
    touch<<<n / 256, 256>>>(p, n); cudaDeviceSynchronize();
    if (k == 2) unlink(arm);
  }
  printf("done\n"); return 0;
}
