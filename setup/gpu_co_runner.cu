// Standalone resource loads. Build: nvcc -O3 -arch=sm_110 gpu_co_runner.cu -lcublas -o gpu-co-runner
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nvtx3/nvToolsExt.h>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

static volatile sig_atomic_t stopped = 0;
static void stop(int) { stopped = 1; }
static int64_t now_ns() {
    timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) throw std::runtime_error("clock_gettime failed");
    return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void blas_check(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(int(e)));
}
__global__ void stream_copy(uint4 * dst, const uint4 * src, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
}
__global__ void fill(float * data, size_t count, float value) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) data[i] = value;
}
struct Row { int64_t start, end; float gpu_ms; };

int main(int argc, char ** argv) {
    try {
        std::string mode, ready;
        int n = 4096, memory_mib = 512, batch = 1, iterations = 0;
        double pause_ms = 0;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 == argc) throw std::runtime_error("missing argument value");
            std::string key = argv[i], val = argv[i + 1];
            if (key == "--mode") mode = val;
            else if (key == "--ready") ready = val;
            else if (key == "--size") n = std::stoi(val);
            else if (key == "--memory-mib") memory_mib = std::stoi(val);
            else if (key == "--batch") batch = std::stoi(val);
            else if (key == "--iterations") iterations = std::stoi(val);
            else if (key == "--pause-ms") pause_ms = std::stod(val);
            else throw std::runtime_error("unknown option " + key);
        }
        if ((mode != "compute" && mode != "memory") || ready.empty() ||
            n < 128 || n > 16384 || memory_mib < 16 || memory_mib > 8192 ||
            batch < 1 || batch > 100 || iterations < 0 || iterations > 10000000 ||
            !(pause_ms >= 0 && pause_ms <= 10000))
            throw std::runtime_error("invalid mode, ready path or load setting");
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        cudaDeviceProp prop;
        check(cudaGetDeviceProperties(&prop, 0));
        cudaStream_t stream;
        cudaEvent_t begin, end;
        check(cudaStreamCreate(&stream));
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        void * a = nullptr, * b = nullptr, * c = nullptr;
        const size_t bytes = mode == "memory" ? size_t(memory_mib) * 1024 * 1024 : size_t(n) * n * sizeof(float);
        check(cudaMalloc(&a, bytes));
        check(cudaMalloc(&b, bytes));
        fill<<<prop.multiProcessorCount * 8, 256, 0, stream>>>((float *) a, bytes / sizeof(float), 0.125f);
        fill<<<prop.multiProcessorCount * 8, 256, 0, stream>>>((float *) b, bytes / sizeof(float), 0.25f);
        check(cudaGetLastError());
        cublasHandle_t handle = nullptr;
        if (mode == "compute") {
            check(cudaMalloc(&c, bytes));
            check(cudaMemsetAsync(c, 0, bytes, stream));
            blas_check(cublasCreate(&handle));
            blas_check(cublasSetStream(handle, stream));
            blas_check(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
        }
        auto iteration = [&]() {
            const float alpha = 1, beta = 0;
            for (int j = 0; j < batch; ++j) {
                if (mode == "compute") {
                    blas_check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                          n, n, n, &alpha, (float *) a, n,
                                          (float *) b, n, &beta, (float *) c, n));
                } else {
                    stream_copy<<<prop.multiProcessorCount * 8, 256, 0, stream>>>(
                        (uint4 *) b, (const uint4 *) a, bytes / sizeof(uint4));
                    check(cudaGetLastError());
                    std::swap(a, b);
                }
            }
        };
        iteration();
        check(cudaStreamSynchronize(stream));
        const int64_t ready_ns = now_ns();
        const std::string temporary = ready + ".tmp";
        {
            std::ofstream file(temporary);
            file << "{\"mode\":\"" << mode << "\",\"pid\":" << getpid()
                 << ",\"ready_ns\":" << ready_ns << ",\"clock\":\"CLOCK_MONOTONIC\""
                 << ",\"sms\":" << prop.multiProcessorCount << ",\"bytes_per_buffer\":" << bytes
                 << ",\"size\":" << n << ",\"batch\":" << batch << ",\"pause_ms\":" << pause_ms << "}\n";
            if (!file) throw std::runtime_error("cannot write readiness");
        }
        if (std::rename(temporary.c_str(), ready.c_str())) throw std::runtime_error("cannot publish readiness");
        std::vector<Row> rows;
        rows.reserve(100000);
        const bool mark = std::getenv("LBI_CORUNNER_NVTX") != nullptr;
        while (!stopped && (!iterations || rows.size() < size_t(iterations))) {
            Row row;
            row.start = now_ns();
            if (mark) nvtxRangePushA("timed");
            check(cudaEventRecord(begin, stream));
            iteration();
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            row.end = now_ns();
            check(cudaEventElapsedTime(&row.gpu_ms, begin, end));
            if (mark) nvtxRangePop();
            rows.push_back(row);
            if (pause_ms > 0) {
                timespec delay{time_t(pause_ms / 1000), long((pause_ms - int(pause_ms / 1000) * 1000) * 1000000)};
                nanosleep(&delay, nullptr);
            }
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto & r = rows[i];
            std::printf("{\"iteration\":%zu,\"start_ns\":%lld,\"end_ns\":%lld,\"gpu_ms\":%.6f}\n",
                        i, (long long) r.start, (long long) r.end, r.gpu_ms);
        }
        std::fflush(stdout);
        if (handle) blas_check(cublasDestroy(handle));
        check(cudaFree(a)); check(cudaFree(b));
        if (c) check(cudaFree(c));
        check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
        check(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
