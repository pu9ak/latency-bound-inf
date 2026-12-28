// CPU memory latency and load for the bandwidth-latency curves (harness.memory_curves).
//
//   cpu_memory --seconds S [--chase-cpu C] [--load-cpus 4,5,... --kind read|copy --work K]
//
// The chase thread follows a random cycle of cache lines through 256 MB, so every load misses
// the caches and waits for the one before it. Each load thread streams through its own 128 MB,
// with K multiply-adds after every 64-byte line, which sets how much traffic it makes.
// Prints CSV: "chase" rows give loads and seconds per window; "load" rows give each thread's
// bytes moved (a copy counts its read and its write) over the whole time.
//   kind,cpu,t_start,t_end,count
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

static double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static void pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof set, &set)) perror("affinity"), exit(1);
}

static char* huge(size_t bytes) {  // huge pages, so that page-table walks add little
  void* p = nullptr;
  if (posix_memalign(&p, 2 << 20, bytes)) exit(1);
  madvise(p, bytes, MADV_HUGEPAGE);
  memset(p, 1, bytes);
  return (char*)p;
}

struct Row {
  const char* kind;
  int cpu;
  double start, end;
  double count;
};

static std::atomic<int> ready{0};
static std::atomic<double> begin_at{0};
static double seconds;

static void wait_for_start() {
  ready++;
  while (begin_at == 0) usleep(100);
  while (now() < begin_at) {}
}

static void chase(int cpu, std::vector<Row>& rows) {
  pin(cpu);
  const size_t bytes = 256u << 20, lines = bytes / 64;
  char* memory = huge(bytes);
  std::vector<uint32_t> order(lines);
  std::iota(order.begin(), order.end(), 0u);
  std::shuffle(order.begin(), order.end(), std::mt19937(1));
  for (size_t i = 0; i < lines; i++)
    *(char**)(memory + 64ul * order[i]) = memory + 64ul * order[(i + 1) % lines];
  char* p = memory;
  rows.reserve(100000);
  wait_for_start();
  const double end = begin_at + seconds;
  for (double t = now(); t < end;) {
    for (int i = 0; i < 50000; i++) p = *(char* volatile*)p;
    const double u = now();
    rows.push_back({"chase", cpu, t, u, 50000});
    t = u;
  }
}

static void load(int cpu, bool copy, int work, Row& row) {
  pin(cpu);
  const size_t bytes = 128u << 20;
  float *a = (float*)huge(bytes), *b = copy ? (float*)huge(bytes) : nullptr;
  float32x4_t sum = vdupq_n_f32(0), x = vdupq_n_f32(1.5f), y = vdupq_n_f32(0.99f);
  double moved = 0;
  wait_for_start();
  const double start = now(), end = begin_at + seconds;
  while (now() < end) {
    for (size_t i = 0; i < bytes / 4; i += 16) {
      float32x4x4_t v = vld1q_f32_x4(a + i);
      if (copy) vst1q_f32_x4(b + i, v);
      sum = vaddq_f32(sum, vaddq_f32(vaddq_f32(v.val[0], v.val[1]), vaddq_f32(v.val[2], v.val[3])));
      for (int k = 0; k < work; k++) x = vfmaq_f32(y, x, y);
      if ((i & 0xffff) == 0 && now() >= end) {
        moved += i * 4.0 * (copy ? 2 : 1);
        goto done;
      }
    }
    moved += bytes * (copy ? 2.0 : 1.0);
  }
done:
  row = {"load", cpu, start, now(), moved};
  static volatile float sink;
  sink = vaddvq_f32(sum) + vaddvq_f32(x);
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> o{{"kind", "read"}, {"work", "0"}, {"load-cpus", ""}};
  for (int i = 1; i + 1 < argc; i += 2) o[argv[i] + 2] = argv[i + 1];
  seconds = atof(o["seconds"].c_str());
  if (seconds <= 0) return fprintf(stderr, "need --seconds\n"), 2;
  std::vector<int> cpus;
  for (char* s = strtok(&o["load-cpus"][0], ","); s; s = strtok(nullptr, ","))
    cpus.push_back(atoi(s));
  std::vector<Row> latency, loads(cpus.size());
  std::vector<std::thread> threads;
  if (o.count("chase-cpu"))
    threads.emplace_back(chase, atoi(o["chase-cpu"].c_str()), std::ref(latency));
  for (size_t i = 0; i < cpus.size(); i++)
    threads.emplace_back(load, cpus[i], o["kind"] == "copy", atoi(o["work"].c_str()),
                         std::ref(loads[i]));
  while (ready < (int)threads.size()) usleep(1000);
  begin_at = now() + 0.05;
  for (auto& t : threads) t.join();
  puts("kind,cpu,t_start,t_end,count");
  for (auto* rows : {&latency, &loads})
    for (const Row& r : *rows)
      printf("%s,%d,%.6f,%.6f,%.0f\n", r.kind, r.cpu, r.start, r.end, r.count);
}
