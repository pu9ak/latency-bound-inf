// What the CPU programs (cameras.cpp, robot.cpp) share: clocks, a thread's own memory traffic and
// the cap on it, and arithmetic that keeps a core busy without memory traffic.
#pragma once
#include <fcntl.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#define DIE(...) (fprintf(stderr, __VA_ARGS__), fprintf(stderr, "\n"), exit(1))

static const uint64_t L2_REFILL = 0x17, L2_WRITEBACK = 0x18;  // Armv8 PMU event numbers
static const double LINE = 64, STEP_US = 250;

static std::atomic<bool> stopping{false};
static void on_stop(int) { stopping = true; }

static double clock_s(clockid_t id) {
  timespec t;
  clock_gettime(id, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static double now() { return clock_s(CLOCK_MONOTONIC); }
static void sleep_until(double t) {
  timespec ts{(time_t)t, (long)((t - (time_t)t) * 1e9)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR && !stopping) {}
}

// --- this thread's own memory traffic, and the cap on it ---

struct Meter {
  int refill = -1, writeback = -1;
  double share = 0;  // bytes per second this thread may move; 0: no cap
  volatile double busy_since = 0, spent = 0, throttled = 0;
};
static thread_local Meter meter;

static int open_counter(uint64_t event, uint64_t period) {
  perf_event_attr a{};
  a.size = sizeof a;
  // The core PMU's own type number: PERF_TYPE_RAW picks one PMU and is enough on the Thor.
  a.type = PERF_TYPE_RAW;
  a.config = event;
  a.exclude_kernel = a.exclude_hv = 1;
  a.sample_period = period;
  a.wakeup_events = 1;
  a.disabled = 1;
  return syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
}

// Runs in the thread whose counter overflowed, every `share * STEP_US` bytes of its traffic.
static void on_overflow(int, siginfo_t*, void*) {
  const int saved = errno;
  Meter& m = meter;
  const double t = now();
  m.spent = m.spent + m.share * STEP_US * 1e-6;
  const double allowed = m.busy_since + m.spent / m.share;  // when this much traffic is due
  if (allowed > t) {
    timespec ts{(time_t)allowed, (long)((allowed - (time_t)allowed) * 1e9)};
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
    m.throttled = m.throttled + (now() - t);
  } else {  // under its share: unused allowance is not saved up for a later burst
    m.busy_since = t;
    m.spent = 0;
  }
  errno = saved;
}

static void start_meter(double share) {
  Meter& m = meter;
  m.share = share;
  const uint64_t period = share > 0 ? (uint64_t)(share * STEP_US * 1e-6 / LINE) : 0;
  m.refill = open_counter(L2_REFILL, period);
  m.writeback = open_counter(L2_WRITEBACK, period);
  if (m.refill < 0 || m.writeback < 0) DIE("no L2 counters: %s", strerror(errno));
  for (int fd : {m.refill, m.writeback}) {
    if (share > 0) {
      f_owner_ex owner{F_OWNER_TID, (pid_t)syscall(SYS_gettid)};
      if (fcntl(fd, F_SETFL, O_ASYNC) || fcntl(fd, F_SETSIG, SIGRTMIN) ||
          fcntl(fd, F_SETOWN_EX, &owner))
        DIE("cannot route counter overflows: %s", strerror(errno));
    }
    ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
  }
}

static uint64_t traffic() {
  uint64_t a = 0, b = 0;
  if (read(meter.refill, &a, 8) != 8 || read(meter.writeback, &b, 8) != 8) return 0;
  return (a + b) * (uint64_t)LINE;
}

// Nanoseconds this thread has been ready to run but had no core: somebody else had it.
static uint64_t waited_ns() {
  static thread_local int fd = open("/proc/thread-self/schedstat", O_RDONLY);
  char text[96];
  const ssize_t n = pread(fd, text, sizeof text - 1, 0);
  if (n <= 0) return 0;
  text[n] = 0;
  unsigned long long ran = 0, waited = 0;
  sscanf(text, "%llu %llu", &ran, &waited);
  return waited;
}

static void pin_to(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof set, &set)) DIE("cannot use CPU %d", cpu);
}

static float spin(double cpu_s) {  // arithmetic in registers until the thread has used cpu_s
  const double end = clock_s(CLOCK_THREAD_CPUTIME_ID) + cpu_s;
  float a[16], b = 1.0000001f;
  for (int i = 0; i < 16; i++) a[i] = i;
  do {
    for (int k = 0; k < 4096; k++)
      for (int i = 0; i < 16; i++) a[i] = a[i] * b + 0.5f;
  } while (clock_s(CLOCK_THREAD_CPUTIME_ID) < end);
  float sum = 0;
  for (float x : a) sum += x;
  return sum;
}
