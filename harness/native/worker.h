// The pipe between a cell and its policy's process, as in harness/workers/protocol.py.
#pragma once
#include <signal.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <ctime>
#include <functional>
#include <string>

inline double now_s() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

inline void sleep_until_s(double t) {
  timespec ts{(time_t)t, (long)((t - (time_t)t) * 1e9)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
}

// Holds a model's DRAM traffic to a cap by sleeping: every layer takes at least bytes / cap.
// Unused allowance is not saved up, or a prompt (little traffic, much arithmetic) would let the
// first tokens after it run uncapped.
struct Pacer {
  double rate = 0, last = 0, bytes = 0, paused_s = 0;  // last: when the previous layer was due
  void start(double cap_gbps) { *this = {cap_gbps * 1e9, now_s(), 0, 0}; }
  void spend(double n) {
    bytes += n;
    if (rate <= 0) return;
    const double now = now_s(), due = last + n / rate;
    last = due > now ? due : now;  // not the time we wake up: oversleeping does not add up
    if (due <= now) return;
    sleep_until_s(due);
    paused_s += now_s() - now;
  }
};

// Keeps stdout for the protocol; anything a library prints goes to stderr.
inline FILE* claim_stdout() {
  FILE* channel = fdopen(dup(1), "w");
  setvbuf(channel, nullptr, _IOLBF, 0);
  dup2(2, 1);
  return channel;
}

// run(input, cap_gbps) returns the answer's own fields as JSON text starting with a comma,
// or throws std::string.
inline int serve(FILE* channel, const std::string& facts, int warmup,
                 const std::function<std::string(int, double)>& run) {
  signal(SIGINT, SIG_IGN);  // Ctrl-C reaches the whole group; the controller stops workers
  std::string times;
  for (int i = 0; i < warmup; i++) {
    const double t = now_s();
    run(i, 0);
    times += (i ? ", " : "") + std::to_string((now_s() - t) * 1e3);
  }
  fprintf(channel, "{\"ready\": true, \"warmup_ms\": [%s], %s}\n", times.c_str(), facts.c_str());
  char line[4096];
  while (fgets(line, sizeof line, stdin)) {
    long id;
    int input;
    double cap;
    if (sscanf(line, "{\"id\": %ld, \"input\": %d, \"cap_gbps\": %lf}", &id, &input, &cap) != 3) {
      fprintf(stderr, "bad request: %s", line);
      return 1;
    }
    const double start = now_s();
    std::string fields;
    try {
      fields = run(input, cap);
    } catch (const std::string& error) {
      fields = ", \"error\": \"" + error + "\"";
    }
    fprintf(channel, "{\"id\": %ld, \"t_start\": %.9f%s, \"t_ready\": %.9f}\n", id, start,
            fields.c_str(), now_s());
  }
  return 0;
}
