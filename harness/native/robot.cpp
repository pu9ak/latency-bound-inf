// The robot's CPU work next to the model (harness.sensor): several periodic tasks, each with its
// own cores. The tasks themselves are in robot_tasks.h.
//
//   robot --task NAME,HZ,CPUS,ARITHMETIC_MS,CAP_MBPS --task ... --out robot.csv --ready ready.json
//         --inputs DIR [the tasks' own options]
//
// CPUS is a "+"-separated list; the task gets one thread on each. Every 1/HZ s one job is released
// to all of them; it is done when the last one is. A job that would start only after the next was
// released is dropped. ARITHMETIC_MS > 0 replaces the work of every thread by arithmetic in
// registers for that much CPU time: the control for "these cores are busy".
//
// CAP_MBPS > 0 limits the task's memory traffic, split evenly between its threads (meter.h).
//
// Rows go to memory and are written at exit (SIGTERM or SIGINT), so the run does no file I/O:
//   task,job,t_release,t_start,t_done,cpu_ms,bytes,throttled_ms,waited_ms,outcome,result
// cpu_ms, bytes, throttled_ms and waited_ms are summed over the threads. waited_ms is the time
// they were ready to run but another program had their core. Times are CLOCK_MONOTONIC seconds.
#include <thread>

#include "robot_tasks.h"

struct Used {
  double cpu_s = 0, throttled_s = 0;
  uint64_t bytes = 0, waited = 0;
  char pad[32];
};

struct Row {
  long job;
  double release, start, done, cpu_ms;
  uint64_t bytes;
  double throttled_ms, waited_ms;
  bool dropped;
  double result;
};

struct Periodic {
  std::string name;
  double period = 0, cpu_s = 0, cap = 0;
  std::vector<int> cpus;
  std::unique_ptr<Task> task;
  std::vector<Used> used;
  std::vector<Row> rows;
  bool stop = false, drop = false;
  double start = 0;
};

static Used reading() {
  Used u;
  u.cpu_s = clock_s(CLOCK_THREAD_CPUTIME_ID);
  u.throttled_s = meter.throttled;
  u.bytes = traffic();
  u.waited = waited_ns();
  return u;
}

static std::atomic<int> warm{0};
static std::atomic<double> first{0};
static std::atomic<float> sink{0};

static void run(Periodic& p, int w) {
  pin_to(p.cpus[w]);
  Task& task = *p.task;
  if (p.cpu_s <= 0)
    for (long job = 0; job < 3; job++) {  // touch all memory before the run
      task.meet();
      task.work(w, job);
      task.meet();
    }
  start_meter(p.cap / p.cpus.size());
  warm++;
  while (first == 0 && !stopping) usleep(200);
  for (long job = 0;; job++) {
    const double release = first + job * p.period;
    sleep_until(release);
    if (w == 0) {  // the team decides together
      p.stop = stopping;
      p.start = now();
      p.drop = p.start >= release + p.period;
    }
    task.meet();
    if (p.stop) return;
    if (p.drop) {
      if (w == 0) p.rows.push_back({job, release, p.start, p.start, 0, 0, 0, 0, true, 0});
      continue;
    }
    const Used before = reading();
    if (p.cpu_s > 0) sink = spin(p.cpu_s);
    else task.work(w, job);
    const Used after = reading();
    p.used[w].cpu_s = after.cpu_s - before.cpu_s;
    p.used[w].throttled_s = after.throttled_s - before.throttled_s;
    p.used[w].bytes = after.bytes - before.bytes;
    p.used[w].waited = after.waited - before.waited;
    task.meet();
    if (w == 0) {
      Row row{job, release, p.start, now(), 0, 0, 0, 0, false, p.cpu_s > 0 ? 0 : task.result()};
      for (const Used& u : p.used) {
        row.cpu_ms += u.cpu_s * 1e3;
        row.throttled_ms += u.throttled_s * 1e3;
        row.bytes += u.bytes;
        row.waited_ms += u.waited * 1e-6;
      }
      p.rows.push_back(row);
    }
  }
}

static std::vector<std::string> split(const std::string& text, char at) {
  std::vector<std::string> parts;
  for (size_t from = 0, to; from <= text.size(); from = to + 1) {
    to = std::min(text.find(at, from), text.size());
    parts.push_back(text.substr(from, to - from));
  }
  return parts;
}

int main(int argc, char** argv) {
  Options o;
  std::vector<std::unique_ptr<Periodic>> tasks;
  std::vector<std::string> wanted;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string(argv[i]) == "--task") wanted.push_back(argv[i + 1]);
    else o[argv[i] + 2] = argv[i + 1];
  }
  for (const char* k : {"out", "ready", "inputs"})
    if (!o.count(k)) DIE("missing --%s", k);
  signal(SIGTERM, on_stop);
  signal(SIGINT, on_stop);
  struct sigaction overflow{};
  overflow.sa_sigaction = on_overflow;
  overflow.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGRTMIN, &overflow, nullptr);
  cv::setNumThreads(1);

  for (const std::string& text : wanted) {
    const auto f = split(text, ',');
    if (f.size() != 5) DIE("--task needs five fields: %s", text.c_str());
    auto p = std::make_unique<Periodic>();
    p->name = f[0];
    p->period = 1 / atof(f[1].c_str());
    for (const auto& cpu : split(f[2], '+')) p->cpus.push_back(atoi(cpu.c_str()));
    p->cpu_s = atof(f[3].c_str()) / 1e3;
    p->cap = atof(f[4].c_str()) * 1e6;
    if (p->name == "costmap") p->task = std::make_unique<Costmap>();
    else if (p->name == "kdnn") p->task = std::make_unique<Kdnn>();
    else if (p->name == "sgm") p->task = std::make_unique<Sgm>();
    else if (p->name == "cameras") p->task = std::make_unique<Cameras>();
    else if (p->name == "tracking") p->task = std::make_unique<Tracking>();
    else DIE("unknown task %s", p->name.c_str());
    p->task->n = p->cpus.size();
    if (p->task->n > 16) DIE("too many threads");
    p->task->sync = std::make_unique<std::barrier<>>(p->task->n);
    p->used.resize(p->task->n);
    p->rows.reserve(1 << 16);
    if (p->cpu_s <= 0) p->task->load(o);
    tasks.push_back(std::move(p));
  }
  if (tasks.empty()) DIE("no --task");

  std::vector<std::thread> threads;
  for (auto& p : tasks)
    for (size_t w = 0; w < p->cpus.size(); w++) threads.emplace_back(run, std::ref(*p), w);
  while (warm < (int)threads.size() && !stopping) usleep(1000);
  const double start = now() + 0.2;
  first = start;
  if (FILE* ready = fopen(o["ready"].c_str(), "w")) {
    fprintf(ready, "{\"pid\": %d, \"t_first_release\": %.6f}\n", getpid(), start);
    fclose(ready);
  }
  for (auto& t : threads) t.join();
  FILE* out = fopen(o["out"].c_str(), "w");
  if (!out) DIE("cannot write %s", o["out"].c_str());
  fprintf(out, "task,job,t_release,t_start,t_done,cpu_ms,bytes,throttled_ms,waited_ms,outcome,result\n");
  for (auto& p : tasks)
    for (const Row& r : p->rows)
      fprintf(out, "%s,%ld,%.6f,%.6f,%.6f,%.3f,%lu,%.3f,%.3f,%s,%.3f\n", p->name.c_str(), r.job, r.release,
              r.start, r.done, r.cpu_ms, (unsigned long)r.bytes, r.throttled_ms, r.waited_ms,
              r.dropped ? "dropped" : "ok", r.result);
  return fclose(out) ? 1 : 0;
}
