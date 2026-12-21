// CPU memory-bandwidth load for #19 E6: N threads copy their own 256 MiB buffers in a loop.
//   gcc -O2 -pthread -o cpu_memory_hog cpu_memory_hog.c && ./cpu_memory_hog <threads> <seconds>
// Prints the bytes copied per second (read + written) at the end, so the load is measured;
// SIGINT or SIGTERM stops it early and it still prints.
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BYTES (256UL << 20)
static double seconds;
static volatile sig_atomic_t stop;
static void on_signal(int sig) { (void)sig; stop = 1; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

static void *work(void *out) {
  char *a = malloc(BYTES), *b = malloc(BYTES);
  memset(a, 1, BYTES); memset(b, 2, BYTES);
  double end = now() + seconds, copied = 0;
  while (now() < end && !stop) { memcpy(b, a, BYTES); copied += 2.0 * BYTES; char *t = a; a = b; b = t; }
  *(double *)out = copied;
  return NULL;
}

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 4;
  seconds = argc > 2 ? atof(argv[2]) : 60;
  signal(SIGINT, on_signal); signal(SIGTERM, on_signal);  // stop early, still report
  pthread_t th[64]; double copied[64] = {0};
  double start = now();
  for (int i = 0; i < n; i++) pthread_create(&th[i], NULL, work, &copied[i]);
  double total = 0;
  for (int i = 0; i < n; i++) { pthread_join(th[i], NULL); total += copied[i]; }
  printf("threads=%d seconds=%.1f GB/s=%.1f\n", n, now() - start, total / (now() - start) / 1e9);
  return 0;
}
