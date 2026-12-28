#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static volatile sig_atomic_t running = 1;
static int memory_mode;
static double now(clockid_t clock) { struct timespec ts; clock_gettime(clock, &ts); return ts.tv_sec+ts.tv_nsec/1e9; }
static void stop(int sig) { (void)sig; running=0; }
static pthread_barrier_t barrier;
struct worker { int cpu; double wall, cpu_time; uint64_t bytes, checksum; };
static void *work(void *pointer) {
    struct worker *w=pointer;
    cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(w->cpu,&mask);
    if(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask)) abort();
    const size_t size=256UL<<20;
    unsigned char *a=malloc(size),*b=malloc(size);
    if(!a||!b) abort();
    memset(a,1,size); memset(b,2,size);
    uint64_t x=17, loops=0;
    pthread_barrier_wait(&barrier);
    double begin=now(CLOCK_MONOTONIC), cpu_begin=now(CLOCK_THREAD_CPUTIME_ID);
    while(running) {
        if(memory_mode) {
            memcpy(b,a,size); unsigned char *t=a;a=b;b=t; w->bytes+=2*size;
            x+=a[(loops*4096)%size];
        } else {
            for(int i=0;i<100000;i++) x=x*6364136223846793005ULL+1442695040888963407ULL;
            __asm__ volatile("" : "+r"(x));
        }
        loops++;
    }
    w->wall=now(CLOCK_MONOTONIC)-begin;
    w->cpu_time=now(CLOCK_THREAD_CPUTIME_ID)-cpu_begin;
    w->checksum=x;
    free(a);free(b);return NULL;
}
int main(int argc,char **argv) {
    if(argc!=7) return 2;
    memory_mode=!strcmp(argv[1],"memory");
    if(!memory_mode&&strcmp(argv[1],"compute"))return 2;
    signal(SIGTERM,stop);signal(SIGINT,stop);
    struct worker workers[4]={0}; pthread_t threads[4];
    pthread_barrier_init(&barrier,NULL,5);
    for(int i=0;i<4;i++){workers[i].cpu=atoi(argv[i+3]);if(pthread_create(&threads[i],NULL,work,&workers[i]))abort();}
    pthread_barrier_wait(&barrier);
    FILE *f=fopen(argv[2],"w");if(!f)abort();
    fprintf(f,"{\"pid\":%d,\"ready_s\":%.9f}\n",getpid(),now(CLOCK_MONOTONIC));fclose(f);
    for(int i=0;i<4;i++){
        pthread_join(threads[i],NULL);
        printf("{\"cpu\":%d,\"wall_s\":%.9f,\"cpu_s\":%.9f,\"bytes\":%llu,\"checksum\":%llu}\n",
            workers[i].cpu,workers[i].wall,workers[i].cpu_time,
            (unsigned long long)workers[i].bytes,(unsigned long long)workers[i].checksum);
    }
    return 0;
}
