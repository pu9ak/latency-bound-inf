// ucf2 SECONDS INTERVAL_MS [name:ucf|gpu:EVENT:FILTER ...]: only the two fabric PMUs; system-wide DRAM byte counters from the SoC fabric PMUs, as CSV on stdout. Reads only.
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>
#define P "/sys/bus/event_source/devices/"
static int rd(const char*d,const char*f){char p[256];snprintf(p,256,P"%s/%s",d,f);FILE*h=fopen(p,"r");int v=0;if(h){if(fscanf(h,"%d",&v)!=1)v=0;fclose(h);}return v;}
struct ev{char name[32],dev[32];uint64_t cfg,cfg1;int fd;}E[8]={
 {"cpu_rd_bytes","nvidia_ucf_pmu_0",0x123,0xA},{"cpu_wr_bytes","nvidia_ucf_pmu_0",0x124,0xA},
 {"noncpu_rd_bytes","nvidia_ucf_pmu_0",0x123,0x9},{"noncpu_wr_bytes","nvidia_ucf_pmu_0",0x124,0x9},
 {"gpu_rd_bytes","nvidia_ucf_gpu_pmu_0",0x0,0},{"gpu_wr_bytes","nvidia_ucf_gpu_pmu_0",0x2,0}};
int main(int c,char**v){double T=c>1?atof(v[1]):1,dt=(c>2?atof(v[2]):10)/1e3;int n=6,ok=0;if(c>3){n=0;for(int i=3;i<c&&n<8;i++){char w[8];unsigned long a,b;if(sscanf(v[i],"%31[a-z0-9_]:%7[a-z]:%lx:%lx",E[n].name,w,&a,&b)!=4)return 2;strcpy(E[n].dev,w[0]=='g'?"nvidia_ucf_gpu_pmu_0":"nvidia_ucf_pmu_0");E[n].cfg=a;E[n].cfg1=b;n++;}}printf("t_monotonic");
for(int i=0;i<n;i++){struct perf_event_attr a;memset(&a,0,sizeof a);a.size=sizeof a;a.type=rd(E[i].dev,"type");a.config=E[i].cfg;a.config1=E[i].cfg1;E[i].fd=syscall(SYS_perf_event_open,&a,-1,rd(E[i].dev,"cpumask"),-1,0);if(E[i].fd<0)fprintf(stderr,"%s: %s\n",E[i].name,strerror(errno));else ok++;printf(",%s",E[i].name);}
puts("");if(!ok)return 1;struct timespec s,x;clock_gettime(CLOCK_MONOTONIC,&s);double b=s.tv_sec+s.tv_nsec*1e-9;
for(long k=0;k*dt<=T;k++){double g=b+k*dt;x.tv_sec=g;x.tv_nsec=(g-x.tv_sec)*1e9;clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&x,0);clock_gettime(CLOCK_MONOTONIC,&x);printf("%.6f",x.tv_sec+x.tv_nsec*1e-9);for(int i=0;i<n;i++){uint64_t q=0;if(E[i].fd<0||read(E[i].fd,&q,8)!=8)printf(",");else printf(",%llu",(unsigned long long)q);}puts("");}return 0;}
