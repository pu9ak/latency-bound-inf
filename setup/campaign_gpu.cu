#include <cuda_runtime.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <time.h>
#include <unistd.h>
static volatile sig_atomic_t running=1;
static void stop(int){running=0;}
static double now(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}
static void check(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(3);}}
__global__ void read_ring(const uint4 *data,size_t n,int passes,unsigned long long *sink){
    unsigned long long s=threadIdx.x+1;
    for(int p=0;p<passes;p++)for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        uint4 v=data[i];s+=(unsigned long long)v.x+v.y+v.z+v.w;
    }
    atomicAdd(sink,s);
}
int main(int argc,char **argv){
    check(cudaSetDevice(0));cudaDeviceProp prop;check(cudaGetDeviceProperties(&prop,0));
    if(argc==1){printf("{\"pid\":%d,\"sms\":%d}\n",getpid(),prop.multiProcessorCount);return 0;}
    if(argc!=3)return 2;
    int mib=atoi(argv[1]);if(mib!=24&&mib!=28)return 2;
    uint4 *data;unsigned long long *sink;size_t size=size_t(mib)<<20;
    check(cudaMalloc(&data,size));check(cudaMalloc(&sink,sizeof(*sink)));
    check(cudaMemset(data,1,size));check(cudaMemset(sink,0,sizeof(*sink)));
    read_ring<<<160,256>>>(data,size/sizeof(uint4),168/mib,sink);check(cudaDeviceSynchronize());
    signal(SIGTERM,stop);signal(SIGINT,stop);
    FILE *f=fopen(argv[2],"w");if(!f)return 2;
    fprintf(f,"{\"pid\":%d,\"sms\":%d,\"mib\":%d,\"ready_s\":%.9f}\n",getpid(),prop.multiProcessorCount,mib,now());fclose(f);
    struct Row{double start,end;};std::vector<Row> rows;
    while(running){
        double start=now();read_ring<<<160,256>>>(data,size/sizeof(uint4),168/mib,sink);check(cudaDeviceSynchronize());
        rows.push_back({start,now()});
    }
    unsigned long long sum;check(cudaMemcpy(&sum,sink,sizeof(sum),cudaMemcpyDeviceToHost));
    for(auto &r:rows)printf("{\"start_s\":%.9f,\"end_s\":%.9f,\"read_bytes\":176160768}\n",r.start,r.end);
    fprintf(stderr,"checksum=%llu\n",sum);cudaFree(sink);cudaFree(data);return 0;
}
