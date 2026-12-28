#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>
#include <cuda_runtime_api.h>
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *prop,int device) {
    static int reported=0;
    typedef cudaError_t (*query)(struct cudaDeviceProp *,int);
    query real=(query)dlsym(RTLD_NEXT,"cudaGetDeviceProperties");
    if(!real)return cudaErrorUnknown;
    cudaError_t result=real(prop,device);
    if(result==cudaSuccess&&!reported){reported=1;fprintf(stderr,"CAMPAIGN_SM pid=%d device=%d sms=%d\n",getpid(),device,prop->multiProcessorCount);}
    return result;
}
typedef int (*get_attr)(int *,int,int);
int cuDeviceGetAttribute(int *value,int attribute,int device) {
    get_attr real=(get_attr)dlsym(RTLD_NEXT,"cuDeviceGetAttribute");
    if(!real)return 999;
    int result=real(value,attribute,device);
    if(!result&&attribute==16)fprintf(stderr,"CAMPAIGN_SM pid=%d device=%d sms=%d\n",getpid(),device,*value);
    return result;
}
