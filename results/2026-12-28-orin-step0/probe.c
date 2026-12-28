// Check unprivileged access only. These are bus events, not calibrated bytes.
#include <linux/perf_event.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>
int main(void) {
    unsigned type;
    FILE *f = fopen("/sys/bus/event_source/devices/scf_pmu/type","r");
    if (!f || fscanf(f,"%u",&type)!=1) return 2;
    fclose(f);
    int failed = 0;
    for (int event=0x60; event<=0x61; ++event) {
        struct perf_event_attr a = {.type=type,.size=sizeof(a),.config=event<<4,.disabled=1};
        int fd = syscall(SYS_perf_event_open,&a,-1,0,-1,0);
        printf("scf_pmu event %#x unit 0 on CPU 0: ",event);
        fflush(stdout);
        if (fd<0) {perror("perf_event_open"); failed=1;}
        else {puts("opened"); close(fd);}
    }
    return failed;
}
