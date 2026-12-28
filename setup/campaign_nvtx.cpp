#include <nvtx3/nvToolsExt.h>
extern "C" unsigned long long begin_range(const char *message) { return nvtxRangeStartA(message); }
extern "C" void end_range(unsigned long long id) { nvtxRangeEnd(id); }
