#include <nvtx3/nvToolsExt.h>
extern "C" int push(const char * text) { return nvtxRangePushA(text); }
extern "C" int pop() { return nvtxRangePop(); }
