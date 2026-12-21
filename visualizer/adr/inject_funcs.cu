// Frameglass ADR: the device function NVBit inserts before each global memory instruction.
// Based on NVBit's mem_trace tool (tools/mem_trace/inject_funcs.cu, NVBit 1.8.2).
#include <stdint.h>
#include <stdio.h>

#include "utils/channel.hpp"
#include "utils/utils.h"

#include "common.h"

extern "C" __device__ __noinline__ void adr_mem(int pred, int instr_id, int size,
                                                uint64_t addr, uint64_t launch_id,
                                                uint64_t pchannel_dev, uint64_t ppushed,
                                                uint64_t pgate) {
    // the tool's gate: 1 only during a traced launch. NVBit 1.8.2 on Thor keeps running a
    // kernel's instrumented code after nvbit_enable_instrumented(..., false), so the tool
    // switches tracing with this flag instead.
    if (*(volatile int*)pgate == 0) {
        return;
    }
    if (!pred) {
        return;  // predicated off: this lane does not access memory
    }
    const int active_mask = __ballot_sync(__activemask(), 1);
    const int laneid = get_laneid();
    const int first_laneid = __ffs(active_mask) - 1;

    adr_access_t a;
    for (int i = 0; i < 32; i++) {
        a.addrs[i] = __shfl_sync(active_mask, addr, i);
    }
    a.launch_id = launch_id;
    a.instr_id = (uint32_t)instr_id;
    a.active_mask = (uint32_t)active_mask;

    if (first_laneid == laneid) {
        ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
        // every touched sector within 64 of the lowest? then send the sector set only
        const uint64_t bytes = size > 0 ? (uint64_t)size : 1;
        uint64_t base = ~0ull;
        for (int i = 0; i < 32; i++)
            if (active_mask & (1u << i)) base = min(base, a.addrs[i] / ADR_SECTOR_BYTES);
        uint64_t sectors = 0;
        bool fits = true;
        for (int i = 0; i < 32 && fits; i++) {
            if (!(active_mask & (1u << i))) continue;
            const uint64_t lo = a.addrs[i] / ADR_SECTOR_BYTES - base;
            const uint64_t hi = (a.addrs[i] + bytes - 1) / ADR_SECTOR_BYTES - base;
            if (hi >= 64) {
                fits = false;
                break;
            }
            for (uint64_t s = lo; s <= hi; s++) sectors |= 1ull << s;
        }
        if (fits) {
            adr_window_t w;
            w.launch_id = launch_id;
            w.instr_id = (uint32_t)instr_id | ADR_WINDOW;
            w.active_mask = (uint32_t)active_mask;
            w.base_sector = base;
            w.sectors = sectors;
            channel_dev->push(&w, sizeof(adr_window_t));
        } else {
            channel_dev->push(&a, sizeof(adr_access_t));
        }
        // count pushes on the device; the host compares with what it received (loss count)
        atomicAdd((unsigned long long*)ppushed, 1ULL);
    }
}

// ---- warp-time mode ------------------------------------------------------------------------

static __device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ adr_warp_t* warp_entry(const adr_warp_desc_t* d) {
    const unsigned long long block = blockIdx.x + (unsigned long long)blockIdx.y * gridDim.x +
                                     (unsigned long long)blockIdx.z * gridDim.x * gridDim.y;
    const unsigned warp = (threadIdx.x + threadIdx.y * blockDim.x +
                           threadIdx.z * blockDim.x * blockDim.y) / 32;
    const unsigned long long i = block * d->warps_per_block + warp;
    return i < d->capacity ? d->table + i : nullptr;
}

// Before the kernel's first instruction: the warp's start (timer read first).
extern "C" __device__ __noinline__ void adr_warp_start(int pred, uint64_t pdesc) {
    const unsigned long long t = global_ns();
    const unsigned long long c = clock64();
    const adr_warp_desc_t* d = (const adr_warp_desc_t*)pdesc;
    if (d->gate == 0) {
        return;
    }
    const unsigned mask = __activemask();
    if (get_laneid() != __ffs(mask) - 1) {
        return;
    }
    adr_warp_t* e = warp_entry(d);
    if (e == nullptr) {
        return;
    }
    e->t_start_ns = t;
    e->clk_start = c;
    e->smid = get_smid();
    e->hw_warp = get_warpid();
    e->started = 1;
}

// Before each EXIT (timer read first): the latest end, and how many lanes exited.
extern "C" __device__ __noinline__ void adr_warp_exit(int pred, uint64_t pdesc) {
    const unsigned long long t = global_ns();
    const unsigned long long c = clock64();
    const adr_warp_desc_t* d = (const adr_warp_desc_t*)pdesc;
    if (d->gate == 0 || !pred) {
        return;
    }
    const unsigned mask = __ballot_sync(__activemask(), 1);
    if (get_laneid() != __ffs(mask) - 1) {
        return;
    }
    adr_warp_t* e = warp_entry(d);
    if (e == nullptr) {
        return;
    }
    atomicMax(&e->t_end_ns, t);
    atomicMax(&e->clk_end, c);
    atomicAdd(&e->lanes_exited, (unsigned)__popc(mask));
    atomicAdd(&e->exits, 1u);
}
