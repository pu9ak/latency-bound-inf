// Frameglass ADR (address trace), shared between the injected device function and the tool.
// One record per executed warp-level global memory instruction while a frame window is armed.
#pragma once
#include <stdint.h>

// Footprints are kept in 32-byte sectors (the L2 sector). Records come in two sizes, told apart
// by ADR_WINDOW in instr_id. A window record is sent when every sector the active lanes touch
// lies within 64 sectors (2 KiB) of the lowest one: the base sector and a 64-bit set of sectors
// travel, which is exact for any access pattern inside that window. Otherwise all 32 lane
// addresses travel.
#define ADR_SECTOR_BYTES 32
#define ADR_WINDOW 0x80000000u

typedef struct {
    uint64_t launch_id;
    uint32_t instr_id;     // | ADR_WINDOW
    uint32_t active_mask;
    uint64_t base_sector;  // address / ADR_SECTOR_BYTES of the lowest touched sector
    uint64_t sectors;      // bit i: sector base_sector + i was touched
} adr_window_t;

typedef struct {
    uint64_t launch_id;    // the tool's launch counter (one per kernel launch in the process)
    uint32_t instr_id;     // index into the tool's instruction table (function, offset, opcode)
    uint32_t active_mask;  // lanes that executed the instruction; other addrs[] are undefined
    uint64_t addrs[32];    // effective address of each lane
} adr_access_t;

// Warp-time mode (ADR_MODE=warp-time): per warp, when it started and when it ended, on which SM.
// Nothing goes through the channel while the kernel runs: each warp writes its own entry of a
// table in device memory, at block * warps_per_block + warp_in_block. The start hook fills the
// entry; each EXIT hook raises t_end/clk_end with atomicMax and adds its lanes, so a warp whose
// lanes exit at different EXITs ends at the last one. Every hook reads the timer first. After
// the launch the tool copies the table out.
typedef struct {
    unsigned long long t_start_ns, t_end_ns;  // %globaltimer (ns, one clock for the whole GPU)
    unsigned long long clk_start, clk_end;    // clock64 (cycles of that SM)
    unsigned int smid, hw_warp, lanes_exited, exits;
    unsigned int started, pad[3];
} adr_warp_t;

typedef struct {
    adr_warp_t* table;
    unsigned long long capacity;  // entries
    unsigned int warps_per_block;
    int gate;                     // 1 only during a traced launch
} adr_warp_desc_t;
