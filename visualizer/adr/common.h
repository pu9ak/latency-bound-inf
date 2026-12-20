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
