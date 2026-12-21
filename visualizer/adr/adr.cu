// Frameglass ADR: whole-frame address trace of one process (#17 "ADR", #43 step 9).
// An NVBit tool, based on NVBit 1.8.2's mem_trace (same channel and launch handling).
//
//   CUDA_INJECTION64_PATH=adr.so ADR_OUT=<dir> ADR_ARM_FILE=<file> <program>
//
// Environment:
//   ADR_OUT           output folder (required); each process writes ADR_OUT/pid-<pid>/
//   ADR_ARM_FILE      trace only launches made while this file exists (a frame window);
//                     unset: trace every launch
//   ADR_KERNEL_REGEX  trace only kernels whose demangled name matches (default: all)
//   ADR_MODE          addresses (default) or warp-time: instead of memory instructions, each
//                     traced warp records its start and end (%globaltimer, clock64) and its SM
//                     into window-<k>/warps.csv (see common.h)
//
// While armed, every global (and generic, and global-to-shared) memory instruction of a traced
// launch pushes one record per warp: launch id, instruction id, active lanes, 32 addresses.
// The receiving thread turns the lanes' bytes into sectors and merges them into address ranges
// per launch, reads and writes apart. When the window closes (the first launch after the arm
// file disappears, or the context ends) the tool synchronises, drains the channel until every
// pushed record is received, and writes window-<k>/{launches,footprint,instructions}.csv and
// meta.json. Allocation events (cuMemAlloc*, cuMemFree*, cuMemCreate/Map/Unmap/Release,
// cuMemAddressReserve/Free) go to allocations.csv for the whole process lifetime.
//
// After each traced launch the tool synchronises and flushes the channel, so every launch's
// records are complete before the next one starts. (NVBit's USE_ASYNC_STREAM channel deadlocked
// on Thor: its copy waits behind the kernel that waits for it.) Throughput is about 0.5 M warp
// records per second, so whole-frame traces of a large model take tens of minutes: ADR is a
// replay for one question, usually limited to the kernels it names (ADR_KERNEL_REGEX).
//
// Coverage: kernels in CUDA graphs launched while armed are counted, not traced (run the
// workload with graphs off); the channel blocks rather than drops, and the tool reports
// pushed - received as the loss. Instrumentation slows the kernels: timings are not valid.

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nvbit.h"
#include "nvbit_tool.h"
#include "utils/channel.hpp"

#include "common.h"

#define CHANNEL_SIZE (1l << 20)

enum class RecvThreadState { INIT, WORKING, STOP, FINISHED };

struct CTXstate {
    ChannelDev* channel_dev = nullptr;
    ChannelHost channel_host;
    CUmodule tool_module;
    CUfunction flush_channel_func;
    unsigned long long* pushed = nullptr;  // managed: records pushed by the device
    int* gate = nullptr;                   // managed: 1 only during a traced launch
    adr_warp_desc_t* desc = nullptr;       // device: warp-time table descriptor
    adr_warp_t* table = nullptr;           // device: warp-time table
    unsigned long long capacity = 0;
    volatile RecvThreadState recv_thread_done = RecvThreadState::INIT;
};

#include "tool_func/flush_channel.c"

struct InstrInfo {
    std::string func;
    uint32_t offset;
    std::string opcode;
    std::string space;
    bool load, store;
    int size;
};

struct LaunchRow {
    uint64_t id;
    int64_t t_ns;
    std::string name;
    unsigned grid[3], block[3];
    uint64_t stream;
    bool traced;
};

// One bit per sector, in pages of 2048 sectors (64 KiB at 32-byte sectors): setting a bit per
// lane is cheap enough for the receiving thread to keep up with whole-frame traces.
struct Page {
    uint64_t r[32] = {}, w[32] = {};
};
struct Footprint {
    std::unordered_map<uint64_t, Page*> pages;
    uint64_t records = 0, lanes = 0;
    struct Slot {
        uint64_t key = ~0ull;
        Page* page = nullptr;
    } cache[256];  // direct-mapped in front of the hash map
    Footprint() = default;
    Footprint(const Footprint&) = delete;
    Footprint& operator=(const Footprint&) = delete;
    Page* page(uint64_t key) {
        Slot& slot = cache[key & 255];
        if (slot.key == key) return slot.page;
        Page*& pg = pages[key];
        if (!pg) pg = new Page();
        slot.key = key;
        slot.page = pg;
        return pg;
    }
    ~Footprint() {
        for (auto& kv : pages) delete kv.second;
    }
};

// Sector ranges [lo, hi) of one kind (reads or writes), in address order, merged across pages.
static std::vector<std::pair<uint64_t, uint64_t>> ranges(const Footprint& fp, bool writes) {
    std::vector<uint64_t> keys;
    for (auto& kv : fp.pages) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (uint64_t key : keys) {
        const uint64_t* bits = writes ? fp.pages.at(key)->w : fp.pages.at(key)->r;
        for (int word = 0; word < 32; word++) {
            uint64_t b = bits[word];
            while (b) {
                int i = __builtin_ctzll(b);
                uint64_t sec = (key << 11) + word * 64 + i;
                if (!out.empty() && out.back().second == sec)
                    out.back().second++;
                else
                    out.push_back({sec, sec + 1});
                b &= b - 1;
            }
        }
    }
    return out;
}

static std::recursive_mutex mutex;           // ctx map, launch table, instruction table
static std::recursive_mutex cuda_event_mutex;
static std::mutex fp_mutex;                  // footprints (receiving thread vs. dump)
static std::mutex instr_mutex;               // instruction table (never held while draining)
static std::unordered_map<CUcontext, CTXstate*> ctx_state_map;
static bool skip_callback_flag = false;

static std::string out_dir, arm_file;
static std::regex kernel_regex;
static bool kernel_filter = false;
static const uint64_t sector = ADR_SECTOR_BYTES;  // fixed: window records use it

static std::vector<InstrInfo> instrs;
static std::unordered_set<CUfunction> already_instrumented;
static std::vector<LaunchRow> launches;
static std::unordered_map<uint64_t, Footprint> footprints;
static uint64_t next_launch_id = 0, received = 0, window_records = 0, received_at_progress = 0;
static int64_t last_progress = 0;
static uint64_t received_in_windows = 0;
static bool debug = false;
static bool warp_mode = false;
struct WarpRow {
    uint64_t launch_id;
    unsigned block[3], warp_in_block;
    adr_warp_t w;
};
static std::vector<WarpRow> warps;  // warp-time entries of the open window (under fp_mutex)
static std::unordered_map<uint64_t, uint64_t> warp_records;  // per launch
static struct {
    uint64_t id;
    unsigned grid[3], wpb;
    unsigned long long n;
} warp_launch;  // the traced launch in flight (warp-time mode)
static bool warp_gate_open = false;
static bool window_open = false, last_launch_traced = false;
static int window_index = 0;
static int64_t window_t_open = 0;
static uint64_t graph_nodes_while_armed = 0, received_at_open = 0, pushed_at_open = 0;
static FILE* alloc_csv = nullptr;

static int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static bool armed() { return arm_file.empty() || access(arm_file.c_str(), F_OK) == 0; }

void nvbit_at_init() {
    setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
    const char* o = getenv("ADR_OUT");
    if (!o) {
        fprintf(stderr, "ADR: set ADR_OUT\n");
        exit(2);
    }
    // one folder per process: engines such as vLLM and SGLang start CUDA worker processes,
    // and every process that inherits CUDA_INJECTION64_PATH loads this tool
    mkdir(o, 0775);
    out_dir = std::string(o) + "/pid-" + std::to_string(getpid());
    mkdir(out_dir.c_str(), 0775);
    if (const char* a = getenv("ADR_ARM_FILE")) arm_file = a;
    debug = getenv("ADR_DEBUG") != nullptr;
    if (const char* m = getenv("ADR_MODE")) {
        if (std::string(m) == "warp-time") {
            warp_mode = true;
        } else if (std::string(m) != "addresses") {
            fprintf(stderr, "ADR: ADR_MODE must be addresses or warp-time, not %s\n", m);
            exit(2);
        }
    }
    if (const char* r = getenv("ADR_KERNEL_REGEX")) {
        kernel_regex = std::regex(r);
        kernel_filter = true;
    }
    alloc_csv = fopen((out_dir + "/allocations.csv").c_str(), "w");
    fprintf(alloc_csv, "t_ns,event,api,ptr,size,handle\n");
    fflush(alloc_csv);
    fprintf(stderr, "ADR: out %s, arm file %s, sector %lu\n", out_dir.c_str(),
            arm_file.empty() ? "(always)" : arm_file.c_str(), sector);
}

// Warp-time mode: the kernel's first instruction and every EXIT (kernels only; device functions
// called from it return with RET and need nothing).
static void instrument_warp_time(CUcontext ctx, CUfunction func) {
    if (!already_instrumented.insert(func).second) return;
    CTXstate* cs = ctx_state_map[ctx];
    const std::vector<Instr*>& code = nvbit_get_instrs(ctx, func);
    if (code.empty()) return;
    nvbit_insert_call(code[0], "adr_warp_start", IPOINT_BEFORE);
    nvbit_add_call_arg_guard_pred_val(code[0]);
    nvbit_add_call_arg_const_val64(code[0], (uint64_t)cs->desc);
    for (auto instr : code) {
        if (std::string(instr->getOpcodeShort()) != "EXIT") continue;
        nvbit_insert_call(instr, "adr_warp_exit", IPOINT_BEFORE);
        nvbit_add_call_arg_guard_pred_val(instr);
        nvbit_add_call_arg_const_val64(instr, (uint64_t)cs->desc);
    }
}

static void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
    if (warp_mode) {
        instrument_warp_time(ctx, func);
        return;
    }
    CTXstate* cs = ctx_state_map[ctx];
    std::vector<CUfunction> related = nvbit_get_related_functions(ctx, func);
    related.push_back(func);
    for (auto f : related) {
        if (!already_instrumented.insert(f).second) continue;
        const char* fname = nvbit_get_func_name(ctx, f);
        for (auto instr : nvbit_get_instrs(ctx, f)) {
            auto space = instr->getMemorySpace();
            if (space != InstrType::MemorySpace::GLOBAL &&
                space != InstrType::MemorySpace::GENERIC &&
                space != InstrType::MemorySpace::GLOBAL_TO_SHARED)
                continue;
            int mref_idx = 0;
            for (int i = 0; i < instr->getNumOperands(); i++) {
                if (instr->getOperand(i)->type != InstrType::OperandType::MREF) continue;
                std::lock_guard<std::mutex> gi(instr_mutex);
                int id = (int)instrs.size();
                instrs.push_back({fname, instr->getOffset(), instr->getOpcode(),
                                  InstrType::MemorySpaceStr[(int)space], instr->isLoad(),
                                  instr->isStore(), instr->getSize()});
                nvbit_insert_call(instr, "adr_mem", IPOINT_BEFORE);
                nvbit_add_call_arg_guard_pred_val(instr);
                nvbit_add_call_arg_const_val32(instr, id);
                nvbit_add_call_arg_const_val32(instr, instr->getSize());
                nvbit_add_call_arg_mref_addr64(instr, mref_idx);
                nvbit_add_call_arg_launch_val64(instr, 0);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)cs->channel_dev);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)cs->pushed);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)cs->gate);
                mref_idx++;
            }
        }
    }
}

static unsigned long long pushed_total() {
    unsigned long long n = 0;
    for (auto& kv : ctx_state_map) n += *kv.second->pushed;
    return n;
}

// Synchronise, flush every channel and wait until the host has every pushed record.
static bool drain() {
    cudaDeviceSynchronize();
    for (auto& kv : ctx_state_map) {
        void* args[] = {&kv.second->channel_dev};
        nvbit_launch_kernel(kv.first, kv.second->flush_channel_func, 1, 1, 1, 1, 1, 1, 0,
                            nullptr, args, nullptr);
    }
    cudaDeviceSynchronize();
    int64_t deadline = now_ns() + 120LL * 1000000000LL;
    while (now_ns() < deadline) {
        {
            std::lock_guard<std::mutex> g(fp_mutex);
            if (received >= pushed_total()) return true;
        }
        usleep(1000);
    }
    return false;
}

static void close_window(const char* reason) {
    bool complete = drain();
    int64_t t_close = now_ns();
    std::string dir = out_dir + "/window-" + std::to_string(window_index);
    mkdir(dir.c_str(), 0775);
    std::lock_guard<std::mutex> gi(instr_mutex);  // same order as the receiving thread
    std::lock_guard<std::mutex> g(fp_mutex);
    std::unordered_set<uint32_t> used;
    {
        std::ofstream f(dir + "/launches.csv");
        f << "launch_id,t_ns,kernel,grid_x,grid_y,grid_z,block_x,block_y,block_z,stream,traced,"
             "records,lane_accesses,read_bytes,write_bytes\n";
        for (auto& l : launches) {
            uint64_t rb = 0, wb = 0, rec = warp_mode ? warp_records[l.id] : 0, lanes = 0;
            auto it = footprints.find(l.id);
            if (it != footprints.end()) {
                for (auto& kv : it->second.pages)
                    for (int i = 0; i < 32; i++) {
                        rb += __builtin_popcountll(kv.second->r[i]) * sector;
                        wb += __builtin_popcountll(kv.second->w[i]) * sector;
                    }
                rec = it->second.records;
                lanes = it->second.lanes;
            }
            std::string name = l.name;
            std::replace(name.begin(), name.end(), '"', '\'');
            f << l.id << "," << l.t_ns << ",\"" << name << "\"," << l.grid[0] << ","
              << l.grid[1] << "," << l.grid[2] << "," << l.block[0] << "," << l.block[1]
              << "," << l.block[2] << "," << l.stream << "," << (l.traced ? 1 : 0) << ","
              << rec << "," << lanes << "," << rb << "," << wb << "\n";
        }
    }
    {
        std::ofstream f(dir + "/footprint.csv");
        f << "launch_id,kind,start,end\n";
        for (auto& l : launches) {
            auto it = footprints.find(l.id);
            if (it == footprints.end()) continue;
            for (auto& r : ranges(it->second, false))
                f << l.id << ",read," << r.first * sector << "," << r.second * sector << "\n";
            for (auto& r : ranges(it->second, true))
                f << l.id << ",write," << r.first * sector << "," << r.second * sector << "\n";
        }
    }
    if (warp_mode) {
        std::ofstream f(dir + "/warps.csv");
        f << "launch_id,ctaid_x,ctaid_y,ctaid_z,warp_in_block,smid,hw_warp,lanes_exited,exits,"
             "t_start_ns,t_end_ns,clk_start,clk_end\n";
        for (auto& r : warps)
            f << r.launch_id << "," << r.block[0] << "," << r.block[1] << "," << r.block[2] << ","
              << r.warp_in_block << "," << r.w.smid << "," << r.w.hw_warp << ","
              << r.w.lanes_exited << "," << r.w.exits << "," << r.w.t_start_ns << ","
              << r.w.t_end_ns << "," << r.w.clk_start << "," << r.w.clk_end << "\n";
    }
    {
        std::ofstream f(dir + "/instructions.csv");
        f << "instr_id,kernel,offset,opcode,space,load,store,size\n";
        for (size_t i = 0; i < instrs.size(); i++) {
            auto& in = instrs[i];
            std::string name = in.func;
            std::replace(name.begin(), name.end(), '"', '\'');
            f << i << ",\"" << name << "\"," << in.offset << "," << in.opcode << ","
              << in.space << "," << in.load << "," << in.store << "," << in.size << "\n";
        }
    }
    uint64_t traced = 0;
    for (auto& l : launches) traced += l.traced;
    received_in_windows += received - received_at_open;
    unsigned long long pushed = pushed_total();
    std::ofstream m(dir + "/meta.json");
    m << "{\n  \"tool\": \"frameglass-adr\",\n  \"nvbit\": \"" << NVBIT_VERSION << "\",\n"
      << "  \"mode\": \"" << (warp_mode ? "warp-time" : "addresses") << "\",\n"
      << "  \"sector_bytes\": " << sector << ",\n  \"arm_file\": \"" << arm_file << "\",\n"
      << "  \"kernel_regex\": \"" << (getenv("ADR_KERNEL_REGEX") ? getenv("ADR_KERNEL_REGEX") : "")
      << "\",\n  \"t_open_ns\": " << window_t_open << ",\n  \"t_close_ns\": " << t_close
      << ",\n  \"close_reason\": \"" << reason << "\",\n  \"launches\": " << launches.size()
      << ",\n  \"launches_traced\": " << traced
      << ",\n  \"graph_node_launches_while_armed_not_traced\": " << graph_nodes_while_armed
      << ",\n  \"records_pushed\": " << (pushed - pushed_at_open)
      << ",\n  \"records_received\": " << (received - received_at_open)
      << ",\n  \"records_window_process_total\": " << window_records
      << ",\n  \"records_lost\": " << (long long)(pushed - received)
      << ",\n  \"drained\": " << (complete ? "true" : "false") << ",\n  \"clock\": \"CLOCK_MONOTONIC\"\n}\n";
    fprintf(stderr, "ADR: window %d closed (%s): %zu launches, %lu traced, %llu records, lost %lld\n",
            window_index, reason, launches.size(), traced, pushed - pushed_at_open,
            (long long)(pushed - received));
    launches.clear();
    footprints.clear();
    warps.clear();
    warp_records.clear();
    graph_nodes_while_armed = 0;
    window_open = false;
    window_index++;
}

static void open_window() {
    window_open = true;
    window_t_open = now_ns();
    std::lock_guard<std::mutex> g(fp_mutex);
    received_at_open = received;
    pushed_at_open = pushed_total();
}

static void on_launch(CUcontext ctx, CUfunction func, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz, CUstream stream) {
    bool now_armed = armed();
    if (window_open && !now_armed) close_window("arm file removed");
    if (!window_open && now_armed) open_window();
    instrument_function_if_needed(ctx, func);
    const char* name = nvbit_get_func_name(ctx, func);
    bool trace = window_open && (!kernel_filter || std::regex_search(name, kernel_regex));
    uint64_t id = next_launch_id++;
    if (window_open)
        launches.push_back({id, now_ns(), name, {gx, gy, gz}, {bx, by, bz}, (uint64_t)stream, trace});
    // NVBit 1.8.2 on Thor keeps running instrumented code once enabled, so tracing is switched
    // by the device gate. Before opening it, wait for earlier (untraced) kernels: they run the
    // same instrumented code and would push records under a stale launch id.
    if (trace && warp_mode) {
        cudaDeviceSynchronize();
        CTXstate* cs = ctx_state_map[ctx];
        unsigned threads = bx * by * bz, wpb = (threads + 31) / 32;
        unsigned long long n = (unsigned long long)gx * gy * gz * wpb;
        if (n > cs->capacity) {
            if (cs->table) cudaFree(cs->table);
            cudaMalloc(&cs->table, n * sizeof(adr_warp_t));
            cs->capacity = n;
        }
        cudaMemset(cs->table, 0, n * sizeof(adr_warp_t));
        adr_warp_desc_t d = {cs->table, n, wpb, 1};
        cudaMemcpy(cs->desc, &d, sizeof(d), cudaMemcpyHostToDevice);
        warp_gate_open = true;
        warp_launch = {id, {gx, gy, gz}, wpb, n};
    }
    if (trace) {
        cudaDeviceSynchronize();
        for (auto& kv : ctx_state_map) *kv.second->gate = 1;
        nvbit_set_at_launch(ctx, func, id);
        nvbit_enable_instrumented(ctx, func, true);
    } else {
        for (auto& kv : ctx_state_map) *kv.second->gate = 0;  // after_launch synchronised
        if (warp_mode && warp_gate_open) {  // close the device gate once, after a traced launch
            adr_warp_desc_t d = {nullptr, 0, 0, 0};
            cudaMemcpy(ctx_state_map[ctx]->desc, &d, sizeof(d), cudaMemcpyHostToDevice);
            warp_gate_open = false;
        }
        nvbit_enable_instrumented(ctx, func, false);
    }
    last_launch_traced = trace;
    if (debug)
        fprintf(stderr, "ADR: launch %lu %s trace=%d window=%d pushed=%llu received=%lu\n", id,
                name, trace, window_open, pushed_total(), received);
}

// After a traced launch: wait for it and flush the channels, so its records are all received
// before the next launch (the flush kernel pushes what is left in the buffer).
static void after_launch() {
    if (!last_launch_traced) return;
    last_launch_traced = false;
    cudaDeviceSynchronize();
    if (warp_mode) {  // copy the launch's warp table out; entries of warps that ran
        CTXstate* cs = ctx_state_map.begin()->second;
        std::vector<adr_warp_t> host(warp_launch.n);
        cudaMemcpy(host.data(), cs->table, warp_launch.n * sizeof(adr_warp_t),
                   cudaMemcpyDeviceToHost);
        std::lock_guard<std::mutex> g(fp_mutex);
        unsigned gx = warp_launch.grid[0], gy = warp_launch.grid[1];
        for (unsigned long long i = 0; i < warp_launch.n; i++) {
            if (!host[i].started) continue;
            unsigned long long b = i / warp_launch.wpb;
            warps.push_back({warp_launch.id,
                             {(unsigned)(b % gx), (unsigned)((b / gx) % gy), (unsigned)(b / gx / gy)},
                             (unsigned)(i % warp_launch.wpb), host[i]});
            warp_records[warp_launch.id]++;
        }
        return;
    }
    for (auto& kv : ctx_state_map) {
        void* args[] = {&kv.second->channel_dev};
        nvbit_launch_kernel(kv.first, kv.second->flush_channel_func, 1, 1, 1, 1, 1, 1, 0,
                            nullptr, args, nullptr);
    }
    cudaDeviceSynchronize();
}

static void log_alloc(const char* event, const char* api, uint64_t ptr, uint64_t size,
                      uint64_t handle) {
    fprintf(alloc_csv, "%ld,%s,%s,%lu,%lu,%lu\n", now_ns(), event, api, ptr, size, handle);
    fflush(alloc_csv);
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char* name,
                         void* params, CUresult* pStatus) {
    std::lock_guard<std::recursive_mutex> ev(cuda_event_mutex);
    if (skip_callback_flag) return;
    if (ctx_state_map.find(ctx) == ctx_state_map.end()) return;
    skip_callback_flag = true;
    std::lock_guard<std::recursive_mutex> g(mutex);
    bool ok = is_exit && pStatus && *pStatus == CUDA_SUCCESS;
    switch (cbid) {
        case API_CUDA_cuLaunchKernel_ptsz:
        case API_CUDA_cuLaunchKernel:
        case API_CUDA_cuLaunchCooperativeKernel:
        case API_CUDA_cuLaunchCooperativeKernel_ptsz: {
            auto* p = (cuLaunchKernel_params*)params;
            cudaStreamCaptureStatus st;
            cudaStreamIsCapturing(p->hStream, &st);
            if (st == cudaStreamCaptureStatusActive) break;
            if (!is_exit)
                on_launch(ctx, p->f, p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX,
                          p->blockDimY, p->blockDimZ, p->hStream);
            else
                after_launch();
        } break;
        case API_CUDA_cuLaunchKernelEx:
        case API_CUDA_cuLaunchKernelEx_ptsz: {
            auto* p = (cuLaunchKernelEx_params*)params;
            cudaStreamCaptureStatus st;
            cudaStreamIsCapturing(p->config->hStream, &st);
            if (st == cudaStreamCaptureStatusActive) break;
            if (!is_exit)
                on_launch(ctx, p->f, p->config->gridDimX, p->config->gridDimY,
                          p->config->gridDimZ, p->config->blockDimX, p->config->blockDimY,
                          p->config->blockDimZ, p->config->hStream);
            else
                after_launch();
        } break;
        case API_CUDA_cuMemAlloc_v2:
            if (ok) { auto* p = (cuMemAlloc_v2_params*)params; log_alloc("alloc", name, *p->dptr, p->bytesize, 0); }
            break;
        case API_CUDA_cuMemAllocAsync:
            if (ok) { auto* p = (cuMemAllocAsync_params*)params; log_alloc("alloc", name, *p->dptr, p->bytesize, 0); }
            break;
        case API_CUDA_cuMemAllocFromPoolAsync:
            if (ok) { auto* p = (cuMemAllocFromPoolAsync_params*)params; log_alloc("alloc", name, *p->dptr, p->bytesize, 0); }
            break;
        case API_CUDA_cuMemAllocManaged:
            if (ok) { auto* p = (cuMemAllocManaged_params*)params; log_alloc("alloc", name, *p->dptr, p->bytesize, 0); }
            break;
        case API_CUDA_cuMemAllocPitch_v2:
            if (ok) { auto* p = (cuMemAllocPitch_v2_params*)params; log_alloc("alloc", name, *p->dptr, (uint64_t)*p->pPitch * p->Height, 0); }
            break;
        case API_CUDA_cuMemFree_v2:
            if (!is_exit) { auto* p = (cuMemFree_v2_params*)params; log_alloc("free", name, p->dptr, 0, 0); }
            break;
        case API_CUDA_cuMemFreeAsync:
            if (!is_exit) { auto* p = (cuMemFreeAsync_params*)params; log_alloc("free", name, p->dptr, 0, 0); }
            break;
        case API_CUDA_cuMemCreate:
            if (ok) { auto* p = (cuMemCreate_params*)params; log_alloc("create", name, 0, p->size, (uint64_t)*p->handle); }
            break;
        case API_CUDA_cuMemRelease:
            if (!is_exit) { auto* p = (cuMemRelease_params*)params; log_alloc("release", name, 0, 0, (uint64_t)p->handle); }
            break;
        case API_CUDA_cuMemMap:
            if (ok) { auto* p = (cuMemMap_params*)params; log_alloc("map", name, p->ptr, p->size, (uint64_t)p->handle); }
            break;
        case API_CUDA_cuMemUnmap:
            if (!is_exit) { auto* p = (cuMemUnmap_params*)params; log_alloc("unmap", name, p->ptr, p->size, 0); }
            break;
        case API_CUDA_cuMemAddressReserve:
            if (ok) { auto* p = (cuMemAddressReserve_params*)params; log_alloc("reserve", name, *p->ptr, p->size, 0); }
            break;
        case API_CUDA_cuMemAddressFree:
            if (!is_exit) { auto* p = (cuMemAddressFree_params*)params; log_alloc("address_free", name, p->ptr, p->size, 0); }
            break;
        default:
            break;
    }
    skip_callback_flag = false;
}

void nvbit_at_graph_node_launch(CUcontext ctx, CUfunction func, CUstream stream,
                                uint64_t launch_handle) {
    std::lock_guard<std::recursive_mutex> g(mutex);
    if (window_open) graph_nodes_while_armed++;
    nvbit_set_at_launch(ctx, func, next_launch_id++, stream, launch_handle);
}

void* recv_thread_fun(void* args) {
    CUcontext ctx = (CUcontext)args;
    mutex.lock();
    CTXstate* cs = ctx_state_map[ctx];
    ChannelHost* ch = &cs->channel_host;
    mutex.unlock();
    char* buf = (char*)malloc(CHANNEL_SIZE);
    while (cs->recv_thread_done == RecvThreadState::WORKING) {
        uint32_t n = ch->recv(buf, CHANNEL_SIZE);
        if (n == 0) continue;
        std::lock_guard<std::mutex> gi(instr_mutex);
        std::lock_guard<std::mutex> g(fp_mutex);
        uint32_t off = 0;
        while (off < n) {
            adr_access_t* a = (adr_access_t*)&buf[off];  // the header is common to all sizes
            bool window = a->instr_id & ADR_WINDOW;
            off += window ? sizeof(adr_window_t) : sizeof(adr_access_t);
            received++;
            const InstrInfo& in = instrs[a->instr_id & ~ADR_WINDOW];
            uint64_t size = in.size > 0 ? (uint64_t)in.size : 1;
            bool is_write = in.store, is_read = in.load || !in.store;
            Footprint& fp = footprints[a->launch_id];
            fp.records++;
            fp.lanes += __builtin_popcount(a->active_mask);
            auto set = [&](uint64_t sec) {
                Page* pg = fp.page(sec >> 11);
                uint64_t bit = 1ull << (sec & 63);
                int word = (sec >> 6) & 31;
                if (is_read) pg->r[word] |= bit;
                if (is_write) pg->w[word] |= bit;
            };
            auto mark = [&](uint64_t lo, uint64_t hi) {  // bytes [lo, hi)
                for (uint64_t sec = lo / sector; sec <= (hi - 1) / sector; sec++) set(sec);
            };
            if (window) {
                adr_window_t* w = (adr_window_t*)a;
                for (uint64_t b = w->sectors; b; b &= b - 1) set(w->base_sector + __builtin_ctzll(b));
                window_records++;
                continue;
            }
            for (int i = 0; i < 32; i++)
                if (a->active_mask & (1u << i)) mark(a->addrs[i], a->addrs[i] + size);
        }
        int64_t t = now_ns();
        if (t - last_progress > 10000000000LL) {
            if (last_progress)
                fprintf(stderr, "ADR: progress %lu records received (%lu as sector windows), %.2f M/s\n",
                        received, window_records,
                        (received - received_at_progress) / ((t - last_progress) / 1e9) / 1e6);
            last_progress = t;
            received_at_progress = received;
        }
    }
    free(buf);
    cs->recv_thread_done = RecvThreadState::FINISHED;
    return NULL;
}

void nvbit_at_ctx_init(CUcontext ctx) {
    std::lock_guard<std::recursive_mutex> g(mutex);
    CTXstate* cs = new CTXstate;
    ctx_state_map[ctx] = cs;
    nvbit_load_tool_module(ctx, (const void*)flush_channel_bin, &cs->tool_module);
    nvbit_find_function_by_name(ctx, cs->tool_module, "flush_channel", &cs->flush_channel_func);
}

void nvbit_tool_init(CUcontext ctx) {
    std::lock_guard<std::recursive_mutex> g(mutex);
    CTXstate* cs = ctx_state_map[ctx];
    cs->recv_thread_done = RecvThreadState::WORKING;
    cudaMallocManaged(&cs->channel_dev, sizeof(ChannelDev));
    cudaMallocManaged(&cs->pushed, sizeof(unsigned long long));
    *cs->pushed = 0;
    cudaMallocManaged(&cs->gate, sizeof(int));
    *cs->gate = 0;
    cudaMalloc(&cs->desc, sizeof(adr_warp_desc_t));
    adr_warp_desc_t d = {nullptr, 0, 0, 0};
    cudaMemcpy(cs->desc, &d, sizeof(d), cudaMemcpyHostToDevice);
    cs->channel_host.init((int)ctx_state_map.size() - 1, CHANNEL_SIZE, cs->channel_dev,
                          recv_thread_fun, ctx);
    nvbit_set_tool_thread(cs->channel_host.get_thread_id());
}

void nvbit_at_ctx_term(CUcontext ctx) {
    std::lock_guard<std::recursive_mutex> g(mutex);
    skip_callback_flag = true;
    if (window_open) close_window("context ended");
    CTXstate* cs = ctx_state_map[ctx];
    // records received outside every window would mean a launch ran instrumented while not
    // traced (it should be 0; the windows' records_received sum to the total otherwise)
    fprintf(stderr, "ADR: process total %lu records received, %lu in windows\n", received,
            received_in_windows);
    if (cs->recv_thread_done != RecvThreadState::INIT) {
        cs->recv_thread_done = RecvThreadState::STOP;
        while (cs->recv_thread_done != RecvThreadState::FINISHED);
    }
    cs->channel_host.destroy(false);
    cudaFree(cs->channel_dev);
    cudaFree(cs->pushed);
    cudaFree(cs->gate);
    cudaFree(cs->desc);
    if (cs->table) cudaFree(cs->table);
    skip_callback_flag = false;
    delete cs;
    ctx_state_map.erase(ctx);
}

void nvbit_at_term() {
    if (alloc_csv) fclose(alloc_csv);
}
