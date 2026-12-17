//
// nvgl_opencl_proxy.cpp
// NVGLDriver - Native zero-Metal OpenCL 1.2 runtime & Turing+ compute dispatch
// Directly over NVGeForce.kext + GPUCompiler.framework + nvair2nir + Mesa NAK
//

#include "nvgl/nvgl_cl_compiler.h"
#include "nvgl/nvgl_internal.h"

#include <mach/mach_time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

// ============================================================================
// Exact macOS OpenCL.framework GLD ABI Structs (verified from abi_spec.md)
// ============================================================================

struct GLDQueueStateRec {
    uint32_t flags;     // +0x00: bit 0 (0x1) = CL_QUEUE_PROFILING_ENABLE
    uint32_t priority;  // +0x04: 0 = low, 1 = normal
    uint32_t reserved;  // +0x08
};

struct GLDBufferImageRegionRec {
    size_t width;        // +0x00 (bytes for buffer copy/fill)
    size_t height;       // +0x08
    size_t depth;        // +0x10
    size_t elem_size;    // +0x18
    size_t row_pitch;    // +0x20
    size_t slice_pitch;  // +0x28
    size_t byte_offset;  // +0x30
    size_t count;        // +0x38
};
static_assert(sizeof(GLDBufferImageRegionRec) == 0x40, "GLDBufferImageRegionRec must be 0x40 bytes");

struct GLDTextureImageRegionRec {
    size_t width;     // +0x00
    size_t height;    // +0x08
    size_t depth;     // +0x10
    size_t origin_x;  // +0x18
    size_t origin_y;  // +0x20
    size_t origin_z;  // +0x28
};
static_assert(sizeof(GLDTextureImageRegionRec) == 0x30, "GLDTextureImageRegionRec must be 0x30 bytes");

struct GLDTextureComputeViewRec {
    NVGLTextureRec *texture;  // +0x00
    uint32_t mip_level;       // +0x08
    uint32_t slice;           // +0x0c
};
static_assert(sizeof(GLDTextureComputeViewRec) == 0x10, "GLDTextureComputeViewRec must be 0x10 bytes");

struct GLDProgramKernelInfoRec {
    char *name;           // +0x00
    uint64_t num_args;    // +0x08
    uint64_t *arg_flags;  // +0x10
    uint64_t *arg_sizes;  // +0x18
};
static_assert(sizeof(GLDProgramKernelInfoRec) == 0x20, "GLDProgramKernelInfoRec must be 0x20 bytes");

struct GLDComputeProgramConfigRec {
    void *binary_data;                 // +0x00
    GLDProgramKernelInfoRec *kernels;  // +0x08
    size_t binary_size;                // +0x10
    uint32_t binary_type;              // +0x18
    uint32_t num_kernels;              // +0x1c
    CFArrayRef kernel_names;           // +0x20
    char *build_log;                   // +0x28
};
static_assert(sizeof(GLDComputeProgramConfigRec) == 0x30, "GLDComputeProgramConfigRec must be 0x30 bytes");

struct GLDComputeModuleConfigRec {
    void *binary_data;     // +0x00
    size_t binary_size;    // +0x08
    uint32_t binary_type;  // +0x10 (1=COMPILED_OBJECT, 2=LIBRARY)
    uint32_t pad;          // +0x14
    char *build_log;       // +0x18
};
static_assert(sizeof(GLDComputeModuleConfigRec) == 0x20, "GLDComputeModuleConfigRec must be 0x20 bytes");

struct GLDKernelStateRec {
    const char *kernel_name;  // +0x00
};

struct GLDKernelConfigRec {
    uint64_t num_args;                    // +0x00
    uint64_t *arg_sizes;                  // +0x08
    uint32_t *arg_flags;                  // +0x10
    size_t max_work_group_size;           // +0x18 (MUST BE > 0)
    uint64_t local_mem_size;              // +0x20
    uint64_t reserved_28;                 // +0x28
    uint64_t private_mem_size;            // +0x30
    size_t preferred_wg_multiple;         // +0x38
    size_t compile_work_group_size[3];    // +0x40..+0x57
    CFArrayRef arg_names;                 // +0x58
    CFArrayRef arg_type_names;            // +0x60
};
static_assert(sizeof(GLDKernelConfigRec) == 0x68, "GLDKernelConfigRec must be 0x68 bytes");

// ============================================================================
// Constants & Small Utilities
// ============================================================================

constexpr int kGLDErrBuildFail = 0x271e;
constexpr int kGLDErrInvalidBin = 0x2718;

constexpr uint32_t kClRingSlots = 4u;
constexpr size_t kPushBufBytes = 2u * 1024u * 1024u;
constexpr size_t kQmdBufBytes = 1u * 1024u * 1024u;
constexpr size_t kCbufBufBytes = 4u * 1024u * 1024u;
constexpr uint32_t kTicPoolCount = 4096u;
constexpr uint32_t kTscPoolCount = 512u;
constexpr uint32_t kTicHtSize = 8192u;
constexpr uint32_t kTscHtSize = 1024u;
constexpr size_t kZeroPageBytes = 4096u;
constexpr size_t kClStageBufBytes = 8u * 1024u * 1024u;
constexpr size_t kClShaderSlabBytes = 4u * 1024u * 1024u;
constexpr uint32_t kMaxBatchOps = 256u;
constexpr uint32_t kSubmitFlagsComputeBase = NVMTL_SUBMIT_FLAG_EXPLICIT_COH | NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
constexpr uint32_t kSubmitFlagsCompute =
    kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ | NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;

inline uint8_t rd_u8(const void *p, size_t off) {
    return *(reinterpret_cast<const uint8_t *>(p) + off);
}
inline uint32_t rd_u32(const void *p, size_t off) {
    uint32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t *>(p) + off, sizeof(v));
    return v;
}
inline uint64_t rd_u64(const void *p, size_t off) {
    uint64_t v = 0;
    std::memcpy(&v, reinterpret_cast<const uint8_t *>(p) + off, sizeof(v));
    return v;
}
inline void *rd_ptr(const void *p, size_t off) {
    void *v = nullptr;
    std::memcpy(&v, reinterpret_cast<const uint8_t *>(p) + off, sizeof(v));
    return v;
}

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

inline bool is_metallib_magic(const void *p, size_t len) {
    if (!p || len < 4u) return false;
    return std::memcmp(p, "MTLB", 4u) == 0;
}

inline bool is_bitcode_magic(const void *p, size_t len) {
    if (!p || len < 4u) return false;
    const auto *b = reinterpret_cast<const uint8_t *>(p);
    return (b[0] == 'B' && b[1] == 'C' && b[2] == 0xc0u && b[3] == 0xdeu) ||
           (b[0] == 0xdeu && b[1] == 0xc0u && b[2] == 0x17u && b[3] == 0x0bu);
}

char *dup_cstr(const char *s) {
    if (!s) return nullptr;
    const size_t n = std::strlen(s);
    char *p = static_cast<char *>(std::malloc(n + 1u));
    if (p) {
        std::memcpy(p, s, n + 1u);
    }
    return p;
}

struct ScopedMutex {
    pthread_mutex_t *m;
    explicit ScopedMutex(pthread_mutex_t *mtx) : m(mtx) { pthread_mutex_lock(m); }
    ~ScopedMutex() { pthread_mutex_unlock(m); }
    ScopedMutex(const ScopedMutex &) = delete;
    ScopedMutex &operator=(const ScopedMutex &) = delete;
};

// ============================================================================
// Resource Tracking & VA-Range Compute Hazard State
// ============================================================================

struct BufTrackList {
    const NVGLBuffer *bufs[480] {};
    uint32_t count = 0;
    bool has_sysmem = false;

    void clear() {
        count = 0;
        has_sysmem = false;
    }

    void add(const NVGLBuffer *b) {
        if (!b || !b->ioaccel_res || count >= 480u) return;
        if (!b->is_vram) {
            has_sysmem = true;
        }
        const uint32_t rid = b->resource_id;
        for (uint32_t i = 0; i < count; ++i) {
            if (bufs[i]->resource_id == rid) return;
        }
        bufs[count++] = b;
    }
};

struct CLVaRange {
    uint64_t start;
    uint64_t end;
};

struct CLVaRangeSet {
    static constexpr uint32_t kCap = 128u;
    CLVaRange items[kCap] {};
    uint32_t count = 0u;

    void clear() { count = 0u; }
    bool empty() const { return count == 0u; }

    void add(uint64_t va, uint64_t len) {
        if (va == 0ull || len == 0ull) return;
        uint64_t s = va;
        uint64_t e = (UINT64_MAX - va < len) ? UINT64_MAX : (va + len);
        // Coalesce with any overlapping or adjacent existing intervals so the set stays compact & sound.
        uint32_t w = 0u;
        for (uint32_t i = 0; i < count; ++i) {
            if (items[i].end >= s && items[i].start <= e) {
                s = std::min(s, items[i].start);
                e = std::max(e, items[i].end);
            } else {
                items[w++] = items[i];
            }
        }
        count = w;
        if (count < kCap) {
            items[count++] = {s, e};
        } else {
            // Conservative sound collapse of all intervals into one bounding [min_start, max_end] range.
            for (uint32_t i = 0; i < count; ++i) {
                s = std::min(s, items[i].start);
                e = std::max(e, items[i].end);
            }
            items[0] = {s, e};
            count = 1u;
        }
    }

    bool overlaps(const CLVaRange &r) const {
        if (r.start >= r.end) return false;
        for (uint32_t i = 0; i < count; ++i) {
            if (r.start < items[i].end && items[i].start < r.end) return true;
        }
        return false;
    }

    bool overlaps_arr(const CLVaRange *arr, uint32_t n) const {
        for (uint32_t i = 0; i < n; ++i) {
            if (overlaps(arr[i])) return true;
        }
        return false;
    }
};

struct CLComputeHazardState {
    CLVaRangeSet written_ranges {};
    CLVaRangeSet read_ranges {};
    CLVaRangeSet dirty_const_ranges {};
    bool has_dispatched = false;
    bool wrote_any_tex = false;
    bool last_was_copy = false;

    void reset_after_barrier(bool inv_const) {
        written_ranges.clear();
        read_ranges.clear();
        has_dispatched = false;
        wrote_any_tex = false;
        last_was_copy = false;
        if (inv_const) {
            dirty_const_ranges.clear();
        }
    }

    void reset_all() {
        reset_after_barrier(true);
    }
};

inline uint32_t hash_desc_32b(const uint32_t words[8]) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < 8; ++i) {
        h ^= words[i];
        h *= 16777619u;
    }
    return h ^ (h >> 16u);
}

// ============================================================================
// Internal Driver Objects (Queues, Modules, Programs, Kernels)
// ============================================================================

struct NVGLCLRingSlot {
    NVGLBuffer push_buf {};
    NVGLBuffer qmd_buf {};
    NVGLBuffer cbuf_buf {};
    uint64_t seq = 0ull;
};

struct NVGLCLQueueRec {
    NVGLShareGroupRec *sg = nullptr;
    NVGLDeviceRec *dev = nullptr;
    NVGLCommandQueue *ioq = nullptr;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    uint32_t flags = 0;
    uint32_t priority = 1;

    // 4-slot async command/QMD/cbuf rings (eliminates mid-workload GPU pipeline drain stalls)
    NVGLCLRingSlot rings[kClRingSlots] {};
    uint32_t cur_ring = 0u;

    NVGLBuffer tic_pool {};
    NVGLBuffer tsc_pool {};
    NVGLBuffer slm_buf {};
    NVGLBuffer zero_page {};
    NVMTLRootCbuf empty_root {};

    // Deduplicated TIC/TSC caches (eliminates per-dispatch TIC/TSC cache invalidation & wrap stalls)
    uint16_t tic_ht[kTicHtSize] {};
    uint16_t tsc_ht[kTscHtSize] {};

    // Persistent 2-slot 4 MiB WC upload + 2-slot 4 MiB WB download ping-pong staging buffers
    NVGLBuffer up_stage_buf[2] {};
    uint64_t up_stage_seq[2] = {0ull, 0ull};
    uint32_t up_stage_next = 0u;
    NVGLBuffer dn_stage_buf[2] {};
    uint64_t dn_stage_seq[2] = {0ull, 0ull};
    uint32_t dn_stage_next = 0u;

    // Reusable image staging buffer (avoids kernel IOAccelResource alloc/free for large >16 MiB images)
    NVGLBuffer img_stage_buf {};
    uint64_t img_stage_seq = 0ull;

    NVGLBuffer &cur_push() { return rings[cur_ring].push_buf; }
    NVGLBuffer &cur_qmd() { return rings[cur_ring].qmd_buf; }
    NVGLBuffer &cur_cbuf() { return rings[cur_ring].cbuf_buf; }

    bool channel_initialized = false;
    uint32_t channel_reset_gen = 0;
    uint64_t slm_per_warp = 0;
    uint64_t slm_per_tpc = 0;
    uint64_t emitted_slm_va = 0;
    uint64_t emitted_slm_per_tpc = 0;
    uint64_t last_seq = 0;

    size_t push_off = 0;
    size_t qmd_off = 0;
    size_t cbuf_off = 0;
    uint32_t tic_next = 1;
    uint32_t tsc_next = 1;

    bool need_icache_inval = true;
    bool need_tic_inval = true;
    bool need_tsc_inval = true;
    uint64_t last_code_gen = 0;

    // Open compute/copy command batch state
    bool batch_active = false;
    std::atomic<bool> batch_active_atomic {false};
    NVMTLPushBuf batch_pb {};
    size_t batch_push_start = 0;
    uint32_t batch_ops = 0;
    bool batch_has_compute = false;
    bool batch_prologued = false;
    BufTrackList batch_reads {};
    BufTrackList batch_writes {};
    CLComputeHazardState hazards {};

    // Deferred retirement list for transient staging buffers
    std::vector<std::pair<uint64_t, NVGLBuffer>> retired_bufs;
};

std::atomic<uint64_t> g_cl_code_gen {1u};

struct NVGLCLCompiledVariant {
    std::string kernel_name;
    uint16_t wg_ov[3] = {0, 0, 0};
    bool nonuniform = false;
    bool disable_smem_scratch = false;
    uint16_t max_threads_override = 0;
    bool zero_global_offset = true;

    NVAirShaderResult *res = nullptr;
    uint32_t hw_cbuf_slot_mask = 0u;
    uint32_t hw_cbuf_req_bytes[NV_ROOT_CBUF_MAX_BUFFERS] {};
    bool has_any_image = false;
    bool has_packed_scalars = false;
    uint32_t packed_scalars_bytes = 0u;

    pthread_mutex_t upload_lock = PTHREAD_MUTEX_INITIALIZER;
    std::atomic<bool> uploaded {false};
    bool is_slab_backed = false;
    NVGLBuffer code_buf {};
    uint64_t code_va = 0;
    NVGLBuffer rodata_buf {};
    uint64_t rodata_va = 0;

    ~NVGLCLCompiledVariant() {
        if (!is_slab_backed) {
            if (code_buf.ioaccel_res) {
                nvgl_buffer_free(&code_buf);
            }
            if (rodata_buf.ioaccel_res) {
                nvgl_buffer_free(&rodata_buf);
            }
        }
        if (res) {
            nvair_result_destroy(res);
            res = nullptr;
        }
        pthread_mutex_destroy(&upload_lock);
    }
};

struct NVGLCLSpecDecision {
    std::string kernel_name;
    uint16_t wg_ov[3] = {0, 0, 0};
    std::shared_ptr<NVGLCLCompiledVariant> variant; // nullptr = evaluated and rejected
};

struct NVGLCLProgramVariantCache {
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    std::vector<std::shared_ptr<NVGLCLCompiledVariant>> variants;
    std::vector<NVGLCLSpecDecision> spec_decisions;

    ~NVGLCLProgramVariantCache() {
        spec_decisions.clear();
        variants.clear();
        pthread_mutex_destroy(&lock);
    }
};

struct NVGLCLModuleRec {
    NVGLShareGroupRec *sg = nullptr;
    GLDComputeModuleConfigRec *cfg = nullptr;
    std::vector<uint8_t> bin_data;
    uint32_t bin_type = 0;
    char *build_log = nullptr;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

struct NVGLCLProgramRec {
    NVGLShareGroupRec *sg = nullptr;
    GLDComputeProgramConfigRec *cfg = nullptr;
    std::shared_ptr<std::vector<uint8_t>> mtlb;
    std::shared_ptr<NVGLCLProgramVariantCache> var_cache;
    NVGLCLKernelInfo *kernels = nullptr;
    uint32_t num_kernels = 0;
    GLDProgramKernelInfoRec *gld_kernels = nullptr;
    CFArrayRef kernel_names = nullptr;
    char *build_log = nullptr;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

// OpenCL negative cl_int error codes required by OpenCL.framework for queue-execution exports
// (gldExecuteKernel, gldExecuteNativeKernel, gldCopy*WithQueue bypass cglErrorToCLError and pass
// the return code raw into updateEventStatus, which compares new_status < 3 signed!).
constexpr int kCLErrOutOfResources = -5;
constexpr int kCLErrOutOfHostMem = -6;
constexpr int kCLErrInvalidValue = -30;
constexpr int kCLErrInvalidWorkGroupSize = -54;

struct NVGLCLPerfCounters {
    std::atomic<uint64_t> dispatches {0};
    std::atomic<uint64_t> batches {0};
    std::atomic<uint64_t> batch_ops_sum {0};
    std::atomic<uint64_t> compute_barriers {0};
    std::atomic<uint64_t> war_wfi_only {0};
    std::atomic<uint64_t> hw_cbuf_copies {0};
    std::atomic<uint64_t> inline_writes {0};
    std::atomic<uint64_t> inline_fills {0};
    std::atomic<uint64_t> ring_advances {0};
    std::atomic<uint64_t> spec_hits {0};
    std::atomic<uint64_t> spec_adopted {0};
    std::atomic<uint64_t> spec_rejected {0};
    std::atomic<uint64_t> flush_queue_calls {0};
};
NVGLCLPerfCounters g_cl_perf {};
const bool g_cl_stats_enabled = (std::getenv("NVGL_CL_STATS") != nullptr);

void dump_cl_perf_stats() {
    if (!g_cl_stats_enabled) return;
    const uint64_t b = g_cl_perf.batches.load();
    const uint64_t d = g_cl_perf.dispatches.load();
    std::fprintf(stderr,
                 "[NVGL_CL_STATS] dispatches=%llu batches=%llu (avg_ops=%.2f) barriers=%llu war_wfi=%llu "
                 "hw_cbuf_copies=%llu inline_writes=%llu inline_fills=%llu ring_adv=%llu "
                 "spec_adopted=%llu spec_rej=%llu spec_hits=%llu flush_q=%llu\n",
                 static_cast<unsigned long long>(d),
                 static_cast<unsigned long long>(b),
                 b ? static_cast<double>(g_cl_perf.batch_ops_sum.load()) / static_cast<double>(b) : 0.0,
                 static_cast<unsigned long long>(g_cl_perf.compute_barriers.load()),
                 static_cast<unsigned long long>(g_cl_perf.war_wfi_only.load()),
                 static_cast<unsigned long long>(g_cl_perf.hw_cbuf_copies.load()),
                 static_cast<unsigned long long>(g_cl_perf.inline_writes.load()),
                 static_cast<unsigned long long>(g_cl_perf.inline_fills.load()),
                 static_cast<unsigned long long>(g_cl_perf.ring_advances.load()),
                 static_cast<unsigned long long>(g_cl_perf.spec_adopted.load()),
                 static_cast<unsigned long long>(g_cl_perf.spec_rejected.load()),
                 static_cast<unsigned long long>(g_cl_perf.spec_hits.load()),
                 static_cast<unsigned long long>(g_cl_perf.flush_queue_calls.load()));
}
struct NVGLCLPerfDumper {
    ~NVGLCLPerfDumper() { dump_cl_perf_stats(); }
} g_cl_perf_dumper;

struct NVGLCLKernelRec {
    NVGLShareGroupRec *sg = nullptr;
    NVGLCLProgramRec *prog = nullptr;
    std::shared_ptr<std::vector<uint8_t>> mtlb;
    std::shared_ptr<NVGLCLProgramVariantCache> var_cache;
    std::shared_ptr<NVGLCLCompiledVariant> default_var;
    std::shared_ptr<NVGLCLCompiledVariant> nonuniform_var;
    std::shared_ptr<NVGLCLCompiledVariant> single_warp_var;
    // Lock-free write-once workgroup-size specialization table (evaluated on first encounter during warmup/autotuner)
    struct SpecSlot {
        uint16_t lsize[3] {0, 0, 0};
        std::shared_ptr<NVGLCLCompiledVariant> var;
    };
    static constexpr uint32_t kMaxSpecSlots = 8u;
    std::atomic<uint32_t> spec_count {0u};
    SpecSlot spec_slots[kMaxSpecSlots] {};
    uint64_t scalar_arg_mask = 0ull;
    NVGLCLKernelInfo info {};
    GLDKernelConfigRec *cfg = nullptr;

    uint64_t *owned_arg_sizes = nullptr;
    uint32_t *owned_arg_flags = nullptr;
    CFArrayRef owned_arg_names = nullptr;
    CFArrayRef owned_arg_type_names = nullptr;
    size_t max_wg_size = 1024u;
    bool has_local_args = false;

    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
};

// ============================================================================
// Queue Hardware Ring, Batching, Channel Init, SLM & Pipelined Staging Helpers
// ============================================================================

void cl_queue_reset_tic_tsc_locked(NVGLCLQueueRec *q) {
    q->tic_next = 1u;
    q->tsc_next = 1u;
    std::memset(q->tic_ht, 0, sizeof(q->tic_ht));
    std::memset(q->tsc_ht, 0, sizeof(q->tsc_ht));
    q->need_tic_inval = true;
    q->need_tsc_inval = true;
}

void cl_queue_reset_ring_cursors_locked(NVGLCLQueueRec *q) {
    q->push_off = 0;
    q->qmd_off = 0;
    q->cbuf_off = 0;
}

void cl_queue_reclaim_retired_locked(NVGLCLQueueRec *q, bool force_all) {
    if (!q || !q->dev || q->retired_bufs.empty()) return;
    const uint64_t done = force_all ? UINT64_MAX : nvgl_queue_get_completed_seq(q->ioq);
    size_t dst = 0;
    for (size_t i = 0; i < q->retired_bufs.size(); ++i) {
        if (q->retired_bufs[i].first <= done) {
            nvgl_device_pool_recycle(q->dev, q->retired_bufs[i].second);
        } else {
            if (dst != i) q->retired_bufs[dst] = q->retired_bufs[i];
            ++dst;
        }
    }
    q->retired_bufs.resize(dst);
}

bool cl_queue_flush_batch_locked(NVGLCLQueueRec *q) {
    if (!q || !q->batch_active) return true;
    // Kernel emitBarrierAndStamp already issues WFI at end of every submission, and the next batch's
    // cb_prologue_compute invalidates L1/TEX/CONST caches. Only flush copy barrier if batch ended on CE.
    if (q->hazards.last_was_copy) {
        nvmtl_emit_copy_barrier(&q->dev->hw_info, &q->batch_pb);
    }
    const size_t dw = nvmtl_push_dwords(&q->batch_pb);
    bool ok = true;
    if (dw > 0u) {
        if (__builtin_expect(g_cl_stats_enabled, 0)) {
            g_cl_perf.batches.fetch_add(1u, std::memory_order_relaxed);
            g_cl_perf.batch_ops_sum.fetch_add(q->batch_ops, std::memory_order_relaxed);
        }
        uint32_t sflags = kSubmitFlagsComputeBase;
        if (q->batch_reads.has_sysmem) sflags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
        if (q->batch_writes.has_sysmem) sflags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
        NVMTLGpfifoWireEntry entry {q->batch_pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
        const uint64_t seq = nvgl_queue_submit_async(q->ioq,
                                                     &entry,
                                                     1u,
                                                     q->batch_reads.bufs,
                                                     q->batch_reads.count,
                                                     q->batch_writes.bufs,
                                                     q->batch_writes.count,
                                                     sflags);
        if (seq != 0ull) {
            q->last_seq = seq;
            q->rings[q->cur_ring].seq = seq;
        } else {
            q->last_seq = q->last_seq + 1ull;
            ok = false;
        }
        q->push_off = q->batch_push_start + align_up(dw * sizeof(uint32_t), 64u);
    }
    q->batch_active = false;
    q->batch_active_atomic.store(false, std::memory_order_release);
    q->batch_ops = 0u;
    q->batch_has_compute = false;
    q->batch_prologued = false;
    q->batch_reads.clear();
    q->batch_writes.clear();
    q->hazards.reset_all();
    cl_queue_reclaim_retired_locked(q, false);
    return ok;
}

void cl_queue_open_batch_locked(NVGLCLQueueRec *q, bool emit_compute_prologue) {
    NVGLBuffer &pbuf = q->cur_push();
    NVGLBuffer &qbuf = q->cur_qmd();
    NVGLBuffer &cbuf = q->cur_cbuf();
    q->batch_push_start = q->push_off;
    nvmtl_push_init(&q->batch_pb,
                    reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                    (pbuf.size - q->push_off) / sizeof(uint32_t),
                    pbuf.gpu_va + q->push_off);
    q->batch_active = true;
    q->batch_active_atomic.store(true, std::memory_order_release);
    q->batch_ops = 0u;
    q->batch_has_compute = false;
    q->batch_prologued = false;
    q->batch_reads.clear();
    q->batch_writes.clear();
    q->hazards.reset_all();
    q->batch_reads.add(&pbuf);
    q->batch_reads.add(&qbuf);
    q->batch_reads.add(&cbuf);
    q->batch_reads.add(&q->tic_pool);
    q->batch_reads.add(&q->tsc_pool);
    q->batch_reads.add(&q->zero_page);
    if (q->slm_buf.ioaccel_res) q->batch_writes.add(&q->slm_buf);
    if (emit_compute_prologue) {
        const uint64_t cur_code_gen = g_cl_code_gen.load(std::memory_order_acquire);
        const bool inval_icache = q->need_icache_inval || (q->last_code_gen != cur_code_gen);
        nvmtl_emit_cb_prologue_compute(&q->dev->hw_info,
                                       &q->batch_pb,
                                       true,
                                       true,
                                       true,
                                       inval_icache,
                                       q->need_tic_inval,
                                       q->need_tsc_inval);
        q->need_icache_inval = false;
        q->last_code_gen = cur_code_gen;
        q->need_tic_inval = false;
        q->need_tsc_inval = false;
        q->batch_prologued = true;
    }
}

bool cl_queue_wait_idle_locked(NVGLCLQueueRec *q) {
    if (!q) return true;
    cl_queue_flush_batch_locked(q);
    bool ok = true;
    if (q->ioq) {
        ok = nvgl_queue_wait_idle(q->ioq);
    }
    if (ok) {
        cl_queue_reset_ring_cursors_locked(q);
        for (uint32_t i = 0; i < kClRingSlots; ++i) q->rings[i].seq = 0ull;
        q->up_stage_seq[0] = q->up_stage_seq[1] = 0ull;
        q->dn_stage_seq[0] = q->dn_stage_seq[1] = 0ull;
        q->img_stage_seq = 0ull;
        cl_queue_reclaim_retired_locked(q, true);
    }
    return ok;
}

bool cl_queue_advance_ring_locked(NVGLCLQueueRec *q) {
    if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.ring_advances.fetch_add(1u, std::memory_order_relaxed);
    if (!cl_queue_flush_batch_locked(q)) {
        return false;
    }
    const uint32_t next = (q->cur_ring + 1u) % kClRingSlots;
    const uint64_t wait_s = q->rings[next].seq;
    if (wait_s != 0ull && q->ioq) {
        if (!nvgl_queue_wait_seq(q->ioq, wait_s)) {
            return false;
        }
        q->rings[next].seq = 0ull;
    }
    q->cur_ring = next;
    cl_queue_reset_ring_cursors_locked(q);
    cl_queue_reclaim_retired_locked(q, false);
    return true;
}

bool cl_queue_ensure_space_locked(NVGLCLQueueRec *q,
                                  size_t push_bytes,
                                  size_t qmd_bytes,
                                  size_t cbuf_bytes,
                                  uint32_t tic_slots,
                                  uint32_t tsc_slots) {
    const size_t push_need = align_up(push_bytes, 64u);
    const size_t qmd_need = align_up(qmd_bytes, 256u);
    const size_t cbuf_need = align_up(cbuf_bytes, 256u);

    // TIC/TSC overflow (rare thanks to deduplication + 4096/512 slots) requires draining GPU before reset.
    if (q->tic_next + tic_slots > kTicPoolCount || q->tsc_next + tsc_slots > kTscPoolCount) {
        if (!cl_queue_wait_idle_locked(q)) {
            return false;
        }
        cl_queue_reset_tic_tsc_locked(q);
    }

    const size_t push_cap = q->cur_push().size;
    const size_t qmd_cap = q->cur_qmd().size;
    const size_t cbuf_cap = q->cur_cbuf().size;

    if (q->batch_active) {
        const size_t cur_pb_bytes = nvmtl_push_dwords(&q->batch_pb) * sizeof(uint32_t);
        const size_t rem_pb_bytes =
            (q->batch_pb.limit > q->batch_pb.cur)
                ? static_cast<size_t>(q->batch_pb.limit - q->batch_pb.cur) * sizeof(uint32_t)
                : 0u;
        const bool ring_full =
            (rem_pb_bytes < push_need + 256u) ||
            (q->batch_push_start + cur_pb_bytes + push_need + 256u > push_cap) ||
            (q->qmd_off + qmd_need > qmd_cap) ||
            (q->cbuf_off + cbuf_need > cbuf_cap);
        if (ring_full) {
            return cl_queue_advance_ring_locked(q);
        }
        if (q->batch_ops >= kMaxBatchOps || q->batch_reads.count >= 400u || q->batch_writes.count >= 400u) {
            if (!cl_queue_flush_batch_locked(q)) {
                return false;
            }
        }
    }

    if (!q->batch_active &&
        (q->push_off + push_need + 256u > push_cap ||
         q->qmd_off + qmd_need > qmd_cap ||
         q->cbuf_off + cbuf_need > cbuf_cap)) {
        return cl_queue_advance_ring_locked(q);
    }
    return true;
}

bool cl_queue_alloc_slm_locked(NVGLCLQueueRec *q, size_t total_bytes) {
    if (total_bytes < 4096u) total_bytes = 4096u;
    if (q->slm_buf.ioaccel_res && q->slm_buf.size >= total_bytes) {
        return true;
    }
    if (q->slm_buf.ioaccel_res) {
        cl_queue_wait_idle_locked(q);
        nvgl_buffer_free(&q->slm_buf);
        std::memset(&q->slm_buf, 0, sizeof(q->slm_buf));
        q->emitted_slm_va = 0ull;
        q->emitted_slm_per_tpc = 0ull;
    }
    if (!nvgl_buffer_alloc(q->dev->ioaccel_dev, total_bytes, true, false, &q->slm_buf)) {
        if (!nvgl_buffer_alloc(q->dev->ioaccel_dev, total_bytes, false, false, &q->slm_buf)) {
            return false;
        }
    }
    return true;
}

bool cl_queue_ensure_channel_init_locked(NVGLCLQueueRec *q) {
    if (!q || !q->dev || !q->ioq) return false;
    const uint32_t cur_gen = nvgl_device_get_channel_reset_gen(q->dev->ioaccel_dev);
    if (__builtin_expect(q->channel_initialized && cur_gen == q->channel_reset_gen, 1)) {
        return true;
    }
    if (q->batch_active || q->push_off > 0) {
        cl_queue_wait_idle_locked(q);
    }

    uint64_t per_warp = 0, per_tpc = 0, total = 0;
    if (!nvmtl_compute_slm_layout(&q->dev->hw_info, 0u, 0u, &per_warp, &per_tpc, &total)) {
        return false;
    }
    if (!cl_queue_alloc_slm_locked(q, static_cast<size_t>(total))) {
        return false;
    }

    NVGLBuffer &pbuf = q->cur_push();
    NVMTLPushBuf pb {};
    nvmtl_push_init(&pb,
                    reinterpret_cast<uint32_t *>(pbuf.cpu_ptr),
                    pbuf.size / sizeof(uint32_t),
                    pbuf.gpu_va);

    if (!nvmtl_emit_compute_channel_init(&q->dev->hw_info,
                                         &pb,
                                         q->tic_pool.gpu_va,
                                         kTicPoolCount,
                                         q->tsc_pool.gpu_va,
                                         kTscPoolCount,
                                         q->slm_buf.gpu_va,
                                         q->slm_buf.size)) {
        NVGL_LOG("CL nvmtl_emit_compute_channel_init FAILED");
        return false;
    }

    NVMTLGpfifoWireEntry entry {};
    entry.gpu_va = pbuf.gpu_va;
    entry.dword_count = static_cast<uint32_t>(nvmtl_push_dwords(&pb));
    entry.flags = NVMTL_GPFIFO_FLAG_SYNC;

    const NVGLBuffer *reads[] = {&pbuf, &q->tic_pool, &q->tsc_pool, &q->zero_page};
    const NVGLBuffer *writes[] = {&q->slm_buf};
    const uint32_t init_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ |
                                (q->slm_buf.is_vram ? 0u : NVMTL_SUBMIT_FLAG_SYSMEM_WRITE);
    if (!nvgl_queue_submit_and_wait(q->ioq, &entry, 1u, reads, 4u, writes, 1u, init_flags)) {
        NVGL_LOG("CL compute channel_init GPU submit FAILED");
        return false;
    }

    q->channel_initialized = true;
    q->channel_reset_gen = cur_gen;
    q->slm_per_warp = per_warp;
    q->slm_per_tpc = per_tpc;
    q->emitted_slm_va = q->slm_buf.gpu_va;
    q->emitted_slm_per_tpc = per_tpc;
    cl_queue_reset_ring_cursors_locked(q);
    q->need_icache_inval = true;
    q->need_tic_inval = true;
    q->need_tsc_inval = true;
    NVGL_LOG("CL compute channel initialized (compute=0x%04x, copy=0x%04x, reset_gen=%u)",
             q->dev->hw_info.cls_compute,
             q->dev->hw_info.cls_copy,
             cur_gen);
    return true;
}

bool cl_queue_ensure_slm_locked(NVGLCLQueueRec *q,
                                uint32_t slm_bytes_per_lane,
                                uint32_t crs_bytes_per_warp,
                                bool *out_need_emit) {
    if (out_need_emit) *out_need_emit = false;
    if (__builtin_expect(slm_bytes_per_lane == 0u && crs_bytes_per_warp == 0u &&
                         q->slm_buf.gpu_va == q->emitted_slm_va && q->slm_per_tpc == q->emitted_slm_per_tpc, 1)) {
        return true;
    }
    uint64_t per_warp = 0, per_tpc = 0, total = 0;
    if (!nvmtl_compute_slm_layout(&q->dev->hw_info, slm_bytes_per_lane, crs_bytes_per_warp,
                                  &per_warp, &per_tpc, &total)) {
        return false;
    }
    if (total > q->slm_buf.size) {
        if (!cl_queue_alloc_slm_locked(q, static_cast<size_t>(total))) {
            return false;
        }
    }
    if (per_warp > q->slm_per_warp) q->slm_per_warp = per_warp;
    if (per_tpc > q->slm_per_tpc) q->slm_per_tpc = per_tpc;
    if (q->slm_buf.gpu_va != q->emitted_slm_va || q->slm_per_tpc > q->emitted_slm_per_tpc) {
        if (out_need_emit) *out_need_emit = true;
    }
    return true;
}

bool cl_queue_ensure_up_stage_bufs_locked(NVGLCLQueueRec *q) {
    if (!q || !q->dev) return false;
    for (int i = 0; i < 2; ++i) {
        if (!q->up_stage_buf[i].ioaccel_res) {
            // Write-Back cached sysmem: macOS IOAccel cache_mode=0x400 degrades x86_64 writes to 0.17 GB/s (UC),
            // while WB cached sysmem achieves ~10.7 GB/s PCIe upload bandwidth.
            if (!nvgl_buffer_alloc(q->dev->ioaccel_dev, kClStageBufBytes, false, false, &q->up_stage_buf[i])) {
                return false;
            }
            q->up_stage_seq[i] = 0ull;
        }
    }
    return true;
}

bool cl_queue_ensure_dn_stage_bufs_locked(NVGLCLQueueRec *q) {
    if (!q || !q->dev) return false;
    for (int i = 0; i < 2; ++i) {
        if (!q->dn_stage_buf[i].ioaccel_res) {
            // Write-Back cached sysmem: fast CPU memcpy reads after GPU DMA write
            if (!nvgl_buffer_alloc(q->dev->ioaccel_dev, kClStageBufBytes, false, false, &q->dn_stage_buf[i])) {
                return false;
            }
            q->dn_stage_seq[i] = 0ull;
        }
    }
    return true;
}

bool cl_queue_ensure_img_stage_locked(NVGLCLQueueRec *q, size_t min_bytes) {
    if (!q || !q->dev) return false;
    if (q->img_stage_seq != 0ull && q->ioq) {
        if (!nvgl_queue_wait_seq(q->ioq, q->img_stage_seq)) return false;
        q->img_stage_seq = 0ull;
    }
    const size_t want = align_up(min_bytes < 4096u ? 4096u : min_bytes, 4096u);
    if (q->img_stage_buf.ioaccel_res && q->img_stage_buf.size >= want) {
        return true;
    }
    if (q->img_stage_buf.ioaccel_res) {
        nvgl_buffer_free(&q->img_stage_buf);
        std::memset(&q->img_stage_buf, 0, sizeof(q->img_stage_buf));
    }
    return nvgl_buffer_alloc(q->dev->ioaccel_dev, want, false, false, &q->img_stage_buf);
}

bool cl_queue_alloc_cbuf_locked(NVGLCLQueueRec *q, size_t bytes, size_t align, void **out_cpu, uint64_t *out_va) {
    NVGLBuffer &cb = q->cur_cbuf();
    const size_t a = align ? align : 256u;
    const size_t off = align_up(q->cbuf_off, a);
    const size_t sz = align_up(bytes ? bytes : a, a);
    if (off + sz > cb.size) {
        return false;
    }
    *out_cpu = reinterpret_cast<uint8_t *>(cb.cpu_ptr) + off;
    *out_va = cb.gpu_va + off;
    q->cbuf_off = off + sz;
    return true;
}

bool cl_queue_alloc_qmd_locked(NVGLCLQueueRec *q, size_t bytes, void **out_cpu, uint64_t *out_va) {
    NVGLBuffer &qb = q->cur_qmd();
    const size_t sz = align_up(bytes ? bytes : 256u, 256u);
    if (q->qmd_off + sz > qb.size) {
        return false;
    }
    *out_cpu = reinterpret_cast<uint8_t *>(qb.cpu_ptr) + q->qmd_off;
    *out_va = qb.gpu_va + q->qmd_off;
    q->qmd_off += sz;
    return true;
}

uint32_t cl_queue_alloc_tic_locked(NVGLCLQueueRec *q, const NVMTLTicDesc *tic) {
    if (!q || !tic || !q->tic_pool.cpu_ptr) {
        return 0u;
    }
    const uint32_t h = hash_desc_32b(tic->bits) & (kTicHtSize - 1u);
    uint8_t *base = reinterpret_cast<uint8_t *>(q->tic_pool.cpu_ptr);
    for (uint32_t probe = 0; probe < kTicHtSize; ++probe) {
        const uint32_t idx = (h + probe) & (kTicHtSize - 1u);
        const uint16_t slot = q->tic_ht[idx];
        if (slot == 0u) {
            if (q->tic_next >= kTicPoolCount) return 0u;
            const uint32_t ns = q->tic_next++;
            std::memcpy(base + static_cast<size_t>(ns) * NVMTL_TIC_SIZE, tic->bits, NVMTL_TIC_SIZE);
            q->tic_ht[idx] = static_cast<uint16_t>(ns);
            q->need_tic_inval = true;
            return ns;
        }
        if (std::memcmp(base + static_cast<size_t>(slot) * NVMTL_TIC_SIZE, tic->bits, NVMTL_TIC_SIZE) == 0) {
            return slot;
        }
    }
    return 0u;
}

uint32_t cl_queue_alloc_tsc_locked(NVGLCLQueueRec *q, const NVMTLTscDesc *tsc) {
    if (!q || !tsc || !q->tsc_pool.cpu_ptr) {
        return 0u;
    }
    const uint32_t h = hash_desc_32b(tsc->bits) & (kTscHtSize - 1u);
    uint8_t *base = reinterpret_cast<uint8_t *>(q->tsc_pool.cpu_ptr);
    for (uint32_t probe = 0; probe < kTscHtSize; ++probe) {
        const uint32_t idx = (h + probe) & (kTscHtSize - 1u);
        const uint16_t slot = q->tsc_ht[idx];
        if (slot == 0u) {
            if (q->tsc_next >= kTscPoolCount) return 0u;
            const uint32_t ns = q->tsc_next++;
            std::memcpy(base + static_cast<size_t>(ns) * NVMTL_TSC_SIZE, tsc->bits, NVMTL_TSC_SIZE);
            q->tsc_ht[idx] = static_cast<uint16_t>(ns);
            q->need_tsc_inval = true;
            return (ns & 0xfffu) << 20u;
        }
        if (std::memcmp(base + static_cast<size_t>(slot) * NVMTL_TSC_SIZE, tsc->bits, NVMTL_TSC_SIZE) == 0) {
            return (static_cast<uint32_t>(slot) & 0xfffu) << 20u;
        }
    }
    return 0u;
}

void cl_queue_attach_fence_locked(NVGLCLQueueRec *q, NVGLFenceRec *fence, bool already_complete) {
    if (!fence) return;
    const uint64_t now = mach_absolute_time();
    fence->cl_queue = q;
    const uint64_t cur_sub = q->ioq ? nvgl_queue_get_submitted_seq(q->ioq) : q->last_seq;
    if (already_complete) {
        fence->seq = 0ull;
    } else if (q->batch_active) {
        fence->seq = cur_sub + 1ull;
    } else {
        fence->seq = cur_sub;
    }
    fence->timestamps[2] = now;  // QUEUED
    fence->timestamps[3] = now;  // SUBMIT
    fence->timestamps[0] = now;  // START
    fence->timestamps[1] = now;  // END
    if (already_complete || fence->seq == 0ull) {
        fence->status = 3u;
        fence->signaled = true;
    } else {
        fence->status = q->batch_active ? 0u : 1u;
        fence->signaled = false;
    }
}

// ============================================================================
// Buffer & Texture State Helpers
// ============================================================================

bool is_host_transfer_buf(const NVGLBufferRec *b) {
    if (!b || !b->gl_state) return false;
    void *host_ptr = rd_ptr(b->gl_state, 0x00);
    if (!host_ptr) return false;
    return rd_u8(b->gl_state, 0x1F) != 0u;
}

bool buf_wants_host_sync(const NVGLBufferRec *b) {
    (void)b;
    // OpenCL only synchronizes host pointers on explicit clEnqueueReadBuffer / clEnqueueMapBuffer,
    // never synchronously after every kernel dispatch.
    return false;
}

uint8_t *get_buf_host_ptr(const NVGLBufferRec *b) {
    return (b && b->gl_state) ? static_cast<uint8_t *>(rd_ptr(b->gl_state, 0x00)) : nullptr;
}

size_t get_buf_byte_size(const NVGLBufferRec *b) {
    if (!b) return 0;
    if (b->size > 0) return b->size;
    if (b->gl_state) {
        const uint64_t ds = rd_u64(b->gl_state, 0x10);
        const uint64_t as = rd_u64(b->gl_state, 0x08);
        return static_cast<size_t>(ds ? ds : as);
    }
    return 0;
}

bool ensure_cl_buffer_gpu(NVGLBufferRec *b) {
    if (!b) return false;
    nvgl_buffer_ensure_loaded(b);
    if (b->gpu_valid && b->sg && b->sg->dev && b->gpu_buf.resource_id != 0u) {
        nvgl_device_flush_resource(b->sg->dev, b->gpu_buf.resource_id);
    }
    return b->gpu_valid && b->gpu_buf.gpu_va != 0ull;
}

// Download a contiguous range [offset, offset + len) from a GPU buffer (sysmem or VRAM) to CPU pointer.
// Small reads (< 1 MiB) inline directly onto the tail of an active compute batch (0 extra kernel submits!);
// larger reads use persistent 2-slot 8 MiB WB ping-pong staging buffers on the dedicated async Copy Engine.
bool cl_download_gpu_buf_range_locked(NVGLCLQueueRec *q,
                                      const NVGLBuffer *gpu_buf,
                                      size_t offset,
                                      void *dst_cpu,
                                      size_t len) {
    if (!q || !gpu_buf || !dst_cpu || len == 0) return true;
    if (gpu_buf->cpu_ptr && !gpu_buf->is_vram) {
        cl_queue_flush_batch_locked(q);
        cl_queue_wait_idle_locked(q);
        std::memcpy(dst_cpu, reinterpret_cast<const uint8_t *>(gpu_buf->cpu_ptr) + offset, len);
        return true;
    }
    if (!cl_queue_ensure_channel_init_locked(q) || !cl_queue_ensure_dn_stage_bufs_locked(q)) {
        return false;
    }

    // Fast single-submit path for <= 1 MiB readbacks when a compute batch is already open!
    if (len <= (1u << 20) && q->batch_active &&
        q->batch_reads.count < 470u && q->batch_writes.count < 470u &&
        static_cast<size_t>(q->batch_pb.limit - q->batch_pb.cur) >= 64u) {
        const uint32_t slot = q->dn_stage_next;
        q->dn_stage_next ^= 1u;
        if (q->dn_stage_seq[slot] != 0ull) {
            if (!nvgl_queue_wait_seq(q->ioq, q->dn_stage_seq[slot])) return false;
            q->dn_stage_seq[slot] = 0ull;
        }
        if (q->batch_has_compute) {
            nvmtl_emit_compute_barrier_scoped(&q->dev->hw_info, &q->batch_pb, true, true, false, false);
        } else if (q->hazards.last_was_copy) {
            nvmtl_emit_copy_barrier(&q->dev->hw_info, &q->batch_pb);
        }
        if (nvmtl_emit_copy_buffer(&q->dev->hw_info, &q->batch_pb, gpu_buf->gpu_va + offset,
                                   q->dn_stage_buf[slot].gpu_va, len)) {
            q->batch_reads.add(gpu_buf);
            q->batch_writes.add(&q->dn_stage_buf[slot]);
            q->hazards.last_was_copy = true;
            q->batch_ops++;
            if (!cl_queue_flush_batch_locked(q)) return false;
            const uint64_t seq = q->last_seq;
            if (seq != 0ull && !nvgl_queue_wait_seq(q->ioq, seq)) return false;
            std::memcpy(dst_cpu, q->dn_stage_buf[slot].cpu_ptr, len);
            return true;
        }
    }

    if (!cl_queue_flush_batch_locked(q)) return false;

    auto *dst = static_cast<uint8_t *>(dst_cpu);
    const size_t nchunks = (len + kClStageBufBytes - 1u) / kClStageBufBytes;
    const uint32_t dn_flags = kSubmitFlagsCompute;

    auto issue_chunk = [&](size_t ci, uint32_t slot) -> uint64_t {
        if (q->dn_stage_seq[slot] != 0ull) {
            if (!nvgl_queue_wait_seq(q->ioq, q->dn_stage_seq[slot])) return 0ull;
            q->dn_stage_seq[slot] = 0ull;
        }
        if (!cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) return 0ull;
        NVGLBuffer &pbuf = q->cur_push();
        const size_t pos = ci * kClStageBufBytes;
        const size_t clen = std::min<size_t>(kClStageBufBytes, len - pos);
        NVMTLPushBuf pb {};
        nvmtl_push_init(&pb,
                        reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                        (pbuf.size - q->push_off) / sizeof(uint32_t),
                        pbuf.gpu_va + q->push_off);
        if (!nvmtl_emit_copy_buffer(&q->dev->hw_info, &pb, gpu_buf->gpu_va + offset + pos, q->dn_stage_buf[slot].gpu_va, clen) ||
            !nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb)) {
            return 0ull;
        }
        const size_t dw = nvmtl_push_dwords(&pb);
        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
        const NVGLBuffer *reads[] = {&pbuf, gpu_buf};
        const NVGLBuffer *writes[] = {&q->dn_stage_buf[slot]};
        const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, dn_flags);
        if (seq == 0ull) return 0ull;
        q->last_seq = seq;
        q->rings[q->cur_ring].seq = seq;
        q->dn_stage_seq[slot] = seq;
        q->push_off += align_up(dw * sizeof(uint32_t), 64u);
        return seq;
    };

    uint32_t slot0 = q->dn_stage_next;
    q->dn_stage_next ^= 1u;
    uint64_t cur_seq = issue_chunk(0u, slot0);
    if (cur_seq == 0ull) return false;
    uint32_t cur_slot = slot0;

    for (size_t ci = 0; ci < nchunks; ++ci) {
        uint32_t next_slot = 0u;
        uint64_t next_seq = 0ull;
        if (ci + 1u < nchunks) {
            next_slot = q->dn_stage_next;
            q->dn_stage_next ^= 1u;
            next_seq = issue_chunk(ci + 1u, next_slot);
            if (next_seq == 0ull) return false;
        }
        if (q->dn_stage_seq[cur_slot] != 0ull) {
            if (!nvgl_queue_wait_seq(q->ioq, cur_seq)) return false;
            q->dn_stage_seq[cur_slot] = 0ull;
        }
        const size_t pos = ci * kClStageBufBytes;
        const size_t clen = std::min<size_t>(kClStageBufBytes, len - pos);
        std::memcpy(dst + pos, q->dn_stage_buf[cur_slot].cpu_ptr, clen);
        cur_slot = next_slot;
        cur_seq = next_seq;
    }
    return true;
}

// Upload a contiguous range from CPU pointer to a GPU buffer (sysmem or VRAM) at [offset, offset + len).
// Small async VRAM uploads (<= 64 KiB) are inlined directly into the active command batch (0 extra submits);
// larger transfers use persistent 2-slot 8 MiB Write-Back ping-pong staging buffers.
bool cl_upload_gpu_buf_range_locked(NVGLCLQueueRec *q,
                                    const NVGLBuffer *gpu_buf,
                                    size_t offset,
                                    const void *src_cpu,
                                    size_t len,
                                    bool async_ok = false) {
    if (!q || !gpu_buf || !src_cpu || len == 0) return true;
    constexpr size_t kInlineWriteMaxBytes = 64u * 1024u;
    if (async_ok && gpu_buf->is_vram && len <= kInlineWriteMaxBytes && cl_queue_ensure_channel_init_locked(q)) {
        const size_t st_sz = align_up(len, 64u);
        if (!cl_queue_ensure_space_locked(q, 512u, 0u, st_sz, 0u, 0u)) {
            return false;
        }
        if (!q->batch_active) {
            cl_queue_open_batch_locked(q, false);
        }
        const uint64_t dst_va = gpu_buf->gpu_va + offset;
        if (q->hazards.has_dispatched) {
            const CLVaRange dr {dst_va, (UINT64_MAX - dst_va < len) ? UINT64_MAX : (dst_va + len)};
            if (q->hazards.written_ranges.overlaps(dr) || q->hazards.read_ranges.overlaps(dr)) {
                nvmtl_emit_compute_barrier_scoped(&q->dev->hw_info, &q->batch_pb, true, true, false, false);
                q->hazards.reset_after_barrier(false);
            }
        }
        void *st_cpu = nullptr;
        uint64_t st_va = 0ull;
        if (cl_queue_alloc_cbuf_locked(q, len, 64u, &st_cpu, &st_va)) {
            std::memcpy(st_cpu, src_cpu, len);
            if (nvmtl_emit_copy_buffer(&q->dev->hw_info, &q->batch_pb, st_va, dst_va, len)) {
                q->batch_writes.add(gpu_buf);
                q->hazards.last_was_copy = true;
                q->hazards.dirty_const_ranges.add(dst_va, len);
                q->batch_ops++;
                if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.inline_writes.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
        }
    }
    if (!cl_queue_flush_batch_locked(q)) return false;
    if (gpu_buf->cpu_ptr && !gpu_buf->is_vram) {
        cl_queue_wait_idle_locked(q);
        std::memcpy(reinterpret_cast<uint8_t *>(gpu_buf->cpu_ptr) + offset, src_cpu, len);
        return true;
    }
    if (!cl_queue_ensure_channel_init_locked(q) || !cl_queue_ensure_up_stage_bufs_locked(q)) {
        return false;
    }

    const auto *src = static_cast<const uint8_t *>(src_cpu);
    const uint32_t up_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ;
    uint64_t final_seq = 0ull;

    for (size_t pos = 0; pos < len; pos += kClStageBufBytes) {
        const size_t clen = std::min<size_t>(kClStageBufBytes, len - pos);
        const uint32_t slot = q->up_stage_next;
        q->up_stage_next ^= 1u;
        if (q->up_stage_seq[slot] != 0ull) {
            if (!nvgl_queue_wait_seq(q->ioq, q->up_stage_seq[slot])) return false;
            q->up_stage_seq[slot] = 0ull;
        }
        std::memcpy(q->up_stage_buf[slot].cpu_ptr, src + pos, clen);

        if (!cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) return false;
        NVGLBuffer &pbuf = q->cur_push();
        NVMTLPushBuf pb {};
        nvmtl_push_init(&pb,
                        reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                        (pbuf.size - q->push_off) / sizeof(uint32_t),
                        pbuf.gpu_va + q->push_off);
        if (!nvmtl_emit_copy_buffer(&q->dev->hw_info, &pb, q->up_stage_buf[slot].gpu_va, gpu_buf->gpu_va + offset + pos, clen) ||
            !nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb)) {
            return false;
        }
        const size_t dw = nvmtl_push_dwords(&pb);
        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
        const NVGLBuffer *reads[] = {&pbuf, &q->up_stage_buf[slot]};
        const NVGLBuffer *writes[] = {gpu_buf};
        const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, up_flags);
        if (seq == 0ull) return false;
        q->last_seq = seq;
        q->rings[q->cur_ring].seq = seq;
        q->up_stage_seq[slot] = seq;
        q->push_off += align_up(dw * sizeof(uint32_t), 64u);
        final_seq = seq;
    }

    if (!async_ok && final_seq != 0ull) {
        if (!nvgl_queue_wait_seq(q->ioq, final_seq)) return false;
        q->up_stage_seq[0] = 0ull;
        q->up_stage_seq[1] = 0ull;
    }
    return true;
}

// Allocate or promote ALL non-host-transfer OpenCL device buffers (including < 64 KiB atomic counters,
// histograms, and material tables) into RTX GDDR6 VRAM + L2 cache (336 GB/s vs uncached PCIe sysmem).
bool ensure_cl_buffer_gpu_on_queue_locked(NVGLCLQueueRec *q, NVGLBufferRec *b) {
    if (!b) return false;
    if (!q || !q->dev) {
        return ensure_cl_buffer_gpu(b);
    }
    NVGLDeviceRec *dev = q->dev;
    // Fast path for already-resident clean GDDR6 VRAM buffers when no GL contexts are active (~2ns!)
    if (__builtin_expect(b->gpu_valid && b->gpu_buf.is_vram && b->gpu_buf.gpu_va != 0ull, 1)) {
        if ((!b->gl_plugin_data || rd_u32(b->gl_plugin_data, 0x00) == 0u) &&
            __atomic_load_n(&dev->active_ctx_count, __ATOMIC_RELAXED) == 0u) {
            return true;
        }
    }
    constexpr size_t kClVramThreshold = 1u;

    if (!b->gpu_valid && b->gl_state && rd_u8(b->gl_state, 0x1F) == 0u) {
        const uint64_t ds = rd_u64(b->gl_state, 0x10);
        const uint64_t as = rd_u64(b->gl_state, 0x08);
        const size_t want_size = static_cast<size_t>(ds ? ds : as);
        if (want_size >= kClVramThreshold) {
            const size_t alloc_bytes = align_up(want_size, 256u);
            NVGLBuffer vbuf {};
            if (nvgl_device_vram_pool_alloc(dev, alloc_bytes, &vbuf)) {
                b->gpu_buf = vbuf;
                b->gpu_valid = true;
                b->capacity = vbuf.size;
                b->size = want_size;
                const uint32_t dirty = b->gl_plugin_data ? rd_u32(b->gl_plugin_data, 0x00) : 0x5u;
                void *src_data = rd_ptr(b->gl_state, 0x00);
                if (src_data && dirty != 0u) {
                    cl_upload_gpu_buf_range_locked(q, &b->gpu_buf, 0u, src_data, want_size, true);
                }
                if (b->gl_plugin_data) {
                    const uint32_t zero = 0u;
                    std::memcpy(b->gl_plugin_data, &zero, sizeof(zero));
                }
                return true;
            }
        }
    }

    if (!ensure_cl_buffer_gpu(b)) {
        return false;
    }

    // Promote sysmem CL device buffers (e.g. created via CL_MEM_COPY_HOST_PTR -> gldLoadBuffer) into GDDR6 VRAM once.
    if (!b->gpu_buf.is_vram && b->size >= kClVramThreshold && b->dynamic_writes == 0u &&
        (!b->gl_state || rd_u8(b->gl_state, 0x1F) == 0u) &&
        !nvgl_device_resource_is_busy(dev, b->gpu_buf.resource_id)) {
        b->dynamic_writes = 1u;  // mark promotion attempted so VRAM exhaustion won't retry
        const size_t alloc_bytes = align_up(b->size, 256u);
        NVGLBuffer vbuf {};
        if (nvgl_device_vram_pool_alloc(dev, alloc_bytes, &vbuf)) {
            if (cl_queue_ensure_channel_init_locked(q)) {
                cl_queue_wait_idle_locked(q);
                NVGLBuffer &pbuf = q->cur_push();
                NVMTLPushBuf pb {};
                nvmtl_push_init(&pb,
                                reinterpret_cast<uint32_t *>(pbuf.cpu_ptr),
                                pbuf.size / sizeof(uint32_t),
                                pbuf.gpu_va);
                bool copied = nvmtl_emit_copy_buffer(&dev->hw_info, &pb, b->gpu_buf.gpu_va, vbuf.gpu_va, b->size) &&
                              nvmtl_emit_copy_barrier(&dev->hw_info, &pb);
                if (copied) {
                    NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(nvmtl_push_dwords(&pb)),
                                                NVMTL_GPFIFO_FLAG_SYNC};
                    const NVGLBuffer *reads[] = {&pbuf, &b->gpu_buf};
                    const NVGLBuffer *writes[] = {&vbuf};
                    const uint32_t promo_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ;
                    copied = nvgl_queue_submit_and_wait(q->ioq, &entry, 1u, reads, 2u, writes, 1u, promo_flags);
                    if (copied) {
                        cl_queue_reset_ring_cursors_locked(q);
                    }
                }
                if (copied) {
                    NVGLBuffer old_buf = b->gpu_buf;
                    b->gpu_buf = vbuf;
                    b->capacity = vbuf.size;
                    nvgl_device_pool_recycle(dev, old_buf);
                    return true;
                }
            }
            nvgl_device_pool_recycle(dev, vbuf);
        }
    }
    return true;
}

void copy_rect_cpu(uint8_t *dst,
                   size_t dst_off,
                   size_t dst_rp,
                   size_t dst_sp,
                   const uint8_t *src,
                   size_t src_off,
                   size_t src_rp,
                   size_t src_sp,
                   size_t row_bytes,
                   size_t h,
                   size_t d) {
    if (h == 1u && d == 1u) {
        std::memcpy(dst + dst_off, src + src_off, row_bytes);
        return;
    }
    if (src_rp == row_bytes && dst_rp == row_bytes &&
        (d == 1u || (src_sp == row_bytes * h && dst_sp == row_bytes * h))) {
        std::memcpy(dst + dst_off, src + src_off, row_bytes * h * d);
        return;
    }
    for (size_t z = 0; z < d; ++z) {
        const uint8_t *sz = src + src_off + z * src_sp;
        uint8_t *dz = dst + dst_off + z * dst_sp;
        for (size_t y = 0; y < h; ++y) {
            std::memcpy(dz + y * dst_rp, sz + y * src_rp, row_bytes);
        }
    }
}

void fill_pattern_rect_cpu(uint8_t *dst,
                           size_t dst_off,
                           size_t dst_rp,
                           size_t dst_sp,
                           const uint8_t *pat,
                           size_t pat_sz,
                           size_t row_bytes,
                           size_t h,
                           size_t d) {
    if (!dst || !pat || pat_sz == 0 || row_bytes == 0) return;
    for (size_t z = 0; z < d; ++z) {
        uint8_t *dz = dst + dst_off + z * dst_sp;
        for (size_t y = 0; y < h; ++y) {
            uint8_t *row = dz + y * dst_rp;
            if (pat_sz == 1u) {
                std::memset(row, pat[0], row_bytes);
            } else {
                size_t pos = 0;
                while (pos + pat_sz <= row_bytes) {
                    std::memcpy(row + pos, pat, pat_sz);
                    pos += pat_sz;
                }
                if (pos < row_bytes) {
                    std::memcpy(row + pos, pat, row_bytes - pos);
                }
            }
        }
    }
}

// ============================================================================
// OpenCL Image Format, Swizzle, Fill-Color Packing & Texture Region Mapping
// ============================================================================

struct CLImageFormatResolved {
    uint64_t mtl_fmt = 70u;
    uint32_t cl_order = 0x10B5u;  // CL_RGBA
    uint32_t cl_type = 0x10D2u;   // CL_UNORM_INT8
    uint32_t cld_order = 6u;
    uint32_t cld_type = 3u;
    uint32_t bpp = 4u;
    NVMTLSwizzle swizzle[4] = {NVMTL_SWIZZLE_R, NVMTL_SWIZZLE_G, NVMTL_SWIZZLE_B, NVMTL_SWIZZLE_A};
};

void set_cl_swizzle(uint32_t cl_order, uint64_t mtl_fmt, NVMTLSwizzle out[4]) {
    out[0] = NVMTL_SWIZZLE_R;
    out[1] = NVMTL_SWIZZLE_G;
    out[2] = NVMTL_SWIZZLE_B;
    out[3] = NVMTL_SWIZZLE_A;
    switch (cl_order) {
    case 0x10B0u:  // CL_R
    case 0x10BAu:  // CL_Rx
        out[0] = NVMTL_SWIZZLE_R;
        out[1] = NVMTL_SWIZZLE_ZERO;
        out[2] = NVMTL_SWIZZLE_ZERO;
        out[3] = NVMTL_SWIZZLE_ONE;
        break;
    case 0x10B1u:  // CL_A
        if (mtl_fmt != 1u) {  // Non-A8Unorm (stored in R channel)
            out[0] = NVMTL_SWIZZLE_ZERO;
            out[1] = NVMTL_SWIZZLE_ZERO;
            out[2] = NVMTL_SWIZZLE_ZERO;
            out[3] = NVMTL_SWIZZLE_R;
        }
        break;
    case 0x10B2u:  // CL_RG
    case 0x10BBu:  // CL_RGx
        out[0] = NVMTL_SWIZZLE_R;
        out[1] = NVMTL_SWIZZLE_G;
        out[2] = NVMTL_SWIZZLE_ZERO;
        out[3] = NVMTL_SWIZZLE_ONE;
        break;
    case 0x10B3u:  // CL_RA
        out[0] = NVMTL_SWIZZLE_R;
        out[1] = NVMTL_SWIZZLE_ZERO;
        out[2] = NVMTL_SWIZZLE_ZERO;
        out[3] = NVMTL_SWIZZLE_G;
        break;
    case 0x10B4u:       // CL_RGB
    case 0x10BCu:       // CL_RGBx
    case 0x10000006u:   // CL_1RGB_APPLE
    case 0x10000007u:   // CL_BGR1_APPLE
        out[0] = NVMTL_SWIZZLE_R;
        out[1] = NVMTL_SWIZZLE_G;
        out[2] = NVMTL_SWIZZLE_B;
        out[3] = NVMTL_SWIZZLE_ONE;
        break;
    case 0x10B8u:  // CL_INTENSITY
        out[0] = NVMTL_SWIZZLE_R;
        out[1] = NVMTL_SWIZZLE_R;
        out[2] = NVMTL_SWIZZLE_R;
        out[3] = NVMTL_SWIZZLE_R;
        break;
    case 0x10B9u:  // CL_LUMINANCE
        out[0] = NVMTL_SWIZZLE_R;
        out[1] = NVMTL_SWIZZLE_R;
        out[2] = NVMTL_SWIZZLE_R;
        out[3] = NVMTL_SWIZZLE_ONE;
        break;
    default:
        break;
    }
}

void ensure_cl_texture_loaded(NVGLTextureRec *tex) {
    nvgl_texture_ensure_loaded(tex);
    if (!tex || !tex->sg || !tex->sg->dev || !tex->gl_state || tex->is_iosurface || tex->target_kind == 7u) {
        return;
    }
    const uint32_t cld_type = rd_u32(tex->gl_state, 0x98);
    const uint32_t cld_order = rd_u32(tex->gl_state, 0x9c);
    if (cld_order < 1u || cld_order > 19u || cld_type < 1u || cld_type > 17u) {
        return;
    }
    uint32_t cl_order = 0u, cl_type = 0u;
    const uint64_t cl_mtl = nvgl_cl_image_format_to_mtl(cld_order, cld_type, &cl_order, &cl_type);
    tex->cl_channel_order = cl_order;
    tex->cl_channel_type = cl_type;

    if (cl_mtl == tex->mtl_pixel_format && tex->gpu_valid && (tex->gpu_buf.is_vram || tex->has_cpu_upload)) {
        return;
    }

    NVGLDeviceRec *dev = tex->sg->dev;
    NVMTLFormatInfo fi_cur {}, fi_want {};
    const bool cur_ok = nvmtl_format_lookup_for_device(&dev->hw_info, tex->mtl_pixel_format, &fi_cur);
    const bool want_ok = nvmtl_format_lookup_for_device(&dev->hw_info, cl_mtl, &fi_want);
    if (!want_ok) {
        return;
    }
    // Reallocate texture layout & backing storage if GL fallback format did not match CL image format
    // or if small CL texture (< 64 KiB, e.g. 3D LUTs) landed in sysmem instead of GDDR6 VRAM.
    if (!tex->gpu_valid || (!tex->gpu_buf.is_vram && !tex->has_cpu_upload) ||
        tex->gl_internal_format == 0u || !cur_ok || fi_cur.block_bytes != fi_want.block_bytes) {
        NVMTLTextureDesc td {};
        td.mtl_pixel_format = cl_mtl;
        td.dim = tex->layout.dim ? tex->layout.dim : NVMTL_TEX_DIM_2D;
        td.width = tex->width ? tex->width : 1u;
        td.height = tex->height ? tex->height : 1u;
        td.depth = tex->layout.depth ? tex->layout.depth : 1u;
        td.array_len = tex->layout.array_len ? tex->layout.array_len : 1u;
        td.mip_levels = tex->mip_levels ? tex->mip_levels : 1u;
        td.sample_count = 1u;
        td.linear = false;

        NVMTLTextureLayout new_layout {};
        if (!nvmtl_texture_layout_init(&dev->hw_info, &td, &new_layout)) {
            return;
        }
        if (tex->gpu_valid) {
            if (!nvgl_device_try_retire_resource(dev, tex->gpu_buf)) {
                nvgl_buffer_free(&tex->gpu_buf);
            }
            std::memset(&tex->gpu_buf, 0, sizeof(tex->gpu_buf));
            tex->gpu_valid = false;
        }
        size_t bytes = static_cast<size_t>(new_layout.size_bytes);
        if (bytes < 4096u) bytes = 4096u;
        const bool try_vram = true;
        tex->gpu_valid = nvgl_buffer_alloc(dev->ioaccel_dev, bytes, try_vram, false, &tex->gpu_buf);
        if (!tex->gpu_valid && try_vram) {
            tex->gpu_valid = nvgl_buffer_alloc(dev->ioaccel_dev, bytes, false, false, &tex->gpu_buf);
        }
        if (tex->gpu_valid && tex->gpu_buf.cpu_ptr && !tex->gpu_buf.is_vram) {
            std::memset(tex->gpu_buf.cpu_ptr, 0, bytes);
        }
        tex->layout = new_layout;
        tex->mtl_pixel_format = cl_mtl;
    }
}

CLImageFormatResolved resolve_cl_image_format(const NVMTLDeviceInfo *hw, const NVGLTextureRec *tex) {
    CLImageFormatResolved r {};
    r.mtl_fmt = tex->mtl_pixel_format ? tex->mtl_pixel_format : 70u;
    r.cl_order = tex->cl_channel_order ? tex->cl_channel_order : 0x10B5u;
    r.cl_type = tex->cl_channel_type ? tex->cl_channel_type : 0x10D2u;

    if (tex->gl_state) {
        const uint32_t cld_type = rd_u32(tex->gl_state, 0x98);
        const uint32_t cld_order = rd_u32(tex->gl_state, 0x9c);
        if (cld_order >= 1u && cld_order <= 19u && cld_type >= 1u && cld_type <= 17u) {
            r.cld_order = cld_order;
            r.cld_type = cld_type;
            uint32_t o = 0, t = 0;
            const uint64_t mf = nvgl_cl_image_format_to_mtl(cld_order, cld_type, &o, &t);
            r.cl_order = o;
            r.cl_type = t;
            // Only override view format if block size matches underlying layout!
            NVMTLFormatInfo fi_base {}, fi_view {};
            if (nvmtl_format_lookup_for_device(hw, r.mtl_fmt, &fi_base) &&
                nvmtl_format_lookup_for_device(hw, mf, &fi_view) &&
                fi_base.block_bytes == fi_view.block_bytes) {
                r.mtl_fmt = mf;
            }
        }
    }

    NVMTLFormatInfo fi {};
    if (nvmtl_format_lookup_for_device(hw, r.mtl_fmt, &fi) && fi.block_bytes > 0u) {
        r.bpp = fi.block_bytes;
    } else {
        r.bpp = 4u;
    }
    set_cl_swizzle(r.cl_order, r.mtl_fmt, r.swizzle);
    return r;
}

uint16_t float_to_half_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23u) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 1u : 0u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | ((mant + 0x1000u) >> 13u));
}

void pack_cl_fill_pixel(const CLImageFormatResolved &fmt, const uint8_t fill_color[16], uint8_t out_px[16]) {
    std::memset(out_px, 0, 16u);
    float fv[4] {};
    int32_t iv[4] {};
    uint32_t uv[4] {};
    std::memcpy(fv, fill_color, 16u);
    std::memcpy(iv, fill_color, 16u);
    std::memcpy(uv, fill_color, 16u);

    // Channel permutation from CL RGBA order to texture storage order
    int map[4] = {0, 1, 2, 3};
    int nch = 4;
    switch (fmt.cl_order) {
    case 0x10B0u:  // R
    case 0x10BAu:  // Rx
    case 0x10B8u:  // INTENSITY
    case 0x10B9u:  // LUMINANCE
    case 0x10BDu:  // DEPTH
        nch = 1;
        map[0] = 0;
        break;
    case 0x10B1u:  // A
        nch = 1;
        map[0] = 3;
        break;
    case 0x10B2u:  // RG
    case 0x10BBu:  // RGx
        nch = 2;
        map[0] = 0;
        map[1] = 1;
        break;
    case 0x10B3u:  // RA
        nch = 2;
        map[0] = 0;
        map[1] = 3;
        break;
    case 0x10B6u:       // BGRA
    case 0x10000007u:   // BGR1
        nch = 4;
        map[0] = 2;
        map[1] = 1;
        map[2] = 0;
        map[3] = 3;
        break;
    case 0x10B7u:       // ARGB
    case 0x10000006u:   // 1RGB
        nch = 4;
        map[0] = 3;
        map[1] = 0;
        map[2] = 1;
        map[3] = 2;
        break;
    default:
        nch = 4;
        break;
    }

    auto clamp01 = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
    auto clamp_s = [](float v) { return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v); };

    switch (fmt.cl_type) {
    case 0x10D2u:  // CL_UNORM_INT8
        for (int c = 0; c < nch; ++c) {
            out_px[c] = static_cast<uint8_t>(std::lround(clamp01(fv[map[c]]) * 255.0f));
        }
        break;
    case 0x10D0u:  // CL_SNORM_INT8
        for (int c = 0; c < nch; ++c) {
            const int8_t s = static_cast<int8_t>(std::lround(clamp_s(fv[map[c]]) * 127.0f));
            out_px[c] = static_cast<uint8_t>(s);
        }
        break;
    case 0x10D3u:  // CL_UNORM_INT16
        for (int c = 0; c < nch; ++c) {
            const uint16_t u = static_cast<uint16_t>(std::lround(clamp01(fv[map[c]]) * 65535.0f));
            std::memcpy(out_px + c * 2, &u, 2u);
        }
        break;
    case 0x10D1u:  // CL_SNORM_INT16
        for (int c = 0; c < nch; ++c) {
            const int16_t s = static_cast<int16_t>(std::lround(clamp_s(fv[map[c]]) * 32767.0f));
            std::memcpy(out_px + c * 2, &s, 2u);
        }
        break;
    case 0x10D7u:  // CL_SIGNED_INT8
        for (int c = 0; c < nch; ++c) {
            const int8_t s = static_cast<int8_t>(std::clamp<int32_t>(iv[map[c]], -128, 127));
            out_px[c] = static_cast<uint8_t>(s);
        }
        break;
    case 0x10D8u:  // CL_SIGNED_INT16
        for (int c = 0; c < nch; ++c) {
            const int16_t s = static_cast<int16_t>(std::clamp<int32_t>(iv[map[c]], -32768, 32767));
            std::memcpy(out_px + c * 2, &s, 2u);
        }
        break;
    case 0x10D9u:  // CL_SIGNED_INT32
        for (int c = 0; c < nch; ++c) {
            std::memcpy(out_px + c * 4, &iv[map[c]], 4u);
        }
        break;
    case 0x10DAu:  // CL_UNSIGNED_INT8
        for (int c = 0; c < nch; ++c) {
            out_px[c] = static_cast<uint8_t>(std::min<uint32_t>(uv[map[c]], 255u));
        }
        break;
    case 0x10DBu:  // CL_UNSIGNED_INT16
        for (int c = 0; c < nch; ++c) {
            const uint16_t u = static_cast<uint16_t>(std::min<uint32_t>(uv[map[c]], 65535u));
            std::memcpy(out_px + c * 2, &u, 2u);
        }
        break;
    case 0x10DCu:  // CL_UNSIGNED_INT32
        for (int c = 0; c < nch; ++c) {
            std::memcpy(out_px + c * 4, &uv[map[c]], 4u);
        }
        break;
    case 0x10DDu:  // CL_HALF_FLOAT
        for (int c = 0; c < nch; ++c) {
            const uint16_t h = float_to_half_bits(fv[map[c]]);
            std::memcpy(out_px + c * 2, &h, 2u);
        }
        break;
    case 0x10DEu:  // CL_FLOAT
        for (int c = 0; c < nch; ++c) {
            std::memcpy(out_px + c * 4, &fv[map[c]], 4u);
        }
        break;
    default:
        std::memcpy(out_px, fill_color, std::min<uint32_t>(fmt.bpp, 16u));
        break;
    }
}

struct CLTexCopyCoords {
    uint32_t ox = 0, oy = 0, oz = 0;
    uint32_t base_slice = 0;
    uint32_t w = 1, h = 1, depth_or_layers = 1;
    bool is_1d_array = false;
    bool is_1d_buffer = false;
};

CLTexCopyCoords resolve_cl_tex_coords(const NVGLTextureRec *tex,
                                      const GLDTextureComputeViewRec *view,
                                      const GLDTextureImageRegionRec *reg) {
    CLTexCopyCoords c {};
    const uint32_t tk = tex->target_kind;
    const uint32_t view_slice = view ? view->slice : 0u;
    const uint32_t rw = reg && reg->width ? static_cast<uint32_t>(reg->width) : 1u;
    const uint32_t rh = reg && reg->height ? static_cast<uint32_t>(reg->height) : 1u;
    const uint32_t rd = reg && reg->depth ? static_cast<uint32_t>(reg->depth) : 1u;
    const uint32_t rx = reg ? static_cast<uint32_t>(reg->origin_x) : 0u;
    const uint32_t ry = reg ? static_cast<uint32_t>(reg->origin_y) : 0u;
    const uint32_t rz = reg ? static_cast<uint32_t>(reg->origin_z) : 0u;

    if (tk == 1u) {  // 3D
        c.ox = rx;
        c.oy = ry;
        c.oz = rz;
        c.base_slice = view_slice;
        c.w = rw;
        c.h = rh;
        c.depth_or_layers = rd;
    } else if (tk == 5u) {  // 2D_ARRAY
        c.ox = rx;
        c.oy = ry;
        c.oz = 0;
        c.base_slice = view_slice + rz;
        c.w = rw;
        c.h = rh;
        c.depth_or_layers = rd;
    } else if (tk == 6u) {  // 1D_ARRAY
        c.ox = rx;
        c.oy = 0;
        c.oz = 0;
        c.base_slice = view_slice + ry;
        c.w = rw;
        c.h = 1u;
        c.depth_or_layers = rh;
        c.is_1d_array = true;
    } else if (tk == 4u || tk == 7u) {  // 1D / IMAGE1D_BUFFER
        c.ox = rx;
        c.oy = 0;
        c.oz = 0;
        c.base_slice = view_slice;
        c.w = rw;
        c.h = 1u;
        c.depth_or_layers = 1u;
        c.is_1d_buffer = (tk == 7u);
    } else {  // 2D / RECT / CUBE
        c.ox = rx;
        c.oy = ry;
        c.oz = 0;
        c.base_slice = view_slice;
        c.w = rw;
        c.h = rh;
        c.depth_or_layers = 1u;
    }
    return c;
}

NVGLBufferRec *get_tex_backing_tbo(const NVGLTextureRec *tex) {
    if (!tex || tex->target_kind != 7u || !tex->gl_plugin_data) return nullptr;
    return static_cast<NVGLBufferRec *>(rd_ptr(tex->gl_plugin_data, 0x00));
}

// ============================================================================
// Program & Kernel Metadata Encoding Helpers
// ============================================================================

std::string build_options_from_flags(uint32_t flags, const char *user_opts) {
    std::string out;
    if (user_opts && user_opts[0]) {
        out = user_opts;
    }
    auto add = [&](const char *opt) {
        if (!out.empty()) out.push_back(' ');
        out += opt;
    };
    if (flags & (1u << 1)) add("-cl-single-precision-constant");
    if (flags & (1u << 3)) add("-cl-denorms-are-zero");
    if (flags & (1u << 4)) add("-cl-opt-disable");
    if (flags & (1u << 5)) add("-cl-strict-aliasing");
    if (flags & (1u << 6)) add("-cl-mad-enable");
    if (flags & (1u << 7)) add("-cl-no-signed-zeros");
    if (flags & (1u << 8)) add("-cl-unsafe-math-optimizations");
    if (flags & (1u << 9)) add("-cl-finite-math-only");
    if (flags & (1u << 11)) add("-cl-fast-relaxed-math");
    if (flags & (1u << 12)) add("-w");
    if (flags & (1u << 15)) add("-Werror");
    if (flags & (1u << 17)) add("-cl-std=CL1.1");
    if (flags & (1u << 18)) add("-cl-std=CL1.2");
    if (flags & (1u << 19)) add("-cl-kernel-arg-info");
    return out;
}

uint32_t encode_gld_arg_flags(const NVGLCLKernelArgMeta &a) {
    uint32_t f = 0u;
    switch (a.kind) {
    case NVGL_CL_ARG_IMAGE:
        f |= 0x000001u;
        break;
    case NVGL_CL_ARG_BUFFER:
        if (a.address_qualifier == NVGL_CL_ARG_ADDR_CONSTANT) {
            f |= 0x000008u;
        } else {
            f |= 0x000002u;
        }
        break;
    case NVGL_CL_ARG_LOCAL:
        f |= 0x000004u;
        break;
    case NVGL_CL_ARG_SAMPLER:
        f |= 0x008000u;
        break;
    case NVGL_CL_ARG_SCALAR:
    default:
        f |= 0x100000u;  // BYVAL
        break;
    }

    if (a.access_qualifier == NVGL_CL_ARG_ACCESS_READ_ONLY) {
        f |= 0x001000u;
    } else if (a.access_qualifier == NVGL_CL_ARG_ACCESS_WRITE_ONLY) {
        f |= 0x002000u;
    } else if (a.access_qualifier == NVGL_CL_ARG_ACCESS_READ_WRITE) {
        f |= 0x003000u;
    } else if (a.kind == NVGL_CL_ARG_BUFFER) {
        const bool is_ro = (a.address_qualifier == NVGL_CL_ARG_ADDR_CONSTANT) ||
                           ((a.type_qualifier & NVGL_CL_ARG_TYPE_CONST) != 0u);
        f |= is_ro ? 0x001000u : 0x003000u;
    }

    if (a.type_qualifier & NVGL_CL_ARG_TYPE_CONST) f |= 0x020000u;
    if (a.type_qualifier & NVGL_CL_ARG_TYPE_RESTRICT) f |= 0x040000u;
    if (a.type_qualifier & NVGL_CL_ARG_TYPE_VOLATILE) f |= 0x080000u;
    return f;
}

uint64_t encode_gld_arg_size(const NVGLCLKernelArgMeta &a) {
    if (a.kind == NVGL_CL_ARG_SCALAR) {
        return a.byte_size ? static_cast<uint64_t>(a.byte_size) : 4ull;
    }
    return 8ull;
}

void clear_program_state_locked(NVGLCLProgramRec *prog) {
    if (!prog) return;
    if (prog->gld_kernels) {
        for (uint32_t i = 0; i < prog->num_kernels; ++i) {
            std::free(prog->gld_kernels[i].name);
            std::free(prog->gld_kernels[i].arg_flags);
            std::free(prog->gld_kernels[i].arg_sizes);
        }
        std::free(prog->gld_kernels);
        prog->gld_kernels = nullptr;
    }
    if (prog->kernels) {
        nvgl_cl_free(prog->kernels);
        prog->kernels = nullptr;
    }
    prog->num_kernels = 0;
    if (prog->kernel_names) {
        CFRelease(prog->kernel_names);
        prog->kernel_names = nullptr;
    }
    if (prog->build_log) {
        std::free(prog->build_log);
        prog->build_log = nullptr;
    }
    prog->mtlb.reset();
    prog->var_cache.reset();
    if (prog->cfg) {
        prog->cfg->binary_data = nullptr;
        prog->cfg->kernels = nullptr;
        prog->cfg->binary_size = 0;
        prog->cfg->binary_type = 0;
        prog->cfg->num_kernels = 0;
        prog->cfg->kernel_names = nullptr;
        prog->cfg->build_log = nullptr;
    }
}

bool populate_program_from_metallib_locked(NVGLCLProgramRec *prog,
                                           const uint8_t *mtlb_bytes,
                                           size_t mtlb_size,
                                           char *build_log_owned) {
    clear_program_state_locked(prog);
    prog->build_log = build_log_owned;
    if (prog->cfg) {
        prog->cfg->build_log = prog->build_log;
    }
    if (!mtlb_bytes || mtlb_size < 88u) {
        return false;
    }

    NVGLCLKernelInfo *kernels = nullptr;
    uint32_t num_kernels = 0;
    if (!nvgl_cl_inspect_metallib(mtlb_bytes, mtlb_size, &kernels, &num_kernels)) {
        return false;
    }

    auto blob = std::make_shared<std::vector<uint8_t>>(mtlb_bytes, mtlb_bytes + mtlb_size);
    prog->mtlb = std::move(blob);
    prog->var_cache = std::make_shared<NVGLCLProgramVariantCache>();
    prog->kernels = kernels;
    prog->num_kernels = num_kernels;

    if (num_kernels > 0u) {
        prog->gld_kernels = static_cast<GLDProgramKernelInfoRec *>(
            std::calloc(num_kernels, sizeof(GLDProgramKernelInfoRec)));
        std::vector<CFStringRef> cf_names(num_kernels, nullptr);
        for (uint32_t i = 0; i < num_kernels; ++i) {
            const NVGLCLKernelInfo &ki = kernels[i];
            GLDProgramKernelInfoRec &dst = prog->gld_kernels[i];
            dst.name = dup_cstr(ki.name);
            dst.num_args = ki.num_args;
            if (ki.num_args > 0u) {
                dst.arg_flags = static_cast<uint64_t *>(std::calloc(ki.num_args, sizeof(uint64_t)));
                dst.arg_sizes = static_cast<uint64_t *>(std::calloc(ki.num_args, sizeof(uint64_t)));
                for (uint32_t a = 0; a < ki.num_args; ++a) {
                    dst.arg_flags[a] = encode_gld_arg_flags(ki.args[a]);
                    dst.arg_sizes[a] = encode_gld_arg_size(ki.args[a]);
                }
            }
            cf_names[i] = CFStringCreateWithCString(kCFAllocatorDefault, ki.name, kCFStringEncodingUTF8);
        }
        prog->kernel_names = CFArrayCreate(kCFAllocatorDefault,
                                           reinterpret_cast<const void **>(cf_names.data()),
                                           static_cast<CFIndex>(num_kernels),
                                           &kCFTypeArrayCallBacks);
        for (CFStringRef s : cf_names) {
            if (s) CFRelease(s);
        }
    } else {
        prog->kernel_names = CFArrayCreate(kCFAllocatorDefault, nullptr, 0, &kCFTypeArrayCallBacks);
    }

    if (prog->cfg) {
        prog->cfg->binary_data = prog->mtlb->data();
        prog->cfg->binary_size = prog->mtlb->size();
        prog->cfg->binary_type = 2u;  // Matches AppleMetalOpenGLRenderer GLDComputeProgramConfigRec.binary_type
        prog->cfg->kernels = prog->gld_kernels;
        prog->cfg->num_kernels = prog->num_kernels;
        prog->cfg->kernel_names = prog->kernel_names;
        prog->cfg->build_log = prog->build_log;
    }
    return true;
}

// ============================================================================
// Compute Dispatch Plan (Exact Port of NVMTLDispatchPlan)
// ============================================================================

struct CLDispatchPlan {
    struct Axis {
        uint32_t grid = 1;
        uint32_t nominal = 1;
        uint32_t groups = 1;
        uint32_t tail = 0;
        uint32_t limit = UINT32_MAX;
        uint32_t runs = 1;

        void configure(size_t extent, size_t stride, size_t count, uint32_t max_groups) {
            grid = static_cast<uint32_t>(extent);
            nominal = static_cast<uint32_t>(stride);
            groups = static_cast<uint32_t>(count);
            const uint32_t last = grid - (groups - 1u) * nominal;
            tail = last < nominal ? last : 0u;
            limit = max_groups;
            const uint32_t full = groups - (tail != 0u ? 1u : 0u);
            runs = (full > limit ? 1u + (full - 1u) / limit : (full != 0u ? 1u : 0u)) + (tail != 0u ? 1u : 0u);
        }
    };

    Axis axes[3];
    size_t count = 1;
    bool partial = false;

    CLDispatchPlan(const size_t grid[3], const size_t local[3], const size_t groups[3]) {
        axes[0].configure(grid[0], local[0], groups[0], UINT32_MAX);
        axes[1].configure(grid[1], local[1], groups[1], UINT16_MAX);
        axes[2].configure(grid[2], local[2], groups[2], UINT16_MAX);
        count = static_cast<size_t>(axes[0].runs) * axes[1].runs * axes[2].runs;
        partial = axes[0].tail || axes[1].tail || axes[2].tail;
    }

    bool needs_origin() const { return partial || count > 1u; }

    void select(size_t index, NVMTLRootCbuf &root, NVAirQmdDesc &qd) const {
        for (unsigned i = 0; i < 3u; ++i) {
            const Axis &ax = axes[i];
            uint32_t run = 0u;
            if (ax.runs > 1u) {
                run = static_cast<uint32_t>(index % ax.runs);
                index /= ax.runs;
            }
            const bool last = ax.tail && run == ax.runs - 1u;
            const uint32_t origin = last ? ax.groups - 1u : run * ax.limit;
            const uint32_t full = ax.groups - (ax.tail != 0u ? 1u : 0u);
            root.grid_threads[i] = ax.grid;
            root.grid_groups[i] = ax.groups;
            root.dispatch_tg[i] = ax.nominal;
            root.group_origin[i] = origin;
            root.tg_threads[i] = last ? ax.tail : ax.nominal;
            qd.grid_size[i] = last ? 1u : std::min(full - origin, ax.limit);
            qd.local_size[i] = static_cast<uint16_t>(root.tg_threads[i]);
        }
    }
};

void choose_default_local_size(uint32_t work_dim,
                               const size_t gsize[3],
                               size_t max_wg,
                               bool allow_nonuniform,
                               size_t out_lsize[3]) {
    out_lsize[0] = 1;
    out_lsize[1] = 1;
    out_lsize[2] = 1;
    const size_t cap = std::min<size_t>(max_wg ? max_wg : 256u, 256u);

    auto largest_divisor = [](size_t n, size_t limit) -> size_t {
        if (n <= limit) return n;
        for (size_t d = limit; d >= 1u; --d) {
            if ((n % d) == 0u) return d;
        }
        return 1u;
    };

    if (work_dim == 1u) {
        size_t l0 = largest_divisor(gsize[0], cap);
        if ((l0 < 32u || (allow_nonuniform && (l0 & 31u) != 0u)) && gsize[0] > 32u) {
            l0 = std::min<size_t>(cap & ~31ull, gsize[0] >= 256u ? 256u : ((gsize[0] + 31u) & ~31ull));
            if (l0 < 32u) l0 = std::min<size_t>(cap, 32u);
        }
        out_lsize[0] = l0;
        return;
    }
    if (work_dim == 2u) {
        size_t target_x = (cap >= 256u) ? 16u : 8u;
        size_t l0 = largest_divisor(gsize[0], std::min<size_t>(cap, target_x * 2u));
        if ((l0 < 8u || (allow_nonuniform && l0 < target_x)) && gsize[0] >= target_x) {
            l0 = target_x;
        }
        size_t rem = cap / l0;
        size_t l1 = largest_divisor(gsize[1], rem);
        if ((l1 < 4u || (allow_nonuniform && l0 * l1 < 64u)) && gsize[1] >= 8u && rem >= 8u) {
            l1 = std::min<size_t>(rem, (l0 >= 16u) ? 16u : 8u);
        }
        out_lsize[0] = l0;
        out_lsize[1] = l1;
        return;
    }
    // 3D
    size_t l0 = largest_divisor(gsize[0], std::min<size_t>(cap, 8u));
    if (allow_nonuniform && l0 < 8u && gsize[0] >= 8u && cap >= 8u) l0 = 8u;
    size_t l1 = largest_divisor(gsize[1], std::min<size_t>(cap / l0, 8u));
    if (allow_nonuniform && l1 < 4u && gsize[1] >= 4u && (cap / l0) >= 4u) l1 = std::min<size_t>(cap / l0, 8u);
    size_t l2 = largest_divisor(gsize[2], std::min<size_t>(cap / (l0 * l1), 4u));
    if (allow_nonuniform && l2 < 2u && gsize[2] >= 2u && (cap / (l0 * l1)) >= 2u) l2 = std::min<size_t>(cap / (l0 * l1), 4u);
    out_lsize[0] = l0;
    out_lsize[1] = l1;
    out_lsize[2] = std::min<size_t>(l2, 64u);
}

// Exact port of NVMTLEncoders.mm combineThreadgroups (2x-3x SM occupancy when compiler proves global-ID-only)
void combine_cl_threadgroups(size_t groups[3],
                             size_t threads[3],
                             const size_t grid[3],
                             const NVAirShaderResult *res,
                             uint32_t tpcs,
                             size_t max_threads) {
    if (!res ||
        !res->reflection.can_pair_threadgroups ||
        res->reflection.has_fixed_workgroup_size ||
        res->smem_size ||
        res->smem_scratch_per_thread ||
        res->num_control_barriers ||
        !tpcs ||
        !res->max_warps_per_sm ||
        grid[0] < threads[0] ||
        grid[1] < threads[1]) {
        return;
    }
    const size_t lanes = threads[0] * threads[1];
    const uint64_t wave = 2ull * tpcs * res->max_warps_per_sm;
    if (lanes < 32u) {
        if ((grid[0] % threads[0]) != 0u ||
            (grid[1] % threads[1]) != 0u ||
            (32u % lanes) != 0u ||
            (grid[0] * grid[1]) / 32u < wave ||
            max_threads < 32u) {
            return;
        }
        if (res->reflection.num_bindings > NVAIR_MAX_BINDINGS) return;
        for (uint32_t i = 0; i < res->reflection.num_bindings; ++i) {
            if (res->reflection.bindings[i].kind == NVAIR_BINDING_THREADGROUP) return;
        }
        const size_t target =
            (max_threads >= 64u && res->local_size[0] >= 64u && res->max_warps_per_sm >= 2u) ? 64u : 32u;
        size_t x = 1u, y = 1u;
        while (x * lanes < target && (groups[0] % (2u * x)) == 0u) x *= 2u;
        while (x * y * lanes < target && (groups[1] % (2u * y)) == 0u) y *= 2u;
        if (x * y * lanes >= 32u && x * y * lanes <= res->local_size[0]) {
            groups[0] /= x;
            groups[1] /= y;
            threads[0] *= x;
            threads[1] *= y;
        }
        return;
    }
    if (lanes != 32u || threads[2] != 1u || groups[0] * groups[1] < wave) return;
    for (unsigned factor : {2u, 3u}) {
        const size_t new_lanes = lanes * factor;
        if (factor > res->max_warps_per_sm || new_lanes > max_threads || new_lanes > res->local_size[0] ||
            new_lanes > 1024u) {
            return;
        }
        if (threads[1] == 1u && (grid[0] % (factor * threads[0])) == 0u) {
            groups[0] /= factor;
            threads[0] *= factor;
            return;
        }
        if ((grid[1] % (factor * threads[1])) == 0u) {
            groups[1] /= factor;
            threads[1] *= factor;
            return;
        }
    }
}

// ============================================================================
// Sampler Mapping Helpers (Inline AIR Samplers & OpenCL Sampler Bitmask)
// ============================================================================

NVMTLAddressMode map_air_inline_addr(uint8_t mode) {
    switch (mode) {
    case 0u: return NVMTL_ADDR_CLAMP_TO_BORDER;
    case 1u: return NVMTL_ADDR_CLAMP_TO_EDGE;
    case 2u: return NVMTL_ADDR_REPEAT;
    case 3u: return NVMTL_ADDR_MIRROR_REPEAT;
    case 4u: return NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE;
    default: return NVMTL_ADDR_CLAMP_TO_EDGE;
    }
}

NVMTLBorderColor map_air_inline_border(uint8_t bc) {
    switch (bc) {
    case 1u: return NVMTL_BORDER_OPAQUE_BLACK;
    case 2u: return NVMTL_BORDER_OPAQUE_WHITE;
    default: return NVMTL_BORDER_TRANSPARENT_BLACK;
    }
}

NVMTLSamplerDesc sampler_desc_from_air_inline(const NVAirInlineSampler &is) {
    NVMTLSamplerDesc sd {};
    sd.addr_u = map_air_inline_addr(is.addr_u);
    sd.addr_v = map_air_inline_addr(is.addr_v);
    sd.addr_w = map_air_inline_addr(is.addr_w);
    sd.mag_filter = is.mag_filter ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.min_filter = is.min_filter ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    if (is.mip_filter == 2u) {
        sd.mip_filter = NVMTL_MIP_FILTER_LINEAR;
    } else if (is.mip_filter == 1u) {
        sd.mip_filter = NVMTL_MIP_FILTER_NEAREST;
    } else {
        sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    }
    sd.max_anisotropy = is.max_anisotropy ? is.max_anisotropy : 1u;
    sd.normalized_coords = is.normalized_coords;
    sd.lod_min_clamp = std::isfinite(is.lod_min_clamp) ? is.lod_min_clamp : 0.0f;
    sd.lod_max_clamp = std::isfinite(is.lod_max_clamp) ? is.lod_max_clamp : 15.0f;
    sd.border_color = map_air_inline_border(is.border_color);
    return sd;
}

NVMTLSamplerDesc sampler_desc_from_cl_mask(uint32_t mask) {
    NVMTLSamplerDesc sd {};
    if (mask & 0x01u) {
        sd.addr_u = sd.addr_v = sd.addr_w = NVMTL_ADDR_REPEAT;
    } else if (mask & 0x02u) {
        sd.addr_u = sd.addr_v = sd.addr_w = NVMTL_ADDR_MIRROR_REPEAT;
    } else if (mask & 0x04u) {
        sd.addr_u = sd.addr_v = sd.addr_w = NVMTL_ADDR_CLAMP_TO_BORDER;
    } else if (mask & 0x08u) {
        sd.addr_u = sd.addr_v = sd.addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
    } else {
        sd.addr_u = sd.addr_v = sd.addr_w = NVMTL_ADDR_CLAMP_TO_ZERO;
    }
    const bool linear = ((mask & 0x20u) == 0u) && ((mask & 0x40u) != 0u);
    sd.mag_filter = linear ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.min_filter = linear ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    sd.max_anisotropy = 1u;
    sd.normalized_coords = ((mask & 0x80u) != 0u);
    sd.lod_min_clamp = 0.0f;
    sd.lod_max_clamp = 0.0f;
    sd.border_color = NVMTL_BORDER_TRANSPARENT_BLACK;
    return sd;
}

// ============================================================================
// Device GDDR6 VRAM Shader Slab & Program-Level Variant Cache
// ============================================================================

bool dev_alloc_cl_shader_slab(NVGLDeviceRec *dev,
                              size_t bytes,
                              size_t align,
                              NVGLBuffer *out_slab,
                              uint64_t *out_va,
                              size_t *out_off) {
    if (!dev || !dev->ioaccel_dev || !out_slab || !out_va || !out_off || bytes == 0u) {
        return false;
    }
    ScopedMutex guard(&dev->cl_slab_lock);
    size_t off = align_up(dev->cl_shader_slab_off, align ? align : 256u);
    if (dev->cl_shader_slab_count == 0u ||
        off + bytes > dev->cl_shader_slabs[dev->cl_shader_slab_count - 1u].size) {
        if (dev->cl_shader_slab_count >= 32u) {
            return false;
        }
        const size_t slab_sz = std::max<size_t>(kClShaderSlabBytes, align_up(bytes, 4096u));
        NVGLBuffer slab {};
        if (!nvgl_buffer_alloc(dev->ioaccel_dev, slab_sz, true, false, &slab)) {
            return false;
        }
        dev->cl_shader_slabs[dev->cl_shader_slab_count++] = slab;
        dev->cl_shader_slab_off = 0u;
        off = 0u;
    }
    const NVGLBuffer &cur = dev->cl_shader_slabs[dev->cl_shader_slab_count - 1u];
    *out_slab = cur;
    *out_va = cur.gpu_va + off;
    *out_off = off;
    dev->cl_shader_slab_off = off + bytes;
    return true;
}

bool ensure_variant_uploaded_on_queue_locked(NVGLCLQueueRec *q, const std::shared_ptr<NVGLCLCompiledVariant> &v) {
    if (!q || !q->dev || !v || !v->res || !v->res->code || v->res->code_size == 0u) {
        return false;
    }
    if (v->uploaded.load(std::memory_order_acquire)) {
        return v->code_va != 0ull;
    }
    ScopedMutex uguard(&v->upload_lock);
    if (v->uploaded.load(std::memory_order_acquire)) {
        return v->code_va != 0ull;
    }

    NVGLDeviceRec *dev = q->dev;
    // Turing+ SM I-cache hardware prefetcher fetches up to 2 KiB past EXIT; add a mapped 4 KiB zero guard tail.
    const size_t code_alloc = align_up(v->res->code_size + 4096u, 4096u);
    const size_t ro_alloc =
        (v->res->rodata && v->res->rodata_size > 0u) ? align_up(std::max<size_t>(v->res->rodata_size, 256u), 256u) : 0u;

    NVGLBuffer code_slab {}, ro_slab {};
    uint64_t code_va = 0ull, ro_va = 0ull;
    size_t code_off = 0u, ro_off = 0u;
    bool slab_ok = dev_alloc_cl_shader_slab(dev, code_alloc, 4096u, &code_slab, &code_va, &code_off);
    if (slab_ok && ro_alloc > 0u) {
        slab_ok = dev_alloc_cl_shader_slab(dev, ro_alloc, 256u, &ro_slab, &ro_va, &ro_off);
    }

    if (slab_ok) {
        std::vector<uint8_t> code_padded(code_alloc, 0u);
        std::memcpy(code_padded.data(), v->res->code, v->res->code_size);
        bool up_ok = cl_upload_gpu_buf_range_locked(q, &code_slab, code_off, code_padded.data(), code_alloc, false);
        if (up_ok && ro_alloc > 0u) {
            std::vector<uint8_t> ro_padded(ro_alloc, 0u);
            std::memcpy(ro_padded.data(), v->res->rodata, v->res->rodata_size);
            up_ok = cl_upload_gpu_buf_range_locked(q, &ro_slab, ro_off, ro_padded.data(), ro_alloc, false);
        }
        if (up_ok) {
            v->is_slab_backed = true;
            v->code_buf = code_slab;
            v->code_va = code_va;
            v->rodata_buf = ro_slab;
            v->rodata_va = ro_va;
            g_cl_code_gen.fetch_add(1u, std::memory_order_release);
            v->uploaded.store(true, std::memory_order_release);
            return true;
        }
    }

    // Fallback to dedicated sysmem allocation if VRAM shader slab is exhausted
    if (!nvgl_buffer_alloc(dev->ioaccel_dev, code_alloc, false, false, &v->code_buf)) {
        return false;
    }
    std::memset(v->code_buf.cpu_ptr, 0, code_alloc);
    std::memcpy(v->code_buf.cpu_ptr, v->res->code, v->res->code_size);
    v->code_va = v->code_buf.gpu_va;
    if (ro_alloc > 0u) {
        if (!nvgl_buffer_alloc(dev->ioaccel_dev, ro_alloc, false, false, &v->rodata_buf)) {
            nvgl_buffer_free(&v->code_buf);
            std::memset(&v->code_buf, 0, sizeof(v->code_buf));
            v->code_va = 0ull;
            return false;
        }
        std::memset(v->rodata_buf.cpu_ptr, 0, ro_alloc);
        std::memcpy(v->rodata_buf.cpu_ptr, v->res->rodata, v->res->rodata_size);
        v->rodata_va = v->rodata_buf.gpu_va;
    }
    v->is_slab_backed = false;
    g_cl_code_gen.fetch_add(1u, std::memory_order_release);
    v->uploaded.store(true, std::memory_order_release);
    return true;
}

std::shared_ptr<NVGLCLCompiledVariant> get_or_compile_variant(NVGLCLKernelRec *kern,
                                                              bool nonuniform,
                                                              bool disable_smem_scratch,
                                                              uint16_t max_threads_override,
                                                              bool *out_compiled_new,
                                                              const uint16_t *explicit_wg_ov = nullptr,
                                                              bool zero_global_offset = true) {
    if (out_compiled_new) *out_compiled_new = false;
    if (!kern || !kern->sg || !kern->sg->dev || !kern->mtlb || kern->mtlb->empty() || !kern->var_cache) {
        return nullptr;
    }

    uint16_t wg_ov[3] = {0, 0, 0};
    if (kern->info.has_reqd_work_group_size) {
        wg_ov[0] = static_cast<uint16_t>(kern->info.reqd_work_group_size[0]);
        wg_ov[1] = static_cast<uint16_t>(kern->info.reqd_work_group_size[1]);
        wg_ov[2] = static_cast<uint16_t>(kern->info.reqd_work_group_size[2]);
    } else if (explicit_wg_ov && explicit_wg_ov[0] > 0u) {
        wg_ov[0] = explicit_wg_ov[0];
        wg_ov[1] = explicit_wg_ov[1] ? explicit_wg_ov[1] : 1u;
        wg_ov[2] = explicit_wg_ov[2] ? explicit_wg_ov[2] : 1u;
    }

    // 1. Check program-level in-memory SASS cache by exact compile key (zero recompile & zero eviction).
    {
        ScopedMutex cguard(&kern->var_cache->lock);
        for (const auto &v : kern->var_cache->variants) {
            if (v && v->res &&
                v->nonuniform == nonuniform &&
                v->disable_smem_scratch == disable_smem_scratch &&
                v->max_threads_override == max_threads_override &&
                v->zero_global_offset == zero_global_offset &&
                v->wg_ov[0] == wg_ov[0] && v->wg_ov[1] == wg_ov[1] && v->wg_ov[2] == wg_ov[2] &&
                v->kernel_name == kern->info.name) {
                return v;
            }
        }
    }

    NVGLDeviceRec *dev = kern->sg->dev;
    NVAirCompiler *air = nvgl_device_get_air_compiler(dev);
    if (!air) {
        return nullptr;
    }

    NVAirShaderResult *res = nullptr;
    NVAirStatus st = NVAIR_ERR_INVALID_ARG;
    {
        ScopedMutex air_guard(&dev->air_lock);
        st = nvgl_cl_compile_kernel_to_sass(air,
                                            kern->mtlb->data(),
                                            kern->mtlb->size(),
                                            kern->info.name,
                                            wg_ov,
                                            nonuniform,
                                            disable_smem_scratch,
                                            max_threads_override,
                                            zero_global_offset,
                                            kern->scalar_arg_mask,
                                            dev->shader_cache_dir,
                                            &res);
    }
    if (st != NVAIR_OK || !res) {
        NVGL_LOG("CL kernel '%s' compile FAILED (st=%d, nonuniform=%d, no_smem=%d, max_t=%u): %s",
                 kern->info.name,
                 static_cast<int>(st),
                 nonuniform ? 1 : 0,
                 disable_smem_scratch ? 1 : 0,
                 static_cast<unsigned>(max_threads_override),
                 res ? res->error_msg : "no result");
        if (res) nvair_result_destroy(res);
        return nullptr;
    }

    auto v = std::make_shared<NVGLCLCompiledVariant>();
    v->kernel_name = kern->info.name;
    v->wg_ov[0] = wg_ov[0];
    v->wg_ov[1] = wg_ov[1];
    v->wg_ov[2] = wg_ov[2];
    v->nonuniform = nonuniform;
    v->disable_smem_scratch = disable_smem_scratch;
    v->max_threads_override = max_threads_override;
    v->zero_global_offset = zero_global_offset;
    v->res = res;
    uint32_t hw_mask = 0u;
    const uint32_t nhw = std::min<uint32_t>(res->reflection.num_hw_cbufs, NV_MAX_HW_CBUFS);
    for (uint32_t k = 0; k < nhw; ++k) {
        const uint32_t slot = res->reflection.hw_cbuf_slots[k];
        if (slot < NV_ROOT_CBUF_MAX_BUFFERS) {
            hw_mask |= (1u << slot);
            const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
            if (req > v->hw_cbuf_req_bytes[slot]) {
                v->hw_cbuf_req_bytes[slot] = req;
            }
        }
    }
    v->hw_cbuf_slot_mask = hw_mask;
    v->has_packed_scalars = (hw_mask & (1u << NVAIR_CL_SCALARS_SLOT)) != 0u;
    v->packed_scalars_bytes = v->hw_cbuf_req_bytes[NVAIR_CL_SCALARS_SLOT];
    bool has_img = false;
    for (uint32_t bi = 0; bi < res->reflection.num_bindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        if (b.kind == NVAIR_BINDING_TEXTURE ||
            (b.kind == NVAIR_BINDING_BUFFER && b.slot == NVAIR_CL_IMAGES_SLOT)) {
            has_img = true;
            break;
        }
    }
    v->has_any_image = has_img;

    {
        ScopedMutex cguard(&kern->var_cache->lock);
        // Re-check in case another thread raced on the same key
        for (const auto &existing : kern->var_cache->variants) {
            if (existing && existing->res &&
                existing->nonuniform == nonuniform &&
                existing->disable_smem_scratch == disable_smem_scratch &&
                existing->max_threads_override == max_threads_override &&
                existing->zero_global_offset == zero_global_offset &&
                existing->wg_ov[0] == wg_ov[0] && existing->wg_ov[1] == wg_ov[1] && existing->wg_ov[2] == wg_ov[2] &&
                existing->kernel_name == kern->info.name) {
                return existing;
            }
        }
        kern->var_cache->variants.push_back(v);
    }

    if (out_compiled_new) *out_compiled_new = true;
    return v;
}

}  // namespace

// ============================================================================
// Queue Exports
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateQueue(void *sg_raw,
                                          void **out_q,
                                          void *unused_0,
                                          const void *state_raw,
                                          void *out_config) {
    (void)unused_0;
    (void)out_config;
    if (!sg_raw || !out_q) {
        return NVGL_CGL_BAD_VALUE;
    }
    auto *sg = static_cast<NVGLShareGroupRec *>(sg_raw);
    if (!sg->dev || !sg->dev->ioaccel_dev) {
        return NVGL_CGL_BAD_CONTEXT;
    }
    NVGLDeviceRec *dev = sg->dev;

    auto *q = new (std::nothrow) NVGLCLQueueRec();
    if (!q) {
        return NVGL_CGL_BAD_ALLOC;
    }
    q->sg = sg;
    q->dev = dev;
    pthread_mutex_init(&q->lock, nullptr);
    if (state_raw) {
        const auto *st = static_cast<const GLDQueueStateRec *>(state_raw);
        q->flags = st->flags;
        q->priority = st->priority;
    }

    q->ioq = nvgl_queue_create(dev->ioaccel_dev);
    bool ok = (q->ioq != nullptr);
    for (uint32_t r = 0; r < kClRingSlots && ok; ++r) {
        ok = nvgl_buffer_alloc(dev->ioaccel_dev, kPushBufBytes, false, false, &q->rings[r].push_buf) &&
             nvgl_buffer_alloc(dev->ioaccel_dev, kQmdBufBytes, false, false, &q->rings[r].qmd_buf) &&
             nvgl_buffer_alloc(dev->ioaccel_dev, kCbufBufBytes, false, false, &q->rings[r].cbuf_buf);
    }
    if (ok) ok = nvgl_buffer_alloc(dev->ioaccel_dev, static_cast<size_t>(kTicPoolCount) * NVMTL_TIC_SIZE, false, false, &q->tic_pool);
    if (ok) ok = nvgl_buffer_alloc(dev->ioaccel_dev, static_cast<size_t>(kTscPoolCount) * NVMTL_TSC_SIZE, false, false, &q->tsc_pool);
    if (ok) ok = nvgl_buffer_alloc(dev->ioaccel_dev, kZeroPageBytes, false, false, &q->zero_page);

    if (!ok) {
        if (q->zero_page.ioaccel_res) nvgl_buffer_free(&q->zero_page);
        if (q->tsc_pool.ioaccel_res) nvgl_buffer_free(&q->tsc_pool);
        if (q->tic_pool.ioaccel_res) nvgl_buffer_free(&q->tic_pool);
        for (uint32_t r = 0; r < kClRingSlots; ++r) {
            if (q->rings[r].cbuf_buf.ioaccel_res) nvgl_buffer_free(&q->rings[r].cbuf_buf);
            if (q->rings[r].qmd_buf.ioaccel_res) nvgl_buffer_free(&q->rings[r].qmd_buf);
            if (q->rings[r].push_buf.ioaccel_res) nvgl_buffer_free(&q->rings[r].push_buf);
        }
        if (q->ioq) nvgl_queue_destroy(q->ioq);
        pthread_mutex_destroy(&q->lock);
        delete q;
        return NVGL_CGL_BAD_ALLOC;
    }

    std::memset(q->zero_page.cpu_ptr, 0, kZeroPageBytes);
    // Pre-populate static zero-offset dispatch metadata slots {0, 0, 0, work_dim} at +256/+512/+768.
    for (uint32_t dim = 1u; dim <= 3u; ++dim) {
        uint32_t dm[4] = {0u, 0u, 0u, dim};
        std::memcpy(reinterpret_cast<uint8_t *>(q->zero_page.cpu_ptr) + static_cast<size_t>(dim) * 256u, dm, sizeof(dm));
    }
    std::memset(q->tic_pool.cpu_ptr, 0, static_cast<size_t>(kTicPoolCount) * NVMTL_TIC_SIZE);
    std::memset(q->tsc_pool.cpu_ptr, 0, static_cast<size_t>(kTscPoolCount) * NVMTL_TSC_SIZE);

    // Slot 0 of TIC pool = null TIC; slot 0 of TSC pool = default nearest/clamp-to-edge sampler.
    NVMTLTicDesc null_tic {};
    nvmtl_null_pack_tic(&dev->hw_info, q->zero_page.gpu_va, &null_tic);
    std::memcpy(q->tic_pool.cpu_ptr, null_tic.bits, NVMTL_TIC_SIZE);

    NVMTLSamplerDesc def_sd {};
    def_sd.addr_u = def_sd.addr_v = def_sd.addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
    def_sd.mag_filter = def_sd.min_filter = NVMTL_FILTER_NEAREST;
    def_sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    def_sd.max_anisotropy = 1u;
    def_sd.normalized_coords = true;
    NVMTLTscDesc def_tsc {};
    nvmtl_sampler_pack_tsc(&dev->hw_info, &def_sd, &def_tsc);
    std::memcpy(q->tsc_pool.cpu_ptr, def_tsc.bits, NVMTL_TSC_SIZE);

    std::memset(&q->empty_root, 0, sizeof(q->empty_root));
    for (uint32_t i = 0; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        q->empty_root.buffers[i] = q->zero_page.gpu_va;
    }

    *out_q = q;
    NVGL_LOG("gldCreateQueue OK: q=%p flags=0x%x", static_cast<void *>(q), q->flags);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyQueue(void *q_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    if (!q) return NVGL_CGL_NO_ERROR;
    {
        ScopedMutex guard(&q->lock);
        cl_queue_wait_idle_locked(q);
    }
    if (q->img_stage_buf.ioaccel_res) nvgl_buffer_free(&q->img_stage_buf);
    if (q->up_stage_buf[0].ioaccel_res) nvgl_buffer_free(&q->up_stage_buf[0]);
    if (q->up_stage_buf[1].ioaccel_res) nvgl_buffer_free(&q->up_stage_buf[1]);
    if (q->dn_stage_buf[0].ioaccel_res) nvgl_buffer_free(&q->dn_stage_buf[0]);
    if (q->dn_stage_buf[1].ioaccel_res) nvgl_buffer_free(&q->dn_stage_buf[1]);
    if (q->slm_buf.ioaccel_res) nvgl_buffer_free(&q->slm_buf);
    if (q->zero_page.ioaccel_res) nvgl_buffer_free(&q->zero_page);
    if (q->tsc_pool.ioaccel_res) nvgl_buffer_free(&q->tsc_pool);
    if (q->tic_pool.ioaccel_res) nvgl_buffer_free(&q->tic_pool);
    for (uint32_t r = 0; r < kClRingSlots; ++r) {
        if (q->rings[r].cbuf_buf.ioaccel_res) nvgl_buffer_free(&q->rings[r].cbuf_buf);
        if (q->rings[r].qmd_buf.ioaccel_res) nvgl_buffer_free(&q->rings[r].qmd_buf);
        if (q->rings[r].push_buf.ioaccel_res) nvgl_buffer_free(&q->rings[r].push_buf);
    }
    if (q->ioq) nvgl_queue_destroy(q->ioq);
    pthread_mutex_destroy(&q->lock);
    delete q;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT void gldFlushQueue(void *q_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    if (!q) return;
    if (q->batch_active_atomic.load(std::memory_order_acquire)) {
        if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.flush_queue_calls.fetch_add(1u, std::memory_order_relaxed);
        ScopedMutex guard(&q->lock);
        cl_queue_flush_batch_locked(q);
    }
}

extern "C" NVGL_EXPORT int gldFinishQueue(void *q_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    if (!q) return NVGL_CGL_NO_ERROR;
    ScopedMutex guard(&q->lock);
    cl_queue_wait_idle_locked(q);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Queue Fence Exports
// ============================================================================

extern "C" bool nvgl_cl_fence_is_complete(NVGLFenceRec *f) {
    if (!f || f->signaled || f->status >= 3u) {
        return true;
    }
    auto *fq = static_cast<NVGLCLQueueRec *>(f->cl_queue);
    if (!fq || !fq->ioq || f->seq == 0ull) {
        f->status = 3u;
        f->signaled = true;
        return true;
    }
    if (nvgl_queue_get_completed_seq(fq->ioq) >= f->seq) {
        f->status = 3u;
        f->signaled = true;
        f->timestamps[1] = mach_absolute_time();
        return true;
    }
    if (fq->batch_active_atomic.load(std::memory_order_acquire) &&
        f->seq > nvgl_queue_get_submitted_seq(fq->ioq)) {
        ScopedMutex guard(&fq->lock);
        cl_queue_flush_batch_locked(fq);
    }
    if (nvgl_queue_get_completed_seq(fq->ioq) >= f->seq) {
        f->status = 3u;
        f->signaled = true;
        f->timestamps[1] = mach_absolute_time();
        return true;
    }
    return false;
}

extern "C" NVGL_EXPORT void gldSetFenceOnQueue(void *q_raw, void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    auto *f = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !f) return;
    ScopedMutex guard(&q->lock);
    cl_queue_attach_fence_locked(q, f, !q->batch_active && q->last_seq == 0ull);
}

extern "C" NVGL_EXPORT void gldWaitForFenceOnQueue(void *q_raw, void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    auto *f = static_cast<NVGLFenceRec *>(fence_raw);
    if (!f || !f->cl_queue || f->seq == 0ull) return;
    auto *fq = static_cast<NVGLCLQueueRec *>(f->cl_queue);
    if (fq != q && fq->ioq) {
        if (fq->batch_active_atomic.load(std::memory_order_acquire)) {
            ScopedMutex guard(&fq->lock);
            cl_queue_flush_batch_locked(fq);
        }
        nvgl_queue_wait_seq(fq->ioq, f->seq);
        f->status = 3u;
        f->signaled = true;
        f->timestamps[1] = mach_absolute_time();
    }
}

extern "C" NVGL_EXPORT void gldFlushFenceOnQueue(void *q_raw, void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    auto *f = static_cast<NVGLFenceRec *>(fence_raw);
    auto *fq = (f && f->cl_queue) ? static_cast<NVGLCLQueueRec *>(f->cl_queue) : q;
    if (fq && fq->batch_active_atomic.load(std::memory_order_acquire) &&
        (!f || f->seq == 0ull || !fq->ioq || f->seq > nvgl_queue_get_submitted_seq(fq->ioq))) {
        ScopedMutex guard(&fq->lock);
        cl_queue_flush_batch_locked(fq);
    }
    if (f && f->status == 0u) {
        f->status = 1u;
    }
}

extern "C" NVGL_EXPORT int gldFinishFenceOnQueue(void *q_raw, void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    auto *f = static_cast<NVGLFenceRec *>(fence_raw);
    auto *fq = (f && f->cl_queue) ? static_cast<NVGLCLQueueRec *>(f->cl_queue) : q;
    if (fq && fq->ioq) {
        if (!(f && f->seq != 0ull && nvgl_queue_get_completed_seq(fq->ioq) >= f->seq)) {
            if (fq->batch_active_atomic.load(std::memory_order_acquire) &&
                (!f || f->seq == 0ull || f->seq > nvgl_queue_get_submitted_seq(fq->ioq))) {
                ScopedMutex guard(&fq->lock);
                cl_queue_flush_batch_locked(fq);
            }
            if (f && f->seq != 0ull) {
                nvgl_queue_wait_seq(fq->ioq, f->seq);
            } else {
                nvgl_queue_wait_idle(fq->ioq);
            }
        }
    }
    if (f) {
        f->status = 3u;
        f->signaled = true;
        f->timestamps[1] = mach_absolute_time();
    }
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Queue Buffer / Texture Copy & Fill Exports
// ============================================================================

extern "C" NVGL_EXPORT int gldCopyBufferDataWithQueue(void *q_raw,
                                                      const void *src_region_raw,
                                                      void *src_buf_raw,
                                                      const void *dst_region_raw,
                                                      void *dst_buf_raw,
                                                      uint32_t is_fill,
                                                      void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    const auto *src_reg = static_cast<const GLDBufferImageRegionRec *>(src_region_raw);
    const auto *dst_reg = static_cast<const GLDBufferImageRegionRec *>(dst_region_raw);
    auto *src_buf = static_cast<NVGLBufferRec *>(src_buf_raw);
    auto *dst_buf = static_cast<NVGLBufferRec *>(dst_buf_raw);
    auto *fence = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !src_reg || !dst_reg || !src_buf || !dst_buf) {
        return kCLErrInvalidValue;
    }

    ScopedMutex guard(&q->lock);

    const size_t row_bytes = dst_reg->width ? dst_reg->width : src_reg->width;
    const size_t h = dst_reg->height ? dst_reg->height : 1u;
    const size_t d = dst_reg->depth ? dst_reg->depth : 1u;
    const size_t src_rp = src_reg->row_pitch ? src_reg->row_pitch : row_bytes;
    const size_t src_sp = src_reg->slice_pitch ? src_reg->slice_pitch : src_rp * h;
    const size_t dst_rp = dst_reg->row_pitch ? dst_reg->row_pitch : row_bytes;
    const size_t dst_sp = dst_reg->slice_pitch ? dst_reg->slice_pitch : dst_rp * h;
    const size_t src_off = src_reg->byte_offset;
    const size_t dst_off = dst_reg->byte_offset;

    if (row_bytes == 0u) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    const bool src_host = is_host_transfer_buf(src_buf);
    const bool dst_host = is_host_transfer_buf(dst_buf);

    size_t row_h = 0u;
    size_t total_rect_bytes = 0u;
    if (__builtin_mul_overflow(row_bytes, h, &row_h) ||
        __builtin_mul_overflow(row_h, d, &total_rect_bytes)) {
        return kCLErrInvalidValue;
    }
    auto gpu_range_valid = [](const NVGLBuffer &b, size_t off, size_t len) -> bool {
        size_t end = 0u;
        return !__builtin_add_overflow(off, len, &end) && end <= b.size &&
               (UINT64_MAX - b.gpu_va >= end);
    };

    // ---- clEnqueueFillBuffer ----
    if (is_fill != 0u) {
        size_t pat_sz = src_reg->width ? src_reg->width : (src_reg->elem_size ? src_reg->elem_size : 1u);
        uint8_t pat_stack[128] {};
        std::vector<uint8_t> pat_heap;
        uint8_t *pat_ptr = pat_stack;
        if (pat_sz > sizeof(pat_stack)) {
            pat_heap.assign(pat_sz, 0u);
            pat_ptr = pat_heap.data();
        }
        if (src_host && get_buf_host_ptr(src_buf)) {
            std::memcpy(pat_ptr, get_buf_host_ptr(src_buf) + src_off, pat_sz);
        } else if (ensure_cl_buffer_gpu(src_buf)) {
            cl_download_gpu_buf_range_locked(q, &src_buf->gpu_buf, src_off, pat_ptr, pat_sz);
        } else if (get_buf_host_ptr(src_buf)) {
            std::memcpy(pat_ptr, get_buf_host_ptr(src_buf) + src_off, pat_sz);
        }

        bool fill_async = false;
        if (dst_host && get_buf_host_ptr(dst_buf)) {
            fill_pattern_rect_cpu(get_buf_host_ptr(dst_buf), dst_off, dst_rp, dst_sp, pat_ptr, pat_sz, row_bytes, h, d);
        } else if (ensure_cl_buffer_gpu_on_queue_locked(q, dst_buf)) {
            const bool contig_dst = (h == 1u && d == 1u) ||
                                    (dst_rp == row_bytes && (d == 1u || dst_sp == row_h));
            const size_t total = total_rect_bytes;
            if (contig_dst && !gpu_range_valid(dst_buf->gpu_buf, dst_off, total)) {
                return kCLErrInvalidValue;
            }
            bool uniform_byte = (pat_sz >= 1u);
            for (size_t pi = 1u; pi < pat_sz && uniform_byte; ++pi) {
                if (pat_ptr[pi] != pat_ptr[0]) uniform_byte = false;
            }

            if (dst_buf->gpu_buf.is_vram && contig_dst && uniform_byte &&
                cl_queue_ensure_channel_init_locked(q)) {
                // Fast hardware GPU Copy Engine fill directly in GDDR6 VRAM, inlined into active command batch!
                if (!cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) {
                    return kCLErrOutOfResources;
                }
                if (!q->batch_active) {
                    cl_queue_open_batch_locked(q, false);
                }
                const uint64_t dst_va = dst_buf->gpu_buf.gpu_va + dst_off;
                if (q->hazards.has_dispatched) {
                    const CLVaRange dr {dst_va, (UINT64_MAX - dst_va < total) ? UINT64_MAX : (dst_va + total)};
                    if (q->hazards.written_ranges.overlaps(dr) || q->hazards.read_ranges.overlaps(dr)) {
                        nvmtl_emit_compute_barrier_scoped(&q->dev->hw_info, &q->batch_pb, true, true, false, false);
                        q->hazards.reset_after_barrier(false);
                    }
                }
                if (nvmtl_emit_fill_buffer(&q->dev->hw_info, &q->batch_pb, dst_va, total, pat_ptr[0])) {
                    q->batch_writes.add(&dst_buf->gpu_buf);
                    q->hazards.last_was_copy = true;
                    q->hazards.dirty_const_ranges.add(dst_va, total);
                    q->batch_ops++;
                    if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.inline_fills.fetch_add(1u, std::memory_order_relaxed);
                    fill_async = true;
                }
            } else if (dst_buf->gpu_buf.cpu_ptr && !dst_buf->gpu_buf.is_vram) {
                cl_queue_wait_idle_locked(q);
                fill_pattern_rect_cpu(static_cast<uint8_t *>(dst_buf->gpu_buf.cpu_ptr),
                                      dst_off, dst_rp, dst_sp, pat_ptr, pat_sz, row_bytes, h, d);
            } else if (contig_dst && cl_queue_ensure_channel_init_locked(q) && cl_queue_ensure_up_stage_bufs_locked(q)) {
                // Stream multi-byte fill pattern directly through ping-pong WC staging buffers (no std::vector copy!)
                if (!cl_queue_flush_batch_locked(q)) {
                    return kCLErrOutOfResources;
                }
                const uint32_t up_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ;
                for (size_t pos = 0; pos < total; ) {
                    size_t clen = std::min<size_t>(kClStageBufBytes, total - pos);
                    if (pat_sz > 1u && clen < total - pos && clen >= pat_sz) {
                        clen -= (clen % pat_sz);
                    }
                    const uint32_t slot = q->up_stage_next;
                    q->up_stage_next ^= 1u;
                    if (q->up_stage_seq[slot] != 0ull) {
                        if (!nvgl_queue_wait_seq(q->ioq, q->up_stage_seq[slot])) {
                            return kCLErrOutOfResources;
                        }
                        q->up_stage_seq[slot] = 0ull;
                    }
                    fill_pattern_rect_cpu(static_cast<uint8_t *>(q->up_stage_buf[slot].cpu_ptr),
                                          0u, clen, clen, pat_ptr, pat_sz, clen, 1u, 1u);
                    if (!cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) {
                        return kCLErrOutOfResources;
                    }
                    NVGLBuffer &pbuf = q->cur_push();
                    NVMTLPushBuf pb {};
                    nvmtl_push_init(&pb,
                                    reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                                    (pbuf.size - q->push_off) / sizeof(uint32_t),
                                    pbuf.gpu_va + q->push_off);
                    if (nvmtl_emit_copy_buffer(&q->dev->hw_info, &pb, q->up_stage_buf[slot].gpu_va,
                                               dst_buf->gpu_buf.gpu_va + dst_off + pos, clen) &&
                        nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb)) {
                        const size_t dw = nvmtl_push_dwords(&pb);
                        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
                        const NVGLBuffer *reads[] = {&pbuf, &q->up_stage_buf[slot]};
                        const NVGLBuffer *writes[] = {&dst_buf->gpu_buf};
                        const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, up_flags);
                        if (seq) {
                            q->last_seq = seq;
                            q->rings[q->cur_ring].seq = seq;
                            q->up_stage_seq[slot] = seq;
                        }
                        q->push_off += align_up(dw * sizeof(uint32_t), 64u);
                        fill_async = true;
                    }
                    pos += clen;
                }
            } else {
                const size_t span = (h == 1u && d == 1u) ? row_bytes : (dst_sp * (d - 1u) + dst_rp * (h - 1u) + row_bytes);
                std::vector<uint8_t> tmp(span, 0u);
                if (h > 1u || d > 1u) {
                    cl_download_gpu_buf_range_locked(q, &dst_buf->gpu_buf, dst_off, tmp.data(), span);
                }
                fill_pattern_rect_cpu(tmp.data(), 0u, dst_rp, dst_sp, pat_ptr, pat_sz, row_bytes, h, d);
                cl_upload_gpu_buf_range_locked(q, &dst_buf->gpu_buf, dst_off, tmp.data(), span, false);
            }
            dst_buf->gpu_written = true;
        }
        cl_queue_attach_fence_locked(q, fence, !fill_async);
        return NVGL_CGL_NO_ERROR;
    }

    // ---- Case 1: Host -> GPU (clEnqueueWriteBuffer / Rect) ----
    if (src_host && !dst_host) {
        const uint8_t *sh = get_buf_host_ptr(src_buf);
        bool write_async = false;
        if (sh && ensure_cl_buffer_gpu_on_queue_locked(q, dst_buf)) {
            if (dst_buf->gpu_buf.cpu_ptr && !dst_buf->gpu_buf.is_vram) {
                cl_queue_wait_idle_locked(q);
                copy_rect_cpu(static_cast<uint8_t *>(dst_buf->gpu_buf.cpu_ptr), dst_off, dst_rp, dst_sp,
                              sh, src_off, src_rp, src_sp, row_bytes, h, d);
            } else {
                const size_t total = total_rect_bytes;
                const bool contig_src = (h == 1u && d == 1u) ||
                                        (src_rp == row_bytes && (d == 1u || src_sp == row_h));
                const bool contig_dst = (h == 1u && d == 1u) ||
                                        (dst_rp == row_bytes && (d == 1u || dst_sp == row_h));
                if (contig_dst && !gpu_range_valid(dst_buf->gpu_buf, dst_off, total)) {
                    return kCLErrInvalidValue;
                }
                if (contig_src && contig_dst) {
                    // Direct zero-vector pipelined ping-pong DMA directly from host_ptr!
                    if (!cl_upload_gpu_buf_range_locked(q, &dst_buf->gpu_buf, dst_off, sh + src_off, total, true)) {
                        return kCLErrOutOfResources;
                    }
                    write_async = true;
                } else if (contig_dst && total <= kClStageBufBytes &&
                           cl_queue_ensure_channel_init_locked(q) && cl_queue_ensure_up_stage_bufs_locked(q)) {
                    if (!cl_queue_flush_batch_locked(q)) {
                        return kCLErrOutOfResources;
                    }
                    const uint32_t slot = q->up_stage_next;
                    q->up_stage_next ^= 1u;
                    if (q->up_stage_seq[slot] != 0ull) {
                        if (!nvgl_queue_wait_seq(q->ioq, q->up_stage_seq[slot])) {
                            return kCLErrOutOfResources;
                        }
                        q->up_stage_seq[slot] = 0ull;
                    }
                    copy_rect_cpu(static_cast<uint8_t *>(q->up_stage_buf[slot].cpu_ptr), 0u, row_bytes, row_h,
                                  sh, src_off, src_rp, src_sp, row_bytes, h, d);
                    if (!cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) {
                        return kCLErrOutOfResources;
                    }
                    NVGLBuffer &pbuf = q->cur_push();
                    NVMTLPushBuf pb {};
                    nvmtl_push_init(&pb,
                                    reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                                    (pbuf.size - q->push_off) / sizeof(uint32_t),
                                    pbuf.gpu_va + q->push_off);
                    if (nvmtl_emit_copy_buffer(&q->dev->hw_info, &pb, q->up_stage_buf[slot].gpu_va,
                                               dst_buf->gpu_buf.gpu_va + dst_off, total) &&
                        nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb)) {
                        const size_t dw = nvmtl_push_dwords(&pb);
                        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
                        const NVGLBuffer *reads[] = {&pbuf, &q->up_stage_buf[slot]};
                        const NVGLBuffer *writes[] = {&dst_buf->gpu_buf};
                        const uint32_t up_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ;
                        const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, up_flags);
                        if (seq) {
                            q->last_seq = seq;
                            q->rings[q->cur_ring].seq = seq;
                            q->up_stage_seq[slot] = seq;
                            write_async = true;
                        }
                        q->push_off += align_up(dw * sizeof(uint32_t), 64u);
                    }
                } else if (contig_dst) {
                    std::vector<uint8_t> packed(total);
                    copy_rect_cpu(packed.data(), 0u, row_bytes, row_bytes * h,
                                  sh, src_off, src_rp, src_sp, row_bytes, h, d);
                    cl_upload_gpu_buf_range_locked(q, &dst_buf->gpu_buf, dst_off, packed.data(), total, true);
                    write_async = true;
                } else {
                    for (size_t z = 0; z < d; ++z) {
                        for (size_t y = 0; y < h; ++y) {
                            cl_upload_gpu_buf_range_locked(q,
                                                           &dst_buf->gpu_buf,
                                                           dst_off + z * dst_sp + y * dst_rp,
                                                           sh + src_off + z * src_sp + y * src_rp,
                                                           row_bytes,
                                                           true);
                        }
                    }
                    write_async = true;
                }
            }
            dst_buf->gpu_written = true;
        }
        cl_queue_attach_fence_locked(q, fence, !write_async);
        return NVGL_CGL_NO_ERROR;
    }

    // ---- Case 2: GPU -> Host (clEnqueueReadBuffer / Rect) ----
    if (!src_host && dst_host) {
        uint8_t *dh = get_buf_host_ptr(dst_buf);
        if (dh && ensure_cl_buffer_gpu_on_queue_locked(q, src_buf)) {
            if (src_buf->gpu_buf.cpu_ptr && !src_buf->gpu_buf.is_vram) {
                cl_queue_wait_idle_locked(q);
                copy_rect_cpu(dh, dst_off, dst_rp, dst_sp,
                              static_cast<const uint8_t *>(src_buf->gpu_buf.cpu_ptr), src_off, src_rp, src_sp,
                              row_bytes, h, d);
            } else {
                const size_t total = row_bytes * h * d;
                const bool contig_src = (h == 1u && d == 1u) ||
                                        (src_rp == row_bytes && (d == 1u || src_sp == row_bytes * h));
                const bool contig_dst = (h == 1u && d == 1u) ||
                                        (dst_rp == row_bytes && (d == 1u || dst_sp == row_bytes * h));
                if (contig_src && contig_dst) {
                    // Direct zero-vector pipelined ping-pong DMA directly into host_ptr!
                    cl_download_gpu_buf_range_locked(q, &src_buf->gpu_buf, src_off, dh + dst_off, total);
                } else if (contig_src) {
                    std::vector<uint8_t> tmp(total);
                    cl_download_gpu_buf_range_locked(q, &src_buf->gpu_buf, src_off, tmp.data(), tmp.size());
                    copy_rect_cpu(dh, dst_off, dst_rp, dst_sp,
                                  tmp.data(), 0u, row_bytes, row_bytes * h, row_bytes, h, d);
                } else {
                    for (size_t z = 0; z < d; ++z) {
                        for (size_t y = 0; y < h; ++y) {
                            cl_download_gpu_buf_range_locked(q,
                                                             &src_buf->gpu_buf,
                                                             src_off + z * src_sp + y * src_rp,
                                                             dh + dst_off + z * dst_sp + y * dst_rp,
                                                             row_bytes);
                        }
                    }
                }
            }
        }
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    // ---- Case 3: Host -> Host ----
    if (src_host && dst_host) {
        const uint8_t *sh = get_buf_host_ptr(src_buf);
        uint8_t *dh = get_buf_host_ptr(dst_buf);
        if (sh && dh) {
            copy_rect_cpu(dh, dst_off, dst_rp, dst_sp, sh, src_off, src_rp, src_sp, row_bytes, h, d);
        }
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    // ---- Case 4: GPU -> GPU (clEnqueueCopyBuffer / Rect via Copy Engine DMA) ----
    if (!ensure_cl_buffer_gpu_on_queue_locked(q, src_buf) || !ensure_cl_buffer_gpu_on_queue_locked(q, dst_buf)) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }
    if (!cl_queue_ensure_channel_init_locked(q)) {
        return kCLErrOutOfResources;
    }

    const bool contig = (h == 1u && d == 1u) ||
                        (src_rp == row_bytes && dst_rp == row_bytes &&
                         (d == 1u || (src_sp == row_h && dst_sp == row_h)));
    if (contig && (!gpu_range_valid(src_buf->gpu_buf, src_off, total_rect_bytes) ||
                   !gpu_range_valid(dst_buf->gpu_buf, dst_off, total_rect_bytes))) {
        return kCLErrInvalidValue;
    }
    const uint32_t copy_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ |
                                (dst_buf->gpu_buf.is_vram ? 0u : NVMTL_SUBMIT_FLAG_SYSMEM_WRITE);

    if (contig && q->batch_active && q->batch_ops < kMaxBatchOps &&
        q->batch_reads.count < 350u && q->batch_writes.count < 350u &&
        static_cast<size_t>(q->batch_pb.limit - q->batch_pb.cur) >= 64u) {
        // Inline GPU->GPU copy directly inside the active compute batch (0 extra kernel submit!)
        if (q->batch_has_compute) {
            nvmtl_emit_compute_barrier(&q->dev->hw_info, &q->batch_pb);
        }
        nvmtl_emit_copy_buffer(&q->dev->hw_info,
                               &q->batch_pb,
                               src_buf->gpu_buf.gpu_va + src_off,
                               dst_buf->gpu_buf.gpu_va + dst_off,
                               total_rect_bytes);
        q->batch_reads.add(&src_buf->gpu_buf);
        q->batch_writes.add(&dst_buf->gpu_buf);
        q->hazards.reset_after_barrier(false);
        q->hazards.last_was_copy = true;
        q->hazards.dirty_const_ranges.add(dst_buf->gpu_buf.gpu_va + dst_off, total_rect_bytes);
        q->batch_ops++;
        dst_buf->gpu_written = true;
        cl_queue_attach_fence_locked(q, fence, false);
        return NVGL_CGL_NO_ERROR;
    }

    if (!cl_queue_flush_batch_locked(q)) {
        return kCLErrOutOfResources;
    }

    auto submit_ce_chunk = [&](NVMTLPushBuf &pb, bool async) {
        nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb);
        const size_t dw = nvmtl_push_dwords(&pb);
        NVMTLGpfifoWireEntry entry {};
        entry.gpu_va = pb.gpu_va;
        entry.dword_count = static_cast<uint32_t>(dw);
        entry.flags = NVMTL_GPFIFO_FLAG_SYNC;
        NVGLBuffer &pbuf = q->cur_push();
        const NVGLBuffer *reads[] = {&pbuf, &src_buf->gpu_buf};
        const NVGLBuffer *writes[] = {&dst_buf->gpu_buf};
        if (async) {
            const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, copy_flags);
            if (seq) {
                q->last_seq = seq;
                q->rings[q->cur_ring].seq = seq;
            }
            q->push_off += align_up(dw * sizeof(uint32_t), 64u);
        } else {
            if (nvgl_queue_submit_and_wait(q->ioq, &entry, 1u, reads, 2u, writes, 1u, copy_flags)) {
                cl_queue_reset_ring_cursors_locked(q);
            }
        }
    };

    if (contig) {
        if (!cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) {
            return kCLErrOutOfResources;
        }
        NVGLBuffer &pbuf = q->cur_push();
        NVMTLPushBuf pb {};
        nvmtl_push_init(&pb,
                        reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                        (pbuf.size - q->push_off) / sizeof(uint32_t),
                        pbuf.gpu_va + q->push_off);
        nvmtl_emit_copy_buffer(&q->dev->hw_info,
                               &pb,
                               src_buf->gpu_buf.gpu_va + src_off,
                               dst_buf->gpu_buf.gpu_va + dst_off,
                               total_rect_bytes);
        submit_ce_chunk(pb, true);
    } else {
        if (!cl_queue_ensure_space_locked(q, 4096u, 0, 0, 0, 0)) {
            return kCLErrOutOfResources;
        }
        NVGLBuffer &pbuf = q->cur_push();
        NVMTLPushBuf pb {};
        nvmtl_push_init(&pb,
                        reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                        (pbuf.size - q->push_off) / sizeof(uint32_t),
                        pbuf.gpu_va + q->push_off);
        for (size_t z = 0; z < d; ++z) {
            for (size_t y = 0; y < h; ++y) {
                if (static_cast<size_t>(pb.limit - pb.cur) < 64u) {
                    submit_ce_chunk(pb, false);
                    NVGLBuffer &pb2 = q->cur_push();
                    nvmtl_push_init(&pb,
                                    reinterpret_cast<uint32_t *>(pb2.cpu_ptr),
                                    pb2.size / sizeof(uint32_t),
                                    pb2.gpu_va);
                }
                nvmtl_emit_copy_buffer(&q->dev->hw_info,
                                       &pb,
                                       src_buf->gpu_buf.gpu_va + src_off + z * src_sp + y * src_rp,
                                       dst_buf->gpu_buf.gpu_va + dst_off + z * dst_sp + y * dst_rp,
                                       row_bytes);
            }
        }
        submit_ce_chunk(pb, true);
    }

    dst_buf->gpu_written = true;
    cl_queue_attach_fence_locked(q, fence, false);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCopyBufferDataToTextureWithQueue(void *q_raw,
                                                               const void *src_region_raw,
                                                               void *src_buf_raw,
                                                               const void *dst_region_raw,
                                                               void *dst_view_raw,
                                                               uint32_t is_fill,
                                                               void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    const auto *src_reg = static_cast<const GLDBufferImageRegionRec *>(src_region_raw);
    const auto *dst_reg = static_cast<const GLDTextureImageRegionRec *>(dst_region_raw);
    auto *src_buf = static_cast<NVGLBufferRec *>(src_buf_raw);
    auto *dst_view = static_cast<GLDTextureComputeViewRec *>(dst_view_raw);
    auto *fence = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !src_reg || !dst_reg || !src_buf || !dst_view || !dst_view->texture) {
        return kCLErrInvalidValue;
    }

    ScopedMutex guard(&q->lock);
    NVGLTextureRec *tex = dst_view->texture;
    ensure_cl_texture_loaded(tex);
    if (!tex->gpu_valid) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    const CLImageFormatResolved fmt = resolve_cl_image_format(&q->dev->hw_info, tex);
    const CLTexCopyCoords cc = resolve_cl_tex_coords(tex, dst_view, dst_reg);
    const size_t row_bytes = static_cast<size_t>(cc.w) * fmt.bpp;
    const size_t total_bytes = row_bytes * cc.h * cc.depth_or_layers;
    if (total_bytes == 0u) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    // Special case: IMAGE1D_BUFFER (target_kind == 7) is backed by an NVGLBufferRec*.
    if (cc.is_1d_buffer) {
        NVGLBufferRec *tbo = get_tex_backing_tbo(tex);
        if (tbo && ensure_cl_buffer_gpu(tbo)) {
            const size_t dst_off = static_cast<size_t>(cc.ox) * fmt.bpp;
            if (is_fill != 0u) {
                uint8_t fill_color[16] {};
                if (get_buf_host_ptr(src_buf)) {
                    std::memcpy(fill_color, get_buf_host_ptr(src_buf) + src_reg->byte_offset, 16u);
                }
                uint8_t px[16] {};
                pack_cl_fill_pixel(fmt, fill_color, px);
                std::vector<uint8_t> tmp(total_bytes);
                fill_pattern_rect_cpu(tmp.data(), 0u, row_bytes, row_bytes, px, fmt.bpp, row_bytes, 1u, 1u);
                cl_upload_gpu_buf_range_locked(q, &tbo->gpu_buf, dst_off, tmp.data(), total_bytes);
            } else if (is_host_transfer_buf(src_buf) && get_buf_host_ptr(src_buf)) {
                cl_upload_gpu_buf_range_locked(q, &tbo->gpu_buf, dst_off,
                                               get_buf_host_ptr(src_buf) + src_reg->byte_offset, total_bytes);
            } else if (ensure_cl_buffer_gpu_on_queue_locked(q, src_buf) && cl_queue_ensure_channel_init_locked(q)) {
                if (!cl_queue_flush_batch_locked(q) || !cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) {
                    return kCLErrOutOfResources;
                }
                NVGLBuffer &pbuf = q->cur_push();
                NVMTLPushBuf pb {};
                nvmtl_push_init(&pb,
                                reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                                (pbuf.size - q->push_off) / sizeof(uint32_t),
                                pbuf.gpu_va + q->push_off);
                nvmtl_emit_copy_buffer(&q->dev->hw_info, &pb,
                                       src_buf->gpu_buf.gpu_va + src_reg->byte_offset,
                                       tbo->gpu_buf.gpu_va + dst_off, total_bytes);
                nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb);
                const size_t dw = nvmtl_push_dwords(&pb);
                NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
                const NVGLBuffer *reads[] = {&pbuf, &src_buf->gpu_buf};
                const NVGLBuffer *writes[] = {&tbo->gpu_buf};
                const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, kSubmitFlagsCompute);
                if (seq) {
                    q->last_seq = seq;
                    q->rings[q->cur_ring].seq = seq;
                }
                q->push_off += align_up(dw * sizeof(uint32_t), 64u);
                cl_queue_attach_fence_locked(q, fence, false);
                return NVGL_CGL_NO_ERROR;
            }
            tbo->gpu_written = true;
        }
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    if (tex->gpu_buf.resource_id != 0u) {
        nvgl_device_flush_resource(q->dev, tex->gpu_buf.resource_id);
    }
    if (!cl_queue_ensure_channel_init_locked(q)) {
        return kCLErrOutOfResources;
    }
    cl_queue_flush_batch_locked(q);

    const size_t src_rp = cc.is_1d_array ? row_bytes : (src_reg->row_pitch ? src_reg->row_pitch : row_bytes);
    const size_t src_sp = cc.is_1d_array ? (src_reg->row_pitch ? src_reg->row_pitch : row_bytes)
                                         : (src_reg->slice_pitch ? src_reg->slice_pitch : src_rp * cc.h);

    const bool use_staging = (is_fill != 0u) || is_host_transfer_buf(src_buf);
    const bool use_persistent_img_stage = use_staging && (total_bytes > 16u * 1024u * 1024u);
    NVGLBuffer stage {};
    const NVGLBuffer *ce_src_buf = nullptr;
    uint64_t ce_src_va = 0;
    uint32_t ce_src_rp = 0;
    uint32_t ce_src_sp = 0;

    if (use_staging) {
        NVGLBuffer *st_ptr = &stage;
        if (use_persistent_img_stage) {
            if (!cl_queue_ensure_img_stage_locked(q, total_bytes)) {
                return kCLErrOutOfHostMem;
            }
            st_ptr = &q->img_stage_buf;
        } else {
            const size_t alloc_sz = align_up(total_bytes < 256u ? 256u : total_bytes, 256u);
            if (!nvgl_device_pool_alloc(q->dev, alloc_sz, &stage)) {
                return kCLErrOutOfHostMem;
            }
        }
        if (is_fill != 0u) {
            uint8_t fill_color[16] {};
            if (get_buf_host_ptr(src_buf)) {
                std::memcpy(fill_color, get_buf_host_ptr(src_buf) + src_reg->byte_offset, 16u);
            } else if (ensure_cl_buffer_gpu(src_buf)) {
                cl_download_gpu_buf_range_locked(q, &src_buf->gpu_buf, src_reg->byte_offset, fill_color, 16u);
            }
            uint8_t px[16] {};
            pack_cl_fill_pixel(fmt, fill_color, px);
            fill_pattern_rect_cpu(static_cast<uint8_t *>(st_ptr->cpu_ptr),
                                  0u, row_bytes, row_bytes * cc.h, px, fmt.bpp, row_bytes, cc.h, cc.depth_or_layers);
        } else {
            const uint8_t *sh = get_buf_host_ptr(src_buf);
            if (sh) {
                copy_rect_cpu(static_cast<uint8_t *>(st_ptr->cpu_ptr), 0u, row_bytes, row_bytes * cc.h,
                              sh, src_reg->byte_offset, src_rp, src_sp, row_bytes, cc.h, cc.depth_or_layers);
            }
        }
        ce_src_buf = st_ptr;
        ce_src_va = st_ptr->gpu_va;
        ce_src_rp = static_cast<uint32_t>(row_bytes);
        ce_src_sp = static_cast<uint32_t>(row_bytes * cc.h);
    } else {
        if (!ensure_cl_buffer_gpu_on_queue_locked(q, src_buf)) {
            cl_queue_attach_fence_locked(q, fence, true);
            return NVGL_CGL_NO_ERROR;
        }
        ce_src_buf = &src_buf->gpu_buf;
        ce_src_va = src_buf->gpu_buf.gpu_va + src_reg->byte_offset;
        ce_src_rp = static_cast<uint32_t>(src_rp);
        ce_src_sp = static_cast<uint32_t>(src_sp);
    }

    NVMTLCopySurface cs_src {};
    cs_src.is_buffer = true;
    cs_src.gpu_va = ce_src_va;
    cs_src.bpp = fmt.bpp;
    cs_src.row_stride_bytes = ce_src_rp;
    cs_src.image_stride_bytes = ce_src_sp;

    NVMTLCopySurface cs_dst {};
    cs_dst.is_buffer = false;
    cs_dst.gpu_va = tex->gpu_buf.gpu_va;
    cs_dst.bpp = fmt.bpp;
    cs_dst.layout = &tex->layout;
    cs_dst.mip_level = dst_view->mip_level;
    cs_dst.slice = cc.base_slice;
    cs_dst.x = cc.ox;
    cs_dst.y = cc.oy;
    cs_dst.z = cc.oz;
    cs_dst.aspect = NVMTL_COPY_ASPECT_ALL;

    const size_t push_need = std::max<size_t>(1024u, static_cast<size_t>(cc.depth_or_layers) * 256u + 256u);
    if (!cl_queue_ensure_space_locked(q, push_need, 0, 0, 0, 0)) {
        return kCLErrOutOfResources;
    }

    NVGLBuffer &pbuf = q->cur_push();
    NVMTLPushBuf pb {};
    nvmtl_push_init(&pb,
                    reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                    (pbuf.size - q->push_off) / sizeof(uint32_t),
                    pbuf.gpu_va + q->push_off);

    bool ok = nvmtl_emit_copy_texture(&q->dev->hw_info, &pb, &cs_src, &cs_dst, cc.w, cc.h, cc.depth_or_layers) &&
              nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb);
    if (ok) {
        const size_t dw = nvmtl_push_dwords(&pb);
        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
        const NVGLBuffer *reads[] = {&pbuf, ce_src_buf};
        const NVGLBuffer *writes[] = {&tex->gpu_buf};
        const uint32_t up_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ |
                                  (tex->gpu_buf.is_vram ? 0u : NVMTL_SUBMIT_FLAG_SYSMEM_WRITE);
        const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, up_flags);
        if (seq) {
            q->last_seq = seq;
            q->rings[q->cur_ring].seq = seq;
        }
        q->push_off += align_up(dw * sizeof(uint32_t), 64u);
        if (use_persistent_img_stage) {
            q->img_stage_seq = seq;
        } else if (use_staging) {
            if (seq) {
                q->retired_bufs.push_back({seq, stage});
                cl_queue_reclaim_retired_locked(q, false);
            } else {
                nvgl_device_pool_recycle(q->dev, stage);
            }
        }
    } else if (use_staging && !use_persistent_img_stage) {
        nvgl_device_pool_recycle(q->dev, stage);
    }

    cl_queue_attach_fence_locked(q, fence, !ok);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCopyTextureDataToBufferWithQueue(void *q_raw,
                                                               const void *src_region_raw,
                                                               void *src_view_raw,
                                                               const void *dst_region_raw,
                                                               void *dst_buf_raw,
                                                               uint32_t flags,
                                                               void *fence_raw) {
    (void)flags;
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    const auto *src_reg = static_cast<const GLDTextureImageRegionRec *>(src_region_raw);
    const auto *dst_reg = static_cast<const GLDBufferImageRegionRec *>(dst_region_raw);
    auto *src_view = static_cast<GLDTextureComputeViewRec *>(src_view_raw);
    auto *dst_buf = static_cast<NVGLBufferRec *>(dst_buf_raw);
    auto *fence = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !src_reg || !dst_reg || !src_view || !src_view->texture || !dst_buf) {
        return kCLErrInvalidValue;
    }

    ScopedMutex guard(&q->lock);
    NVGLTextureRec *tex = src_view->texture;
    ensure_cl_texture_loaded(tex);
    if (!tex->gpu_valid) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    const CLImageFormatResolved fmt = resolve_cl_image_format(&q->dev->hw_info, tex);
    const CLTexCopyCoords cc = resolve_cl_tex_coords(tex, src_view, src_reg);
    const size_t row_bytes = static_cast<size_t>(cc.w) * fmt.bpp;
    const size_t total_bytes = row_bytes * cc.h * cc.depth_or_layers;
    if (total_bytes == 0u) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    // Special case: IMAGE1D_BUFFER (target_kind == 7)
    if (cc.is_1d_buffer) {
        NVGLBufferRec *tbo = get_tex_backing_tbo(tex);
        if (tbo && ensure_cl_buffer_gpu(tbo)) {
            const size_t src_off = static_cast<size_t>(cc.ox) * fmt.bpp;
            if (is_host_transfer_buf(dst_buf) && get_buf_host_ptr(dst_buf)) {
                cl_download_gpu_buf_range_locked(q, &tbo->gpu_buf, src_off,
                                                 get_buf_host_ptr(dst_buf) + dst_reg->byte_offset, total_bytes);
            } else if (ensure_cl_buffer_gpu_on_queue_locked(q, dst_buf) && cl_queue_ensure_channel_init_locked(q)) {
                if (!cl_queue_flush_batch_locked(q) || !cl_queue_ensure_space_locked(q, 512u, 0, 0, 0, 0)) {
                    return kCLErrOutOfResources;
                }
                NVGLBuffer &pbuf = q->cur_push();
                NVMTLPushBuf pb {};
                nvmtl_push_init(&pb,
                                reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                                (pbuf.size - q->push_off) / sizeof(uint32_t),
                                pbuf.gpu_va + q->push_off);
                nvmtl_emit_copy_buffer(&q->dev->hw_info, &pb,
                                       tbo->gpu_buf.gpu_va + src_off,
                                       dst_buf->gpu_buf.gpu_va + dst_reg->byte_offset, total_bytes);
                nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb);
                const size_t dw = nvmtl_push_dwords(&pb);
                NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
                const NVGLBuffer *reads[] = {&pbuf, &tbo->gpu_buf};
                const NVGLBuffer *writes[] = {&dst_buf->gpu_buf};
                const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, kSubmitFlagsCompute);
                if (seq) {
                    q->last_seq = seq;
                    q->rings[q->cur_ring].seq = seq;
                }
                q->push_off += align_up(dw * sizeof(uint32_t), 64u);
                dst_buf->gpu_written = true;
                cl_queue_attach_fence_locked(q, fence, false);
                return NVGL_CGL_NO_ERROR;
            }
        }
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    if (tex->gpu_buf.resource_id != 0u) {
        nvgl_device_flush_resource(q->dev, tex->gpu_buf.resource_id);
    }
    if (!cl_queue_ensure_channel_init_locked(q)) {
        return kCLErrOutOfResources;
    }
    cl_queue_flush_batch_locked(q);

    const size_t dst_rp = cc.is_1d_array ? row_bytes : (dst_reg->row_pitch ? dst_reg->row_pitch : row_bytes);
    const size_t dst_sp = cc.is_1d_array ? (dst_reg->row_pitch ? dst_reg->row_pitch : row_bytes)
                                         : (dst_reg->slice_pitch ? dst_reg->slice_pitch : dst_rp * cc.h);

    const bool dst_host = is_host_transfer_buf(dst_buf);
    const bool use_persistent_img_stage = dst_host && (total_bytes > 16u * 1024u * 1024u);
    NVGLBuffer stage {};
    const NVGLBuffer *ce_dst_buf = nullptr;
    uint64_t ce_dst_va = 0;
    uint32_t ce_dst_rp = 0;
    uint32_t ce_dst_sp = 0;

    if (dst_host) {
        if (use_persistent_img_stage) {
            if (!cl_queue_ensure_img_stage_locked(q, total_bytes)) {
                return kCLErrOutOfHostMem;
            }
            ce_dst_buf = &q->img_stage_buf;
            ce_dst_va = q->img_stage_buf.gpu_va;
        } else {
            const size_t alloc_sz = align_up(total_bytes < 256u ? 256u : total_bytes, 256u);
            if (!nvgl_device_pool_alloc(q->dev, alloc_sz, &stage)) {
                return kCLErrOutOfHostMem;
            }
            ce_dst_buf = &stage;
            ce_dst_va = stage.gpu_va;
        }
        ce_dst_rp = static_cast<uint32_t>(row_bytes);
        ce_dst_sp = static_cast<uint32_t>(row_bytes * cc.h);
    } else {
        if (!ensure_cl_buffer_gpu_on_queue_locked(q, dst_buf)) {
            cl_queue_attach_fence_locked(q, fence, true);
            return NVGL_CGL_NO_ERROR;
        }
        ce_dst_buf = &dst_buf->gpu_buf;
        ce_dst_va = dst_buf->gpu_buf.gpu_va + dst_reg->byte_offset;
        ce_dst_rp = static_cast<uint32_t>(dst_rp);
        ce_dst_sp = static_cast<uint32_t>(dst_sp);
    }

    NVMTLCopySurface cs_src {};
    cs_src.is_buffer = false;
    cs_src.gpu_va = tex->gpu_buf.gpu_va;
    cs_src.bpp = fmt.bpp;
    cs_src.layout = &tex->layout;
    cs_src.mip_level = src_view->mip_level;
    cs_src.slice = cc.base_slice;
    cs_src.x = cc.ox;
    cs_src.y = cc.oy;
    cs_src.z = cc.oz;
    cs_src.aspect = NVMTL_COPY_ASPECT_ALL;

    NVMTLCopySurface cs_dst {};
    cs_dst.is_buffer = true;
    cs_dst.gpu_va = ce_dst_va;
    cs_dst.bpp = fmt.bpp;
    cs_dst.row_stride_bytes = ce_dst_rp;
    cs_dst.image_stride_bytes = ce_dst_sp;

    const size_t push_need = std::max<size_t>(1024u, static_cast<size_t>(cc.depth_or_layers) * 256u + 256u);
    if (!cl_queue_ensure_space_locked(q, push_need, 0, 0, 0, 0)) {
        return kCLErrOutOfResources;
    }

    NVGLBuffer &pbuf = q->cur_push();
    NVMTLPushBuf pb {};
    nvmtl_push_init(&pb,
                    reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                    (pbuf.size - q->push_off) / sizeof(uint32_t),
                    pbuf.gpu_va + q->push_off);

    bool ok = nvmtl_emit_copy_texture(&q->dev->hw_info, &pb, &cs_src, &cs_dst, cc.w, cc.h, cc.depth_or_layers) &&
              nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb);
    if (ok) {
        const size_t dw = nvmtl_push_dwords(&pb);
        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
        const NVGLBuffer *reads[] = {&pbuf, &tex->gpu_buf};
        const NVGLBuffer *writes[] = {ce_dst_buf};
        if (dst_host) {
            if (nvgl_queue_submit_and_wait(q->ioq, &entry, 1u, reads, 2u, writes, 1u, kSubmitFlagsCompute)) {
                cl_queue_reset_ring_cursors_locked(q);
            }
            uint8_t *dh = get_buf_host_ptr(dst_buf);
            if (dh && ce_dst_buf->cpu_ptr) {
                copy_rect_cpu(dh, dst_reg->byte_offset, dst_rp, dst_sp,
                              static_cast<const uint8_t *>(ce_dst_buf->cpu_ptr), 0u, row_bytes, row_bytes * cc.h,
                              row_bytes, cc.h, cc.depth_or_layers);
            }
        } else {
            const uint32_t d_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ |
                                     (ce_dst_buf->is_vram ? 0u : NVMTL_SUBMIT_FLAG_SYSMEM_WRITE);
            const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads, 2u, writes, 1u, d_flags);
            if (seq) {
                q->last_seq = seq;
                q->rings[q->cur_ring].seq = seq;
            }
            q->push_off += align_up(dw * sizeof(uint32_t), 64u);
            dst_buf->gpu_written = true;
        }
    }
    if (dst_host && !use_persistent_img_stage) {
        nvgl_device_pool_recycle(q->dev, stage);
    }

    cl_queue_attach_fence_locked(q, fence, dst_host);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCopyTextureDataWithQueue(void *q_raw,
                                                       const void *src_region_raw,
                                                       void *src_view_raw,
                                                       const void *dst_region_raw,
                                                       void *dst_view_raw,
                                                       uint32_t flags,
                                                       void *fence_raw) {
    (void)flags;
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    const auto *src_reg = static_cast<const GLDTextureImageRegionRec *>(src_region_raw);
    const auto *dst_reg = static_cast<const GLDTextureImageRegionRec *>(dst_region_raw);
    auto *src_view = static_cast<GLDTextureComputeViewRec *>(src_view_raw);
    auto *dst_view = static_cast<GLDTextureComputeViewRec *>(dst_view_raw);
    auto *fence = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !src_reg || !dst_reg || !src_view || !dst_view || !src_view->texture || !dst_view->texture) {
        return kCLErrInvalidValue;
    }

    ScopedMutex guard(&q->lock);
    NVGLTextureRec *src_tex = src_view->texture;
    NVGLTextureRec *dst_tex = dst_view->texture;
    ensure_cl_texture_loaded(src_tex);
    ensure_cl_texture_loaded(dst_tex);
    if (!src_tex->gpu_valid || !dst_tex->gpu_valid) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    if (src_tex->gpu_buf.resource_id != 0u) nvgl_device_flush_resource(q->dev, src_tex->gpu_buf.resource_id);
    if (dst_tex->gpu_buf.resource_id != 0u) nvgl_device_flush_resource(q->dev, dst_tex->gpu_buf.resource_id);
    if (!cl_queue_ensure_channel_init_locked(q)) {
        return kCLErrOutOfResources;
    }
    cl_queue_flush_batch_locked(q);

    const CLImageFormatResolved sfmt = resolve_cl_image_format(&q->dev->hw_info, src_tex);
    const CLImageFormatResolved dfmt = resolve_cl_image_format(&q->dev->hw_info, dst_tex);
    const CLTexCopyCoords sc = resolve_cl_tex_coords(src_tex, src_view, src_reg);
    const CLTexCopyCoords dc = resolve_cl_tex_coords(dst_tex, dst_view, dst_reg);
    const uint32_t copy_w = sc.w;
    const uint32_t copy_h = sc.h;
    const uint32_t copy_d = std::min(sc.depth_or_layers, dc.depth_or_layers);
    if (copy_w == 0u || copy_h == 0u || copy_d == 0u) {
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    NVMTLCopySurface cs_src {};
    cs_src.is_buffer = sc.is_1d_buffer;
    if (sc.is_1d_buffer) {
        NVGLBufferRec *tbo = get_tex_backing_tbo(src_tex);
        if (!tbo || !ensure_cl_buffer_gpu(tbo)) return kCLErrInvalidValue;
        cs_src.gpu_va = tbo->gpu_buf.gpu_va + static_cast<size_t>(sc.ox) * sfmt.bpp;
        cs_src.bpp = sfmt.bpp;
        cs_src.row_stride_bytes = copy_w * sfmt.bpp;
    } else {
        cs_src.gpu_va = src_tex->gpu_buf.gpu_va;
        cs_src.bpp = sfmt.bpp;
        cs_src.layout = &src_tex->layout;
        cs_src.mip_level = src_view->mip_level;
        cs_src.slice = sc.base_slice;
        cs_src.x = sc.ox;
        cs_src.y = sc.oy;
        cs_src.z = sc.oz;
    }
    cs_src.aspect = NVMTL_COPY_ASPECT_ALL;

    NVMTLCopySurface cs_dst {};
    cs_dst.is_buffer = dc.is_1d_buffer;
    if (dc.is_1d_buffer) {
        NVGLBufferRec *tbo = get_tex_backing_tbo(dst_tex);
        if (!tbo || !ensure_cl_buffer_gpu(tbo)) return kCLErrInvalidValue;
        cs_dst.gpu_va = tbo->gpu_buf.gpu_va + static_cast<size_t>(dc.ox) * dfmt.bpp;
        cs_dst.bpp = dfmt.bpp;
        cs_dst.row_stride_bytes = copy_w * dfmt.bpp;
    } else {
        cs_dst.gpu_va = dst_tex->gpu_buf.gpu_va;
        cs_dst.bpp = dfmt.bpp;
        cs_dst.layout = &dst_tex->layout;
        cs_dst.mip_level = dst_view->mip_level;
        cs_dst.slice = dc.base_slice;
        cs_dst.x = dc.ox;
        cs_dst.y = dc.oy;
        cs_dst.z = dc.oz;
    }
    cs_dst.aspect = NVMTL_COPY_ASPECT_ALL;

    const size_t push_need = std::max<size_t>(1024u, static_cast<size_t>(copy_d) * 256u + 256u);
    if (!cl_queue_ensure_space_locked(q, push_need, 0, 0, 0, 0)) {
        return kCLErrOutOfResources;
    }

    NVGLBuffer &pbuf = q->cur_push();
    NVMTLPushBuf pb {};
    nvmtl_push_init(&pb,
                    reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(pbuf.cpu_ptr) + q->push_off),
                    (pbuf.size - q->push_off) / sizeof(uint32_t),
                    pbuf.gpu_va + q->push_off);

    if (nvmtl_emit_copy_texture(&q->dev->hw_info, &pb, &cs_src, &cs_dst, copy_w, copy_h, copy_d) &&
        nvmtl_emit_copy_barrier(&q->dev->hw_info, &pb)) {
        const size_t dw = nvmtl_push_dwords(&pb);
        NVMTLGpfifoWireEntry entry {pb.gpu_va, static_cast<uint32_t>(dw), NVMTL_GPFIFO_FLAG_SYNC};
        BufTrackList reads, writes;
        reads.add(&pbuf);
        reads.add(sc.is_1d_buffer ? &get_tex_backing_tbo(src_tex)->gpu_buf : &src_tex->gpu_buf);
        writes.add(dc.is_1d_buffer ? &get_tex_backing_tbo(dst_tex)->gpu_buf : &dst_tex->gpu_buf);
        const uint32_t tc_flags = kSubmitFlagsComputeBase | NVMTL_SUBMIT_FLAG_SYSMEM_READ |
                                  (writes.has_sysmem ? NVMTL_SUBMIT_FLAG_SYSMEM_WRITE : 0u);
        const uint64_t seq = nvgl_queue_submit_async(q->ioq, &entry, 1u, reads.bufs, reads.count,
                                                     writes.bufs, writes.count, tc_flags);
        if (seq) {
            q->last_seq = seq;
            q->rings[q->cur_ring].seq = seq;
        }
        q->push_off += align_up(dw * sizeof(uint32_t), 64u);
    }

    cl_queue_attach_fence_locked(q, fence, false);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Compute Module Exports
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateComputeModule(void *sg_raw, void **out_mod, void *state, void *cfg_raw) {
    (void)state;
    if (!sg_raw || !out_mod) {
        return NVGL_CGL_BAD_VALUE;
    }
    auto *mod = new (std::nothrow) NVGLCLModuleRec();
    if (!mod) {
        return NVGL_CGL_BAD_ALLOC;
    }
    mod->sg = static_cast<NVGLShareGroupRec *>(sg_raw);
    mod->cfg = static_cast<GLDComputeModuleConfigRec *>(cfg_raw);
    pthread_mutex_init(&mod->lock, nullptr);
    *out_mod = mod;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyComputeModule(void *sg_raw, void *mod_raw) {
    (void)sg_raw;
    auto *mod = static_cast<NVGLCLModuleRec *>(mod_raw);
    if (!mod) return NVGL_CGL_NO_ERROR;
    if (mod->build_log) {
        std::free(mod->build_log);
        mod->build_log = nullptr;
    }
    pthread_mutex_destroy(&mod->lock);
    delete mod;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCompileComputeModule(void *sg_raw,
                                                   void *mod_raw,
                                                   const char *src,
                                                   size_t src_len,
                                                   const char **hdr_srcs,
                                                   const char **hdr_names,
                                                   uint32_t num_hdrs,
                                                   uint32_t flags,
                                                   const char *options) {
    (void)sg_raw;
    auto *mod = static_cast<NVGLCLModuleRec *>(mod_raw);
    if (!mod || !src || src_len == 0u) {
        return kGLDErrBuildFail;
    }

    ScopedMutex guard(&mod->lock);
    if (mod->build_log) {
        std::free(mod->build_log);
        mod->build_log = nullptr;
    }
    mod->bin_data.clear();
    mod->bin_type = 0;

    const std::string opt_str = build_options_from_flags(flags, options);
    uint8_t *bc = nullptr;
    size_t bc_sz = 0;
    char *log = nullptr;
    const bool ok = nvgl_cl_compile_source_to_bc(src,
                                                 src_len,
                                                 hdr_srcs,
                                                 hdr_names,
                                                 num_hdrs,
                                                 opt_str.c_str(),
                                                 &bc,
                                                 &bc_sz,
                                                 &log);
    mod->build_log = log;
    if (ok && bc && bc_sz > 0u) {
        mod->bin_data.assign(bc, bc + bc_sz);
        mod->bin_type = 1u;  // COMPILED_OBJECT
    }
    nvgl_cl_free(bc);

    if (mod->cfg) {
        mod->cfg->binary_data = mod->bin_data.empty() ? nullptr : mod->bin_data.data();
        mod->cfg->binary_size = mod->bin_data.size();
        mod->cfg->binary_type = mod->bin_type;
        mod->cfg->build_log = mod->build_log;
    }
    return ok ? NVGL_CGL_NO_ERROR : kGLDErrBuildFail;
}

extern "C" NVGL_EXPORT int gldLinkComputeModules(void *sg_raw,
                                                 void *out_mod_raw,
                                                 void **in_mods_raw,
                                                 uint32_t count,
                                                 uint32_t flags,
                                                 const char *options) {
    (void)sg_raw;
    auto *out_mod = static_cast<NVGLCLModuleRec *>(out_mod_raw);
    if (!out_mod || !in_mods_raw || count == 0u) {
        return kGLDErrBuildFail;
    }

    std::vector<const uint8_t *> objs;
    std::vector<size_t> sizes;
    objs.reserve(count);
    sizes.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto *m = static_cast<NVGLCLModuleRec *>(in_mods_raw[i]);
        if (!m || m->bin_data.empty()) {
            return kGLDErrInvalidBin;
        }
        objs.push_back(m->bin_data.data());
        sizes.push_back(m->bin_data.size());
    }

    ScopedMutex guard(&out_mod->lock);
    if (out_mod->build_log) {
        std::free(out_mod->build_log);
        out_mod->build_log = nullptr;
    }
    out_mod->bin_data.clear();
    out_mod->bin_type = 0;

    const std::string opt_str = build_options_from_flags(flags, options);
    uint8_t *mtlb = nullptr;
    size_t mtlb_sz = 0;
    char *log = nullptr;
    const bool ok = nvgl_cl_link_bc_to_metallib(objs.data(), sizes.data(), objs.size(), opt_str.c_str(),
                                                &mtlb, &mtlb_sz, &log);
    out_mod->build_log = log;
    if (ok && mtlb && mtlb_sz > 0u) {
        out_mod->bin_data.assign(mtlb, mtlb + mtlb_sz);
        out_mod->bin_type = 2u;  // LIBRARY
    }
    nvgl_cl_free(mtlb);

    if (out_mod->cfg) {
        out_mod->cfg->binary_data = out_mod->bin_data.empty() ? nullptr : out_mod->bin_data.data();
        out_mod->cfg->binary_size = out_mod->bin_data.size();
        out_mod->cfg->binary_type = out_mod->bin_type;
        out_mod->cfg->build_log = out_mod->build_log;
    }
    return ok ? NVGL_CGL_NO_ERROR : kGLDErrBuildFail;
}

extern "C" NVGL_EXPORT int gldWriteComputeModuleBinary(void *sg_raw,
                                                       void *mod_raw,
                                                       const void *bin,
                                                       size_t bin_len,
                                                       uint32_t bin_type) {
    (void)sg_raw;
    auto *mod = static_cast<NVGLCLModuleRec *>(mod_raw);
    if (!mod || !bin || bin_len < 4u) {
        return kGLDErrInvalidBin;
    }
    if (!is_bitcode_magic(bin, bin_len) && !is_metallib_magic(bin, bin_len)) {
        return kGLDErrInvalidBin;
    }
    ScopedMutex guard(&mod->lock);
    const auto *b = static_cast<const uint8_t *>(bin);
    mod->bin_data.assign(b, b + bin_len);
    mod->bin_type = bin_type ? bin_type : (is_metallib_magic(bin, bin_len) ? 2u : 1u);
    if (mod->cfg) {
        mod->cfg->binary_data = mod->bin_data.data();
        mod->cfg->binary_size = mod->bin_data.size();
        mod->cfg->binary_type = mod->bin_type;
    }
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Compute Program Exports
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateComputeProgram(void *sg_raw, void **out_prog, void *state, void *cfg_raw) {
    (void)state;
    if (!sg_raw || !out_prog) {
        return NVGL_CGL_BAD_VALUE;
    }
    auto *prog = new (std::nothrow) NVGLCLProgramRec();
    if (!prog) {
        return NVGL_CGL_BAD_ALLOC;
    }
    prog->sg = static_cast<NVGLShareGroupRec *>(sg_raw);
    prog->cfg = static_cast<GLDComputeProgramConfigRec *>(cfg_raw);
    pthread_mutex_init(&prog->lock, nullptr);
    *out_prog = prog;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyComputeProgram(void *sg_raw, void *prog_raw) {
    (void)sg_raw;
    auto *prog = static_cast<NVGLCLProgramRec *>(prog_raw);
    if (!prog) return NVGL_CGL_NO_ERROR;
    {
        ScopedMutex guard(&prog->lock);
        clear_program_state_locked(prog);
    }
    pthread_mutex_destroy(&prog->lock);
    delete prog;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldBuildComputeProgram(void *sg_raw,
                                                  void *prog_raw,
                                                  const void *src_or_bin,
                                                  size_t len,
                                                  uint32_t flags,
                                                  const char *options) {
    (void)sg_raw;
    auto *prog = static_cast<NVGLCLProgramRec *>(prog_raw);
    if (!prog || !src_or_bin || len == 0u) {
        return kGLDErrBuildFail;
    }

    ScopedMutex guard(&prog->lock);
    const std::string opt_str = build_options_from_flags(flags, options);

    // Binary input (bit 0 set OR magic matches metallib/bitcode)
    if ((flags & 1u) != 0u || is_metallib_magic(src_or_bin, len) || is_bitcode_magic(src_or_bin, len)) {
        if (is_metallib_magic(src_or_bin, len)) {
            const bool ok = populate_program_from_metallib_locked(
                prog, static_cast<const uint8_t *>(src_or_bin), len, nullptr);
            return ok ? NVGL_CGL_NO_ERROR : kGLDErrInvalidBin;
        }
        if (is_bitcode_magic(src_or_bin, len)) {
            const uint8_t *objs[1] = {static_cast<const uint8_t *>(src_or_bin)};
            const size_t sizes[1] = {len};
            uint8_t *mtlb = nullptr;
            size_t mtlb_sz = 0;
            char *log = nullptr;
            const bool linked = nvgl_cl_link_bc_to_metallib(objs, sizes, 1u, opt_str.c_str(), &mtlb, &mtlb_sz, &log);
            if (!linked || !mtlb) {
                clear_program_state_locked(prog);
                prog->build_log = log;
                if (prog->cfg) prog->cfg->build_log = prog->build_log;
                nvgl_cl_free(mtlb);
                return kGLDErrBuildFail;
            }
            const bool pop = populate_program_from_metallib_locked(prog, mtlb, mtlb_sz, log);
            nvgl_cl_free(mtlb);
            return pop ? NVGL_CGL_NO_ERROR : kGLDErrInvalidBin;
        }
        return kGLDErrInvalidBin;
    }

    // OpenCL C source input
    const char *src = static_cast<const char *>(src_or_bin);
    size_t src_len = len;
    while (src_len > 0u && src[src_len - 1u] == '\0') {
        --src_len;
    }

    uint8_t *mtlb = nullptr;
    size_t mtlb_sz = 0;
    char *log = nullptr;
    const bool built = nvgl_cl_build_source_to_metallib(src, src_len, nullptr, nullptr, 0u,
                                                        opt_str.c_str(), &mtlb, &mtlb_sz, &log);
    if (!built || !mtlb) {
        clear_program_state_locked(prog);
        prog->build_log = log ? log : dup_cstr("OpenCL build failed");
        if (prog->cfg) prog->cfg->build_log = prog->build_log;
        nvgl_cl_free(mtlb);
        NVGL_LOG("gldBuildComputeProgram FAILED: %s", prog->build_log ? prog->build_log : "");
        return kGLDErrBuildFail;
    }

    const bool pop = populate_program_from_metallib_locked(prog, mtlb, mtlb_sz, log);
    nvgl_cl_free(mtlb);
    NVGL_LOG("gldBuildComputeProgram OK: %u kernels, metallib=%zu bytes", prog->num_kernels,
             prog->mtlb ? prog->mtlb->size() : 0u);
    return pop ? NVGL_CGL_NO_ERROR : kGLDErrBuildFail;
}

extern "C" NVGL_EXPORT int gldLinkComputeProgram(void *sg_raw,
                                                 void *prog_raw,
                                                 void **in_mods_raw,
                                                 uint32_t count,
                                                 uint32_t flags,
                                                 const char *options) {
    (void)sg_raw;
    auto *prog = static_cast<NVGLCLProgramRec *>(prog_raw);
    if (!prog || !in_mods_raw || count == 0u) {
        return kGLDErrBuildFail;
    }

    std::vector<const uint8_t *> objs;
    std::vector<size_t> sizes;
    objs.reserve(count);
    sizes.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto *m = static_cast<NVGLCLModuleRec *>(in_mods_raw[i]);
        if (!m || m->bin_data.empty()) {
            return kGLDErrInvalidBin;
        }
        objs.push_back(m->bin_data.data());
        sizes.push_back(m->bin_data.size());
    }

    ScopedMutex guard(&prog->lock);
    // Single pre-linked metallib fast path
    if (objs.size() == 1u && is_metallib_magic(objs[0], sizes[0])) {
        const bool pop = populate_program_from_metallib_locked(prog, objs[0], sizes[0], nullptr);
        return pop ? NVGL_CGL_NO_ERROR : kGLDErrInvalidBin;
    }

    const std::string opt_str = build_options_from_flags(flags, options);
    uint8_t *mtlb = nullptr;
    size_t mtlb_sz = 0;
    char *log = nullptr;
    const bool linked = nvgl_cl_link_bc_to_metallib(objs.data(), sizes.data(), objs.size(), opt_str.c_str(),
                                                    &mtlb, &mtlb_sz, &log);
    if (!linked || !mtlb) {
        clear_program_state_locked(prog);
        prog->build_log = log ? log : dup_cstr("OpenCL link failed");
        if (prog->cfg) prog->cfg->build_log = prog->build_log;
        nvgl_cl_free(mtlb);
        return kGLDErrBuildFail;
    }

    const bool pop = populate_program_from_metallib_locked(prog, mtlb, mtlb_sz, log);
    nvgl_cl_free(mtlb);
    return pop ? NVGL_CGL_NO_ERROR : kGLDErrBuildFail;
}

extern "C" NVGL_EXPORT int gldWriteComputeProgramBinary(void *sg_raw,
                                                        void *prog_raw,
                                                        const void *bin,
                                                        size_t len,
                                                        uint32_t bin_type) {
    (void)sg_raw;
    (void)bin_type;
    auto *prog = static_cast<NVGLCLProgramRec *>(prog_raw);
    if (!prog || !bin || len < 4u) {
        return kGLDErrInvalidBin;
    }
    ScopedMutex guard(&prog->lock);
    if (is_metallib_magic(bin, len)) {
        const bool ok = populate_program_from_metallib_locked(
            prog, static_cast<const uint8_t *>(bin), len, nullptr);
        return ok ? NVGL_CGL_NO_ERROR : kGLDErrInvalidBin;
    }
    if (is_bitcode_magic(bin, len)) {
        const uint8_t *objs[1] = {static_cast<const uint8_t *>(bin)};
        const size_t sizes[1] = {len};
        uint8_t *mtlb = nullptr;
        size_t mtlb_sz = 0;
        char *log = nullptr;
        const bool linked = nvgl_cl_link_bc_to_metallib(objs, sizes, 1u, "", &mtlb, &mtlb_sz, &log);
        if (!linked || !mtlb) {
            nvgl_cl_free(log);
            nvgl_cl_free(mtlb);
            return kGLDErrInvalidBin;
        }
        const bool ok = populate_program_from_metallib_locked(prog, mtlb, mtlb_sz, log);
        nvgl_cl_free(mtlb);
        return ok ? NVGL_CGL_NO_ERROR : kGLDErrInvalidBin;
    }
    return kGLDErrInvalidBin;
}

// ============================================================================
// Kernel Creation, Destruction & Hardware QMD Execution
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateKernel(void *sg_raw,
                                           void *prog_raw,
                                           void **out_kernel,
                                           const void *state_raw,
                                           void *dev_state,
                                           void *cfg_raw) {
    (void)dev_state;
    auto *sg = static_cast<NVGLShareGroupRec *>(sg_raw);
    auto *prog = static_cast<NVGLCLProgramRec *>(prog_raw);
    const auto *state = static_cast<const GLDKernelStateRec *>(state_raw);
    auto *cfg = static_cast<GLDKernelConfigRec *>(cfg_raw);
    if (!sg || !sg->dev || !prog || !out_kernel || !state || !state->kernel_name) {
        return kGLDErrBuildFail;
    }

    NVGLCLKernelInfo matched {};
    std::shared_ptr<std::vector<uint8_t>> mtlb;
    std::shared_ptr<NVGLCLProgramVariantCache> var_cache;
    bool found = false;
    {
        ScopedMutex pguard(&prog->lock);
        mtlb = prog->mtlb;
        var_cache = prog->var_cache;
        for (uint32_t i = 0; i < prog->num_kernels; ++i) {
            if (std::strcmp(prog->kernels[i].name, state->kernel_name) == 0 ||
                std::strcmp(prog->kernels[i].air_entry_name, state->kernel_name) == 0) {
                matched = prog->kernels[i];
                found = true;
                break;
            }
        }
    }
    if (!found || !mtlb || mtlb->empty()) {
        NVGL_LOG("gldCreateKernel: kernel '%s' not found", state->kernel_name);
        return kGLDErrBuildFail;
    }
    if (!var_cache) {
        var_cache = std::make_shared<NVGLCLProgramVariantCache>();
    }

    auto *kern = new (std::nothrow) NVGLCLKernelRec();
    if (!kern) {
        return NVGL_CGL_BAD_ALLOC;
    }
    kern->sg = sg;
    kern->prog = prog;
    kern->mtlb = std::move(mtlb);
    kern->var_cache = std::move(var_cache);
    kern->info = matched;
    kern->cfg = cfg;
    for (uint32_t a = 0; a < matched.num_args; ++a) {
        if (matched.args[a].kind == NVGL_CL_ARG_LOCAL) {
            kern->has_local_args = true;
        }
        if (a < 64u && matched.args[a].kind == NVGL_CL_ARG_SCALAR) {
            kern->scalar_arg_mask |= (1ull << a);
        }
    }
    pthread_mutex_init(&kern->lock, nullptr);

    // Pre-compile (or hit program/disk cache) default SASS variant to get exact register, SMEM, SLM, and workgroup limits.
    std::shared_ptr<NVGLCLCompiledVariant> v0 = get_or_compile_variant(kern, false, false, 0u, nullptr);
    if (!v0 || !v0->res) {
        pthread_mutex_destroy(&kern->lock);
        delete kern;
        return kGLDErrBuildFail;
    }
    kern->default_var = v0;

    const NVAirShaderResult *res = v0->res;
    size_t max_wg = res->reflection.max_threads_per_threadgroup ? res->reflection.max_threads_per_threadgroup : 1024u;
    if (res->max_warps_per_sm > 0u) {
        const size_t warp_lim = static_cast<size_t>(res->max_warps_per_sm) * 32u;
        if (warp_lim < max_wg) max_wg = warp_lim;
    }
    if (max_wg > 1024u) max_wg = 1024u;
    if (max_wg == 0u) max_wg = 32u;
    if (matched.has_reqd_work_group_size) {
        const size_t req_tot = static_cast<size_t>(matched.reqd_work_group_size[0]) *
                               matched.reqd_work_group_size[1] *
                               matched.reqd_work_group_size[2];
        if (req_tot > 0u && req_tot <= 1024u) {
            max_wg = req_tot;
        }
    }
    kern->max_wg_size = max_wg;

    if (matched.num_args > 0u) {
        kern->owned_arg_sizes = static_cast<uint64_t *>(std::calloc(matched.num_args, sizeof(uint64_t)));
        kern->owned_arg_flags = static_cast<uint32_t *>(std::calloc(matched.num_args, sizeof(uint32_t)));
        std::vector<CFStringRef> cf_names(matched.num_args, nullptr);
        std::vector<CFStringRef> cf_types(matched.num_args, nullptr);
        for (uint32_t a = 0; a < matched.num_args; ++a) {
            kern->owned_arg_sizes[a] = encode_gld_arg_size(matched.args[a]);
            kern->owned_arg_flags[a] = encode_gld_arg_flags(matched.args[a]);
            cf_names[a] = CFStringCreateWithCString(kCFAllocatorDefault,
                                                    matched.args[a].name[0] ? matched.args[a].name : "",
                                                    kCFStringEncodingUTF8);
            cf_types[a] = CFStringCreateWithCString(kCFAllocatorDefault,
                                                    matched.args[a].type_name[0] ? matched.args[a].type_name : "",
                                                    kCFStringEncodingUTF8);
        }
        kern->owned_arg_names = CFArrayCreate(kCFAllocatorDefault,
                                              reinterpret_cast<const void **>(cf_names.data()),
                                              static_cast<CFIndex>(matched.num_args),
                                              &kCFTypeArrayCallBacks);
        kern->owned_arg_type_names = CFArrayCreate(kCFAllocatorDefault,
                                                   reinterpret_cast<const void **>(cf_types.data()),
                                                   static_cast<CFIndex>(matched.num_args),
                                                   &kCFTypeArrayCallBacks);
        for (uint32_t a = 0; a < matched.num_args; ++a) {
            if (cf_names[a]) CFRelease(cf_names[a]);
            if (cf_types[a]) CFRelease(cf_types[a]);
        }
    }

    if (cfg) {
        cfg->num_args = matched.num_args;
        cfg->arg_sizes = kern->owned_arg_sizes;
        cfg->arg_flags = kern->owned_arg_flags;
        cfg->max_work_group_size = kern->max_wg_size;
        cfg->local_mem_size = res->smem_scratch_per_thread ? 0u : res->smem_size;
        cfg->reserved_28 = 0u;
        cfg->private_mem_size = res->slm_size;
        cfg->preferred_wg_multiple = 32u;
        if (matched.has_reqd_work_group_size) {
            cfg->compile_work_group_size[0] = matched.reqd_work_group_size[0];
            cfg->compile_work_group_size[1] = matched.reqd_work_group_size[1];
            cfg->compile_work_group_size[2] = matched.reqd_work_group_size[2];
        } else {
            cfg->compile_work_group_size[0] = 0;
            cfg->compile_work_group_size[1] = 0;
            cfg->compile_work_group_size[2] = 0;
        }
        cfg->arg_names = kern->owned_arg_names;
        cfg->arg_type_names = kern->owned_arg_type_names;
    }

    *out_kernel = kern;
    NVGL_LOG("gldCreateKernel OK: '%s' args=%u gprs=%u smem=%u slm=%u max_wg=%zu code=%uB",
             matched.name, matched.num_args, res->num_gprs, res->smem_size, res->slm_size,
             kern->max_wg_size, res->code_size);
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldDestroyKernel(void *sg_raw, void *prog_raw, void *kernel_raw) {
    (void)sg_raw;
    (void)prog_raw;
    auto *kern = static_cast<NVGLCLKernelRec *>(kernel_raw);
    if (!kern) return NVGL_CGL_NO_ERROR;
    {
        ScopedMutex guard(&kern->lock);
        kern->default_var.reset();
        kern->nonuniform_var.reset();
        kern->single_warp_var.reset();
        kern->spec_count.store(0u, std::memory_order_release);
        for (uint32_t si = 0; si < NVGLCLKernelRec::kMaxSpecSlots; ++si) {
            kern->spec_slots[si].var.reset();
        }
        kern->var_cache.reset();
        std::free(kern->owned_arg_sizes);
        std::free(kern->owned_arg_flags);
        if (kern->owned_arg_names) CFRelease(kern->owned_arg_names);
        if (kern->owned_arg_type_names) CFRelease(kern->owned_arg_type_names);
    }
    pthread_mutex_destroy(&kern->lock);
    delete kern;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldExecuteKernel(void *q_raw,
                                            void *kernel_raw,
                                            uint32_t work_dim,
                                            size_t *global_offset,
                                            size_t *global_size,
                                            size_t *local_size,
                                            size_t num_args,
                                            void **arg_values,
                                            size_t *arg_sizes,
                                            uint32_t *arg_flags,
                                            void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    auto *kern = static_cast<NVGLCLKernelRec *>(kernel_raw);
    auto *fence = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !kern || !q->dev || !global_size) {
        return kCLErrInvalidValue;
    }

    const uint32_t wd = (work_dim >= 1u && work_dim <= 3u) ? work_dim : 1u;
    size_t gsize[3] = {1u, 1u, 1u};
    uint32_t goff[3] = {0u, 0u, 0u};
    for (uint32_t d = 0; d < wd; ++d) {
        gsize[d] = global_size[d];
        if (global_offset) {
            if (global_offset[d] > static_cast<size_t>(UINT32_MAX)) {
                NVGL_LOG("gldExecuteKernel '%s': global_offset[%u]=%zu exceeds 32-bit dispatch metadata limit",
                         kern->info.name, d, global_offset[d]);
                return kCLErrInvalidValue;
            }
            goff[d] = static_cast<uint32_t>(global_offset[d]);
        }
    }
    if (gsize[0] == 0u || gsize[1] == 0u || gsize[2] == 0u) {
        ScopedMutex qguard(&q->lock);
        cl_queue_attach_fence_locked(q, fence, true);
        return NVGL_CGL_NO_ERROR;
    }

    NVGLDeviceRec *dev = q->dev;
    const uint32_t smem_limit = dev->hw_info.metal_shared_bytes ? dev->hw_info.metal_shared_bytes : 49152u;
    const NVAirShaderResult *def_res = (kern->default_var && kern->default_var->res) ? kern->default_var->res : nullptr;

    size_t lsize[3] = {1u, 1u, 1u};
    if (local_size) {
        for (uint32_t d = 0; d < wd; ++d) {
            lsize[d] = local_size[d] ? local_size[d] : 1u;
        }
    } else if (kern->info.has_reqd_work_group_size) {
        lsize[0] = kern->info.reqd_work_group_size[0];
        lsize[1] = kern->info.reqd_work_group_size[1];
        lsize[2] = kern->info.reqd_work_group_size[2];
    } else {
        size_t auto_cap = kern->max_wg_size;
        if (def_res && def_res->smem_scratch_per_thread > 0u) {
            const size_t scratch_cap = (smem_limit / def_res->smem_scratch_per_thread) & ~31ull;
            if (scratch_cap >= 32u && scratch_cap < auto_cap) {
                auto_cap = scratch_cap;
            }
        }
        const bool allow_nonuniform = def_res && def_res->num_control_barriers == 0u && !kern->has_local_args;
        choose_default_local_size(wd, gsize, auto_cap, allow_nonuniform, lsize);
    }

    if (nvair_workgroup_threads(lsize[0], lsize[1], lsize[2]) == 0u) {
        NVGL_LOG("gldExecuteKernel '%s': invalid local_size (%zu,%zu,%zu)",
                 kern->info.name, lsize[0], lsize[1], lsize[2]);
        return kCLErrInvalidWorkGroupSize;
    }

    size_t groups[3] = {
        (gsize[0] + lsize[0] - 1u) / lsize[0],
        (gsize[1] + lsize[1] - 1u) / lsize[1],
        (gsize[2] + lsize[2] - 1u) / lsize[2],
    };
    if (def_res) {
        combine_cl_threadgroups(groups, lsize, gsize, def_res, dev->hw_info.tpc_count, kern->max_wg_size);
    }

    const CLDispatchPlan plan(gsize, lsize, groups);
    const bool needs_nonuniform = plan.needs_origin();
    const size_t total_tg_threads_init = lsize[0] * lsize[1] * lsize[2];
    const uint16_t max_threads_ov =
        (def_res && def_res->prefer_unsplit_single_warp && total_tg_threads_init <= 32u) ? 32u : 0u;

    const bool zero_goff = (goff[0] == 0u && goff[1] == 0u && goff[2] == 0u);
    bool compiled_new = false;
    std::shared_ptr<NVGLCLCompiledVariant> var;
    if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.dispatches.fetch_add(1u, std::memory_order_relaxed);
    if (__builtin_expect(zero_goff && !needs_nonuniform && max_threads_ov == 0u && kern->default_var && kern->default_var->res, 1)) {
        const NVAirShaderResult *dr = kern->default_var->res;
        if (__builtin_expect(!plan.partial && !kern->info.has_reqd_work_group_size &&
                             dr->num_control_barriers > 0u &&
                             total_tg_threads_init >= 32u && total_tg_threads_init <= 1024u &&
                             lsize[0] <= 1024u && lsize[1] <= 1024u && lsize[2] <= 64u, 0)) {
            const uint16_t lx = static_cast<uint16_t>(lsize[0]);
            const uint16_t ly = static_cast<uint16_t>(lsize[1]);
            const uint16_t lz = static_cast<uint16_t>(lsize[2]);
            const uint32_t sc = kern->spec_count.load(std::memory_order_acquire);
            for (uint32_t si = 0; si < sc; ++si) {
                if (kern->spec_slots[si].lsize[0] == lx &&
                    kern->spec_slots[si].lsize[1] == ly &&
                    kern->spec_slots[si].lsize[2] == lz) {
                    var = kern->spec_slots[si].var;
                    if (__builtin_expect(g_cl_stats_enabled, 0) && var != kern->default_var) {
                        g_cl_perf.spec_hits.fetch_add(1u, std::memory_order_relaxed);
                    }
                    break;
                }
            }
            if (!var && sc < NVGLCLKernelRec::kMaxSpecSlots) {
                // Evaluate on first encounter (warmup/autotuner, before timed benchmark runs).
                bool found_decision = false;
                std::shared_ptr<NVGLCLCompiledVariant> cached_sp;
                {
                    ScopedMutex cguard(&kern->var_cache->lock);
                    for (const auto &d : kern->var_cache->spec_decisions) {
                        if (d.wg_ov[0] == lx && d.wg_ov[1] == ly && d.wg_ov[2] == lz && d.kernel_name == kern->info.name) {
                            found_decision = true;
                            cached_sp = d.variant;
                            break;
                        }
                    }
                }
                if (!found_decision) {
                    const uint16_t wg_ov[3] = {lx, ly, lz};
                    bool spec_new = false;
                    auto sp = get_or_compile_variant(kern, false, false, 0u, &spec_new, wg_ov, true);
                    const uint64_t sp_scratch = sp && sp->res
                        ? ((total_tg_threads_init + 31u) & ~31ull) * sp->res->smem_scratch_per_thread
                        : 0ull;
                    const bool sp_smem_ok = sp && sp->res &&
                        (std::max<uint64_t>(sp_scratch, sp->res->smem_size) <= smem_limit);
                    const bool win = sp_smem_ok &&
                        ((sp->res->slm_size < dr->slm_size &&
                          sp->res->max_warps_per_sm >= dr->max_warps_per_sm) ||
                         (sp->res->slm_size <= dr->slm_size &&
                          sp->res->max_warps_per_sm >= dr->max_warps_per_sm &&
                          sp->res->num_static_cycles <= dr->num_static_cycles &&
                          (sp->res->num_static_cycles * 100ull <= dr->num_static_cycles * 98ull ||
                           sp->res->num_gprs < dr->num_gprs ||
                           sp->res->max_warps_per_sm > dr->max_warps_per_sm)));
                    if (win) {
                        cached_sp = sp;
                        if (g_cl_stats_enabled) {
                            std::fprintf(stderr,
                                         "[NVGL_CL_SPEC] '%s' (%ux%ux%u): gpr %u->%u warps %u->%u ins %u->%u cyc %llu->%llu\n",
                                         kern->info.name, lx, ly, lz,
                                         dr->num_gprs, sp->res->num_gprs,
                                         dr->max_warps_per_sm, sp->res->max_warps_per_sm,
                                         dr->num_instrs, sp->res->num_instrs,
                                         static_cast<unsigned long long>(dr->num_static_cycles),
                                         static_cast<unsigned long long>(sp->res->num_static_cycles));
                            g_cl_perf.spec_adopted.fetch_add(1u, std::memory_order_relaxed);
                        }
                    } else if (g_cl_stats_enabled) {
                        g_cl_perf.spec_rejected.fetch_add(1u, std::memory_order_relaxed);
                    }
                    ScopedMutex cguard(&kern->var_cache->lock);
                    kern->var_cache->spec_decisions.push_back({kern->info.name, {lx, ly, lz}, cached_sp});
                }
                std::shared_ptr<NVGLCLCompiledVariant> chosen =
                    (cached_sp && cached_sp->res) ? cached_sp : kern->default_var;
                {
                    ScopedMutex kguard(&kern->lock);
                    const uint32_t cur_sc = kern->spec_count.load(std::memory_order_relaxed);
                    bool exists = false;
                    for (uint32_t si = 0; si < cur_sc; ++si) {
                        if (kern->spec_slots[si].lsize[0] == lx &&
                            kern->spec_slots[si].lsize[1] == ly &&
                            kern->spec_slots[si].lsize[2] == lz) {
                            chosen = kern->spec_slots[si].var;
                            exists = true;
                            break;
                        }
                    }
                    if (!exists && cur_sc < NVGLCLKernelRec::kMaxSpecSlots) {
                        kern->spec_slots[cur_sc].lsize[0] = lx;
                        kern->spec_slots[cur_sc].lsize[1] = ly;
                        kern->spec_slots[cur_sc].lsize[2] = lz;
                        kern->spec_slots[cur_sc].var = chosen;
                        kern->spec_count.store(cur_sc + 1u, std::memory_order_release);
                    }
                }
                var = std::move(chosen);
                if (__builtin_expect(g_cl_stats_enabled, 0) && var != kern->default_var) {
                    g_cl_perf.spec_hits.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
        if (!var) {
            var = kern->default_var;
        }
    } else if (zero_goff && needs_nonuniform && max_threads_ov == 0u && kern->nonuniform_var && kern->nonuniform_var->res) {
        var = kern->nonuniform_var;
    } else if (zero_goff && !needs_nonuniform && max_threads_ov == 32u && kern->single_warp_var && kern->single_warp_var->res) {
        var = kern->single_warp_var;
    } else {
        var = get_or_compile_variant(kern, needs_nonuniform, false, max_threads_ov, &compiled_new, nullptr, zero_goff);
        if (zero_goff && var && var->res) {
            ScopedMutex kguard(&kern->lock);
            if (needs_nonuniform && max_threads_ov == 0u && !kern->nonuniform_var) {
                kern->nonuniform_var = var;
            } else if (!needs_nonuniform && max_threads_ov == 32u && !kern->single_warp_var) {
                kern->single_warp_var = var;
            }
        }
    }
    if (!var || !var->res) {
        return kCLErrOutOfResources;
    }
    const NVAirShaderResult *res = var->res;

    // If per-thread SMEM scratch pushes total SMEM over hardware limit (e.g. 32x32=1024 threads * 64B > 48 KiB
    // in Geekbench fast_corners), transparently compile & cache a fallback variant using SLM instead of SMEM scratch.
    if (__builtin_expect(res->smem_scratch_per_thread > 0u, 0)) {
        const uint64_t scratch_check = ((total_tg_threads_init + 31u) & ~31ull) * res->smem_scratch_per_thread;
        uint64_t smem_check = (std::max<uint64_t>(scratch_check, res->smem_size) + 15u) & ~15ull;
        for (uint32_t bi = 0; bi < res->reflection.num_bindings; ++bi) {
            const NVAirBinding &b = res->reflection.bindings[bi];
            if (b.kind == NVAIR_BINDING_THREADGROUP && b.arg_index < num_args && arg_sizes) {
                smem_check += (arg_sizes[b.arg_index] + 15u) & ~15ull;
            }
        }
        if (smem_check > smem_limit) {
            bool compiled_fallback = false;
            auto fb = get_or_compile_variant(kern, needs_nonuniform, true, max_threads_ov, &compiled_fallback, nullptr, zero_goff);
            if (fb && fb->res) {
                var = std::move(fb);
                res = var->res;
                compiled_new = compiled_new || compiled_fallback;
            }
        }
    }

    if (plan.partial && res->reflection.has_fixed_workgroup_size) {
        NVGL_LOG("gldExecuteKernel '%s': non-uniform grid with fixed reqd_work_group_size", kern->info.name);
        return kCLErrInvalidWorkGroupSize;
    }

    NVAirCompiler *air = nvgl_device_get_air_compiler(dev);
    const uint32_t qmd_size = nvair_qmd_size(air);
    const size_t qmd_stride = align_up(qmd_size, 256u);

    ScopedMutex qguard(&q->lock);
    if (!cl_queue_ensure_channel_init_locked(q)) {
        return kCLErrOutOfResources;
    }

    // ---- PRE-PASS (BEFORE any bump allocation / batch open!) ----
    // 1. Ensure shader code + rodata are uploaded to GDDR6 VRAM slab (may do one-time CE DMA).
    if (!ensure_variant_uploaded_on_queue_locked(q, var)) {
        return kCLErrOutOfResources;
    }
    if (compiled_new) {
        q->need_icache_inval = true;
    }

    // 2. Pre-ensure/promote ALL buffer & texture arguments BEFORE allocating dm_va / scalars / img_meta / QMD!
    //    This guarantees cl_queue_reset_cursors_locked() can NEVER fire mid-dispatch!
    for (uint32_t bi = 0; bi < res->reflection.num_bindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        if (b.arg_index >= num_args) continue;
        const uint32_t ai = b.arg_index;
        const uint32_t aflag = arg_flags ? arg_flags[ai] : 0u;
        void *aval = arg_values ? arg_values[ai] : nullptr;
        if (b.kind == NVAIR_BINDING_BUFFER) {
            const bool is_mem_obj = ((aflag & 0x0au) != 0u) && ((aflag & 0x100000u) == 0u);
            if (is_mem_obj && aval) {
                ensure_cl_buffer_gpu_on_queue_locked(q, static_cast<NVGLBufferRec *>(aval));
            }
        } else if (b.kind == NVAIR_BINDING_TEXTURE && aval) {
            auto *view = static_cast<GLDTextureComputeViewRec *>(aval);
            if (view->texture) {
                ensure_cl_texture_loaded(view->texture);
                if (view->texture->target_kind == 7u) {
                    if (NVGLBufferRec *tbo = get_tex_backing_tbo(view->texture)) {
                        ensure_cl_buffer_gpu_on_queue_locked(q, tbo);
                    }
                } else if (view->texture->gpu_buf.resource_id != 0u) {
                    nvgl_device_flush_resource(dev, view->texture->gpu_buf.resource_id);
                }
            }
        }
    }

    // 3. Ensure SLM buffer capacity BEFORE bump allocation.
    bool need_emit_slm = false;
    if (!cl_queue_ensure_slm_locked(q, res->slm_size, res->crs_size, &need_emit_slm)) {
        NVGL_LOG("gldExecuteKernel '%s': SLM allocation failed (slm=%u)", kern->info.name, res->slm_size);
        return kCLErrOutOfResources;
    }

    // Estimate realistic bump space needed for this dispatch before allocating anything.
    size_t est_cbuf = 256u +
        (var->has_packed_scalars ? (align_up(std::max<size_t>(var->packed_scalars_bytes, 16u), 256u) + 256u) : 0u) +
        (var->has_any_image ? 1024u : 0u) +
        plan.count * NV_ROOT_CBUF_TOTAL_SIZE;
    for (uint32_t bi = 0; bi < res->reflection.num_bindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        if (b.kind != NVAIR_BINDING_BUFFER || b.arg_index >= num_args || b.slot >= NV_ROOT_CBUF_MAX_BUFFERS) continue;
        if (b.slot == NVAIR_CL_SCALARS_SLOT && var->has_packed_scalars) continue;
        const uint32_t ai = b.arg_index;
        const uint32_t af = arg_flags ? arg_flags[ai] : 0u;
        const bool is_mem_obj = ((af & 0x0au) != 0u) && ((af & 0x100000u) == 0u);
        const uint32_t req = var->hw_cbuf_req_bytes[b.slot];
        if (!is_mem_obj) {
            const size_t sz = (arg_sizes && arg_sizes[ai]) ? arg_sizes[ai] : (b.elem_size ? b.elem_size : 4u);
            if (var->hw_cbuf_slot_mask & (1u << b.slot)) {
                const size_t need = std::min<size_t>(std::max<size_t>(sz, req), NV_HW_CBUF_MAX_BYTES);
                est_cbuf += align_up(need, 256u) + 256u;
            } else {
                est_cbuf += align_up(sz, 16u);
            }
        } else if (req > 0u) {
            auto *buf = static_cast<NVGLBufferRec *>(arg_values ? arg_values[ai] : nullptr);
            if (buf && buf->gpu_valid) {
                const uint64_t blen = buf->size ? buf->size : buf->gpu_buf.size;
                const uint32_t dsz = nvmtl_cbuf_binding_size(&dev->hw_info, buf->gpu_buf.gpu_va,
                                                             static_cast<uint32_t>(std::min<uint64_t>(blen, 0xffffffffull)));
                if (!dsz || blen < req) {
                    est_cbuf += align_up(std::min<uint32_t>(req, NV_HW_CBUF_MAX_BYTES), 256u) + 256u;
                }
            }
        }
    }
    const size_t est_qmd = plan.count * qmd_stride;
    const size_t est_push = 2048u + plan.count * 64u;
    const uint32_t est_tics = var->has_any_image ? 64u : 0u;
    const uint32_t est_tscs = 32u;
    if (!cl_queue_ensure_space_locked(q, est_push, est_qmd, est_cbuf, est_tics, est_tscs)) {
        return kCLErrOutOfResources;
    }

    // Open compute batch if not already active (or emit compute prologue if batch was opened by inline CE copy).
    const uint64_t cur_code_gen = g_cl_code_gen.load(std::memory_order_acquire);
    if (!q->batch_active) {
        cl_queue_open_batch_locked(q, true);
    } else if (!q->batch_prologued) {
        const bool inval_icache = q->need_icache_inval || (q->last_code_gen != cur_code_gen);
        nvmtl_emit_cb_prologue_compute(&dev->hw_info,
                                       &q->batch_pb,
                                       true,
                                       true,
                                       true,
                                       inval_icache,
                                       q->need_tic_inval,
                                       q->need_tsc_inval);
        q->need_icache_inval = false;
        q->last_code_gen = cur_code_gen;
        q->need_tic_inval = false;
        q->need_tsc_inval = false;
        q->batch_prologued = true;
    }

    // Build root constant buffer in cached stack memory from pre-initialized template.
    NVMTLRootCbuf root = q->empty_root;
    uint32_t cbuf_backing_sizes[NV_ROOT_CBUF_MAX_BUFFERS] {};
    root.rodata_va = var->rodata_va;

    // 1. Dispatch metadata at NVAIR_CL_DISPATCH_SLOT (slot 0): { global_offset[0..2], work_dim }
    if (goff[0] == 0u && goff[1] == 0u && goff[2] == 0u) {
        root.buffers[NVAIR_CL_DISPATCH_SLOT] = q->zero_page.gpu_va + static_cast<uint64_t>(wd) * 256ull;
        root.buffer_sizes[NVAIR_CL_DISPATCH_SLOT] = 16u;
        cbuf_backing_sizes[NVAIR_CL_DISPATCH_SLOT] = 256u;
    } else {
        void *dm_cpu = nullptr;
        uint64_t dm_va = 0;
        const bool dm_hw = (var->hw_cbuf_slot_mask & (1u << NVAIR_CL_DISPATCH_SLOT)) != 0u;
        const size_t dm_align = dm_hw ? 256u : 16u;
        const size_t dm_alloc = dm_hw ? align_up(std::max<size_t>(16u, var->hw_cbuf_req_bytes[NVAIR_CL_DISPATCH_SLOT]), 256u) : 16u;
        if (!cl_queue_alloc_cbuf_locked(q, dm_alloc, dm_align, &dm_cpu, &dm_va)) {
            return kCLErrOutOfResources;
        }
        uint32_t dm[4] = {goff[0], goff[1], goff[2], wd};
        std::memcpy(dm_cpu, dm, sizeof(dm));
        if (dm_alloc > sizeof(dm)) {
            std::memset(reinterpret_cast<uint8_t *>(dm_cpu) + sizeof(dm), 0, dm_alloc - sizeof(dm));
        }
        root.buffers[NVAIR_CL_DISPATCH_SLOT] = dm_va;
        root.buffer_sizes[NVAIR_CL_DISPATCH_SLOT] = sizeof(dm);
        cbuf_backing_sizes[NVAIR_CL_DISPATCH_SLOT] = static_cast<uint32_t>(dm_alloc);
    }

    // 2. Inline samplers (compile-time constant sampler_t inside kernel source)
    const uint32_t n_inline_samps = std::min<uint32_t>(res->reflection.num_inline_samplers,
                                                       NV_ROOT_CBUF_MAX_INLINE_SAMPLERS);
    for (uint32_t i = 0; i < n_inline_samps; ++i) {
        NVMTLSamplerDesc sd = sampler_desc_from_air_inline(res->reflection.inline_samplers[i]);
        NVMTLTscDesc tsc {};
        nvmtl_sampler_pack_tsc(&dev->hw_info, &sd, &tsc);
        root.inline_samplers[i] = cl_queue_alloc_tsc_locked(q, &tsc);
    }

    // 3. Allocate NVAIR_CL_IMAGES_SLOT (slot 2) metadata table only if kernel binds textures.
    uint32_t *img_meta_cpu = nullptr;
    uint64_t img_meta_va = 0;
    if (var->has_any_image) {
        void *p = nullptr;
        if (!cl_queue_alloc_cbuf_locked(q, NV_ROOT_CBUF_MAX_TEXTURES * 8u, 256u, &p, &img_meta_va)) {
            return kCLErrOutOfResources;
        }
        img_meta_cpu = static_cast<uint32_t *>(p);
        std::memset(img_meta_cpu, 0, NV_ROOT_CBUF_MAX_TEXTURES * 8u);
        root.buffers[NVAIR_CL_IMAGES_SLOT] = img_meta_va;
        root.buffer_sizes[NVAIR_CL_IMAGES_SLOT] = NV_ROOT_CBUF_MAX_TEXTURES * 8u;
        cbuf_backing_sizes[NVAIR_CL_IMAGES_SLOT] = NV_ROOT_CBUF_MAX_TEXTURES * 8u;
    }

    // 3b. Allocate single packed scalar HW cbuf at NVAIR_CL_SCALARS_SLOT (slot 1) if kernel packs by-value scalars.
    uint8_t *packed_scalars_cpu = nullptr;
    size_t packed_scalars_alloc = 0u;
    if (var->has_packed_scalars) {
        packed_scalars_alloc = align_up(std::max<size_t>(var->packed_scalars_bytes, 16u), 256u);
        void *p = nullptr;
        uint64_t pva = 0ull;
        if (!cl_queue_alloc_cbuf_locked(q, packed_scalars_alloc, 256u, &p, &pva)) {
            return kCLErrOutOfResources;
        }
        packed_scalars_cpu = static_cast<uint8_t *>(p);
        std::memset(packed_scalars_cpu, 0, packed_scalars_alloc);
        root.buffers[NVAIR_CL_SCALARS_SLOT] = pva;
        root.buffer_sizes[NVAIR_CL_SCALARS_SLOT] = var->packed_scalars_bytes;
        cbuf_backing_sizes[NVAIR_CL_SCALARS_SLOT] = static_cast<uint32_t>(packed_scalars_alloc);
    }

    // 4. Bind all kernel arguments strictly according to res->reflection.bindings + collect VA hazard ranges on stack.
    q->batch_reads.add(&var->code_buf);
    if (var->rodata_buf.ioaccel_res) q->batch_reads.add(&var->rodata_buf);

    CLVaRange disp_reads[64] {};
    CLVaRange disp_writes[64] {};
    uint32_t n_disp_reads = 0u;
    uint32_t n_disp_writes = 0u;
    bool disp_ranges_overflow = false;
    auto push_range = [&disp_ranges_overflow](CLVaRange *arr, uint32_t &n, uint64_t va, uint64_t len) {
        if (va == 0ull || len == 0ull) return;
        const uint64_t end = (UINT64_MAX - va < len) ? UINT64_MAX : (va + len);
        for (uint32_t i = 0; i < n; ++i) {
            if (arr[i].end >= va && arr[i].start <= end) {
                arr[i].start = std::min(arr[i].start, va);
                arr[i].end = std::max(arr[i].end, end);
                return;
            }
        }
        if (n < 64u) {
            arr[n++] = {va, end};
        } else {
            disp_ranges_overflow = true;
            arr[0].start = std::min(arr[0].start, va);
            arr[0].end = std::max(arr[0].end, end);
        }
    };
    bool disp_reads_tex = false;
    bool disp_writes_tex = false;

    size_t tg_lengths[NV_ROOT_CBUF_MAX_TG_BUFFERS] {};
    uint32_t tg_mask = 0u;

    for (uint32_t bi = 0; bi < res->reflection.num_bindings; ++bi) {
        const NVAirBinding &b = res->reflection.bindings[bi];
        if (b.arg_index >= num_args) {
            continue;  // Synthetic internal binding (e.g., NVAIR_CL_IMAGES_SLOT / DISPATCH_SLOT)
        }
        const uint32_t ai = b.arg_index;
        const uint32_t aflag = arg_flags ? arg_flags[ai] : 0u;
        const size_t asize = arg_sizes ? arg_sizes[ai] : 0u;
        void *aval = arg_values ? arg_values[ai] : nullptr;

        switch (b.kind) {
        case NVAIR_BINDING_BUFFER: {
            if (b.slot >= NV_ROOT_CBUF_MAX_BUFFERS) break;
            const bool is_mem_obj = ((aflag & 0x0au) != 0u) && ((aflag & 0x100000u) == 0u);
            if (is_mem_obj) {
                auto *buf = static_cast<NVGLBufferRec *>(aval);
                if (buf && buf->gpu_valid && buf->gpu_buf.gpu_va != 0ull) {
                    root.buffers[b.slot] = buf->gpu_buf.gpu_va;
                    const uint64_t blen = buf->size ? buf->size : buf->gpu_buf.size;
                    const uint32_t blen32 = static_cast<uint32_t>(blen > 0xffffffffull ? 0xffffffffu : blen);
                    root.buffer_sizes[b.slot] = blen32;
                    cbuf_backing_sizes[b.slot] = blen32;
                    if (b.access != NVAIR_ACCESS_WRITE) {
                        q->batch_reads.add(&buf->gpu_buf);
                        push_range(disp_reads, n_disp_reads, buf->gpu_buf.gpu_va, blen);
                    }
                    // Trust AIR reflection access (avoids false write hazards on __global const buffers!).
                    if (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE) {
                        q->batch_writes.add(&buf->gpu_buf);
                        push_range(disp_writes, n_disp_writes, buf->gpu_buf.gpu_va, blen);
                        buf->gpu_written = true;
                    }
                } else {
                    // Explicit NULL __global/__constant pointer argument
                    root.buffers[b.slot] = 0ull;
                    root.buffer_sizes[b.slot] = 0u;
                }
            } else if (b.slot == NVAIR_CL_SCALARS_SLOT && packed_scalars_cpu) {
                const size_t max_copy = b.elem_size ? static_cast<size_t>(b.elem_size) : 16u;
                const size_t copy_len = asize ? std::min<size_t>(asize, max_copy) : max_copy;
                const size_t off = static_cast<size_t>(b.tex_data_type) * 16u;
                if (aval && copy_len > 0u && off + copy_len <= packed_scalars_alloc) {
                    std::memcpy(packed_scalars_cpu + off, aval, copy_len);
                }
            } else {
                // By-value scalar or struct argument: 256B align & zero-pad to hw_cbuf_req_bytes if promoted to HW cbuf!
                const size_t copy_len = asize ? asize : (b.elem_size ? b.elem_size : 4u);
                const bool is_hw_cb = (b.slot < NV_ROOT_CBUF_MAX_BUFFERS) && ((var->hw_cbuf_slot_mask & (1u << b.slot)) != 0u);
                const size_t scalar_align = is_hw_cb ? 256u : 16u;
                const size_t min_len = is_hw_cb
                    ? std::min<size_t>(std::max<size_t>(copy_len, var->hw_cbuf_req_bytes[b.slot]), NV_HW_CBUF_MAX_BYTES)
                    : copy_len;
                const size_t alloc_len = align_up(min_len, scalar_align);
                void *dst_cpu = nullptr;
                uint64_t dst_va = 0;
                if (!cl_queue_alloc_cbuf_locked(q, alloc_len, scalar_align, &dst_cpu, &dst_va)) {
                    return kCLErrOutOfResources;
                }
                if (aval && copy_len > 0u) {
                    std::memcpy(dst_cpu, aval, copy_len);
                    if (alloc_len > copy_len) {
                        std::memset(reinterpret_cast<uint8_t *>(dst_cpu) + copy_len, 0, alloc_len - copy_len);
                    }
                } else {
                    std::memset(dst_cpu, 0, alloc_len);
                }
                root.buffers[b.slot] = dst_va;
                root.buffer_sizes[b.slot] = static_cast<uint32_t>(copy_len);
                cbuf_backing_sizes[b.slot] = static_cast<uint32_t>(alloc_len);
            }
            break;
        }

        case NVAIR_BINDING_THREADGROUP: {
            if (b.slot < NV_ROOT_CBUF_MAX_TG_BUFFERS) {
                tg_lengths[b.slot] = asize;
                tg_mask |= (1u << b.slot);
            }
            break;
        }

        case NVAIR_BINDING_TEXTURE: {
            if (b.slot >= NV_ROOT_CBUF_MAX_TEXTURES) break;
            auto *view = static_cast<GLDTextureComputeViewRec *>(aval);
            if (!view || !view->texture) {
                root.textures[b.slot] = 0u;
                break;
            }
            NVGLTextureRec *tex = view->texture;
            if (!tex->gpu_valid) {
                root.textures[b.slot] = 0u;
                break;
            }
            const CLImageFormatResolved fmt = resolve_cl_image_format(&dev->hw_info, tex);
            NVMTLTicDesc tic {};
            bool packed = false;
            const NVGLBuffer *track_buf = nullptr;

            if (tex->target_kind == 7u) {
                NVGLBufferRec *tbo = get_tex_backing_tbo(tex);
                if (tbo && tbo->gpu_valid && tbo->gpu_buf.gpu_va != 0ull) {
                    const uint32_t num_el = fmt.bpp ? static_cast<uint32_t>(tbo->size / fmt.bpp) : 0u;
                    packed = nvmtl_buffer_pack_tic(&dev->hw_info, tbo->gpu_buf.gpu_va, fmt.mtl_fmt, num_el, &tic);
                    track_buf = &tbo->gpu_buf;
                }
            } else {
                NVMTLTextureViewDesc vd {};
                vd.mtl_pixel_format = fmt.mtl_fmt;
                vd.storage_access = (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE);
                vd.base_level = view->mip_level;
                vd.num_levels = 1u;
                vd.base_array_layer = view->slice;
                vd.array_len = 1u;
                if (vd.storage_access) {
                    vd.swizzle[0] = NVMTL_SWIZZLE_R;
                    vd.swizzle[1] = NVMTL_SWIZZLE_G;
                    vd.swizzle[2] = NVMTL_SWIZZLE_B;
                    vd.swizzle[3] = NVMTL_SWIZZLE_A;
                } else {
                    for (int c = 0; c < 4; ++c) vd.swizzle[c] = fmt.swizzle[c];
                }

                switch (tex->target_kind) {
                case 0u:
                    vd.view_type = NVMTL_VIEW_CUBE;
                    vd.array_len = 6u;
                    break;
                case 1u:
                    vd.view_type = NVMTL_VIEW_3D;
                    break;
                case 4u:
                    vd.view_type = (tex->layout.dim == NVMTL_TEX_DIM_1D) ? NVMTL_VIEW_1D : NVMTL_VIEW_2D;
                    break;
                case 5u:
                    vd.view_type = NVMTL_VIEW_2D_ARRAY;
                    vd.array_len = tex->layout.array_len > view->slice ? (tex->layout.array_len - view->slice) : 1u;
                    break;
                case 6u:
                    vd.view_type = (tex->layout.dim == NVMTL_TEX_DIM_1D) ? NVMTL_VIEW_1D_ARRAY : NVMTL_VIEW_2D_ARRAY;
                    vd.array_len = tex->layout.array_len > view->slice ? (tex->layout.array_len - view->slice) : 1u;
                    break;
                case 10u:
                    vd.view_type = NVMTL_VIEW_CUBE_ARRAY;
                    vd.array_len = tex->layout.array_len > view->slice ? (tex->layout.array_len - view->slice) : 6u;
                    break;
                default:
                    vd.view_type = NVMTL_VIEW_2D;
                    break;
                }
                packed = nvmtl_texture_pack_tic(&dev->hw_info, &tex->layout, &vd, tex->gpu_buf.gpu_va, &tic);
                if (!packed && vd.storage_access) {
                    vd.storage_access = false;
                    packed = nvmtl_texture_pack_tic(&dev->hw_info, &tex->layout, &vd, tex->gpu_buf.gpu_va, &tic);
                }
                track_buf = &tex->gpu_buf;
            }

            if (packed) {
                uint32_t handle = cl_queue_alloc_tic_locked(q, &tic);
                if (handle && fmt.mtl_fmt == 94u) {  // MTLPixelFormatBGR10A2Unorm
                    handle |= NV_TEXTURE_HANDLE_SWAP_STORE_RB;
                }
                root.textures[b.slot] = handle;
            }
            if (img_meta_cpu) {
                // air_lower_compute.cpp:1182 -> +0 = channel_data_type, +4 = channel_order
                img_meta_cpu[b.slot * 2u + 0u] = fmt.cl_type;
                img_meta_cpu[b.slot * 2u + 1u] = fmt.cl_order;
            }
            if (track_buf) {
                if (b.access != NVAIR_ACCESS_WRITE) {
                    q->batch_reads.add(track_buf);
                    push_range(disp_reads, n_disp_reads, track_buf->gpu_va, track_buf->size);
                    disp_reads_tex = true;
                }
                if (b.access == NVAIR_ACCESS_WRITE || b.access == NVAIR_ACCESS_READ_WRITE) {
                    q->batch_writes.add(track_buf);
                    push_range(disp_writes, n_disp_writes, track_buf->gpu_va, track_buf->size);
                    disp_writes_tex = true;
                }
            }
            break;
        }

        case NVAIR_BINDING_SAMPLER: {
            if (b.slot >= NV_ROOT_CBUF_MAX_SAMPLERS) break;
            // Verified in AppleMetalOpenGLRenderer executeKernel (amogl.asm:41021):
            // arg_values[i] holds the 32-bit OpenCL sampler bitmask directly by value.
            const uint32_t smask = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(aval));
            NVMTLSamplerDesc sd = sampler_desc_from_cl_mask(smask);
            NVMTLTscDesc tsc {};
            nvmtl_sampler_pack_tsc(&dev->hw_info, &sd, &tsc);
            root.samplers[b.slot] = cl_queue_alloc_tsc_locked(q, &tsc);
            break;
        }

        default:
            break;
        }
    }

    // 5. Threadgroup (__local) shared memory layout (exact match to NVMTLEncoders.mm:3880-3911).
    const size_t total_tg_threads = lsize[0] * lsize[1] * lsize[2];
    const uint64_t scratch_smem = ((total_tg_threads + 31u) & ~31ull) * res->smem_scratch_per_thread;
    uint64_t smem_cursor = (std::max<uint64_t>(scratch_smem, res->smem_size) + 15u) & ~15ull;
    uint32_t tmask = tg_mask;
    while (tmask) {
        const unsigned idx = static_cast<unsigned>(__builtin_ctz(tmask));
        tmask &= tmask - 1u;
        const size_t len = tg_lengths[idx];
        root.tg_offsets[idx] = len ? static_cast<uint32_t>(smem_cursor) : 0u;
        smem_cursor += (len + 15u) & ~15ull;
    }
    if (smem_cursor > smem_limit) {
        NVGL_LOG("gldExecuteKernel '%s': shared memory %llu exceeds limit %u",
                 kern->info.name, static_cast<unsigned long long>(smem_cursor), smem_limit);
        return kCLErrInvalidValue;
    }

    // 6. Emit scoped VA-range hazard barriers (copy engine fence before cache invalidations!), SLM, and promoted HW cbufs.
    NVMTLPushBuf &pb = q->batch_pb;

    // Check promoted HW cbuf overlap with dirty_const_ranges before emitting barrier
    bool need_const_inval = false;
    const uint32_t n_hw_cbufs = std::min<uint32_t>(res->reflection.num_hw_cbufs, NV_MAX_HW_CBUFS);
    if (!q->hazards.dirty_const_ranges.empty()) {
        for (uint32_t k = 0; k < n_hw_cbufs; ++k) {
            const uint32_t slot = res->reflection.hw_cbuf_slots[k];
            const uint64_t va = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? root.buffers[slot] : 0ull;
            const uint32_t len = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? root.buffer_sizes[slot] : 0u;
            if (va && len && q->hazards.dirty_const_ranges.overlaps({va, va + len})) {
                need_const_inval = true;
                break;
            }
        }
    }

    const bool raw_or_waw =
        q->hazards.has_dispatched &&
        (disp_ranges_overflow ||
         q->hazards.written_ranges.overlaps_arr(disp_reads, n_disp_reads) ||
         q->hazards.written_ranges.overlaps_arr(disp_writes, n_disp_writes));
    const bool war =
        q->hazards.has_dispatched &&
        q->hazards.read_ranges.overlaps_arr(disp_writes, n_disp_writes);
    const bool tex_hz =
        q->hazards.has_dispatched &&
        q->hazards.wrote_any_tex && (disp_reads_tex || disp_writes_tex);

    if (q->hazards.last_was_copy) {
        const bool need_wfi = raw_or_waw || war || tex_hz;
        nvmtl_emit_copy_barrier(&dev->hw_info, &pb);
        nvmtl_emit_compute_barrier_scoped(&dev->hw_info, &pb, need_wfi, true, true, true);
        if (need_wfi) {
            q->hazards.reset_all();
        } else {
            q->hazards.last_was_copy = false;
            q->hazards.dirty_const_ranges.clear();
        }
    } else if (q->hazards.has_dispatched) {
        if (raw_or_waw || tex_hz) {
            const bool inv_tex = q->hazards.wrote_any_tex && disp_reads_tex;
            nvmtl_emit_compute_barrier_scoped(&dev->hw_info, &pb, true, true, inv_tex, need_const_inval);
            q->hazards.reset_after_barrier(need_const_inval);
            if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.compute_barriers.fetch_add(1u, std::memory_order_relaxed);
        } else if (war) {
            // Pure WAR (no RAW/WAW/tex write hazard): only need WFI to let prior readers finish;
            // keep L1 data/texture caches warm for read-only weights and inputs!
            nvmtl_emit_compute_wfi(&dev->hw_info, &pb);
            if (need_const_inval) {
                nvmtl_emit_compute_barrier_scoped(&dev->hw_info, &pb, false, false, false, true);
                q->hazards.dirty_const_ranges.clear();
            }
            q->hazards.read_ranges.clear();
            if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.war_wfi_only.fetch_add(1u, std::memory_order_relaxed);
        } else if (need_const_inval) {
            nvmtl_emit_compute_barrier_scoped(&dev->hw_info, &pb, false, false, false, true);
            q->hazards.dirty_const_ranges.clear();
        }
    } else if (need_const_inval) {
        nvmtl_emit_compute_barrier_scoped(&dev->hw_info, &pb, false, false, false, true);
        q->hazards.dirty_const_ranges.clear();
    }

    const bool mid_icache = q->need_icache_inval || (q->last_code_gen != cur_code_gen);
    if (mid_icache || q->need_tic_inval || q->need_tsc_inval) {
        nvmtl_emit_cb_prologue_compute(&dev->hw_info,
                                       &pb,
                                       false,
                                       false,
                                       false,
                                       mid_icache,
                                       q->need_tic_inval,
                                       q->need_tsc_inval);
        q->need_icache_inval = false;
        q->last_code_gen = cur_code_gen;
        q->need_tic_inval = false;
        q->need_tsc_inval = false;
    }

    if (need_emit_slm) {
        nvmtl_emit_slm_state_compute(&dev->hw_info, &pb, q->slm_buf.gpu_va, q->slm_buf.size, q->slm_per_tpc);
        q->emitted_slm_va = q->slm_buf.gpu_va;
        q->emitted_slm_per_tpc = q->slm_per_tpc;
    }

    NVAirQmdDesc qd {};
    qd.program_addr = var->code_va;
    qd.smem_size = static_cast<uint32_t>(smem_cursor);
    qd.num_cbufs = 1u;
    qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;

    bool did_hw_cbuf_copy = false;
    for (uint32_t k = 0; k < n_hw_cbufs && qd.num_cbufs < 8u; ++k) {
        const uint32_t slot = res->reflection.hw_cbuf_slots[k];
        const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
        const uint64_t va = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? root.buffers[slot] : 0ull;
        const uint32_t len = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? root.buffer_sizes[slot] : 0u;
        const uint32_t backing_len = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? std::max<uint32_t>(len, cbuf_backing_sizes[slot]) : 0u;

        uint64_t bind_va = q->zero_page.gpu_va;
        uint32_t bind_sz = static_cast<uint32_t>(align_up(std::min<uint32_t>(req ? req : 256u, 4096u), 256u));

        if (va && backing_len) {
            const uint32_t direct_sz = nvmtl_cbuf_binding_size(&dev->hw_info, va, backing_len);
            if (direct_sz && backing_len >= req) {
                bind_va = va;
                bind_sz = direct_sz;
            } else {
                const uint32_t span = req ? req : len;
                const uint32_t bounded = std::min<uint32_t>(span, NV_HW_CBUF_MAX_BYTES);
                const uint32_t copy_bytes = std::min<uint32_t>(len, bounded);
                const uint32_t alloc_bytes = static_cast<uint32_t>(align_up(bounded, 256u));
                void *tmp_cpu = nullptr;
                uint64_t tmp_va = 0;
                if (cl_queue_alloc_cbuf_locked(q, alloc_bytes, 256u, &tmp_cpu, &tmp_va)) {
                    if (alloc_bytes > copy_bytes) {
                        std::memset(reinterpret_cast<uint8_t *>(tmp_cpu) + copy_bytes, 0, alloc_bytes - copy_bytes);
                    }
                    if (nvmtl_emit_copy_buffer(&dev->hw_info, &pb, va, tmp_va, copy_bytes)) {
                        did_hw_cbuf_copy = true;
                        bind_va = tmp_va;
                        bind_sz = alloc_bytes;
                    }
                }
            }
        }
        const uint32_t dst_idx = qd.num_cbufs++;
        qd.cbufs[dst_idx].index = 1u + k;
        qd.cbufs[dst_idx].size = bind_sz;
        qd.cbufs[dst_idx].addr = bind_va;
    }
    if (did_hw_cbuf_copy) {
        if (__builtin_expect(g_cl_stats_enabled, 0)) g_cl_perf.hw_cbuf_copies.fetch_add(1u, std::memory_order_relaxed);
        q->batch_writes.add(&q->cur_cbuf());
        nvmtl_emit_copy_barrier(&dev->hw_info, &pb);
        nvmtl_emit_compute_barrier_scoped(&dev->hw_info, &pb, false, false, false, true);
    }

    // 7. Fill and emit all QMDs for the dispatch plan (stack array for fast <=8 common path).
    uint64_t qmd_vas_stack[8] {};
    std::vector<uint64_t> qmd_vas_heap;
    uint64_t *qmd_vas_ptr = qmd_vas_stack;
    if (plan.count > 8u) {
        qmd_vas_heap.resize(plan.count);
        qmd_vas_ptr = qmd_vas_heap.data();
    }
    for (size_t i = 0; i < plan.count; ++i) {
        plan.select(i, root, qd);

        void *cb_cpu = nullptr;
        uint64_t cb_va = 0;
        void *qmd_cpu = nullptr;
        uint64_t qmd_va = 0;
        if (!cl_queue_alloc_cbuf_locked(q, NV_ROOT_CBUF_TOTAL_SIZE, 256u, &cb_cpu, &cb_va) ||
            !cl_queue_alloc_qmd_locked(q, qmd_size, &qmd_cpu, &qmd_va)) {
            return kCLErrOutOfResources;
        }
        std::memcpy(cb_cpu, &root, sizeof(root));
        qd.cbufs[0].addr = cb_va;

        const NVAirStatus qst = nvair_fill_qmd(air, res, &qd, qmd_cpu, qmd_size);
        if (qst != NVAIR_OK) {
            NVGL_LOG("gldExecuteKernel '%s': nvair_fill_qmd failed (st=%d) grid=(%u,%u,%u) local=(%u,%u,%u) smem=%u",
                     kern->info.name, static_cast<int>(qst),
                     qd.grid_size[0], qd.grid_size[1], qd.grid_size[2],
                     qd.local_size[0], qd.local_size[1], qd.local_size[2], qd.smem_size);
            return kCLErrInvalidValue;
        }
        qmd_vas_ptr[i] = qmd_va;
    }

    for (size_t i = 0; i < plan.count; ++i) {
        if (!nvmtl_emit_compute_dispatch(&dev->hw_info, &pb, qmd_vas_ptr[i])) {
            return kCLErrOutOfResources;
        }
    }

    // Record this dispatch's VA hazard ranges into the active batch
    if (disp_ranges_overflow) {
        q->hazards.read_ranges.add(1ull, UINT64_MAX - 1ull);
        q->hazards.written_ranges.add(1ull, UINT64_MAX - 1ull);
        q->hazards.dirty_const_ranges.add(1ull, UINT64_MAX - 1ull);
    } else {
        for (uint32_t i = 0; i < n_disp_reads; ++i) {
            q->hazards.read_ranges.add(disp_reads[i].start, disp_reads[i].end - disp_reads[i].start);
        }
        for (uint32_t i = 0; i < n_disp_writes; ++i) {
            q->hazards.written_ranges.add(disp_writes[i].start, disp_writes[i].end - disp_writes[i].start);
            q->hazards.dirty_const_ranges.add(disp_writes[i].start, disp_writes[i].end - disp_writes[i].start);
        }
    }
    if (disp_writes_tex) q->hazards.wrote_any_tex = true;
    q->hazards.has_dispatched = true;
    q->batch_has_compute = true;
    q->batch_ops++;

    cl_queue_attach_fence_locked(q, fence, false);
    if (q->batch_ops >= kMaxBatchOps) {
        if (!cl_queue_flush_batch_locked(q)) {
            if (fence) {
                fence->status = 3u;
                fence->signaled = true;
            }
            return kCLErrOutOfResources;
        }
    }
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldExecuteNativeKernel(void *q_raw,
                                                  void (*user_func)(void *),
                                                  void *args,
                                                  size_t cb_args,
                                                  uint32_t num_mem_objs,
                                                  void **mem_list,
                                                  const void **args_mem_loc,
                                                  void *fence_raw) {
    auto *q = static_cast<NVGLCLQueueRec *>(q_raw);
    auto *fence = static_cast<NVGLFenceRec *>(fence_raw);
    if (!q || !user_func) {
        return kCLErrInvalidValue;
    }
    ScopedMutex guard(&q->lock);
    cl_queue_wait_idle_locked(q);

    std::vector<uint8_t> args_copy;
    void *call_args = args;
    if (args && cb_args > 0u) {
        args_copy.assign(static_cast<const uint8_t *>(args), static_cast<const uint8_t *>(args) + cb_args);
        if (num_mem_objs > 0u && mem_list && args_mem_loc) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(args);
            for (uint32_t i = 0; i < num_mem_objs; ++i) {
                const uintptr_t loc = reinterpret_cast<uintptr_t>(args_mem_loc[i]);
                if (loc >= base && loc + sizeof(void *) <= base + cb_args) {
                    auto *b = static_cast<NVGLBufferRec *>(mem_list[i]);
                    void *ptr = nullptr;
                    if (b) {
                        if (ensure_cl_buffer_gpu(b) && b->gpu_buf.cpu_ptr) {
                            ptr = b->gpu_buf.cpu_ptr;
                        } else {
                            ptr = get_buf_host_ptr(b);
                        }
                    }
                    std::memcpy(args_copy.data() + (loc - base), &ptr, sizeof(void *));
                }
            }
        }
        call_args = args_copy.data();
    }

    user_func(call_args);
    cl_queue_attach_fence_locked(q, fence, true);
    return NVGL_CGL_NO_ERROR;
}

// ============================================================================
// Legacy Compute Context & Device Partition Exports (Unused when cfg+0x06 == 1)
// ============================================================================

extern "C" NVGL_EXPORT int gldCreateComputeContext(void *sg_raw, void **out_ctx, void *state, void *cfg) {
    (void)sg_raw;
    (void)out_ctx;
    (void)state;
    (void)cfg;
    return -1;
}

extern "C" NVGL_EXPORT int gldDestroyComputeContext(void *ctx_raw) {
    (void)ctx_raw;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCreateDevicePartition(void *dev_raw, void *props, void *out_parts, void *out_count) {
    (void)dev_raw;
    (void)props;
    (void)out_parts;
    (void)out_count;
    return -1;
}

extern "C" NVGL_EXPORT int gldDestroyDevicePartition(void *part_raw) {
    (void)part_raw;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldCreateDevicePartitionGroup(void *dev_raw, void *props, void *out_grp) {
    (void)dev_raw;
    (void)props;
    (void)out_grp;
    return -1;
}

extern "C" NVGL_EXPORT int gldDestroyDevicePartitionGroup(void *grp_raw) {
    (void)grp_raw;
    return NVGL_CGL_NO_ERROR;
}

extern "C" NVGL_EXPORT int gldGetDevicePartitionInfo(void *part_raw, uint32_t param, size_t sz, void *val, size_t *ret) {
    (void)part_raw;
    (void)param;
    (void)sz;
    (void)val;
    (void)ret;
    return -1;
}
