//
// NVMTLTensorConv.mm
// NVMTLDriver
//
// Self-verifying, hardware-timed vectorized FP32, depthwise 2D, and Tensor Core
// (HMMA.1688/16816) acceleration for Apple MPS compute dispatches.
//

#import "nvmtl_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <objc/message.h>
#include <objc/runtime.h>
#include <unordered_map>

namespace {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wc23-extensions"
#pragma clang diagnostic ignored "-Wc26-extensions"
static const unsigned char kTensorConvMslBytes[] = {
#embed "NVMTLTensorConv.metal"
};
#pragma clang diagnostic pop

static constexpr uint8_t kKindConv = 1u;
static constexpr uint8_t kKindDepthwise = 2u;

static constexpr int kCandBv128 = 0;
static constexpr int kCandBv64 = 1;
static constexpr int kCandK1Fp32 = 2;
static constexpr int kCandS64v32 = 3;
static constexpr int kCandC4k1 = 4;
static constexpr int kCandC4in = 5;
static constexpr int kCandDw = 6;
static constexpr int kCandF32v = 7;
static constexpr int kCandF64x32f = 8;
static constexpr int kCandF64v = 9;
static constexpr int kCandF64x128h = 10;
static constexpr int kCandF64x64h = 11;
static constexpr int kCandF128x128h = 12;
static constexpr int kCandF64x32h = 13;
static constexpr int kCandF64x64h512 = 14;
static constexpr int kCandF64x32h512 = 15;
static constexpr int kCandF64x32fs = 16;
static constexpr int kCandF32x64fp = 17;
static constexpr int kNumCandidates = 18;
static constexpr int kNumStrictCandidates = 7; // 0..6: strict FP32 tolerance

static constexpr int kNumEpilogues = 7;
static constexpr uint8_t kAllEpilogueMask = (1u << kNumEpilogues) - 1u;
static constexpr uint8_t kMaxEpProbes = 8u;
static constexpr int kTimingSamples = 5;
static constexpr int kPsoCount = 63;
static constexpr int kPsoCmpTol = 60;
static constexpr int kPsoCopySpan = 61;
static constexpr int kPsoShiftBias = 62;
static constexpr size_t kMaxCachedLayers = 2048u;

static constexpr int8_t kStateProbing = 0;
static constexpr int8_t kStateEpKnown = 1;
static constexpr int8_t kStateNeedDual = 2;
static constexpr int8_t kStateSelected = 3;
static constexpr int8_t kStateEpDisambig = 4;
static constexpr int8_t kStateRejected = -1;
static constexpr int8_t kStateSlower = -2;

static NSString *const kKernelNames[kPsoCount] = {
    @"nvconv3_bv128",    @"nvconv4_bv128",    @"nvconv5_bv128",    // 0..2
    @"nvconv3_bv64",     @"nvconv4_bv64",     @"nvconv5_bv64",     // 3..5
    @"nvconv3_k1_fp32",  @"nvconv4_k1_fp32",  @"nvconv5_k1_fp32",  // 6..8
    @"nvconvm3_s64v32",  @"nvconvm4_s64v32",  @"nvconvm5_s64v32",  // 9..11
    @"nvconv3_c4k1",     @"nvconv4_c4k1",     @"nvconv5_c4k1",     // 12..14
    @"nvconv3_c4in",     @"nvconv4_c4in",     @"nvconv5_c4in",     // 15..17
    @"nvconv3_dw",       @"nvconv4_dw",       @"nvconv5_dw",       // 18..20
    @"nvconvm3_f32v",    @"nvconvm4_f32v",    @"nvconvm5_f32v",    // 21..23
    @"nvconvm3_f32vf",   @"nvconvm4_f32vf",   @"nvconvm5_f32vf",   // 24..26
    @"nvconvm3_f64x32f", @"nvconvm4_f64x32f", @"nvconvm5_f64x32f", // 27..29
    @"nvconvm3_f64v",    @"nvconvm4_f64v",    @"nvconvm5_f64v",    // 30..32
    @"nvconvm3_f64vf",   @"nvconvm4_f64vf",   @"nvconvm5_f64vf",   // 33..35
    @"nvconvm3_f64x128h", @"nvconvm4_f64x128h", @"nvconvm5_f64x128h", // 36..38
    @"nvconvm3_f64x64h",  @"nvconvm4_f64x64h",  @"nvconvm5_f64x64h",  // 39..41
    @"nvconvm3_f128x128h",@"nvconvm4_f128x128h",@"nvconvm5_f128x128h",// 42..44
    @"nvconvm3_f64x32h",    @"nvconvm4_f64x32h",    @"nvconvm5_f64x32h",    // 45..47
    @"nvconvm3_f64x64h512", @"nvconvm4_f64x64h512", @"nvconvm5_f64x64h512", // 48..50
    @"nvconvm3_f64x32h512", @"nvconvm4_f64x32h512", @"nvconvm5_f64x32h512", // 51..53
    @"nvconvm3_f64x32fs",   @"nvconvm4_f64x32fs",   @"nvconvm5_f64x32fs",   // 54..56
    @"nvconvm3_f32x64fp",   @"nvconvm4_f32x64fp",   @"nvconvm5_f32x64fp",   // 57..59
    @"nvconv_cmp_tol",      @"nvconv_copy_span",    @"nvconv_shift_bias",   // 60..62
};

static const char *const kCandidateNames[kNumCandidates] = {
    "bv128", "bv64", "k1_fp32", "s64v32", "c4k1", "c4in", "dw",
    "f32v", "f64x32f", "f64v", "f64x128h", "f64x64h", "f128x128h",
    "f64x32h", "f64x64h512", "f64x32h512", "f64x32fs", "f32x64fp",
};

static constexpr float kTolerances[4][2] = {
    {1e-3f, 1e-4f},     // 0: strict FP32
    {5e-3f, 1e-3f},     // 1: tight FP16-in/FP32-acc
    {1.2e-2f, 2.5e-3f}, // 2: medium FP16-in/FP32-acc
    {2.5e-2f, 5e-3f},   // 3: relaxed FP16-in (opt-in, locked to strict FP32 epilogue)
};

static bool envFlagDefaultOn(const char *name) {
    const char *e = getenv(name);
    return !(e && e[0] == '0');
}

// Opt-in FP16-input (5-bit exponent, FP32-acc) tolerance tier: 0=off (strict FP32, default),
// 1=tight, 2=medium, 3=relaxed. Accepts legacy alias NVMTL_NVCONV_TF32.
static int envFp16InMode() {
    static std::atomic<int> cached {-1};
    int mode = cached.load(std::memory_order_relaxed);
    if (mode >= 0) {
        return mode;
    }
    const char *e = getenv("NVMTL_NVCONV_FP16");
    if (!e || !*e) {
        e = getenv("NVMTL_NVCONV_TF32");
    }
    if (e && *e) {
        const int v = atoi(e);
        mode = (v >= 0 && v <= 3) ? v : 0;
    } else {
        mode = 0;
    }
    cached.store(mode, std::memory_order_relaxed);
    return mode;
}

// Separate opt-in for FP16-accumulating tiles (f64x32h/f64x32h512/f64x64h/f64x64h512/f64x128h/f128x128h), matching NVMTL_NVGEMM_F16ACC.
static bool envF16AccEnabled() {
    static std::atomic<int> cached {-1};
    int enabled = cached.load(std::memory_order_relaxed);
    if (enabled >= 0) {
        return enabled != 0;
    }
    const char *e = getenv("NVMTL_NVCONV_F16ACC");
    enabled = (e && e[0] == '1') ? 1 : 0;
    cached.store(enabled, std::memory_order_relaxed);
    return enabled != 0;
}

static void appendLogLine(NSString *path, const char *line) {
    if (!path || !line) {
        return;
    }
    FILE *f = fopen(path.UTF8String, "a");
    if (f) {
        fputs(line, f);
        fputc('\n', f);
        fclose(f);
    }
}

static id<MTLCounterSet> findTimestampCounterSet(NVMTLDevice *dev) {
    NSArray<id<MTLCounterSet>> *sets = [dev counterSets];
    for (id<MTLCounterSet> cs in sets) {
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            return cs;
        }
    }
    return nil;
}

static bool queryDeviceSupportsMma(NVMTLDevice *dev) {
    if (!dev) {
        return false;
    }
    if (dev.hwInfo && dev.hwInfo->matrix_k == 0u) {
        return false;
    }
    SEL sel = @selector(supportsSIMDGroupMatrix);
    if ([dev respondsToSelector:sel]) {
        return reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(dev, sel) != NO;
    }
    return dev.hwInfo && dev.hwInfo->matrix_k != 0u;
}

static inline uint32_t ceilDiv32(uint32_t num, uint32_t den) {
    return num ? (1u + (num - 1u) / den) : 0u;
}

static inline bool psoFitsLaunch(id<MTLComputePipelineState> pso, MTLSize tg, NSUInteger maxSmem) {
    if (!pso) {
        return false;
    }
    const uint64_t threads = static_cast<uint64_t>(tg.width) * tg.height * tg.depth;
    if (threads == 0ull || threads > pso.maxTotalThreadsPerThreadgroup) {
        return false;
    }
    return maxSmem == 0u || pso.staticThreadgroupMemoryLength <= maxSmem;
}

struct NVConvLayerKey {
    uint64_t pipelineId = 0ull;
    uint32_t tag = 0u; // kind | (nar << 4) | (alignFlags << 8)
    uint32_t numWords = 0u;
    uint32_t words[5u * 8u + 36u] {};

    bool operator==(const NVConvLayerKey &o) const {
        if (pipelineId != o.pipelineId || tag != o.tag || numWords != o.numWords) {
            return false;
        }
        return memcmp(words, o.words, static_cast<size_t>(numWords) * sizeof(uint32_t)) == 0;
    }
};

struct NVConvLayerKeyHash {
    size_t operator()(const NVConvLayerKey &k) const {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(k.pipelineId);
        mix((static_cast<uint64_t>(k.tag) << 32) | k.numWords);
        for (uint32_t i = 0u; i < k.numWords; ++i) {
            mix(k.words[i]);
        }
        return static_cast<size_t>(h);
    }
};

struct NVConvCandidateSpec {
    int psoSlot = -1;
    MTLSize grid {};
    MTLSize tg {};
};

struct NVConvLayerEntry {
    int8_t status = kStateProbing;
    uint8_t cand = 0u;
    uint8_t epilogue = 0u;
    int8_t bestStrictCand = -1;
    uint8_t epMask = kAllEpilogueMask;
    uint8_t epProbes = 0u;
    double refNsHint = -1.0;
    double bestStrictNs = -1.0;
    __unsafe_unretained id<MTLComputePipelineState> pso = nil; // Owned by NVMTLTensorConvContext::pipelines
    MTLSize grid {};
    MTLSize tg {};
    double logCandNs[kNumCandidates] {};
};

static bool hasBufferRoom(id<MTLBuffer> buf, NSUInteger offset, __uint128_t floatCount) {
    if (!buf) {
        return false;
    }
    const __uint128_t endBytes = static_cast<__uint128_t>(offset) + floatCount * 4u;
    return endBytes <= static_cast<__uint128_t>(buf.length);
}

static bool rangesOverlap(id<MTLBuffer> a, NSUInteger aOff, __uint128_t aFloats,
                          id<MTLBuffer> b, NSUInteger bOff, __uint128_t bFloats) {
    if (!a || !b || a != b || aFloats == 0u || bFloats == 0u) {
        return false;
    }
    const __uint128_t a0 = static_cast<__uint128_t>(aOff);
    const __uint128_t a1 = a0 + aFloats * 4u;
    const __uint128_t b0 = static_cast<__uint128_t>(bOff);
    const __uint128_t b1 = b0 + bFloats * 4u;
    return a0 < b1 && b0 < a1;
}

static inline void dispatchCandidate(NVMTLComputeCommandEncoder *enc,
                                     id<MTLComputePipelineState> pso,
                                     MTLSize grid,
                                     MTLSize tg,
                                     uint32_t epilogueAndShuffle) {
    id<MTLComputeCommandEncoder> mEnc = static_cast<id<MTLComputeCommandEncoder>>(enc);
    NVMTLComputePipelineState *savedPipe = [enc nvConvPipeline];
    [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(pso)];
    [enc setNvConvIn:YES];
    [mEnc setBytes:&epilogueAndShuffle length:sizeof(epilogueAndShuffle) atIndex:30u];
    [mEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc setNvConvIn:NO];
    [enc nvConvSetPipeline:savedPipe];
}

static id<MTLCounterSampleBuffer> makeTimestampBuffer(id<MTLDevice> mDev, id<MTLCounterSet> tsSet, NSUInteger count) {
    if (!mDev || !tsSet || count == 0u) {
        return nil;
    }
    MTLCounterSampleBufferDescriptor *td = [MTLCounterSampleBufferDescriptor new];
    td.counterSet = tsSet;
    td.sampleCount = count;
    td.storageMode = MTLStorageModeShared;
    return [mDev newCounterSampleBufferWithDescriptor:td error:nil];
}

static inline double minDeltaNs(double cur, const uint64_t *t, size_t startIdx, size_t count) {
    for (size_t i = 0u; i < count; ++i) {
        const uint64_t t0 = t[startIdx + 2u * i];
        const uint64_t t1 = t[startIdx + 2u * i + 1u];
        if (t0 != MTLCounterErrorValue && t1 != MTLCounterErrorValue && t1 > t0) {
            const double d = static_cast<double>(t1 - t0);
            if (cur < 0.0 || d < cur) {
                cur = d;
            }
        }
    }
    return cur;
}

static void logSelection(NSString *logPath, NSString *shapeStr, const char *winner, int ep,
                         double refNs, double bestNs, const double candNs[kNumCandidates]) {
    if (!logPath || !shapeStr) {
        return;
    }
    char buf[1024];
    snprintf(buf, sizeof(buf),
             "PICK %s -> %s (ep=%d) | MPS=%.0f ns best=%.0f ns | "
             "bv128=%.0f bv64=%.0f k1=%.0f s64=%.0f c4k1=%.0f c4in=%.0f dw=%.0f "
             "f32=%.0f f64x32=%.0f f64=%.0f f64x128h=%.0f f64x64h=%.0f f128x128h=%.0f "
             "f64x32h=%.0f f64x64h512=%.0f f64x32h512=%.0f f64x32fs=%.0f f32x64fp=%.0f",
             shapeStr.UTF8String, winner, ep, refNs, bestNs,
             candNs[0], candNs[1], candNs[2], candNs[3], candNs[4], candNs[5], candNs[6],
             candNs[7], candNs[8], candNs[9], candNs[10], candNs[11], candNs[12],
             candNs[13], candNs[14], candNs[15], candNs[16], candNs[17]);
    appendLogLine(logPath, buf);
}

} // namespace

@interface NVMTLTensorConvContext : NSObject {
  @public
    std::mutex lock;
    std::atomic<int> readyState; // -1 uninit, 0 disabled/failed, 1 library compiled
    bool mmaSupported;
    bool shuffleEnabled;
    bool timedEnabled;
    bool depthwiseEnabled;
    uint32_t smCount;
    NSUInteger maxThreadgroupMem;
    id<MTLCounterSet> tsSet;
    NSString *logPath;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pipelines[kPsoCount];
    bool psoAttempted[kPsoCount];
    std::unordered_map<NVConvLayerKey, NVConvLayerEntry, NVConvLayerKeyHash> layers;
}
@end

@implementation NVMTLTensorConvContext
- (instancetype)initWithDevice:(NVMTLDevice *)dev {
    self = [super init];
    if (self) {
        readyState.store(-1, std::memory_order_relaxed);
        mmaSupported = envFlagDefaultOn("NVMTL_NVCONV_MMA") && queryDeviceSupportsMma(dev);
        shuffleEnabled = envFlagDefaultOn("NVMTL_NVCONV_SHUFFLE");
        timedEnabled = envFlagDefaultOn("NVMTL_NVCONV_TIMED");
        depthwiseEnabled = envFlagDefaultOn("NVMTL_NVCONV_DW");
        smCount = (dev && dev.hwInfo && dev.hwInfo->tpc_count > 0u) ? (dev.hwInfo->tpc_count * 2u) : 20u;
        maxThreadgroupMem = dev ? [static_cast<id<MTLDevice>>(dev) maxThreadgroupMemoryLength] : 0u;
        tsSet = (timedEnabled && dev) ? findTimestampCounterSet(dev) : nil;
        const char *lp = getenv("NVMTL_NVCONV_LOG");
        logPath = (lp && *lp) ? [NSString stringWithUTF8String:lp] : nil;
        library = nil;
        for (int i = 0; i < kPsoCount; ++i) {
            pipelines[i] = nil;
            psoAttempted[i] = false;
        }
        layers.reserve(128u);
    }
    return self;
}
@end

static inline NVMTLTensorConvContext *convContextForDevice(NVMTLDevice *dev) {
    if (!dev) {
        return nil;
    }
    void *fast = [dev nvConvContextPtr];
    if (__builtin_expect(fast != nullptr, 1)) {
        return (__bridge NVMTLTensorConvContext *)fast;
    }
    static std::mutex sCtxMu;
    std::lock_guard<std::mutex> g(sCtxMu);
    fast = [dev nvConvContextPtr];
    if (fast) {
        return (__bridge NVMTLTensorConvContext *)fast;
    }
    NVMTLTensorConvContext *ctx = [[NVMTLTensorConvContext alloc] initWithDevice:dev];
    [dev setNvConvContext:ctx];
    return ctx;
}

static bool ensureLibraryReadyLocked(NVMTLDevice *dev, NVMTLTensorConvContext *ctx) {
    const int st = ctx->readyState.load(std::memory_order_acquire);
    if (st >= 0) {
        return st == 1;
    }
    if (!envFlagDefaultOn("NVMTL_NVCONV")) {
        ctx->readyState.store(0, std::memory_order_release);
        return false;
    }
    NSString *source = [[NSString alloc] initWithBytesNoCopy:const_cast<unsigned char *>(kTensorConvMslBytes)
                                                      length:sizeof(kTensorConvMslBytes)
                                                    encoding:NSUTF8StringEncoding
                                                freeWhenDone:NO];
    if (!source) {
        ctx->readyState.store(0, std::memory_order_release);
        return false;
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    // Omit simdgroup_matrix kernels on GPUs without Tensor Cores (e.g. TU116/TU117) or when MMA is disabled.
    opts.preprocessorMacros = @{@"NVCONV_HAS_MMA" : ctx->mmaSupported ? @1 : @0};
    NSError *err = nil;
    id<MTLDevice> mDev = static_cast<id<MTLDevice>>(dev);
    id<MTLLibrary> lib = [mDev newLibraryWithSource:source options:opts error:&err];
    if (!lib) {
        if (ctx->logPath) {
            NSString *msg = [NSString stringWithFormat:@"[NVMTLTensorConv] MSL compile failed: %@",
                                                       err ? err.localizedDescription : @"unknown"];
            appendLogLine(ctx->logPath, msg.UTF8String);
        }
        ctx->readyState.store(0, std::memory_order_release);
        return false;
    }
    if ([lib isKindOfClass:[NVMTLLibrary class]]) {
        [static_cast<NVMTLLibrary *>(lib) nvDetachDeviceOwner];
    }
    ctx->library = lib;
    ctx->readyState.store(1, std::memory_order_release);
    return true;
}

static id<MTLComputePipelineState> pipelineForSlotLocked(NVMTLDevice *dev, NVMTLTensorConvContext *ctx, int slot) {
    if (slot < 0 || slot >= kPsoCount || !ctx->library) {
        return nil;
    }
    if (ctx->psoAttempted[slot]) {
        return ctx->pipelines[slot];
    }
    ctx->psoAttempted[slot] = true;
    NSError *err = nil;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:kKernelNames[slot]];
    if (fn) {
        id<MTLDevice> mDev = static_cast<id<MTLDevice>>(dev);
        id<MTLComputePipelineState> pso = [mDev newComputePipelineStateWithFunction:fn error:&err];
        if (pso && [pso isKindOfClass:[NVMTLComputePipelineState class]]) {
            [static_cast<NVMTLComputePipelineState *>(pso) nvDetachDeviceOwner];
        }
        ctx->pipelines[slot] = pso;
    }
    if (!ctx->pipelines[slot] && ctx->logPath) {
        NSString *msg = [NSString stringWithFormat:@"[NVMTLTensorConv] PSO %@ failed: %@",
                                                   kKernelNames[slot],
                                                   err ? err.localizedDescription : @"missing function"];
        appendLogLine(ctx->logPath, msg.UTF8String);
    }
    return ctx->pipelines[slot];
}

static void encodeVerifyRun(NVMTLComputeCommandEncoder *enc,
                            id<MTLComputePipelineState> candPso,
                            MTLSize grid, MTLSize tg, uint32_t epiAndShuf,
                            uint32_t nar, id<MTLBuffer> bo, NSUInteger boOff,
                            id<MTLBuffer> scratch, id<MTLBuffer> res, NSUInteger resOff,
                            uint32_t nSpan32, const float tol[2],
                            id<MTLComputePipelineState> copyPso,
                            id<MTLComputePipelineState> cmpPso,
                            id<MTLCounterSampleBuffer> tsb, NSUInteger tsIdx, bool sample) {
    id<MTLComputeCommandEncoder> mEnc = static_cast<id<MTLComputeCommandEncoder>>(enc);
    if (copyPso) {
        NVMTLComputePipelineState *savedPipe = [enc nvConvPipeline];
        [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(copyPso)];
        [enc setNvConvIn:YES];
        [mEnc setBuffer:bo offset:boOff atIndex:5u];
        [mEnc setBuffer:scratch offset:0u atIndex:6u];
        [mEnc setBytes:&nSpan32 length:sizeof(nSpan32) atIndex:8u];
        [mEnc dispatchThreadgroups:MTLSizeMake(ceilDiv32(nSpan32, 256u), 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc setNvConvIn:NO];
        [enc nvConvSetPipeline:savedPipe];
    }
    [mEnc setBuffer:scratch offset:0u atIndex:(nar - 1u)];
    if (sample && tsb) {
        [mEnc sampleCountersInBuffer:tsb atSampleIndex:tsIdx withBarrier:YES];
    }
    dispatchCandidate(enc, candPso, grid, tg, epiAndShuf);
    if (sample && tsb) {
        [mEnc sampleCountersInBuffer:tsb atSampleIndex:(tsIdx + 1u) withBarrier:YES];
    }
    NVMTLComputePipelineState *savedPipe = [enc nvConvPipeline];
    [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(cmpPso)];
    [enc setNvConvIn:YES];
    [mEnc setBuffer:bo offset:boOff atIndex:5u];
    [mEnc setBuffer:scratch offset:0u atIndex:6u];
    [mEnc setBuffer:res offset:resOff atIndex:7u];
    [mEnc setBytes:&nSpan32 length:sizeof(nSpan32) atIndex:8u];
    [mEnc setBytes:tol length:(2u * sizeof(float)) atIndex:9u];
    [mEnc dispatchThreadgroups:MTLSizeMake(ceilDiv32(nSpan32, 256u), 1u, 1u)
         threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc setNvConvIn:NO];
    [enc nvConvSetPipeline:savedPipe];
}

BOOL NVMTLTensorConvTryDispatch(NVMTLComputeCommandEncoder *enc, MTLSize grid, MTLSize tg) {
    if (!enc || [enc nvConvIn] ||
        static_cast<id<MTLComputeCommandEncoder>>(enc).dispatchType != MTLDispatchTypeSerial) {
        return NO;
    }
    NVMTLComputePipelineState *curPipe = [enc nvConvPipeline];
    const uint8_t kind = curPipe ? curPipe.nvConvKind : 0u;
    if (kind == 0u) {
        return NO;
    }

    const uint32_t kpLen = [enc nvConvKpLen];
    const uint32_t cpLen = [enc nvConvCpLen];
    const uint32_t nar = (kpLen == 368u) ? 3u : (kpLen == 448u) ? 4u : (kpLen == 528u) ? 5u : 0u;
    if (!nar || (kind == kKindConv && cpLen != 272u) || (kind == kKindDepthwise && cpLen != 144u)) {
        return NO;
    }
    if (const NVMTLComputeBindingSummary *sum = curPipe.bindingSummary) {
        const uint32_t expectedMask = ((1u << nar) - 1u) | (1u << 23) | (1u << 29);
        if ((sum->activeBufMask & ~expectedMask) != 0u ||
            ((sum->bufAcc[23] | sum->bufAcc[29]) & kNVMTLResAccessWrite) != 0u) {
            return NO;
        }
    }

    NVMTLDevice *dev = [enc nvConvDevice];
    NVMTLCommandBuffer *cb = [enc nvConvCommandBuffer];
    if (!dev || !cb) {
        return NO;
    }
    NVMTLTensorConvContext *ctx = convContextForDevice(dev);
    if (!ctx || ctx->readyState.load(std::memory_order_acquire) == 0) {
        return NO;
    }
    if (kind == kKindDepthwise && !ctx->depthwiseEnabled) {
        return NO;
    }

    const uint32_t *kp = reinterpret_cast<const uint32_t *>([enc nvConvKpBytes]);
    const uint32_t *cp = reinterpret_cast<const uint32_t *>([enc nvConvCpBytes]);
    const uint32_t ob = (nar - 1u) * 20u;

    uint32_t cin = 0u, cout = 0u, kw = 0u, kh = 0u, batch = 0u;
    uint32_t sw = 0u, sh = 0u, dw = 0u, dh = 0u, shuf = 1u, M = 0u;
    uint32_t strx = 0u, stry = 0u;
    __uint128_t nin = 0u, nwt = 0u, nout = 0u, nspan = 0u, nres = 0u;
    uint32_t alignFlags = 0u;
    bool vec4 = false, vec16 = false, vec32 = false, canC4 = false, canC4In = false, canDw = false;

    NSUInteger biOff = 0u, bwOff = 0u, boOff = 0u, bbOff = 0u, brOff = 0u;
    id<MTLBuffer> bi = [enc nvConvBufferAtIndex:0u outOffset:&biOff];
    id<MTLBuffer> bw = [enc nvConvBufferAtIndex:1u outOffset:&bwOff];
    id<MTLBuffer> bo = [enc nvConvBufferAtIndex:(nar - 1u) outOffset:&boOff];
    id<MTLBuffer> bb = (nar >= 4u) ? [enc nvConvBufferAtIndex:2u outOffset:&bbOff] : nil;
    id<MTLBuffer> br = (nar == 5u) ? [enc nvConvBufferAtIndex:3u outOffset:&brOff] : nil;
    if (!bi || !bw || !bo || (nar >= 4u && !bb) || (nar == 5u && !br)) {
        return NO;
    }

    auto coordInInt32 = [](uint32_t outDim, uint32_t stride, int64_t off, uint32_t kDim, uint32_t dil) {
        const uint64_t oSpan = static_cast<uint64_t>(outDim - 1u) * stride;
        const uint64_t kSpan = static_cast<uint64_t>(kDim - 1u) * dil;
        if (oSpan > static_cast<uint64_t>(INT32_MAX) || kSpan > static_cast<uint64_t>(INT32_MAX) ||
            off < INT32_MIN || off > INT32_MAX) {
            return false;
        }
        const int64_t mid = static_cast<int64_t>(oSpan) + off;
        const int64_t hi = mid + static_cast<int64_t>(kSpan);
        return mid >= INT32_MIN && mid <= INT32_MAX && hi >= INT32_MIN && hi <= INT32_MAX;
    };

    if (kind == kKindConv) {
        cin = cp[32]; cout = cp[33]; kw = cp[34]; kh = cp[35];
        const uint32_t groups = cp[36];
        batch = cp[37]; sw = cp[38]; sh = cp[39]; dw = cp[40]; dh = cp[41];
        const int32_t offx = static_cast<int32_t>(cp[44]);
        const int32_t offy = static_cast<int32_t>(cp[45]);
        strx = cp[46]; stry = cp[47];
        const uint32_t dilx = cp[48], dily = cp[49];
        if (groups != 1u || !cin || !cout || !kw || !kh || !batch || !sw || !sh || !dw || !dh ||
            !strx || !stry || !dilx || !dily ||
            !coordInInt32(dw, strx, offx, kw, dilx) || !coordInInt32(dh, stry, offy, kh, dily)) {
            return NO;
        }
        const __uint128_t m128 = static_cast<__uint128_t>(batch) * dh * dw;
        const __uint128_t k128 = static_cast<__uint128_t>(kw) * kh * cin;
        if (m128 == 0u || m128 > UINT32_MAX - 128u || k128 == 0u || k128 > UINT32_MAX - 64u) {
            return NO;
        }
        M = static_cast<uint32_t>(m128);
        if (kp[4] != cin || kp[5] != sw || kp[6] != sh || kp[7] != batch || kp[8] != 1u) {
            return NO;
        }
        if (kp[24] != cout || kp[25] != cin || kp[26] != kw || kp[27] != kh || kp[28] != 1u) {
            return NO;
        }
        const uint32_t oc = kp[ob + 4], ow = kp[ob + 5], oh = kp[ob + 6];
        shuf = (ow > dw && (ow % dw) == 0u) ? (ow / dw) : 1u;
        if (oc == 0u || oh != static_cast<uint64_t>(dh) * shuf || ow != static_cast<uint64_t>(dw) * shuf ||
            static_cast<__uint128_t>(oc) * shuf * shuf != cout || kp[ob + 7] != batch || shuf > 255u ||
            (shuf > 1u && !ctx->shuffleEnabled)) {
            return NO;
        }
        const uint64_t effW = (ow > 1u) ? kp[ob + 9] : oc;
        const uint64_t effH = (oh > 1u) ? kp[ob + 10] : (effW * ow);
        if (kp[ob + 8] != 1u || (ow > 1u && kp[ob + 9] < oc) ||
            (oh > 1u && static_cast<__uint128_t>(kp[ob + 10]) < static_cast<__uint128_t>(effW) * ow) ||
            (batch > 1u && static_cast<__uint128_t>(kp[ob + 11]) < static_cast<__uint128_t>(effH) * oh)) {
            return NO;
        }
        if (nar >= 4u && (kp[44] != cout || kp[48] != 1u)) {
            return NO;
        }
        if (nar == 5u && (kp[64] != cout || kp[65] != dw || kp[66] != dh || kp[67] != batch)) {
            return NO;
        }
        nin = static_cast<__uint128_t>(cin - 1u) * kp[8] + static_cast<__uint128_t>(sw - 1u) * kp[9] +
              static_cast<__uint128_t>(sh - 1u) * kp[10] + static_cast<__uint128_t>(batch - 1u) * kp[11] + 1u;
        nwt = static_cast<__uint128_t>(cout - 1u) * kp[28] + static_cast<__uint128_t>(cin - 1u) * kp[29] +
              static_cast<__uint128_t>(kw - 1u) * kp[30] + static_cast<__uint128_t>(kh - 1u) * kp[31] + 1u;
        nout = m128 * cout;
        nspan = static_cast<__uint128_t>(batch - 1u) * kp[ob + 11] + static_cast<__uint128_t>(oh - 1u) * kp[ob + 10] +
                static_cast<__uint128_t>(ow - 1u) * kp[ob + 9] + oc;
        nres = (nar == 5u)
                   ? (static_cast<__uint128_t>(cout - 1u) * kp[68] + static_cast<__uint128_t>(dw - 1u) * kp[69] +
                      static_cast<__uint128_t>(dh - 1u) * kp[70] + static_cast<__uint128_t>(batch - 1u) * kp[71] + 1u)
                   : 0u;
        const NSUInteger dstMask = bwOff | boOff | (bb ? bbOff : 0u);
        const NSUInteger offMask = biOff | dstMask;
        const bool src4 = ((biOff & 15u) == 0u) && (((kp[9] | kp[10] | kp[11]) & 3u) == 0u) && ((cin & 3u) == 0u);
        const bool outW4 = ((dstMask & 15u) == 0u) && (((kp[29] | kp[30] | kp[31]) & 3u) == 0u) &&
                           (shuf > 1u || ((kp[ob + 9] | kp[ob + 10] | kp[ob + 11]) & 3u) == 0u) && ((cout & 3u) == 0u);
        canC4 = src4 && kw == 1u && kh == 1u && shuf == 1u && cout <= 4u && ((bwOff | boOff | (bb ? bbOff : 0u)) & 3u) == 0u;
        vec4 = ((offMask & 15u) == 0u) && src4 && outW4;
        canC4In = !vec4 && !canC4 && cin <= 4u && outW4 && ((biOff & 3u) == 0u) && kw <= 7u && kh <= 7u;
        if (!vec4 && !canC4 && !canC4In) {
            return NO;
        }
        vec16 = vec4 && ((cin & 15u) == 0u);
        vec32 = vec4 && ((cin & 31u) == 0u);
        alignFlags = (vec4 ? 1u : 0u) | (canC4 ? 2u : 0u) | (canC4In ? 4u : 0u);
    } else {
        sw = cp[0]; sh = cp[1];
        const uint32_t sd = cp[2], cIn = cp[3];
        dw = cp[4]; dh = cp[5];
        const uint32_t dd = cp[6], cOut = cp[7];
        const int32_t offZ = static_cast<int32_t>(cp[10]);
        kw = cp[12]; kh = cp[13];
        const uint32_t kd = cp[14];
        strx = cp[16]; stry = cp[17];
        const uint32_t strz = cp[18];
        const uint32_t dilx = cp[20], dily = cp[21], dilz = cp[22];
        const uint32_t chMul = cp[29];
        if (!sw || !sh || !sd || sd != dd || !cIn || cIn != cOut || !dw || !dh || offZ != 0 ||
            kd != 1u || strz != 1u || dilz != 1u || chMul != 1u || !strx || !stry || !dilx || !dily ||
            kw == 0u || kh == 0u || kw > 7u || kh > 7u || (kw & 1u) == 0u || (kh & 1u) == 0u) {
            return NO;
        }
        cin = cout = cIn;
        batch = sd;
        const int32_t cOffX = static_cast<int32_t>(cp[8]), cOffY = static_cast<int32_t>(cp[9]);
        const int64_t dwOffX = static_cast<int64_t>(cOffX) - static_cast<int64_t>(kw >> 1u) * dilx;
        const int64_t dwOffY = static_cast<int64_t>(cOffY) - static_cast<int64_t>(kh >> 1u) * dily;
        if ((cin & 3u) != 0u || static_cast<uint64_t>(dh) * batch > 65535ull ||
            static_cast<uint64_t>(cin >> 2u) * dw == 0ull ||
            static_cast<uint64_t>(cin >> 2u) * dw > UINT32_MAX - 128u ||
            ceilDiv32(static_cast<uint32_t>((cin >> 2u) * dw), 128u) > 65535u ||
            !coordInInt32(dw, strx, dwOffX, kw, dilx) || !coordInInt32(dh, stry, dwOffY, kh, dily)) {
            return NO;
        }
        if (kp[4] != cin || kp[5] != sw || kp[6] != sh || kp[7] != batch || kp[8] != 1u) {
            return NO;
        }
        if (kp[24] != cin || kp[25] != kw || kp[26] != kh || kp[27] != 1u || kp[28] != 1u) {
            return NO;
        }
        if (kp[ob + 4] != cin || kp[ob + 5] != dw || kp[ob + 6] != dh || kp[ob + 7] != batch || kp[ob + 8] != 1u) {
            return NO;
        }
        const uint64_t effW = (dw > 1u) ? kp[ob + 9] : cin;
        const uint64_t effH = (dh > 1u) ? kp[ob + 10] : (effW * dw);
        if ((dw > 1u && kp[ob + 9] < cin) ||
            (dh > 1u && static_cast<__uint128_t>(kp[ob + 10]) < static_cast<__uint128_t>(effW) * dw) ||
            (batch > 1u && static_cast<__uint128_t>(kp[ob + 11]) < static_cast<__uint128_t>(effH) * dh)) {
            return NO;
        }
        if (nar >= 4u && (kp[44] != cin || kp[48] != 1u)) {
            return NO;
        }
        if (nar == 5u && (kp[64] != cin || kp[65] != dw || kp[66] != dh || kp[67] != batch)) {
            return NO;
        }
        const NSUInteger offMask = biOff | bwOff | boOff | (bb ? bbOff : 0u);
        const uint32_t strMask = kp[9] | kp[10] | kp[11] | kp[29] | kp[30] | kp[ob + 9] | kp[ob + 10] | kp[ob + 11];
        if ((offMask & 15u) != 0u || (strMask & 3u) != 0u) {
            return NO;
        }
        nin = static_cast<__uint128_t>(cin - 1u) * kp[8] + static_cast<__uint128_t>(sw - 1u) * kp[9] +
              static_cast<__uint128_t>(sh - 1u) * kp[10] + static_cast<__uint128_t>(batch - 1u) * kp[11] + 1u;
        nwt = static_cast<__uint128_t>(cin - 1u) * kp[28] + static_cast<__uint128_t>(kw - 1u) * kp[29] +
              static_cast<__uint128_t>(kh - 1u) * kp[30] + 1u;
        nout = static_cast<__uint128_t>(batch) * dh * dw * cin;
        nspan = static_cast<__uint128_t>(batch - 1u) * kp[ob + 11] + static_cast<__uint128_t>(dh - 1u) * kp[ob + 10] +
                static_cast<__uint128_t>(dw - 1u) * kp[ob + 9] + cin;
        nres = (nar == 5u)
                   ? (static_cast<__uint128_t>(cin - 1u) * kp[68] + static_cast<__uint128_t>(dw - 1u) * kp[69] +
                      static_cast<__uint128_t>(dh - 1u) * kp[70] + static_cast<__uint128_t>(batch - 1u) * kp[71] + 1u)
                   : 0u;
        canDw = true;
        alignFlags = 1u;
    }

    if (nspan == 0u || nspan > UINT32_MAX || nin > UINT32_MAX || nwt > UINT32_MAX || nres > UINT32_MAX ||
        cout > UINT32_MAX - 128u || !hasBufferRoom(bi, biOff, nin) || !hasBufferRoom(bw, bwOff, nwt) ||
        !hasBufferRoom(bo, boOff, nspan) || (bb && !hasBufferRoom(bb, bbOff, cout)) ||
        (br && !hasBufferRoom(br, brOff, nres))) {
        return NO;
    }
    if (rangesOverlap(bo, boOff, nspan, bi, biOff, nin) || rangesOverlap(bo, boOff, nspan, bw, bwOff, nwt) ||
        rangesOverlap(bo, boOff, nspan, bb, bbOff, cout) || rangesOverlap(bo, boOff, nspan, br, brOff, nres)) {
        return NO;
    }
    if (br && (brOff & 3u) != 0u) {
        return NO;
    }

    NVConvLayerKey key {};
    key.pipelineId = curPipe.nvConvPipelineId;
    key.tag = static_cast<uint32_t>(kind) | (nar << 4u) | (alignFlags << 8u);
    for (uint32_t a = 0u; a < nar; ++a) {
        memcpy(key.words + a * 8u, kp + a * 20u + 4u, 8u * sizeof(uint32_t));
    }
    if (kind == kKindConv) {
        memcpy(key.words + nar * 8u, cp + 32u, 18u * sizeof(uint32_t));
        key.numWords = nar * 8u + 18u;
    } else {
        memcpy(key.words + nar * 8u, cp, 36u * sizeof(uint32_t));
        key.numWords = nar * 8u + 36u;
    }

    // Fast path lookup under ctx->lock (zero candidate spec computation when already resolved).
    int8_t actionState = kStateRejected;
    NVConvLayerEntry snap {};
    {
        std::lock_guard<std::mutex> g(ctx->lock);
        auto it = ctx->layers.find(key);
        if (it != ctx->layers.end()) {
            const int8_t st = it->second.status;
            if (__builtin_expect(st == kStateSelected, 1)) {
                snap = it->second;
                actionState = kStateSelected;
            } else if (st == kStateRejected || st == kStateSlower || st == kStateProbing) {
                return NO;
            } else {
                snap = it->second;
                actionState = st; // kStateEpKnown, kStateNeedDual, or kStateEpDisambig
                it->second.status = kStateProbing;
            }
        } else {
            if (ctx->layers.size() >= kMaxCachedLayers) {
                return NO;
            }
            if (!ensureLibraryReadyLocked(dev, ctx)) {
                return NO;
            }
            NVConvLayerEntry init {};
            init.status = kStateProbing;
            init.epMask = kAllEpilogueMask;
            init.epProbes = 0u;
            for (int c = 0; c < kNumCandidates; ++c) {
                init.logCandNs[c] = -1.0;
            }
            ctx->layers.emplace(key, init);
            snap = init;
            actionState = -10; // unseen -> Phase 1
        }
    }

    if (__builtin_expect(actionState == kStateSelected, 1)) {
        if (!snap.pso) {
            return NO;
        }
        NVMTLConvSavedSlot saved30 {};
        [enc nvConvSaveSlot:30u into:&saved30];
        dispatchCandidate(enc, snap.pso, snap.grid, snap.tg,
                          static_cast<uint32_t>(snap.epilogue) | (shuf << 8u));
        [enc nvConvRestoreSlot:30u from:&saved30];
        return YES;
    }

    // Build eligible candidate specs (only executed during the 2-phase probe for unseen layers).
    const int narIdx = static_cast<int>(nar - 3u);
    const int fp16Mode = envFp16InMode();
    const bool mmaOn = ctx->mmaSupported;
    NVConvCandidateSpec specs[kNumCandidates] {};
    if (canDw) {
        const uint32_t xcTotal = (cin >> 2u) * dw;
        specs[kCandDw] = {18 + narIdx,
                          MTLSizeMake(ceilDiv32(xcTotal, 128u), static_cast<NSUInteger>(dh) * batch, 1u),
                          MTLSizeMake(128u, 1u, 1u)};
    } else {
        const uint64_t smCount = std::max<uint64_t>(1ull, ctx->smCount);
        if (vec16 && cout >= 96u) {
            const uint64_t tiles128 = static_cast<uint64_t>(ceilDiv32(M, 128u)) * ceilDiv32(cout, 128u);
            const uint64_t minTiles128 = std::max<uint64_t>(4ull, smCount / 2ull);
            if (tiles128 >= minTiles128) {
                specs[kCandBv128] = {0 + narIdx, MTLSizeMake(ceilDiv32(M, 128u), ceilDiv32(cout, 128u), 1u), MTLSizeMake(256u, 1u, 1u)};
            }
        }
        if (vec4) {
            specs[kCandBv64] = {3 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 64u), 1u), MTLSizeMake(128u, 1u, 1u)};
            if (kw == 1u && kh == 1u) {
                specs[kCandK1Fp32] = {6 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(128u, 1u, 1u)};
            }
            if (mmaOn) {
                specs[kCandS64v32] = {9 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(256u, 1u, 1u)};
                if (fp16Mode >= 1) {
                    specs[kCandF32v] = {(vec32 ? 24 : 21) + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(256u, 1u, 1u)};
                    if (vec32 && cout <= 64u && static_cast<uint64_t>(M) >= smCount * 64ull) {
                        specs[kCandF64x32f] = {27 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(128u, 1u, 1u)};
                    }
                    if (vec32 && cout <= 128u && static_cast<uint64_t>(M) >= smCount * 64ull) {
                        specs[kCandF64x32fs] = {54 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(256u, 1u, 1u)};
                    }
                    if (cout >= 32u) {
                        specs[kCandF64v] = {(vec32 ? 33 : 30) + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 64u), 1u), MTLSizeMake(256u, 1u, 1u)};
                        if (vec32 && M >= 32u) {
                            specs[kCandF32x64fp] = {57 + narIdx, MTLSizeMake(ceilDiv32(M, 32u), ceilDiv32(cout, 64u), 1u), MTLSizeMake(256u, 1u, 1u)};
                        }
                    }
                }
                if (fp16Mode >= 3 && envF16AccEnabled() && vec32) {
                    if (cout >= 16u) {
                        specs[kCandF64x32h] = {45 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(256u, 1u, 1u)};
                        if (M >= 64u) {
                            specs[kCandF64x32h512] = {51 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(512u, 1u, 1u)};
                        }
                    }
                    if (cout >= 32u) {
                        specs[kCandF64x64h] = {39 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 64u), 1u), MTLSizeMake(256u, 1u, 1u)};
                        if (M >= 64u) {
                            specs[kCandF64x64h512] = {48 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 64u), 1u), MTLSizeMake(512u, 1u, 1u)};
                        }
                    }
                    if (cout >= 128u) {
                        const uint64_t tiles64x128 = static_cast<uint64_t>(ceilDiv32(M, 64u)) * ceilDiv32(cout, 128u);
                        if (tiles64x128 >= std::max<uint64_t>(4ull, smCount)) {
                            specs[kCandF64x128h] = {36 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 128u), 1u), MTLSizeMake(256u, 1u, 1u)};
                        }
                        const uint64_t tiles128x128 = static_cast<uint64_t>(ceilDiv32(M, 128u)) * ceilDiv32(cout, 128u);
                        if (M >= 128u && tiles128x128 >= std::max<uint64_t>(4ull, smCount)) {
                            specs[kCandF128x128h] = {42 + narIdx, MTLSizeMake(ceilDiv32(M, 128u), ceilDiv32(cout, 128u), 1u), MTLSizeMake(512u, 1u, 1u)};
                        }
                    }
                }
            }
        }
        if (canC4) {
            specs[kCandC4k1] = {12 + narIdx, MTLSizeMake(ceilDiv32(M, 32u), 1u, 1u), MTLSizeMake(256u, 1u, 1u)};
        }
        if (canC4In) {
            specs[kCandC4in] = {15 + narIdx, MTLSizeMake(ceilDiv32(M, 64u), ceilDiv32(cout, 32u), 1u), MTLSizeMake(128u, 1u, 1u)};
        }
    }

    const int oracle = canDw ? kCandDw : (vec4 ? kCandBv64 : (canC4 ? kCandC4k1 : kCandC4in));
    auto abortProbe = [&](int8_t nextState) {
        std::lock_guard<std::mutex> g(ctx->lock);
        auto it = ctx->layers.find(key);
        if (it != ctx->layers.end() && it->second.status == kStateProbing) {
            if (nextState == -10) {
                ctx->layers.erase(it);
            } else {
                it->second.status = nextState;
            }
        }
    };

    const uint32_t nSpan32 = static_cast<uint32_t>(nspan);
    const bool needCopy = (nspan != nout);
    id<MTLComputeCommandEncoder> mEnc = static_cast<id<MTLComputeCommandEncoder>>(enc);
    id<MTLDevice> mDev = static_cast<id<MTLDevice>>(dev);
    id<MTLCommandBuffer> mCb = static_cast<id<MTLCommandBuffer>>(cb);
    NSString *logPath = ctx->logPath;
    NSString *shapeStr = logPath
                             ? [NSString stringWithFormat:@"%s%ux%ux%u->%u k%ux%u s%u,%u nar=%u%s",
                                                          canDw ? "DW " : "", sw, sh, cin, cout, kw, kh,
                                                          strx, stry, nar, shuf > 1u ? " shuf" : ""]
                             : nil;
    const NVConvLayerKey keyCopy = key;

    // -------------------------------------------------------------------------
    // Phase 1 (unseen) & Phase 1b (kStateEpDisambig): Run MPS + strict-FP32 oracle
    // across candidate epilogues. Never lock an epilogue while >= 2 epilogues tie
    // (e.g. ReLU vs ReLU6 when probe activations stay <= 6.0): on retry, if a bias
    // buffer exists (nar >= 4), probe a +/-1000 shifted bias copy into scratch to
    // disambiguate mathematically in one shot without mutating caller buffers.
    // -------------------------------------------------------------------------
    const NSUInteger maxSmem = ctx->maxThreadgroupMem;
    auto isSelfResOnlyTie = [](uint8_t mask) {
        return mask == ((1u << 0) | (1u << 6)) || mask == ((1u << 1) | (1u << 5));
    };

    if (actionState == -10 || actionState == kStateEpDisambig) {
        const bool isDisambig = (actionState == kStateEpDisambig);
        uint8_t validEpMask = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);
        if (nar >= 4u) {
            validEpMask |= (1u << 4); // PReLU requires buffer(2) slope (nil bias collapses ep=4 to ep=1)
        }
        if (shuf == 1u && cin == cout && sw == dw && sh == dh && (cin & 3u) == 0u) {
            validEpMask |= (1u << 5) | (1u << 6); // self-residual +src requires matching aligned shape
        }
        const uint8_t curMask = isDisambig ? snap.epMask : validEpMask;
        // Shifting bias cannot distinguish ep=0 vs 6 or ep=1 vs 5 when src == 0; wait for a non-zero frame instead.
        const bool useShiftBias = isDisambig && (nar >= 4u) && (bb != nil) && !isSelfResOnlyTie(curMask) &&
                                  (kp[45] <= 1u && kp[46] <= 1u && kp[47] <= 1u);
        id<MTLComputePipelineState> oraclePso = nil, cmpPso = nil, copyPso = nil, shiftPso = nil;
        {
            std::lock_guard<std::mutex> g(ctx->lock);
            oraclePso = pipelineForSlotLocked(dev, ctx, specs[oracle].psoSlot);
            cmpPso = pipelineForSlotLocked(dev, ctx, kPsoCmpTol);
            if (needCopy) {
                copyPso = pipelineForSlotLocked(dev, ctx, kPsoCopySpan);
            }
            if (useShiftBias) {
                shiftPso = pipelineForSlotLocked(dev, ctx, kPsoShiftBias);
            }
        }
        if (!psoFitsLaunch(oraclePso, specs[oracle].tg, maxSmem) ||
            !psoFitsLaunch(cmpPso, MTLSizeMake(256u, 1u, 1u), maxSmem) ||
            (needCopy && !psoFitsLaunch(copyPso, MTLSizeMake(256u, 1u, 1u), maxSmem))) {
            abortProbe(kStateRejected);
            return NO;
        }
        const bool doShift = useShiftBias && psoFitsLaunch(shiftPso, MTLSizeMake(128u, 1u, 1u), maxSmem);
        const size_t resBytes = static_cast<size_t>(kNumEpilogues) * sizeof(uint32_t);
        const uint64_t scratchBytes = (static_cast<uint64_t>(nSpan32) * 4ull + 4095ull) & ~4095ull;
        id<MTLBuffer> res = [mDev newBufferWithLength:resBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> scratch = [mDev newBufferWithLength:static_cast<NSUInteger>(scratchBytes)
                                                  options:MTLResourceStorageModePrivate];
        id<MTLBuffer> refScratch = doShift ? [mDev newBufferWithLength:static_cast<NSUInteger>(scratchBytes)
                                                               options:MTLResourceStorageModePrivate]
                                           : nil;
        const uint64_t biasBytes = (static_cast<uint64_t>(cout) * 4ull + 4095ull) & ~4095ull;
        id<MTLBuffer> tmpBias = doShift ? [mDev newBufferWithLength:static_cast<NSUInteger>(biasBytes)
                                                            options:MTLResourceStorageModePrivate]
                                        : nil;
        if (!res || !res.contents || !scratch || (doShift && (!refScratch || !tmpBias))) {
            abortProbe(actionState);
            return NO;
        }
        memset(res.contents, 0, resBytes);
        const NSUInteger totalSamples = static_cast<NSUInteger>(2 + 2 * kNumEpilogues);
        id<MTLCounterSampleBuffer> tsb = makeTimestampBuffer(mDev, ctx->tsSet, totalSamples);

        const uint32_t savedIndices[8] = {nar - 1u, 2u, 5u, 6u, 7u, 8u, 9u, 30u};
        const int numSaved = (nar >= 4u) ? 8 : 7;
        NVMTLConvSavedSlot savedSlots[8] {};
        for (int i = 0; i < numSaved; ++i) {
            const uint32_t idx = (nar >= 4u) ? savedIndices[i] : savedIndices[i == 0 ? 0 : i + 1];
            [enc nvConvSaveSlot:idx into:&savedSlots[i]];
        }

        // Always execute the real MPS dispatch into bo with unmodified caller inputs.
        if (tsb) [mEnc sampleCountersInBuffer:tsb atSampleIndex:0u withBarrier:YES];
        [enc setNvConvIn:YES];
        [mEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc setNvConvIn:NO];
        if (tsb) [mEnc sampleCountersInBuffer:tsb atSampleIndex:1u withBarrier:YES];

        id<MTLBuffer> refBuf = bo;
        NSUInteger refOff = boOff;
        if (doShift) {
            const float delta = ((curMask & ((1u << 1) | (1u << 2))) == ((1u << 1) | (1u << 2))) ? 1000.0f : -1000.0f;
            NVMTLComputePipelineState *savedPipe = [enc nvConvPipeline];
            [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(shiftPso)];
            [enc setNvConvIn:YES];
            [mEnc setBuffer:bb offset:bbOff atIndex:5u];
            [mEnc setBuffer:tmpBias offset:0u atIndex:6u];
            [mEnc setBytes:&cout length:sizeof(cout) atIndex:8u];
            [mEnc setBytes:&delta length:sizeof(delta) atIndex:9u];
            [mEnc dispatchThreadgroups:MTLSizeMake(ceilDiv32(cout, 128u), 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (copyPso) {
                [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(copyPso)];
                [mEnc setBuffer:bo offset:boOff atIndex:5u];
                [mEnc setBuffer:refScratch offset:0u atIndex:6u];
                [mEnc setBytes:&nSpan32 length:sizeof(nSpan32) atIndex:8u];
                [mEnc dispatchThreadgroups:MTLSizeMake(ceilDiv32(nSpan32, 256u), 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            [enc setNvConvIn:NO];
            [enc nvConvSetPipeline:savedPipe];
            [enc nvConvRestoreSlot:5u from:&savedSlots[2]];
            [enc nvConvRestoreSlot:6u from:&savedSlots[3]];
            [enc nvConvRestoreSlot:8u from:&savedSlots[5]];
            [enc nvConvRestoreSlot:9u from:&savedSlots[6]];

            [mEnc setBuffer:tmpBias offset:0u atIndex:2u];
            [mEnc setBuffer:refScratch offset:0u atIndex:(nar - 1u)];
            [enc setNvConvIn:YES];
            [mEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc setNvConvIn:NO];
            refBuf = refScratch;
            refOff = 0u;
        }

        for (int ep = 0; ep < kNumEpilogues; ++ep) {
            if (!((curMask >> ep) & 1u)) continue;
            encodeVerifyRun(enc, oraclePso, specs[oracle].grid, specs[oracle].tg,
                            static_cast<uint32_t>(ep) | (shuf << 8u), nar, refBuf, refOff, scratch,
                            res, static_cast<NSUInteger>(ep) * sizeof(uint32_t), nSpan32,
                            kTolerances[0], copyPso, cmpPso, tsb, static_cast<NSUInteger>(2 + 2 * ep), !doShift);
        }
        for (int i = 0; i < numSaved; ++i) {
            const uint32_t idx = (nar >= 4u) ? savedIndices[i] : savedIndices[i == 0 ? 0 : i + 1];
            [enc nvConvRestoreSlot:idx from:&savedSlots[i]];
        }

        const uint8_t prevProbes = snap.epProbes;
        const double prevRefHint = snap.refNsHint;
        [mCb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) {
            (void)refScratch;
            (void)tmpBias;
            if (doneCb.status != MTLCommandBufferStatusCompleted) {
                std::lock_guard<std::mutex> g(ctx->lock);
                auto it = ctx->layers.find(keyCopy);
                if (it != ctx->layers.end() && it->second.status == kStateProbing) {
                    if (isDisambig) {
                        it->second.status = kStateEpDisambig;
                    } else {
                        ctx->layers.erase(it);
                    }
                }
                return;
            }
            const uint32_t *counts = static_cast<const uint32_t *>(res.contents);
            uint8_t passedMask = 0u;
            for (int ep = 0; ep < kNumEpilogues; ++ep) {
                if (((curMask >> ep) & 1u) && counts[ep] == 0u) {
                    passedMask |= static_cast<uint8_t>(1u << ep);
                }
            }
            double refNs = prevRefHint;
            NSData *ts = tsb ? [tsb resolveCounterRange:NSMakeRange(0u, totalSamples)] : nil;
            if (ts && ts.length == totalSamples * sizeof(uint64_t)) {
                refNs = minDeltaNs(refNs, static_cast<const uint64_t *>(ts.bytes), 0u, 1u);
            }
            const int nMatch = __builtin_popcount(static_cast<unsigned>(passedMask));
            std::lock_guard<std::mutex> g(ctx->lock);
            auto it = ctx->layers.find(keyCopy);
            if (it == ctx->layers.end()) {
                return;
            }
            it->second.refNsHint = refNs;
            if (nMatch == 1) {
                it->second.epilogue = static_cast<uint8_t>(__builtin_ctz(static_cast<unsigned>(passedMask)));
                it->second.epMask = passedMask;
                it->second.bestStrictCand = static_cast<int8_t>(oracle);
                it->second.bestStrictNs = -1.0;
                it->second.status = kStateEpKnown;
                if (isDisambig && logPath && shapeStr) {
                    char buf[256];
                    snprintf(buf, sizeof(buf), "DISAMBIG %s 0x%02x -> ep=%u (%s)",
                             shapeStr.UTF8String, curMask, it->second.epilogue, doShift ? "shift-bias" : "frame");
                    appendLogLine(logPath, buf);
                }
            } else if (nMatch == 0 || (doShift && cout >= 2u && !isSelfResOnlyTie(passedMask)) ||
                       prevProbes + 1u >= kMaxEpProbes) {
                it->second.status = kStateRejected;
                if (logPath && shapeStr) {
                    double empty[kNumCandidates];
                    for (int c = 0; c < kNumCandidates; ++c) empty[c] = -1.0;
                    logSelection(logPath, shapeStr, nMatch == 0 ? "MPS(refused)" : "MPS(ambig-ep)",
                                 -1, refNs, -1.0, empty);
                }
            } else {
                it->second.epMask = passedMask;
                it->second.epProbes = static_cast<uint8_t>(prevProbes + 1u);
                it->second.status = kStateEpDisambig;
            }
        }];
        return YES;
    }

    // -------------------------------------------------------------------------
    // Phase 2 (kStateEpKnown) & Phase 2b (kStateNeedDual): verify at strictEp
    // and collect min-of-kTimingSamples hardware timestamp samples to reject preemption spikes.
    // -------------------------------------------------------------------------
    const bool isDualPass = (actionState == kStateNeedDual);
    const int strictEp = static_cast<int>(snap.epilogue);
    const uint32_t epiAndShuf = static_cast<uint32_t>(strictEp) | (shuf << 8u);
    const bool hasTiming = (ctx->tsSet != nil);
    uint32_t reqMask = 0u;
    if (!hasTiming) {
        if (specs[oracle].psoSlot >= 0) {
            reqMask = (1u << oracle);
        }
    } else if (isDualPass) {
        if (specs[kCandS64v32].psoSlot >= 0) {
            reqMask = (1u << kCandS64v32);
        }
    } else {
        for (int c = 0; c < kNumCandidates; ++c) {
            if (specs[c].psoSlot < 0) continue;
            // Defer dual-FP16 compilation/probing unless strict FP32 mode or all FP16-in candidates fail tolerance.
            if (c == kCandS64v32 && fp16Mode > 0 && mmaOn && vec4) continue;
            reqMask |= (1u << c);
        }
    }

    id<MTLComputePipelineState> candPsos[kNumCandidates] {};
    id<MTLComputePipelineState> cmpPso = nil, copyPso = nil;
    id<MTLComputePipelineState> oraclePso = nil;
    int testOrder[kNumCandidates];
    int testCount = 0;
    {
        std::lock_guard<std::mutex> g(ctx->lock);
        cmpPso = pipelineForSlotLocked(dev, ctx, kPsoCmpTol);
        if (needCopy) {
            copyPso = pipelineForSlotLocked(dev, ctx, kPsoCopySpan);
        }
        oraclePso = pipelineForSlotLocked(dev, ctx, specs[oracle].psoSlot);
        for (int c = 0; c < kNumCandidates; ++c) {
            if (!((reqMask >> c) & 1u)) continue;
            candPsos[c] = pipelineForSlotLocked(dev, ctx, specs[c].psoSlot);
            if (!psoFitsLaunch(candPsos[c], specs[c].tg, maxSmem) && (c == kCandF32v || c == kCandF64v) && vec32) {
                // Fall back from ping-pong to single-buffered variant if smem/register limits are tighter on this GPU.
                const int fbSlot = ((c == kCandF32v) ? 21 : 30) + narIdx;
                candPsos[c] = pipelineForSlotLocked(dev, ctx, fbSlot);
            }
            if (psoFitsLaunch(candPsos[c], specs[c].tg, maxSmem)) {
                testOrder[testCount++] = c;
            } else {
                candPsos[c] = nil;
            }
        }
    }

    const bool helpersOk = psoFitsLaunch(cmpPso, MTLSizeMake(256u, 1u, 1u), maxSmem) &&
                           (!needCopy || psoFitsLaunch(copyPso, MTLSizeMake(256u, 1u, 1u), maxSmem));
    if (testCount == 0 || !helpersOk) {
        if (isDualPass && helpersOk && snap.bestStrictCand >= 0 && snap.pso &&
            snap.bestStrictNs > 0.0 && (snap.refNsHint <= 0.0 || snap.bestStrictNs <= 0.97 * snap.refNsHint)) {
            std::lock_guard<std::mutex> g(ctx->lock);
            auto it = ctx->layers.find(key);
            if (it != ctx->layers.end() && it->second.status == kStateProbing) {
                it->second.cand = static_cast<uint8_t>(snap.bestStrictCand);
                it->second.status = kStateSelected;
            }
            return NO;
        }
        abortProbe(isDualPass ? kStateSlower : kStateRejected);
        return NO;
    }

    const int mpsSamples = (!hasTiming || isDualPass) ? 1 : ((snap.refNsHint > 2000000.0) ? 2 : kTimingSamples);
    const int candSamples = hasTiming ? kTimingSamples : 0;
    const NSUInteger totalSamples = hasTiming ? static_cast<NSUInteger>(2 * (mpsSamples + testCount * candSamples)) : 0u;
    const size_t resBytes = static_cast<size_t>(testCount) * sizeof(uint32_t);
    id<MTLBuffer> res = [mDev newBufferWithLength:resBytes options:MTLResourceStorageModeShared];
    const uint64_t scratchBytes = (static_cast<uint64_t>(nSpan32) * 4ull + 4095ull) & ~4095ull;
    id<MTLBuffer> scratch = [mDev newBufferWithLength:static_cast<NSUInteger>(scratchBytes)
                                              options:MTLResourceStorageModePrivate];
    if (!res || !res.contents || !scratch) {
        abortProbe(actionState);
        return NO;
    }
    memset(res.contents, 0, resBytes);
    id<MTLCounterSampleBuffer> tsb = makeTimestampBuffer(mDev, ctx->tsSet, totalSamples);

    const uint32_t savedIndices[7] = {nar - 1u, 5u, 6u, 7u, 8u, 9u, 30u};
    NVMTLConvSavedSlot savedSlots[7] {};
    for (int i = 0; i < 7; ++i) [enc nvConvSaveSlot:savedIndices[i] into:&savedSlots[i]];

    // Real MPS dispatch writes to bo; extra timing repeats target scratch (bo already holds the true output).
    NSUInteger tsCursor = 0u;
    for (int r = 0; r < mpsSamples; ++r) {
        if (r == 1) {
            [mEnc setBuffer:scratch offset:0u atIndex:(nar - 1u)];
        }
        if (tsb) [mEnc sampleCountersInBuffer:tsb atSampleIndex:tsCursor withBarrier:YES];
        [enc setNvConvIn:YES];
        [mEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc setNvConvIn:NO];
        if (tsb) [mEnc sampleCountersInBuffer:tsb atSampleIndex:(tsCursor + 1u) withBarrier:YES];
        tsCursor += 2u;
    }

    for (int i = 0; i < testCount; ++i) {
        const int c = testOrder[i];
        if (c != oracle) {
            const float *tol = (c >= kNumStrictCandidates) ? kTolerances[fp16Mode] : kTolerances[0];
            encodeVerifyRun(enc, candPsos[c], specs[c].grid, specs[c].tg, epiAndShuf,
                            nar, bo, boOff, scratch, res, static_cast<NSUInteger>(i) * sizeof(uint32_t),
                            nSpan32, tol, copyPso, cmpPso, nil, 0u, false);
        }
        if (candSamples > 0) {
            [mEnc setBuffer:scratch offset:0u atIndex:(nar - 1u)];
            for (int r = 0; r < candSamples; ++r) {
                if (tsb) [mEnc sampleCountersInBuffer:tsb atSampleIndex:tsCursor withBarrier:YES];
                dispatchCandidate(enc, candPsos[c], specs[c].grid, specs[c].tg, epiAndShuf);
                if (tsb) [mEnc sampleCountersInBuffer:tsb atSampleIndex:(tsCursor + 1u) withBarrier:YES];
                tsCursor += 2u;
            }
        }
    }
    for (int i = 0; i < 7; ++i) [enc nvConvRestoreSlot:savedIndices[i] from:&savedSlots[i]];

    const bool canDeferDual = (hasTiming && !isDualPass && fp16Mode > 0 && mmaOn && vec4 && specs[kCandS64v32].psoSlot >= 0);
    struct CandCopy {
        int c;
        MTLSize grid;
        MTLSize tg;
    };
    struct PlanCopy {
        CandCopy items[kNumCandidates];
        int count;
    } plan {};
    plan.count = testCount;
    for (int i = 0; i < testCount; ++i) {
        const int c = testOrder[i];
        plan.items[i] = {c, specs[c].grid, specs[c].tg};
    }
    const MTLSize oracleGrid = specs[oracle].grid;
    const MTLSize oracleTg = specs[oracle].tg;
    const NVConvLayerEntry snapCopy = snap;
    id<MTLComputePipelineState> retainedPsos[kNumCandidates];
    for (int c = 0; c < kNumCandidates; ++c) retainedPsos[c] = candPsos[c];
    NSArray *psoKeepAlive = nil;
    {
        NSMutableArray *arr = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(testCount)];
        for (int i = 0; i < testCount; ++i) [arr addObject:retainedPsos[plan.items[i].c]];
        psoKeepAlive = arr;
    }

    [mCb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) {
        (void)psoKeepAlive;
        if (doneCb.status != MTLCommandBufferStatusCompleted) {
            std::lock_guard<std::mutex> g(ctx->lock);
            auto it = ctx->layers.find(keyCopy);
            if (it != ctx->layers.end() && it->second.status == kStateProbing) {
                it->second.status = actionState;
            }
            return;
        }

        const uint32_t *counts = static_cast<const uint32_t *>(res.contents);
        double refMin = snapCopy.refNsHint;
        double candNs[kNumCandidates];
        for (int c = 0; c < kNumCandidates; ++c) candNs[c] = snapCopy.logCandNs[c];

        NSData *ts = tsb ? [tsb resolveCounterRange:NSMakeRange(0u, totalSamples)] : nil;
        const uint64_t *t = (ts && ts.length == totalSamples * sizeof(uint64_t))
                                ? static_cast<const uint64_t *>(ts.bytes)
                                : nullptr;
        if (t) {
            refMin = minDeltaNs(refMin, t, 0u, static_cast<size_t>(mpsSamples));
        }

        bool anyTf32Passed = false;
        int bestStrict = snapCopy.bestStrictCand;
        double bestStrictNs = snapCopy.bestStrictNs;
        int bestAll = -1;
        double bestAllNs = -1.0;

        if (isDualPass && bestStrict >= 0 && bestStrictNs > 0.0 &&
            (refMin <= 0.0 || bestStrictNs <= 0.97 * refMin)) {
            bestAll = bestStrict;
            bestAllNs = bestStrictNs;
        }

        for (int i = 0; i < plan.count; ++i) {
            const int c = plan.items[i].c;
            const bool passed = (c == oracle) || (counts[i] == 0u);
            if (!passed) {
                candNs[c] = -1.0;
                continue;
            }
            if (c >= kNumStrictCandidates) {
                anyTf32Passed = true;
            }
            double ns = -1.0;
            if (t) {
                const size_t base = static_cast<size_t>(2 * (mpsSamples + i * kTimingSamples));
                ns = minDeltaNs(-1.0, t, base, static_cast<size_t>(kTimingSamples));
            }
            candNs[c] = ns;
            if (c < kNumStrictCandidates && ns > 0.0 && (bestStrictNs < 0.0 || ns < bestStrictNs)) {
                bestStrict = c;
                bestStrictNs = ns;
            }
            if (refMin > 0.0 && ns > 0.0 && ns <= 0.97 * refMin && (bestAll < 0 || ns < bestAllNs)) {
                bestAll = c;
                bestAllNs = ns;
            }
        }

        std::lock_guard<std::mutex> g(ctx->lock);
        auto it = ctx->layers.find(keyCopy);
        if (it == ctx->layers.end()) {
            return;
        }
        memcpy(it->second.logCandNs, candNs, sizeof(candNs));
        it->second.refNsHint = refMin;
        it->second.bestStrictCand = static_cast<int8_t>(bestStrict);
        it->second.bestStrictNs = bestStrictNs;

        if (canDeferDual && !anyTf32Passed) {
            // Remember best strict-FP32 candidate's geometry so Phase 2b can select it without re-probing.
            if (bestStrict >= 0) {
                for (int i = 0; i < plan.count; ++i) {
                    if (plan.items[i].c == bestStrict) {
                        it->second.grid = plan.items[i].grid;
                        it->second.tg = plan.items[i].tg;
                        it->second.pso = static_cast<id<MTLComputePipelineState>>(
                            [psoKeepAlive objectAtIndex:static_cast<NSUInteger>(i)]);
                        break;
                    }
                }
            }
            it->second.status = kStateNeedDual;
            return;
        }

        if (refMin <= 0.0 && bestAll < 0) {
            if (!psoFitsLaunch(oraclePso, oracleTg, maxSmem)) {
                it->second.status = kStateRejected;
                return;
            }
            it->second.status = kStateSelected;
            it->second.cand = static_cast<uint8_t>(oracle);
            it->second.pso = oraclePso;
            it->second.grid = oracleGrid;
            it->second.tg = oracleTg;
            logSelection(logPath, shapeStr, kCandidateNames[oracle], strictEp, refMin, candNs[oracle], candNs);
            return;
        }

        if (bestAll >= 0) {
            it->second.status = kStateSelected;
            it->second.cand = static_cast<uint8_t>(bestAll);
            for (int i = 0; i < plan.count; ++i) {
                if (plan.items[i].c == bestAll) {
                    it->second.grid = plan.items[i].grid;
                    it->second.tg = plan.items[i].tg;
                    it->second.pso = static_cast<id<MTLComputePipelineState>>(
                        [psoKeepAlive objectAtIndex:static_cast<NSUInteger>(i)]);
                    break;
                }
            }
            logSelection(logPath, shapeStr, kCandidateNames[bestAll], strictEp, refMin, bestAllNs, candNs);
        } else {
            it->second.status = kStateSlower;
            logSelection(logPath, shapeStr, "MPS(slower)", strictEp, refMin, -1.0, candNs);
        }
    }];

    return YES;
}
