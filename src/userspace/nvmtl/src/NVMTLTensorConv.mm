//
// NVMTLTensorConv.mm
// NVMTLDriver
//
// Self-verifying, hardware-timed Tensor Core (HMMA.16816) & tiled FP32 acceleration
// for Apple MPS ndArrayConvolution2D compute dispatches.
//

#import "nvmtl_internal.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <objc/message.h>
#include <objc/runtime.h>

#include "nvconv_lib.h"
#include "nvconv_tc64_lib.h"

namespace {

static constexpr int kNvcNumCandidates = 10;
static constexpr int kNvcNumVariants = 7;
static constexpr int kNvcCmpIdx = 6;
static constexpr int kNvcCopyIdx = 7;
static constexpr int kNvcReduceIdx = 16;
static constexpr int kNvcCmpTf32Idx = 47;
static constexpr int kNvcNumPipelines = 48;

static int envFlagDefaultOn(const char *name) {
    const char *e = getenv(name);
    return !(e && e[0] == '0');
}

static int nvconvTf32Mode() {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("NVMTL_NVCONV_TF32");
        if (e && *e) {
            const int v = atoi(e);
            mode = (v >= 1 && v <= 3) ? v : 0;
        } else {
            mode = 3;
        }
    }
    return mode;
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

} // namespace

@interface NVMTLTensorConvContext : NSObject {
  @public
    std::mutex lock;
    int readyState; // -1 uninit, 0 disabled, 1 ready
    BOOL mmaEnabled;
    BOOL shuffleEnabled;
    BOOL timedEnabled;
    NSMutableArray *pipelines; // kNvcNumPipelines entries (id<MTLComputePipelineState> or NSNull)
    NSMutableDictionary<NSData *, NSNumber *> *layerState;
    NSMutableDictionary<NSData *, id<MTLBuffer>> *splitKPartBufs;
}
@end

@implementation NVMTLTensorConvContext
- (instancetype)init {
    self = [super init];
    if (self) {
        readyState = -1;
        mmaEnabled = envFlagDefaultOn("NVMTL_NVCONV_MMA") != 0;
        shuffleEnabled = envFlagDefaultOn("NVMTL_NVCONV_SHUFFLE") != 0;
        timedEnabled = envFlagDefaultOn("NVMTL_NVCONV_TIMED") != 0;
        pipelines = [[NSMutableArray alloc] initWithCapacity:kNvcNumPipelines];
        for (int i = 0; i < kNvcNumPipelines; ++i) {
            [pipelines addObject:[NSNull null]];
        }
        layerState = [NSMutableDictionary dictionary];
        splitKPartBufs = [NSMutableDictionary dictionary];
    }
    return self;
}
@end

static NVMTLTensorConvContext *contextForDevice(NVMTLDevice *dev) {
    if (!dev) {
        return nil;
    }
    static char kCtxAssocKey = 0;
    static std::mutex sInitMu;
    std::lock_guard<std::mutex> g(sInitMu);
    NVMTLTensorConvContext *ctx = objc_getAssociatedObject(dev, &kCtxAssocKey);
    if (!ctx) {
        ctx = [[NVMTLTensorConvContext alloc] init];
        objc_setAssociatedObject(dev, &kCtxAssocKey, ctx, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    return ctx;
}

static inline id<MTLComputePipelineState> ctxPipelineAt(NVMTLTensorConvContext *ctx, int idx) {
    if (!ctx || idx < 0 || idx >= kNvcNumPipelines) {
        return nil;
    }
    id obj = ctx->pipelines[static_cast<NSUInteger>(idx)];
    return (obj && obj != [NSNull null]) ? static_cast<id<MTLComputePipelineState>>(obj) : nil;
}

static BOOL deviceSupportsMma(NVMTLDevice *dev) {
    if (!dev) {
        return NO;
    }
    SEL sel = @selector(supportsSIMDGroupMatrix);
    if ([dev respondsToSelector:sel]) {
        return reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(dev, sel);
    }
    return NO;
}

static BOOL ensureContextReady(NVMTLDevice *dev, NVMTLTensorConvContext *ctx) {
    if (!dev || !ctx) {
        return NO;
    }
    if (ctx->readyState >= 0) {
        return ctx->readyState == 1;
    }
    std::lock_guard<std::mutex> g(ctx->lock);
    if (ctx->readyState >= 0) {
        return ctx->readyState == 1;
    }
    if (!envFlagDefaultOn("NVMTL_NVCONV")) {
        ctx->readyState = 0;
        return NO;
    }

    id<MTLDevice> mDev = static_cast<id<MTLDevice>>(dev);
    int ok = 1;
    NSError *err = nil;
    dispatch_data_t dd =
        dispatch_data_create(nvconv_metallib, nvconv_metallib_len, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = dd ? [mDev newLibraryWithData:dd error:&err] : nil;
    if (!lib) {
        ctx->readyState = 0;
        return NO;
    }

    NSString *baseNames[8] = {
        @"nvconv3_b", @"nvconv3_s", @"nvconv4_b", @"nvconv4_s",
        @"nvconv5_b", @"nvconv5_s", @"nvconv_cmp", @"nvconv_copy"
    };
    for (int i = 0; i < 8 && ok; ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:baseNames[i]];
        id<MTLComputePipelineState> pso = fn ? [mDev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (pso) {
            ctx->pipelines[static_cast<NSUInteger>(i)] = pso;
        } else {
            ok = 0;
        }
    }

    if (ok) {
        const BOOL allowMma = ctx->mmaEnabled && deviceSupportsMma(dev);
        NSString *extraNames[9] = {
            @"nvconvm3_s", @"nvconvm4_s", @"nvconvm5_s",
            @"nvconv3_t", @"nvconv4_t", @"nvconv5_t",
            @"nvconv4_k", @"nvconv5_k", @"nvconv_reduce"
        };
        for (int i = 0; i < 9; ++i) {
            if (i < 3 && !allowMma) {
                continue;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:extraNames[i]];
            id<MTLComputePipelineState> pso = fn ? [mDev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (pso) {
                ctx->pipelines[static_cast<NSUInteger>(8 + i)] = pso;
            }
        }

        dispatch_data_t td = dispatch_data_create(
            nvconv_tc64_metallib, nvconv_tc64_metallib_len, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> tlib = td ? [mDev newLibraryWithData:td error:&err] : nil;
        if (tlib) {
            NSString *tcNames[31] = {
                @"nvconv3_bv", @"nvconv4_bv", @"nvconv5_bv",
                @"nvconv3_bv128", @"nvconv4_bv128", @"nvconv5_bv128",
                @"nvconv3_bv64", @"nvconv4_bv64", @"nvconv5_bv64",
                @"nvconvm3_s64v", @"nvconvm4_s64v", @"nvconvm5_s64v",
                @"nvconvm3_s64v32", @"nvconvm4_s64v32", @"nvconvm5_s64v32",
                @"nvconvm3_f32v", @"nvconvm4_f32v", @"nvconvm5_f32v",
                @"nvconvm3_f32vf", @"nvconvm4_f32vf", @"nvconvm5_f32vf",
                @"nvconvm3_f64v", @"nvconvm4_f64v", @"nvconvm5_f64v",
                @"nvconvm3_f64vf", @"nvconvm4_f64vf", @"nvconvm5_f64vf",
                @"nvconv3_c4k1", @"nvconv4_c4k1", @"nvconv5_c4k1",
                @"nvconv_cmp_tf32"
            };
            for (int i = 0; i < 31; ++i) {
                if (i >= 9 && i < 27 && !allowMma) {
                    continue;
                }
                id<MTLFunction> fn = [tlib newFunctionWithName:tcNames[i]];
                id<MTLComputePipelineState> pso = fn ? [mDev newComputePipelineStateWithFunction:fn error:&err] : nil;
                if (pso) {
                    ctx->pipelines[static_cast<NSUInteger>(17 + i)] = pso;
                }
            }
        }
    }

    ctx->readyState = ok;
    return ok != 0;
}

static void runKernel(NVMTLComputeCommandEncoder *enc,
                      id<MTLComputePipelineState> pso,
                      MTLSize grid,
                      uint32_t tgW,
                      uint32_t variant) {
    id<MTLComputeCommandEncoder> mEnc = static_cast<id<MTLComputeCommandEncoder>>(enc);
    NVMTLComputePipelineState *saved = [enc nvConvPipeline];
    [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(pso)];
    [enc setNvConvIn:YES];
    [mEnc setBytes:&variant length:4u atIndex:30u];
    [mEnc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tgW, 1u, 1u)];
    [enc setNvConvIn:NO];
    [enc nvConvSetPipeline:saved];
}

static void runCandidate(NVMTLComputeCommandEncoder *enc,
                         NVMTLTensorConvContext *ctx,
                         id<MTLComputePipelineState> pso,
                         MTLSize grid,
                         uint32_t tgW,
                         uint32_t variant,
                         BOOL splitk,
                         id<MTLBuffer> part,
                         uint32_t nsplit,
                         uint32_t nar,
                         uint64_t nout) {
    if (!splitk) {
        runKernel(enc, pso, grid, tgW, variant);
        return;
    }
    id<MTLComputeCommandEncoder> mEnc = static_cast<id<MTLComputeCommandEncoder>>(enc);
    [mEnc setBuffer:part offset:0u atIndex:7u];
    [mEnc setBytes:&nsplit length:4u atIndex:28u];
    runKernel(enc, pso, grid, tgW, variant);

    NVMTLComputePipelineState *saved = [enc nvConvPipeline];
    if (nar == 4u) {
        NSUInteger oOff = 0u;
        id<MTLBuffer> oBuf = [enc nvConvBufferAtIndex:3u outOffset:&oOff];
        if (oBuf) {
            [mEnc setBuffer:oBuf offset:oOff atIndex:5u];
        }
    }
    const uint32_t form = nar;
    id<MTLComputePipelineState> reducePso = ctxPipelineAt(ctx, kNvcReduceIdx);
    [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(reducePso)];
    [enc setNvConvIn:YES];
    [mEnc setBytes:&form length:4u atIndex:27u];
    [mEnc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(nout), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc setNvConvIn:NO];
    [enc nvConvSetPipeline:saved];
}

BOOL NVMTLTensorConvTryDispatch(NVMTLComputeCommandEncoder *enc, MTLSize grid, MTLSize tg) {
    if (!enc || [enc nvConvIn]) {
        return NO;
    }
    NVMTLComputePipelineState *curPipe = [enc nvConvPipeline];
    if (!curPipe || !curPipe.isNdArrayConvolution2D) {
        return NO;
    }
    const uint32_t kpLen = [enc nvConvKpLen];
    const uint32_t cpLen = [enc nvConvCpLen];
    const uint32_t nar = (kpLen == 368u) ? 3u : (kpLen == 448u) ? 4u : (kpLen == 528u) ? 5u : 0u;
    if (!nar || cpLen != 272u) {
        return NO;
    }

    NVMTLDevice *dev = [enc nvConvDevice];
    NVMTLCommandBuffer *cb = [enc nvConvCommandBuffer];
    if (!dev || !cb) {
        return NO;
    }
    NVMTLTensorConvContext *ctx = contextForDevice(dev);
    if (!ensureContextReady(dev, ctx)) {
        return NO;
    }

    const uint32_t *kp = reinterpret_cast<const uint32_t *>([enc nvConvKpBytes]);
    const uint32_t *cp = reinterpret_cast<const uint32_t *>([enc nvConvCpBytes]);
    const uint32_t cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35];
    const uint32_t groups = cp[36], batch = cp[37], sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    if (groups != 1u || !cin || !cout || !kw || !kh || !batch || !sw || !sh || !dw || !dh) {
        return NO;
    }

    const uint32_t ob = (nar - 1u) * 20u;
    if (kp[4] != cin || kp[5] != sw || kp[6] != sh || kp[7] != batch || kp[8] != 1u) {
        return NO;
    }
    if (kp[24] != cout || kp[25] != cin || kp[26] != kw || kp[27] != kh || kp[28] != 1u) {
        return NO;
    }

    const uint32_t oc = kp[ob + 4], ow = kp[ob + 5], oh = kp[ob + 6];
    const uint32_t shuf = (ow > dw && dw && (ow % dw) == 0u) ? (ow / dw) : 1u;
    if (oh != dh * shuf || ow != dw * shuf || static_cast<uint64_t>(oc) * shuf * shuf != cout ||
        kp[ob + 7] != batch || shuf > 255u || (shuf > 1u && !ctx->shuffleEnabled)) {
        return NO;
    }
    if (kp[ob + 8] != 1u ||
        (ow > 1u && kp[ob + 9] < oc) ||
        (oh > 1u && kp[ob + 10] < static_cast<uint64_t>(ow > 1u ? kp[ob + 9] : oc) * ow) ||
        (batch > 1u &&
         kp[ob + 11] < static_cast<uint64_t>(oh > 1u ? kp[ob + 10] : (ow > 1u ? kp[ob + 9] : oc)) * oh)) {
        return NO;
    }
    if (nar >= 4u && (kp[44] != cout || kp[48] != 1u)) {
        return NO;
    }
    if (nar == 5u && (kp[64] != cout || kp[65] != dw || kp[66] != dh || kp[67] != batch)) {
        return NO;
    }

    NSUInteger biOff = 0u, bwOff = 0u, boOff = 0u, bbOff = 0u, brOff = 0u;
    id<MTLBuffer> bi = [enc nvConvBufferAtIndex:0u outOffset:&biOff];
    id<MTLBuffer> bw = [enc nvConvBufferAtIndex:1u outOffset:&bwOff];
    id<MTLBuffer> bo = [enc nvConvBufferAtIndex:(nar - 1u) outOffset:&boOff];
    id<MTLBuffer> bb = (nar >= 4u) ? [enc nvConvBufferAtIndex:2u outOffset:&bbOff] : nil;
    id<MTLBuffer> br = (nar == 5u) ? [enc nvConvBufferAtIndex:3u outOffset:&brOff] : nil;
    if (!bi || !bw || !bo || (nar >= 4u && !bb) || (nar == 5u && !br)) {
        return NO;
    }

    auto hasRoom = [](id<MTLBuffer> b, NSUInteger off, uint64_t floatsNeed) -> bool {
        return b && static_cast<uint64_t>(b.length) >= static_cast<uint64_t>(off) + floatsNeed * 4ull;
    };
    const uint64_t nin = static_cast<uint64_t>(cin - 1u) * kp[8] + static_cast<uint64_t>(sw - 1u) * kp[9] +
                         static_cast<uint64_t>(sh - 1u) * kp[10] + static_cast<uint64_t>(batch - 1u) * kp[11] + 1ull;
    const uint64_t nwt = static_cast<uint64_t>(cout - 1u) * kp[28] + static_cast<uint64_t>(cin - 1u) * kp[29] +
                         static_cast<uint64_t>(kw - 1u) * kp[30] + static_cast<uint64_t>(kh - 1u) * kp[31] + 1ull;
    const uint64_t nout = static_cast<uint64_t>(cout) * dw * dh * batch;
    const uint64_t nspan = static_cast<uint64_t>(batch - 1u) * kp[ob + 11] +
                           static_cast<uint64_t>(oh - 1u) * kp[ob + 10] +
                           static_cast<uint64_t>(ow - 1u) * kp[ob + 9] + oc;
    const uint64_t nres = (nar == 5u)
                              ? (static_cast<uint64_t>(cout - 1u) * kp[68] + static_cast<uint64_t>(dw - 1u) * kp[69] +
                                 static_cast<uint64_t>(dh - 1u) * kp[70] + static_cast<uint64_t>(batch - 1u) * kp[71] + 1ull)
                              : 0ull;
    if (!hasRoom(bi, biOff, nin) || !hasRoom(bw, bwOff, nwt) || !hasRoom(bo, boOff, nspan) ||
        (bb && !hasRoom(bb, bbOff, cout)) || (br && !hasRoom(br, brOff, nres)) || nspan > 0xffffffffull) {
        return NO;
    }

    const uint64_t M = static_cast<uint64_t>(batch) * dh * dw;
    const uint64_t tiles128 = ((M + 127ull) / 128ull) * ((cout + 63ull) / 64ull);
    const BOOL small = tiles128 < 8ull;
    id<MTLComputePipelineState> ours = ctxPipelineAt(ctx, static_cast<int>((nar - 3u) * 2u + (small ? 1u : 0u)));
    const MTLSize g128 = MTLSizeMake(static_cast<NSUInteger>((M + 127ull) / 128ull),
                                     static_cast<NSUInteger>((cout + 63ull) / 64ull),
                                     1u);
    const MTLSize og = small ? MTLSizeMake(static_cast<NSUInteger>((M + 63ull) / 64ull),
                                           static_cast<NSUInteger>((cout + 31ull) / 32ull),
                                           1u)
                             : g128;

    const uint64_t KK = static_cast<uint64_t>(kw) * kh * cin;
    const uint64_t tiles32 = ((M + 31ull) / 32ull) * ((cout + 31ull) / 32ull);
    uint32_t nsplit = tiles32 ? static_cast<uint32_t>(std::min<uint64_t>(8ull, (240ull + tiles32 - 1ull) / tiles32)) : 0u;
    nsplit = static_cast<uint32_t>(std::min<uint64_t>(nsplit, ((KK + 15ull) / 16ull) / 2ull));
    const uint64_t partBytes = static_cast<uint64_t>(nsplit) * M * cout * 4ull;
    const BOOL canK = nar >= 4u && shuf == 1u && nsplit >= 2u && partBytes <= (256ull << 20) &&
                      ctxPipelineAt(ctx, static_cast<int>(14u + (nar - 4u))) != nil &&
                      ctxPipelineAt(ctx, kNvcReduceIdx) != nil;
    const BOOL mmaOn = ctx->mmaEnabled && deviceSupportsMma(dev);
    const NSUInteger offMask = biOff | bwOff | boOff | (bb ? bbOff : 0u);
    const BOOL src4 = ((biOff & 15u) == 0u) && (((kp[9] | kp[10] | kp[11]) & 3u) == 0u) && ((cin & 3u) == 0u);
    const BOOL canC4 = src4 && kw == 1u && kh == 1u && shuf == 1u && cout <= 4u;
    const BOOL str4 = ((kp[9] | kp[10] | kp[11] | kp[29] | kp[30] | kp[31]) & 3u) == 0u &&
                      (shuf > 1u || ((kp[ob + 9] | kp[ob + 10] | kp[ob + 11]) & 3u) == 0u);
    const BOOL vec4 = ((offMask & 15u) == 0u) && str4 && ((cin & 3u) == 0u) && ((cout & 3u) == 0u);
    const BOOL vec16 = vec4 && ((cin & 15u) == 0u);
    const BOOL vec32 = vec4 && ((cin & 31u) == 0u);
    const MTLSize g64x32 = MTLSizeMake(static_cast<NSUInteger>((M + 63ull) / 64ull),
                                       static_cast<NSUInteger>((cout + 31ull) / 32ull),
                                       1u);
    const MTLSize g64x64 = MTLSizeMake(static_cast<NSUInteger>((M + 63ull) / 64ull),
                                       static_cast<NSUInteger>((cout + 63ull) / 64ull),
                                       1u);

    id<MTLComputePipelineState> cps[kNvcNumCandidates] = {
        ours,
        nil, // nvconvm*_s skipped; s64v32/f32v/f64v cover all Tensor Core paths cleanly
        tiles128 < 24ull ? ctxPipelineAt(ctx, static_cast<int>(11u + (nar - 3u))) : nil,
        canK ? ctxPipelineAt(ctx, static_cast<int>(14u + (nar - 4u))) : nil,
        nil, // nvconv*_bv spills 160B SLM; bv128/bv64 cover vec4/vec16 with zero SLM spill
        (vec16 && cout >= 96u && !small) ? ctxPipelineAt(ctx, static_cast<int>(20u + (nar - 3u))) : nil,
        (vec4 && cout >= 64u) ? ctxPipelineAt(ctx, static_cast<int>(23u + (nar - 3u))) : nil,
        (mmaOn && vec4) ? ctxPipelineAt(ctx, static_cast<int>(29u + (nar - 3u))) : nil,
        (mmaOn && vec4) ? ctxPipelineAt(ctx, static_cast<int>((vec32 ? 35u : 32u) + (nar - 3u))) : nil,
        canC4 ? ctxPipelineAt(ctx, static_cast<int>(44u + (nar - 3u)))
              : ((mmaOn && vec4 && cout >= 32u)
                     ? ctxPipelineAt(ctx, static_cast<int>((vec32 ? 41u : 38u) + (nar - 3u)))
                     : nil)
    };
    const MTLSize cg[kNvcNumCandidates] = {
        og,
        g64x32,
        MTLSizeMake(static_cast<NSUInteger>((M + 31ull) / 32ull), static_cast<NSUInteger>((cout + 31ull) / 32ull), 1u),
        MTLSizeMake(static_cast<NSUInteger>((M + 31ull) / 32ull),
                    static_cast<NSUInteger>((cout + 31ull) / 32ull),
                    nsplit),
        g128,
        MTLSizeMake(static_cast<NSUInteger>((M + 127ull) / 128ull),
                    static_cast<NSUInteger>((cout + 127ull) / 128ull),
                    1u),
        g64x64,
        g64x32,
        g64x32,
        canC4 ? MTLSizeMake(static_cast<NSUInteger>((M + 31ull) / 32ull), 1u, 1u) : g64x64
    };
    const uint32_t ctg[kNvcNumCandidates] = {256u, 256u, 256u, 256u, 256u, 256u, 128u, 256u, 256u, 256u};

    const void *pipePtr = (__bridge const void *)curPipe;
    NSMutableData *key = [NSMutableData dataWithBytes:&pipePtr length:sizeof(void *)];
    for (uint32_t a = 0u; a < nar; ++a) {
        [key appendBytes:(kp + a * 20u + 4u) length:8u * sizeof(uint32_t)];
    }
    [key appendBytes:(cp + 32u) length:18u * sizeof(uint32_t)];

    NSNumber *st = nil;
    id<MTLBuffer> cachedPart = nil;
    {
        std::lock_guard<std::mutex> g(ctx->lock);
        st = ctx->layerState[key];
        if (!st) {
            ctx->layerState[key] = @0;
        } else if (st.intValue > 0 && (st.intValue / 100) == 3) {
            cachedPart = ctx->splitKPartBufs[key];
        }
    }

    if (st && st.intValue > 0) {
        const int c = st.intValue / 100;
        const int ep = (st.intValue % 100) - 1;
        if (c >= 0 && c < kNvcNumCandidates && cps[c] && (c != 3 || cachedPart)) {
            runCandidate(enc, ctx, cps[c], cg[c], ctg[c],
                         static_cast<uint32_t>(ep) | (shuf << 8),
                         c == 3, cachedPart, nsplit, nar, M * cout);
            return YES;
        }
        return NO;
    }
    if (st) {
        return NO;
    }

    id<MTLComputeCommandEncoder> mEnc = static_cast<id<MTLComputeCommandEncoder>>(enc);
    id<MTLDevice> mDev = static_cast<id<MTLDevice>>(dev);
    id<MTLCommandBuffer> mCb = static_cast<id<MTLCommandBuffer>>(cb);

    id<MTLCounterSampleBuffer> tsb = nil;
    if (ctx->timedEnabled) {
        id<MTLCounterSet> tsSet = findTimestampCounterSet(dev);
        if (tsSet) {
            MTLCounterSampleBufferDescriptor *td = [MTLCounterSampleBufferDescriptor new];
            td.counterSet = tsSet;
            td.sampleCount = static_cast<NSUInteger>(2 + 2 * kNvcNumCandidates * kNvcNumVariants);
            td.storageMode = MTLStorageModeShared;
            tsb = [mDev newCounterSampleBufferWithDescriptor:td error:nil];
        }
    }

    if (tsb) {
        [mEnc sampleCountersInBuffer:tsb atSampleIndex:0u withBarrier:YES];
    }
    [enc setNvConvIn:YES];
    [mEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc setNvConvIn:NO];
    if (tsb) {
        [mEnc sampleCountersInBuffer:tsb atSampleIndex:1u withBarrier:YES];
    }

    id<MTLBuffer> res = [mDev newBufferWithLength:static_cast<NSUInteger>(32 * kNvcNumCandidates + 48)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> scratch = [mDev newBufferWithLength:static_cast<NSUInteger>(nspan * 4ull)
                                              options:MTLResourceStorageModePrivate];
    if (!res || !res.contents || !scratch) {
        std::lock_guard<std::mutex> g(ctx->lock);
        ctx->layerState[key] = @(-1);
        return YES;
    }
    memset(res.contents, 0, static_cast<size_t>(32 * kNvcNumCandidates + 48));
    id<MTLBuffer> partV = cps[3] ? [mDev newBufferWithLength:static_cast<NSUInteger>(partBytes)
                                                     options:MTLResourceStorageModePrivate]
                                 : nil;

    const uint32_t n = static_cast<uint32_t>(nspan);
    const int tf32Mode = nvconvTf32Mode();
    id<MTLComputePipelineState> cmpPso = ctxPipelineAt(ctx, kNvcCmpIdx);
    id<MTLComputePipelineState> copyPso = ctxPipelineAt(ctx, kNvcCopyIdx);
    id<MTLComputePipelineState> cmpTf32Pso = ctxPipelineAt(ctx, kNvcCmpTf32Idx);
    const BOOL useTf32Cmp = (tf32Mode > 0 && cmpTf32Pso != nil);
    static constexpr float tf32Tol[4][2] = {
        {1e-3f, 1e-4f}, {5e-3f, 1e-3f}, {1.2e-2f, 2.5e-3f}, {2.5e-2f, 5e-3f}
    };

    for (uint32_t pass = 0u; pass < kNvcNumCandidates; ++pass) {
        if (!cps[pass] || (pass == 3u && !partV)) {
            continue;
        }
        for (uint32_t v = 0u; v < kNvcNumVariants; ++v) {
            NVMTLComputePipelineState *saved = [enc nvConvPipeline];
            if (nspan != nout) {
                [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(copyPso)];
                [enc setNvConvIn:YES];
                [mEnc setBuffer:bo offset:boOff atIndex:5u];
                [mEnc setBuffer:scratch offset:0u atIndex:6u];
                [mEnc setBytes:&n length:4u atIndex:8u];
                [mEnc dispatchThreads:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc setNvConvIn:NO];
                [enc nvConvSetPipeline:saved];
            }
            [mEnc setBuffer:scratch offset:0u atIndex:(nar - 1u)];
            const NSUInteger ts0 = static_cast<NSUInteger>(2u + 2u * kNvcNumVariants * pass + 2u * v);
            if (tsb) {
                [mEnc sampleCountersInBuffer:tsb atSampleIndex:ts0 withBarrier:YES];
            }
            runCandidate(enc, ctx, cps[pass], cg[pass], ctg[pass],
                         v | (shuf << 8), pass == 3u, partV, nsplit, nar, M * cout);
            if (tsb) {
                [mEnc sampleCountersInBuffer:tsb atSampleIndex:(ts0 + 1u) withBarrier:YES];
            }
            const BOOL tfPass = useTf32Cmp && (pass == 8u || (pass == 9u && !canC4));
            [enc nvConvSetPipeline:static_cast<NVMTLComputePipelineState *>(tfPass ? cmpTf32Pso : cmpPso)];
            [enc setNvConvIn:YES];
            [mEnc setBuffer:bo offset:boOff atIndex:5u];
            [mEnc setBuffer:scratch offset:0u atIndex:6u];
            [mEnc setBuffer:res offset:static_cast<NSUInteger>(32u * pass + v * 4u) atIndex:7u];
            [mEnc setBytes:&n length:4u atIndex:8u];
            if (tfPass) {
                [mEnc setBytes:tf32Tol[tf32Mode] length:8u atIndex:9u];
            } else {
                [mEnc setBuffer:res offset:static_cast<NSUInteger>(32u * kNvcNumCandidates) atIndex:9u];
            }
            [mEnc dispatchThreads:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc setNvConvIn:NO];
            [enc nvConvSetPipeline:saved];
        }
    }
    [mEnc setBuffer:bo offset:boOff atIndex:(nar - 1u)];

    uint32_t availM = 0u;
    for (int c = 0; c < kNvcNumCandidates; ++c) {
        if (cps[c] && (c != 3 || partV)) {
            availM |= (1u << c);
        }
    }
    NSData *keyCopy = [key copy];
    const char *logPathEnv = getenv("NVMTL_NVCONV_LOG");
    NSString *logPath = (logPathEnv && *logPathEnv) ? [NSString stringWithUTF8String:logPathEnv] : nil;
    NSString *shapeStr = logPath
                             ? [NSString stringWithFormat:@"%ux%ux%u->%u k%ux%u s%u,%u nar=%u%s",
                                                          sw, sh, cin, cout, kw, kh, cp[46], cp[47], nar,
                                                          shuf > 1u ? " shuf" : ""]
                             : nil;

    [mCb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) {
        (void)doneCb;
        const uint32_t *r = static_cast<const uint32_t *>(res.contents);
        int pk[kNvcNumCandidates] {};
        for (int c = 0; c < kNvcNumCandidates; ++c) {
            if (!((availM >> c) & 1u)) {
                continue;
            }
            for (int v = 0; v < kNvcNumVariants && !pk[c]; ++v) {
                if (r[8 * c + v] == 0u) {
                    pk[c] = v + 1;
                }
            }
        }
        if (useTf32Cmp) {
            int exactEp = 0;
            for (int c = 0; c < 8 && !exactEp; ++c) {
                if (pk[c]) {
                    exactEp = pk[c];
                }
            }
            if (!exactEp && canC4 && pk[9]) {
                exactEp = pk[9];
            }
            pk[8] = (exactEp && ((availM >> 8) & 1u) && r[8 * 8 + (exactEp - 1)] == 0u) ? exactEp : 0;
            if (!canC4) {
                pk[9] = (exactEp && ((availM >> 9) & 1u) && r[8 * 9 + (exactEp - 1)] == 0u) ? exactEp : 0;
            }
        }
        int anyv = 0;
        for (int c = 0; c < kNvcNumCandidates; ++c) {
            anyv |= (pk[c] != 0);
        }

        double tm = -1.0;
        double tc[kNvcNumCandidates];
        for (int c = 0; c < kNvcNumCandidates; ++c) {
            tc[c] = -1.0;
        }
        const NSUInteger totalSamples = static_cast<NSUInteger>(2 + 2 * kNvcNumCandidates * kNvcNumVariants);
        NSData *ts = tsb ? [tsb resolveCounterRange:NSMakeRange(0u, totalSamples)] : nil;
        if (anyv && ts.length == totalSamples * sizeof(uint64_t)) {
            const uint64_t *t = static_cast<const uint64_t *>(ts.bytes);
            if (t[0] != MTLCounterErrorValue && t[1] != MTLCounterErrorValue && t[1] > t[0]) {
                tm = static_cast<double>(t[1] - t[0]);
            }
            for (int c = 0; c < kNvcNumCandidates; ++c) {
                if (pk[c]) {
                    const size_t i = static_cast<size_t>(2 + 2 * kNvcNumVariants * c + 2 * (pk[c] - 1));
                    if (t[i] != MTLCounterErrorValue && t[i + 1] != MTLCounterErrorValue && t[i + 1] > t[i]) {
                        tc[c] = static_cast<double>(t[i + 1] - t[i]);
                    }
                }
            }
        }

        int best = -1;
        for (int c = 0; c < kNvcNumCandidates; ++c) {
            if (pk[c] && tc[c] > 0.0 && tm > 0.0 && tc[c] <= 0.95 * tm && (best < 0 || tc[c] < tc[best])) {
                best = c;
            }
        }
        const int state = (best >= 0) ? (best * 100 + pk[best]) : ((pk[0] && tm < 0.0) ? pk[0] : (anyv ? -2 : -1));
        {
            std::lock_guard<std::mutex> g(ctx->lock);
            if (best == 3 && partV) {
                ctx->splitKPartBufs[keyCopy] = partV;
            }
            ctx->layerState[keyCopy] = @(state);
        }
        if (logPath && shapeStr) {
            static const char *kNames[kNvcNumCandidates] = {
                "fp32", "mma", "t32", "splitK", "bv128x64", "bv128", "bv64", "s64v", "f32v", "f64v/c4k1"
            };
            FILE *f = fopen(logPath.UTF8String, "a");
            if (f) {
                fprintf(f, "PICK %s -> %s (state=%d) | MPS=%.0f ns best=%.0f ns | s=%.0f bv=%.0f s64v=%.0f f32v=%.0f c9=%.0f\n",
                        shapeStr.UTF8String,
                        best >= 0 ? kNames[best] : (anyv ? "MPS(slower)" : "MPS(refused)"),
                        state, tm, best >= 0 ? tc[best] : -1.0, tc[1], tc[4], tc[7], tc[8], tc[9]);
                fclose(f);
            }
        }
    }];

    return YES;
}
