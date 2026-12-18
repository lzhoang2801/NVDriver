//
// NVMTLResources.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <objc/message.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

static constexpr uint32_t kSurfaceRefBuckets = 4096u;
static inline uint32_t nvmtlSurfaceBucket(uint32_t sid) {
    return (sid * 2654435761u) >> 20;
}
static std::atomic<int32_t> gSurfaceGpuRefs[kSurfaceRefBuckets] {};
static std::atomic<int32_t> gSurfaceWriteRefs[kSurfaceRefBuckets] {};
static std::mutex gGpuCompleteWaitLock;
static std::condition_variable gGpuCompleteWaitCv;
static std::atomic<uint32_t> gGpuCompleteWaiters {0u};

extern "C" void nvmtlSurfaceGpuRefAdd(uint32_t sid) {
    if (sid != 0u) {
        gSurfaceGpuRefs[nvmtlSurfaceBucket(sid)].fetch_add(1, std::memory_order_acq_rel);
    }
}

extern "C" void nvmtlSurfaceGpuRefSub(uint32_t sid) {
    if (sid != 0u) {
        gSurfaceGpuRefs[nvmtlSurfaceBucket(sid)].fetch_sub(1, std::memory_order_acq_rel);
    }
}

extern "C" bool nvmtlSurfaceIsGpuIdle(uint32_t sid) {
    return (sid == 0u) || (gSurfaceGpuRefs[nvmtlSurfaceBucket(sid)].load(std::memory_order_acquire) <= 0);
}

extern "C" void nvmtlSurfaceWriteRefAdd(uint32_t sid) {
    if (sid != 0u) {
        gSurfaceWriteRefs[nvmtlSurfaceBucket(sid)].fetch_add(1, std::memory_order_acq_rel);
    }
}

extern "C" void nvmtlSurfaceWriteRefSub(uint32_t sid) {
    if (sid != 0u) {
        gSurfaceWriteRefs[nvmtlSurfaceBucket(sid)].fetch_sub(1, std::memory_order_acq_rel);
    }
}

extern "C" bool nvmtlSurfaceIsWriteIdle(uint32_t sid) {
    return (sid == 0u) || (gSurfaceWriteRefs[nvmtlSurfaceBucket(sid)].load(std::memory_order_acquire) <= 0);
}

extern "C" void nvmtlNotifyGpuCompletionWaiters(void) {
    if (gGpuCompleteWaiters.load(std::memory_order_acquire) != 0u) {
        std::lock_guard<std::mutex> lock(gGpuCompleteWaitLock);
        gGpuCompleteWaitCv.notify_all();
    }
}

extern "C" void nvmtlWaitGpuCompletionUntil(bool (*pred)(void *), void *ctx) {
    if (!pred || pred(ctx)) {
        return;
    }
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    // Brief low-latency spin (~20 us) before parking on CV to avoid macOS usleep timer slack.
    while (!pred(ctx)) {
        if (clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0 >= 20000ull) {
            break;
        }
#if defined(__x86_64__)
        _mm_pause();
#endif
    }
    if (pred(ctx)) {
        return;
    }
    gGpuCompleteWaiters.fetch_add(1u, std::memory_order_acq_rel);
    {
        std::unique_lock<std::mutex> lock(gGpuCompleteWaitLock);
        while (!pred(ctx)) {
            if (clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0 > 10000000000ull) {
                break;
            }
            gGpuCompleteWaitCv.wait_for(lock, std::chrono::milliseconds(1));
        }
    }
    gGpuCompleteWaiters.fetch_sub(1u, std::memory_order_acq_rel);
}

static inline float nvmtlF16ToF32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0u) {
                f <<= 1;
                --e;
            }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((f & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t nvmtlF32ToF16(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x007FFFFFu;
    if (exp == 255u) {
        return static_cast<uint16_t>(sign | 0x7C00u | (frac ? ((frac >> 13) | 1u) : 0u));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (unbiased < -24) {
        return sign;
    }
    if (unbiased < -14) {
        const uint32_t m = frac | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased + 13);
        const uint32_t roundBit = 1u << (shift - 1u);
        uint32_t halfFrac = (m + roundBit - 1u + ((m >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | (halfFrac & 0x03FFu));
    }
    const uint32_t rounded = frac + 0x00000FFFu + ((frac >> 13) & 1u);
    uint32_t hExp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hFrac = rounded >> 13;
    if (hFrac >= 0x0400u) {
        hFrac = 0u;
        ++hExp;
        if (hExp >= 31u) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (hExp << 10) | (hFrac & 0x03FFu));
}

extern "C" Boolean IOSurfaceIsDisplayable(IOSurfaceRef surface) __attribute__((weak_import));
extern "C" size_t IOSurfaceGetOffsetOfPlane(IOSurfaceRef surface, size_t plane) __attribute__((weak_import));

@interface MTLIOAccelResource (NVMTLCompletionSPI)
- (BOOL)isComplete;
- (BOOL)isWriteComplete;
- (void)waitUntilComplete;
@end

@interface MTLIOAccelTexture (NVMTLTextureUpdates)
- (void)didModifyData;
@end

static uint32_t resourceCacheMode(MTLResourceOptions options) {
    MTLCPUCacheMode mode = static_cast<MTLCPUCacheMode>(options & MTLResourceCPUCacheModeMask);
    // IOAccelNewResourceArgs::cache_mode uses IOKit map cache bits [11:8] (kIOMapWriteCombineCache = 0x400).
    return (mode == MTLCPUCacheModeWriteCombined) ? 0x400u : 0u;
}

static uint64_t pageAlign4K(uint64_t bytes) { return (bytes + 4095ull) & ~4095ull; }

static uint32_t depthResFlagForPixelFormat(MTLPixelFormat fmt) {
    switch (fmt) {
    case MTLPixelFormatDepth16Unorm:
        return kNVResFlagDepthZ16;
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return kNVResFlagDepthZ24S8;
    // Depth32Float uses generic memory PTE kinds across Turing through Blackwell.
    case MTLPixelFormatDepth32Float_Stencil8:
        return kNVResFlagDepthZ32FS8;
    case MTLPixelFormatStencil8:
        return kNVResFlagStencilS8;
    default:
        return 0u;
    }
}

static NVMTLTextureDim toHwTexDim(MTLTextureType type) {
    switch (type) {
    case MTLTextureType1D:
    case MTLTextureType1DArray:
    case MTLTextureTypeTextureBuffer:
        return NVMTL_TEX_DIM_1D;
    case MTLTextureType3D:
        return NVMTL_TEX_DIM_3D;
    default:
        return NVMTL_TEX_DIM_2D;
    }
}

static NVMTLTextureViewType toHwViewType(MTLTextureType type) {
    switch (type) {
    case MTLTextureType1D:
    case MTLTextureTypeTextureBuffer:
        return NVMTL_VIEW_1D;
    case MTLTextureType1DArray:
        return NVMTL_VIEW_1D_ARRAY;
    case MTLTextureType3D:
        return NVMTL_VIEW_3D;
    case MTLTextureTypeCube:
        return NVMTL_VIEW_CUBE;
    case MTLTextureTypeCubeArray:
        return NVMTL_VIEW_CUBE_ARRAY;
    case MTLTextureType2DArray:
    case MTLTextureType2DMultisampleArray:
        return NVMTL_VIEW_2D_ARRAY;
    default:
        return NVMTL_VIEW_2D;
    }
}

static NVMTLSwizzle toHwSwizzle(MTLTextureSwizzle sw) {
    switch (sw) {
    case MTLTextureSwizzleZero:
        return NVMTL_SWIZZLE_ZERO;
    case MTLTextureSwizzleOne:
        return NVMTL_SWIZZLE_ONE;
    case MTLTextureSwizzleRed:
        return NVMTL_SWIZZLE_R;
    case MTLTextureSwizzleGreen:
        return NVMTL_SWIZZLE_G;
    case MTLTextureSwizzleBlue:
        return NVMTL_SWIZZLE_B;
    case MTLTextureSwizzleAlpha:
        return NVMTL_SWIZZLE_A;
    default:
        return NVMTL_SWIZZLE_R;
    }
}

static NVMTLAddressMode toHwAddressMode(MTLSamplerAddressMode mode) {
    switch (mode) {
    case MTLSamplerAddressModeRepeat:
        return NVMTL_ADDR_REPEAT;
    case MTLSamplerAddressModeMirrorRepeat:
        return NVMTL_ADDR_MIRROR_REPEAT;
    case MTLSamplerAddressModeMirrorClampToEdge:
        return NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE;
    case MTLSamplerAddressModeClampToZero:
        return NVMTL_ADDR_CLAMP_TO_ZERO;
    case MTLSamplerAddressModeClampToBorderColor:
        return NVMTL_ADDR_CLAMP_TO_BORDER;
    case static_cast<MTLSamplerAddressMode>(6): // MTLSamplerAddressModeClampToHalfBorder (GL_CLAMP)
        return NVMTL_ADDR_CLAMP_TO_HALF_BORDER;
    case MTLSamplerAddressModeClampToEdge:
    default:
        return NVMTL_ADDR_CLAMP_TO_EDGE;
    }
}

static NVMTLCompareFunc toHwCompareFunc(MTLCompareFunction fn) {
    switch (fn) {
    case MTLCompareFunctionNever:
        return NVMTL_CMP_NEVER;
    case MTLCompareFunctionLess:
        return NVMTL_CMP_LESS;
    case MTLCompareFunctionEqual:
        return NVMTL_CMP_EQUAL;
    case MTLCompareFunctionLessEqual:
        return NVMTL_CMP_LESS_EQUAL;
    case MTLCompareFunctionGreater:
        return NVMTL_CMP_GREATER;
    case MTLCompareFunctionNotEqual:
        return NVMTL_CMP_NOT_EQUAL;
    case MTLCompareFunctionGreaterEqual:
        return NVMTL_CMP_GREATER_EQUAL;
    case MTLCompareFunctionAlways:
    default:
        return NVMTL_CMP_ALWAYS;
    }
}

static NVMTLStencilOp toHwStencilOp(MTLStencilOperation op) {
    switch (op) {
    case MTLStencilOperationZero:
        return NVMTL_STENCIL_ZERO;
    case MTLStencilOperationReplace:
        return NVMTL_STENCIL_REPLACE;
    case MTLStencilOperationIncrementClamp:
        return NVMTL_STENCIL_INCR_CLAMP;
    case MTLStencilOperationDecrementClamp:
        return NVMTL_STENCIL_DECR_CLAMP;
    case MTLStencilOperationInvert:
        return NVMTL_STENCIL_INVERT;
    case MTLStencilOperationIncrementWrap:
        return NVMTL_STENCIL_INCR_WRAP;
    case MTLStencilOperationDecrementWrap:
        return NVMTL_STENCIL_DECR_WRAP;
    case MTLStencilOperationKeep:
    default:
        return NVMTL_STENCIL_KEEP;
    }
}

static IOAccelResourceRef resolveIOAccelResourceRef(MTLIOAccelResource *res) {
    if (!res) {
        return nullptr;
    }
    if ([res respondsToSelector:@selector(resourceRef)]) {
        IOAccelResourceRef ref = [res resourceRef];
        if (ref) {
            return ref;
        }
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarResourceRes >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)res);
        return *reinterpret_cast<const IOAccelResourceRef *>(raw + abi->ivarResourceRes + kNVMTLResourcePrivateRefOff);
    }
    return nullptr;
}

@implementation NVMTLPrivatePoolSlab
@end

@implementation NVMTLPrivTexPoolSlab
@end

@implementation NVMTLBuffer {
    __weak NVMTLDevice *_nvDevice;
    NVMTLHeap *_parentHeap;
    NVMTLPrivatePoolSlab *_privPoolSlab;
    NSUInteger _heapOffset;
    BOOL _isVramBacked;
    BOOL _isDualBackedManaged;
    BOOL _isBar1Vram;
    BOOL _isPooledBuffer;
    uint64_t _bar1Charge;
    void *_bar1CpuPtr;
    const NVSharedStatusPage *_statusPagePtr;
    void *_gpuVaNode;
}

- (void)addInFlightGpuRef {
    _inFlightGpuRefs.fetch_add(1, std::memory_order_acq_rel);
}
- (void)releaseInFlightGpuRef {
    _inFlightGpuRefs.fetch_sub(1, std::memory_order_acq_rel);
}
- (BOOL)isGpuIdle {
    return _inFlightGpuRefs.load(std::memory_order_acquire) <= 0 ? YES : NO;
}
- (BOOL)isGpuWriteIdle {
    return _inFlightWriteRefs.load(std::memory_order_acquire) <= 0 ? YES : NO;
}
- (BOOL)isComplete {
    if (![self isGpuIdle]) {
        return NO;
    }
    static const BOOL sHasSuper = [MTLIOAccelBuffer instancesRespondToSelector:@selector(isComplete)];
    return sHasSuper ? [super isComplete] : YES;
}
- (BOOL)isWriteComplete {
    if (![self isGpuWriteIdle]) {
        return NO;
    }
    static const BOOL sHasSuper = [MTLIOAccelBuffer instancesRespondToSelector:@selector(isWriteComplete)];
    return sHasSuper ? [super isWriteComplete] : YES;
}
static bool nvmtlBufferIsIdlePred(void *ctx) {
    return [(__bridge NVMTLBuffer *)ctx isGpuIdle] ? true : false;
}

- (void)waitUntilComplete {
    if (![self isGpuIdle]) {
        nvmtlWaitGpuCompletionUntil(nvmtlBufferIsIdlePred, (__bridge void *)self);
    }
    static const BOOL sHasSuper = [MTLIOAccelBuffer instancesRespondToSelector:@selector(waitUntilComplete)];
    if (sHasSuper) {
        [super waitUntilComplete];
    }
}

- (BOOL)isVramBacked {
    return _parentHeap ? _parentHeap.isVramBacked : _isVramBacked;
}
- (BOOL)isDualBackedManaged {
    return _parentHeap ? _parentHeap.isDualBackedManaged : _isDualBackedManaged;
}
- (BOOL)isBar1Vram {
    return _isBar1Vram;
}
- (BOOL)isPooledBuffer {
    return _isPooledBuffer;
}
- (nullable NVMTLHeap *)parentHeap {
    return _parentHeap;
}
- (nullable id<MTLHeap>)heap {
    return _isPooledBuffer ? nil : [super heap];
}
- (NSUInteger)heapOffset {
    return _isPooledBuffer ? 0u : _heapOffset;
}
- (NSUInteger)internalHeapOffset {
    return _heapOffset;
}
- (BOOL)isAliasable {
    return _isPooledBuffer ? NO : [super isAliasable];
}
- (void)makeAliasable {
    if (!_isPooledBuffer) {
        [super makeAliasable];
    }
}
- (nullable const NVSharedStatusPage *)statusPagePtr {
    return _statusPagePtr;
}

- (void *)contents {
    if (_isBar1Vram) {
        return _bar1CpuPtr;
    }
    return [super contents];
}

- (uint64_t)gpuAddress {
    if (_parentHeap) {
        return [_parentHeap gpuAddress] + static_cast<uint64_t>(_heapOffset);
    }
    return [super gpuAddress];
}

- (nullable instancetype)initStatusPageWithDevice:(NVMTLDevice *)device {
    if (!device) {
        return nil;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (!abi || !abi->resourceGetInfo) {
        return nil;
    }

    NVAccelNewResourceArgs args {};
    args.base.data.type = 0x00u;
    args.base.data.cache_mode = 0u;
    args.base.data.version_tag = 1u;
    args.base.data.virtual_size = 4096u;
    args.base.data.resident_size = 4096u;
    args.nvMagic = kNVResArgsMagic;
    args.nvFlags = kNVResFlagStatusPage;

    self = [super initWithDevice:device
                         pointer:nullptr
                          length:4096u
                         options:MTLResourceStorageModeShared
                      sysMemSize:4096u
                      vidMemSize:0u
                            args:&args.base
                        argsSize:sizeof(args)
                     deallocator:nil];
    if (!self) {
        return nil;
    }

    IOAccelResourceRef resRef = resolveIOAccelResourceRef(self);
    NVResourceInfoReturn info {};
    if (!resRef ||
        !abi->resourceGetInfo(resRef, &info, sizeof(info)) ||
        info.magic != kNVResInfoMagic ||
        (info.flags & kNVResInfoFlagStatusMapped) == 0u ||
        info.bar1UserVa == 0u) {
        return nil;
    }
    const auto *page = reinterpret_cast<const NVSharedStatusPage *>(static_cast<uintptr_t>(info.bar1UserVa));
    if (page->magic != kNVStatusPageMagic || page->version != kNVStatusPageVersion) {
        return nil;
    }
    _nvDevice = device;
    _statusPagePtr = page;
    return self;
}

- (void)registerCurrentGpuVaWithPriority:(uint8_t)priority {
    NVMTLDevice *dev = _nvDevice;
    if (!dev) {
        return;
    }
    const uint64_t va = [self gpuAddress];
    const uint64_t len = static_cast<uint64_t>([self length]);
    if (_gpuVaNode != nullptr) {
        [dev unregisterGpuVaNode:_gpuVaNode isHeap:NO];
        _gpuVaNode = nullptr;
    }
    if (va != 0u && len > 0u) {
        _gpuVaNode = [dev registerGpuVa:va length:len resource:self priority:priority isHeap:NO];
    }
}

- (void)dealloc {
    if (_gpuVaNode != nullptr) {
        [_nvDevice unregisterGpuVaNode:_gpuVaNode isHeap:NO];
        _gpuVaNode = nullptr;
    }
    if (_bar1Charge) {
        [_nvDevice releaseBar1Bytes:_bar1Charge];
    }
    NVMTLPrivatePoolSlab *slab = _privPoolSlab;
    _privPoolSlab = nil;
    NVMTLDevice *dev = _nvDevice;
    if (slab && slab->liveCount.fetch_sub(1u, std::memory_order_acq_rel) == 1u && dev) {
        [dev privatePoolSlabDidDrain:slab];
    }
}

- (nullable instancetype)initBar1VramWithDevice:(NVMTLDevice *)device length:(NSUInteger)length {
    if (!device || length == 0u || length > UINT64_MAX - 65535u || device.bar1WcRingCap == 0u) {
        return nil;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (!abi || !abi->resourceGetInfo) {
        return nil;
    }

    const NSUInteger alignedLen = static_cast<NSUInteger>(pageAlign4K(static_cast<uint64_t>(length)));
    NVAccelNewResourceArgs args {};
    args.base.data.type = 0x40u;
    args.base.data.cache_mode = 0x400u;
    args.base.data.version_tag = 1u;
    args.base.data.virtual_size = alignedLen;
    args.base.data.resident_size = alignedLen;
    args.nvMagic = kNVResArgsMagic;
    args.nvFlags = kNVResFlagBar1CpuVisible;
    const uint64_t charge = (length + 65535ULL) & ~65535ULL;
    if (!charge || ![device reserveBar1Bytes:charge]) {
        return nil;
    }

    self = [super initWithDevice:device
                         pointer:nullptr
                          length:length
                         options:MTLResourceStorageModePrivate
                      sysMemSize:alignedLen
                      vidMemSize:alignedLen
                            args:&args.base
                        argsSize:sizeof(args)
                     deallocator:nil];
    if (!self) {
        [device releaseBar1Bytes:charge];
        return nil;
    }
    _nvDevice = device;
    _bar1Charge = charge;

    IOAccelResourceRef resRef = resolveIOAccelResourceRef(self);
    NVResourceInfoReturn info {};
    if (!resRef ||
        !abi->resourceGetInfo(resRef, &info, sizeof(info)) ||
        info.magic != kNVResInfoMagic ||
        (info.flags & kNVResInfoFlagBar1Mapped) == 0u ||
        info.bar1UserVa == 0u ||
        [self gpuAddress] == 0u) {
        return nil;
    }

    _isVramBacked = YES;
    _isBar1Vram = YES;
    _bar1CpuPtr = reinterpret_cast<void *>(static_cast<uintptr_t>(info.bar1UserVa));
    [self registerCurrentGpuVaWithPriority:0u];
    return self;
}

- (void)markDirtyRange:(NSRange)range {
    if (range.length == 0u) {
        return;
    }
    NSUInteger totalLen = [self length];
    if (range.location >= totalLen) {
        return;
    }
    NSUInteger clampedLen = range.length;
    if (clampedLen > totalLen - range.location) {
        clampedLen = totalLen - range.location;
    }
    if (_parentHeap && _parentHeap.isDualBackedManaged) {
        [_parentHeap markDirtyRangeStart:(static_cast<uint64_t>(_heapOffset) + static_cast<uint64_t>(range.location))
                                  length:static_cast<uint64_t>(clampedLen)];
        return;
    }
    if (!_isDualBackedManaged) {
        return;
    }
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev notifyDirtyBufferRangeForResource:self
                                        offset:static_cast<uint64_t>(range.location)
                                        length:static_cast<uint64_t>(clampedLen)];
    }
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                  bytes:(nullable const void *)bytes
                                 noCopy:(BOOL)noCopy
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator {
    if (!device || length == 0u) {
        return nil;
    }

    MTLStorageMode sm =
        static_cast<MTLStorageMode>((options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
    if (sm == MTLStorageModeMemoryless) {
        return nil;
    }
    BOOL isPrivate = (sm == MTLStorageModePrivate);
    BOOL isManaged = (sm == MTLStorageModeManaged);
    BOOL useVidMem = (isPrivate || isManaged);

    const NSUInteger alignedLen = static_cast<NSUInteger>(pageAlign4K(static_cast<uint64_t>(length)));
    IOAccelNewResourceArgs args {};
    args.data.type = useVidMem ? 0x40u : 0x00u;
    args.data.cache_mode = resourceCacheMode(options);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedLen;
    args.data.resident_size = alignedLen;

    void *ptrArg = noCopy ? const_cast<void *>(bytes) : nullptr;
    self = [super initWithDevice:device
                         pointer:ptrArg
                          length:length
                         options:options
                      sysMemSize:alignedLen
                      vidMemSize:(useVidMem ? alignedLen : 0u)args:&args
                        argsSize:sizeof(args)
                     deallocator:deallocator];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _isVramBacked = useVidMem;
    _isDualBackedManaged = (isManaged && useVidMem);
    if (_isDualBackedManaged) {
        (void)[device ensureDirtyRingReady];
    }
    if (bytes && !noCopy && !isPrivate) {
        void *dst = [self contents];
        if (dst) {
            memcpy(dst, bytes, length);
        }
    }
    if (_isDualBackedManaged && bytes != nullptr) {
        if (!noCopy && alignedLen > length) {
            // Kernel-allocated sysmem is zero-padded to alignedLen; mark the full page-aligned range
            // so zeroVidMemory() skips a redundant VRAM zero-fill before pageon().
            [device notifyDirtyBufferRangeForResource:self offset:0ull length:static_cast<uint64_t>(alignedLen)];
        } else {
            [self markDirtyRange:NSMakeRange(0u, length)];
        }
    }
    [self registerCurrentGpuVaWithPriority:0u];
    return self;
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked {
    return [self initWithHeap:heap
                     resource:resource
                       offset:offset
                       length:length
                 isVramBacked:isVramBacked
                       pooled:NO];
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked
                               pooled:(BOOL)pooled {
    return [self initWithHeap:heap
                     resource:resource
                       offset:offset
                       length:length
                 isVramBacked:isVramBacked
                       pooled:pooled
                     privSlab:nil];
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked
                               pooled:(BOOL)pooled
                             privSlab:(nullable NVMTLPrivatePoolSlab *)privSlab {
    if (!heap || !resource || length == 0u) {
        return nil;
    }
    self = [super initWithHeap:heap resource:resource offset:offset length:length];
    if (!self) {
        return nil;
    }
    _nvDevice = heap.nvDevice;
    _parentHeap = heap;
    _privPoolSlab = privSlab;
    _heapOffset = offset;
    _isVramBacked = isVramBacked;
    _isDualBackedManaged = heap.isDualBackedManaged;
    _isPooledBuffer = pooled;
    [self registerCurrentGpuVaWithPriority:1u];
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device iosurface:(IOSurfaceRef)iosurface {
    if (!device || !iosurface) {
        return nil;
    }

    size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    if (allocSize == 0u) {
        return nil;
    }
    uint64_t alignedLen = (static_cast<uint64_t>(allocSize) + 4095ull) & ~4095ull;

    IOAccelNewResourceArgs args {};
    args.data.type = 0x82u;
    args.data.version_tag = 1u;
    args.data.surface_id = IOSurfaceGetID(iosurface);
    args.data.surface_plane = 0u;
    args.data.virtual_size = alignedLen;
    args.data.resident_size = alignedLen;

    self = [super initWithDevice:device iosurface:iosurface args:&args argsSize:sizeof(args)];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    [self registerCurrentGpuVaWithPriority:0u];
    return self;
}

- (void)didModifyRange:(NSRange)range {
    [super didModifyRange:range];
    [self markDirtyRange:range];
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (_isBar1Vram || _isPooledBuffer) ? MTLPurgeableStateNonVolatile : [super setPurgeableState:state];
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow {
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithBuffer:self
                                                                 descriptor:descriptor
                                                                     offset:offset
                                                                bytesPerRow:bytesPerRow]);
}

- (nullable id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                                  offset:(NSUInteger)offset
                                             bytesPerRow:(NSUInteger)bytesPerRow {
    id<MTLTexture> tex = static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initTiledWithBuffer:self
                                                                                    descriptor:descriptor
                                                                                        offset:offset
                                                                                   bytesPerRow:bytesPerRow]);
    if (tex) {
        return tex;
    }
    tex = [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
    if (tex) {
        return tex;
    }

    NVMTLDevice *device = _nvDevice;
    void *srcBase = [self contents];
    if (!device || !descriptor || !srcBase || descriptor.textureType != MTLTextureType2D ||
        descriptor.width == 0u || descriptor.height == 0u || bytesPerRow == 0u) {
        return nil;
    }
    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(descriptor.pixelFormat), &fi) ||
        fi.block_bytes == 0u || fi.block_width == 0u || fi.block_height == 0u) {
        return nil;
    }
    const NSUInteger w = descriptor.width;
    const NSUInteger h = descriptor.height;
    const NSUInteger rowBlocks = (w + fi.block_width - 1u) / fi.block_width;
    const NSUInteger colBlocks = (h + fi.block_height - 1u) / fi.block_height;
    const NSUInteger minRow = rowBlocks * fi.block_bytes;
    if (bytesPerRow < minRow || colBlocks == 0u) {
        return nil;
    }
    const uint64_t minTotal = (colBlocks > 1u)
                                  ? (static_cast<uint64_t>(colBlocks - 1u) * static_cast<uint64_t>(bytesPerRow) +
                                     static_cast<uint64_t>(minRow))
                                  : static_cast<uint64_t>(minRow);
    const uint64_t bufLen = static_cast<uint64_t>([self length]);
    if (static_cast<uint64_t>(offset) > bufLen || minTotal > (bufLen - static_cast<uint64_t>(offset))) {
        return nil;
    }
    MTLTextureDescriptor *copyDesc = [descriptor copy];
    copyDesc.mipmapLevelCount = 1u;
    if (copyDesc.storageMode == MTLStorageModePrivate || copyDesc.storageMode == MTLStorageModeMemoryless) {
        copyDesc.storageMode = MTLStorageModeManaged;
    }
    id<MTLTexture> fallback = [device newTextureWithDescriptor:copyDesc];
    if (fallback) {
        const uint8_t *src = static_cast<const uint8_t *>(srcBase) + offset;
        [fallback replaceRegion:MTLRegionMake2D(0u, 0u, w, h)
                    mipmapLevel:0u
                      withBytes:src
                    bytesPerRow:bytesPerRow];
    }
    return fallback;
}

#if defined(__MAC_26_0)
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                           offset:(NSUInteger)offset
                                            error:(NSError *_Nullable *_Nullable)error API_AVAILABLE(macos(26.0)) {
    return NVMTLCreateTensorFromBuffer(self, descriptor, offset, error);
}
#endif

@end

static bool matchesSurfaceFormat(OSType fourCC, MTLPixelFormat format) {
    switch (fourCC) {
    case 'BGRA':
        return format == MTLPixelFormatBGRA8Unorm || format == MTLPixelFormatBGRA8Unorm_sRGB;
    case 'RGBA':
        return format == MTLPixelFormatRGBA8Unorm || format == MTLPixelFormatRGBA8Unorm_sRGB;
    case 'l10r':
        return format == MTLPixelFormatBGR10A2Unorm;
    case 'w30r':
        return format == static_cast<MTLPixelFormat>(554u) || format == static_cast<MTLPixelFormat>(555u);
    case 'b64a':
    case 'w40a':
        return format == static_cast<MTLPixelFormat>(552u) || format == static_cast<MTLPixelFormat>(553u);
    case 'RGhA':
        return format == MTLPixelFormatRGBA16Float;
    case 'RGfA':
        return format == MTLPixelFormatRGBA32Float;
    case '2C08':
        return format == MTLPixelFormatRG8Unorm;
    case 'L016':
        return format == MTLPixelFormatR16Unorm;
    case 'L008':
        return format == MTLPixelFormatR8Unorm || format == MTLPixelFormatR8Unorm_sRGB;
    default:
        return false;
    }
}

static bool supportsLockedSurfaceAccess(
    IOSurfaceRef surface, NSUInteger plane, MTLTextureDescriptor *desc, size_t rowPitch, size_t elementBytes) {
    if (plane != 0 ||
        IOSurfaceGetPlaneCount(surface) != 0 ||
        !IOSurfaceIsDisplayable ||
        IOSurfaceIsDisplayable(surface) ||
        !IOSurfaceGetOffsetOfPlane ||
        IOSurfaceGetOffsetOfPlane(surface, plane) != 0) {
        return false;
    }
    return desc.storageMode == MTLStorageModeManaged &&
           desc.textureType == MTLTextureType2D &&
           matchesSurfaceFormat(IOSurfaceGetPixelFormat(surface), desc.pixelFormat) &&
           desc.mipmapLevelCount == 1 &&
           desc.arrayLength == 1 &&
           desc.sampleCount == 1 &&
           desc.depth == 1 &&
           elementBytes != 0 &&
           IOSurfaceGetBytesPerElement(surface) == elementBytes &&
           IOSurfaceGetElementWidth(surface) == 1 &&
           IOSurfaceGetElementHeight(surface) == 1 &&
           desc.width == IOSurfaceGetWidth(surface) &&
           desc.height == IOSurfaceGetHeight(surface) &&
           rowPitch != 0 &&
           desc.width <= rowPitch / elementBytes &&
           desc.height <= IOSurfaceGetAllocSize(surface) / rowPitch;
}

static bool validLockedSurfaceRegion(const NVMTLTextureLayout &layout,
                                     MTLRegion region,
                                     NSUInteger level,
                                     NSUInteger slice,
                                     NSUInteger bytesPerRow,
                                     size_t elementBytes) {
    if (!elementBytes ||
        level != 0 ||
        slice != 0 ||
        region.origin.z != 0 ||
        region.size.depth != 1 ||
        region.size.width == 0 ||
        region.size.height == 0 ||
        region.origin.x >= layout.width ||
        region.size.width > layout.width - region.origin.x ||
        region.origin.y >= layout.height ||
        region.size.height > layout.height - region.origin.y) {
        return false;
    }
    if (region.size.width > SIZE_MAX / elementBytes) {
        return false;
    }
    const size_t rowBytes = region.size.width * elementBytes;
    const size_t pitch = bytesPerRow ? bytesPerRow : rowBytes;
    return region.size.height == 1 || (pitch >= rowBytes && region.size.height - 1 <= (SIZE_MAX - rowBytes) / pitch);
}

@implementation NVMTLTexture {
    __weak NVMTLDevice *_nvDevice;
    NVMTLTextureLayout _layout;
    NVMTLLinearShadowLayout _linearShadow;
    BOOL _usesLinearShadow;
    uint32_t _ticSlot;
    uint32_t _storageTicSlot;
    uint64_t _baseGpuVa;
    void *_cpuBase;
    IOSurfaceRef _surfaceRef;
    uint32_t _surfaceBpp;
    bool _usesLockedSurfaceAccess;
    NVMTLBuffer *_backingBuffer;
    NSUInteger _backingBufferOffset;
    NVMTLTexture *_parentTex;
    NVMTLHeap *_parentHeap;
    NSUInteger _heapOffset;
    BOOL _isVramBacked;
    BOOL _isDualBackedManaged;
    BOOL _isCompressedVram;
    MTLPixelFormat _ticPixelFormat;
    MTLTextureType _ticTextureType;
    uint32_t _ticBaseLevel;
    uint32_t _ticNumLevels;
    uint32_t _ticBaseSlice;
    uint32_t _ticSliceCount;
    MTLTextureSwizzleChannels _ticSwizzle;
    NVMTLTexture *_alignedRtShadowTex;
    NVMTLTexture *_xrFloatShadowTex;
    BOOL _xrShadowValid;
    uint32_t _xrLastSurfaceSeed;
    NVMTLTexture *_subRectShadowTex;
    NVMTLTexture *_depthPteBacking;
    uint64_t _subRectBackingGpuVa;
    NVMTLTextureLayout _subRectBackingLayout;
    BOOL _subRectShadowSynced;
    uint32_t _subRectLastSeed;
    BOOL _isPooledTexture;
    NVMTLPrivTexPoolSlab *_privTexPoolSlab;
    NSUInteger _privTexPoolOffset;
    NSUInteger _privTexPoolSize;
    std::atomic<bool> _privTexRetiredNow;
}

- (void)addInFlightGpuRef {
    NVMTLTexture *root = [self rootTexture];
    root->_inFlightGpuRefs.fetch_add(1, std::memory_order_acq_rel);
}
- (void)releaseInFlightGpuRef {
    NVMTLTexture *root = [self rootTexture];
    root->_inFlightGpuRefs.fetch_sub(1, std::memory_order_acq_rel);
}
- (void)markExplicitHigherMipWritten {
    NVMTLTexture *root = [self rootTexture];
    root->_explicitHigherMipWritten.store(true, std::memory_order_release);
}
- (BOOL)isGpuIdle {
    NVMTLTexture *root = [self rootTexture];
    if (root->_inFlightGpuRefs.load(std::memory_order_acquire) > 0) {
        return NO;
    }
    if (root->_surfaceRef && !nvmtlSurfaceIsGpuIdle(IOSurfaceGetID(root->_surfaceRef))) {
        return NO;
    }
    NVMTLBuffer *backing = root->_backingBuffer ? root->_backingBuffer : _backingBuffer;
    if (backing && ![backing isGpuIdle]) {
        return NO;
    }
    return YES;
}
- (BOOL)isGpuWriteIdle {
    NVMTLTexture *root = [self rootTexture];
    if (root->_inFlightWriteRefs.load(std::memory_order_acquire) > 0) {
        return NO;
    }
    if (root->_surfaceRef && !nvmtlSurfaceIsWriteIdle(IOSurfaceGetID(root->_surfaceRef))) {
        return NO;
    }
    NVMTLBuffer *backing = root->_backingBuffer ? root->_backingBuffer : _backingBuffer;
    if (backing && ![backing isGpuWriteIdle]) {
        return NO;
    }
    return YES;
}
- (BOOL)isComplete {
    if (![self isGpuIdle]) {
        return NO;
    }
    static const BOOL sHasSuper = [MTLIOAccelTexture instancesRespondToSelector:@selector(isComplete)];
    return sHasSuper ? [super isComplete] : YES;
}
- (BOOL)isWriteComplete {
    if (![self isGpuWriteIdle]) {
        return NO;
    }
    static const BOOL sHasSuper = [MTLIOAccelTexture instancesRespondToSelector:@selector(isWriteComplete)];
    return sHasSuper ? [super isWriteComplete] : YES;
}
static bool nvmtlTextureIsIdlePred(void *ctx) {
    return [(__bridge NVMTLTexture *)ctx isGpuIdle] ? true : false;
}
- (void)waitUntilComplete {
    if (![self isGpuIdle]) {
        nvmtlWaitGpuCompletionUntil(nvmtlTextureIsIdlePred, (__bridge void *)self);
    }
    static const BOOL sHasSuper = [MTLIOAccelTexture instancesRespondToSelector:@selector(waitUntilComplete)];
    if (sHasSuper) {
        [super waitUntilComplete];
    }
}

- (const NVMTLTextureLayout *)hwLayout {
    return &_layout;
}
- (const NVMTLLinearShadowLayout *)linearShadowLayout {
    return &_linearShadow;
}
- (BOOL)usesLinearShadow {
    return _usesLinearShadow;
}
- (nullable id<MTLHeap>)heap {
    return _isPooledTexture ? nil : [super heap];
}
- (BOOL)isAliasable {
    return _isPooledTexture ? NO : [super isAliasable];
}
- (void)makeAliasable {
    if (!_isPooledTexture) {
        [super makeAliasable];
    }
}
- (uint32_t)textureHandleForSlot:(uint32_t)slot {
    return slot && _ticPixelFormat == MTLPixelFormatBGR10A2Unorm ? slot | NV_TEXTURE_HANDLE_SWAP_STORE_RB : slot;
}

- (uint32_t)shaderTextureHandle {
    return [self textureHandleForSlot:_ticSlot];
}
- (uint32_t)storageTextureHandle {
    return [self textureHandleForSlot:_storageTicSlot ? _storageTicSlot : _ticSlot];
}
- (uint32_t)ticBaseLevel {
    return _ticBaseLevel;
}
- (uint32_t)ticBaseSlice {
    return _ticBaseSlice;
}
- (MTLTextureSwizzleChannels)ticSwizzle {
    return _ticSwizzle;
}
- (nullable IOSurfaceRef)surfaceRef {
    return _surfaceRef;
}
- (nullable NVMTLTexture *)subRectShadowTex {
    return _subRectShadowTex;
}
- (BOOL)isPrivTexPooled {
    return _privTexPoolSlab != nil;
}
- (void)markPrivTexPoolRetired {
    _privTexRetiredNow.store(true, std::memory_order_release);
}
- (nullable NVMTLTexture *)depthPteBacking {
    return _depthPteBacking;
}
- (uint64_t)subRectBackingGpuVa {
    return _subRectBackingGpuVa;
}
- (nullable const NVMTLTextureLayout *)subRectBackingLayout {
    return _subRectShadowTex ? &_subRectBackingLayout : nullptr;
}
- (BOOL)subRectShadowSynced {
    return _subRectShadowSynced;
}
- (void)setSubRectShadowSynced:(BOOL)synced {
    _subRectShadowSynced = synced;
}
- (uint32_t)subRectLastSeed {
    return _subRectLastSeed;
}
- (void)setSubRectLastSeed:(uint32_t)seed {
    _subRectLastSeed = seed;
}
- (nullable NVMTLTexture *)ensureAlignedRenderTargetShadowTexture {
    @synchronized(self) {
        if (_alignedRtShadowTex) {
            return _alignedRtShadowTex;
        }
        NVMTLDevice *dev = _nvDevice;
        if (!dev || !_layout.is_linear || _layout.width == 0u || _layout.height == 0u) {
            return nil;
        }
        const MTLTextureUsage needUsage =
            MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        NVMTLTexture *pooled = [dev acquireExactShadowTextureWithFormat:[self pixelFormat]
                                                                  width:_layout.width
                                                                 height:_layout.height
                                                            textureType:MTLTextureType2D
                                                              needUsage:needUsage];
        if (pooled) {
            _alignedRtShadowTex = pooled;
            return _alignedRtShadowTex;
        }
        MTLTextureDescriptor *desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:[self pixelFormat]
                                                               width:_layout.width
                                                              height:_layout.height
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = needUsage;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
        if (tex && [tex isKindOfClass:[NVMTLTexture class]]) {
            _alignedRtShadowTex = static_cast<NVMTLTexture *>(tex);
        }
        return _alignedRtShadowTex;
    }
}
- (nullable NVMTLTexture *)xrFloatShadowTex {
    return _xrFloatShadowTex;
}
- (BOOL)xrShadowValid {
    return _xrShadowValid;
}
- (void)setXrShadowValid:(BOOL)valid {
    _xrShadowValid = valid;
    if (valid && _surfaceRef) {
        _xrLastSurfaceSeed = IOSurfaceGetSeed(_surfaceRef);
    }
}
- (nullable NVMTLTexture *)ensureXrFloatShadowTexture {
    @synchronized(self) {
        if (_xrFloatShadowTex) {
            return _xrFloatShadowTex;
        }
        NVMTLDevice *dev = _nvDevice;
        if (!dev || _layout.width == 0u || _layout.height == 0u) {
            return nil;
        }
        MTLTextureDescriptor *desc = [MTLTextureDescriptor new];
        desc.textureType = [self textureType];
        desc.pixelFormat = MTLPixelFormatRGBA16Float;
        desc.width = _layout.width;
        desc.height = _layout.height;
        desc.depth = _layout.depth ? _layout.depth : 1u;
        desc.mipmapLevelCount = _layout.mip_levels ? _layout.mip_levels : 1u;
        desc.arrayLength = _layout.array_len ? _layout.array_len : 1u;
        desc.sampleCount = 1u;
        desc.storageMode = ([self storageMode] == MTLStorageModePrivate && !_surfaceRef)
                               ? MTLStorageModePrivate
                               : MTLStorageModeShared;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
        if (tex && [tex isKindOfClass:[NVMTLTexture class]]) {
            _xrFloatShadowTex = static_cast<NVMTLTexture *>(tex);
            const uint64_t selfPf = static_cast<uint64_t>([self pixelFormat]);
            if (selfPf == 554u || selfPf == 555u) {
                [_xrFloatShadowTex forceAlphaOneTicSwizzle];
            }
        }
        return _xrFloatShadowTex;
    }
}
- (void)forceAlphaOneTicSwizzle {
    _ticSwizzle.alpha = MTLTextureSwizzleOne;
    if (_nvDevice && _ticSlot != 0u) {
        [self refreshTicWithDevice:_nvDevice];
    }
}
- (void)syncCpuToXrFloatShadowIfNeeded {
    const uint64_t pf = static_cast<uint64_t>([self pixelFormat]);
    if (pf < 552u || pf > 555u) {
        return;
    }
    const uint32_t curSeed = _surfaceRef ? IOSurfaceGetSeed(_surfaceRef) : 0u;
    if (_xrShadowValid && (!_surfaceRef || curSeed == _xrLastSurfaceSeed)) {
        return;
    }
    if (!_cpuBase && !_surfaceRef) {
        return;
    }
    NVMTLTexture *shadow = [self ensureXrFloatShadowTexture];
    if (!shadow || shadow.storageMode == MTLStorageModePrivate) {
        return;
    }
    const bool is16 = (pf == 552u || pf == 553u);
    const bool isSrgb = (pf == 553u || pf == 555u);
    auto extSrgbToLin = [](float x) -> float {
        const float ax = x < 0.0f ? -x : x;
        const float mag = (ax <= 0.04045f) ? (ax / 12.92f) : __builtin_powf((ax + 0.055f) / 1.055f, 2.4f);
        return x < 0.0f ? -mag : mag;
    };
    auto f32ToF16 = [](float v) -> uint16_t {
        uint32_t bits = 0u;
        memcpy(&bits, &v, 4u);
        const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
        const uint32_t exp = (bits >> 23) & 0xffu;
        const uint32_t frac = bits & 0x7fffffu;
        if (exp == 0xffu) {
            return frac ? 0x0000u : static_cast<uint16_t>(sign | 0x7bffu);
        }
        int32_t ne = static_cast<int32_t>(exp) - 127 + 15;
        if (ne >= 31) {
            return static_cast<uint16_t>(sign | 0x7bffu);
        }
        if (ne <= 0) {
            if (ne < -10) {
                return sign;
            }
            const uint32_t sh = static_cast<uint32_t>(14 - ne);
            const uint32_t m = ((0x800000u | frac) + (1u << (sh - 1u))) >> sh;
            return static_cast<uint16_t>(sign | (m & 0x3ffu));
        }
        uint32_t m = (frac + 0x1000u) >> 13;
        if (m >= 0x400u) {
            m = 0u;
            ++ne;
            if (ne >= 31) {
                return static_cast<uint16_t>(sign | 0x7bffu);
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ne) << 10) | m);
    };
    const uint32_t levels = _layout.mip_levels ? _layout.mip_levels : 1u;
    const uint32_t slices = _layout.array_len ? _layout.array_len : 1u;
    std::vector<uint8_t> rawBuf;
    std::vector<uint16_t> f16Buf;
    for (uint32_t lvl = 0u; lvl < levels; ++lvl) {
        const uint32_t w = (_layout.width >> lvl) ? (_layout.width >> lvl) : 1u;
        const uint32_t h = (_layout.height >> lvl) ? (_layout.height >> lvl) : 1u;
        const size_t srcBpp = is16 ? 8u : 4u;
        rawBuf.resize(static_cast<size_t>(w) * h * srcBpp);
        f16Buf.resize(static_cast<size_t>(w) * h * 4u);
        for (uint32_t sl = 0u; sl < slices; ++sl) {
            [self getBytes:rawBuf.data()
               bytesPerRow:(w * srcBpp)
             bytesPerImage:0u
                fromRegion:MTLRegionMake2D(0u, 0u, w, h)
               mipmapLevel:lvl
                     slice:sl];
            const size_t n = static_cast<size_t>(w) * h;
            if (is16) {
                const uint16_t *p16 = reinterpret_cast<const uint16_t *>(rawBuf.data());
                for (size_t k = 0u; k < n; ++k) {
                    float b = (static_cast<float>(p16[k * 4u + 0u] >> 6) - 384.0f) / 510.0f;
                    float g = (static_cast<float>(p16[k * 4u + 1u] >> 6) - 384.0f) / 510.0f;
                    float r = (static_cast<float>(p16[k * 4u + 2u] >> 6) - 384.0f) / 510.0f;
                    float a = (static_cast<float>(p16[k * 4u + 3u] >> 6) - 384.0f) / 510.0f;
                    if (isSrgb) {
                        r = extSrgbToLin(r);
                        g = extSrgbToLin(g);
                        b = extSrgbToLin(b);
                    }
                    f16Buf[k * 4u + 0u] = f32ToF16(r);
                    f16Buf[k * 4u + 1u] = f32ToF16(g);
                    f16Buf[k * 4u + 2u] = f32ToF16(b);
                    f16Buf[k * 4u + 3u] = f32ToF16(a);
                }
            } else {
                const uint32_t *p32 = reinterpret_cast<const uint32_t *>(rawBuf.data());
                for (size_t k = 0u; k < n; ++k) {
                    const uint32_t px = p32[k];
                    float b = (static_cast<float>(px & 0x3ffu) - 384.0f) / 510.0f;
                    float g = (static_cast<float>((px >> 10) & 0x3ffu) - 384.0f) / 510.0f;
                    float r = (static_cast<float>((px >> 20) & 0x3ffu) - 384.0f) / 510.0f;
                    if (isSrgb) {
                        r = extSrgbToLin(r);
                        g = extSrgbToLin(g);
                        b = extSrgbToLin(b);
                    }
                    f16Buf[k * 4u + 0u] = f32ToF16(r);
                    f16Buf[k * 4u + 1u] = f32ToF16(g);
                    f16Buf[k * 4u + 2u] = f32ToF16(b);
                    f16Buf[k * 4u + 3u] = 0x3c00u;
                }
            }
            [shadow replaceRegion:MTLRegionMake2D(0u, 0u, w, h)
                      mipmapLevel:lvl
                            slice:sl
                        withBytes:f16Buf.data()
                      bytesPerRow:(w * 8u)
                    bytesPerImage:0u];
        }
    }
    _xrShadowValid = YES;
    if (_surfaceRef) {
        _xrLastSurfaceSeed = curSeed;
    }
}
- (uint64_t)textureGpuVa {
    if (_parentTex) {
        return [_parentTex textureGpuVa];
    }
    if (_depthPteBacking) {
        return [_depthPteBacking textureGpuVa];
    }
    if (_parentHeap) {
        return [_parentHeap gpuAddress] + static_cast<uint64_t>(_heapOffset);
    }
    return _baseGpuVa;
}
- (uint64_t)gpuAddress {
    return [self textureGpuVa];
}
- (BOOL)isVramBacked {
    if (_parentTex)
        return _parentTex.isVramBacked;
    if (_parentHeap)
        return _parentHeap.isVramBacked;
    return _isVramBacked;
}
- (BOOL)isDualBackedManaged {
    if (_parentTex)
        return _parentTex.isDualBackedManaged;
    if (_isDualBackedManaged)
        return YES;
    if (_backingBuffer)
        return _backingBuffer.isDualBackedManaged;
    if (_parentHeap)
        return _parentHeap.isDualBackedManaged;
    return _isDualBackedManaged;
}
- (BOOL)isCompressedVram {
    if (_parentTex)
        return _parentTex.isCompressedVram;
    if (_depthPteBacking)
        return _depthPteBacking.isCompressedVram;
    if (_parentHeap)
        return NO;
    return _isCompressedVram;
}
- (nullable NVMTLHeap *)parentHeap {
    return _parentHeap;
}
- (BOOL)isPooledTexture {
    return _isPooledTexture;
}
- (NSUInteger)heapOffset {
    return _isPooledTexture ? 0u : _heapOffset;
}
- (nullable void *)mappedCpuBase {
    return _cpuBase;
}
- (nullable id<MTLBuffer>)buffer {
    return _backingBuffer ? static_cast<id<MTLBuffer>>(_backingBuffer) : [super buffer];
}

- (NSUInteger)bufferOffset {
    return _backingBuffer ? _backingBufferOffset : [super bufferOffset];
}

- (nullable NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (nullable NVMTLTexture *)parentTexture {
    return _parentTex;
}

- (NVMTLTexture *)rootTexture {
    NVMTLTexture *cur = self;
    while (cur->_parentTex) {
        cur = cur->_parentTex;
    }
    return cur;
}

- (void)didModifyData {
    [super didModifyData];
    NVMTLTexture *root = self.rootTexture;
    if (root->_usesLinearShadow && root->_isDualBackedManaged) {
        [root notifyDirtyLinearShadowSlice:0u level:0u x:0u y:0u w:root->_layout.width h:root->_layout.height];
    }
}

- (void)markDirtyByteRangeStart:(uint64_t)start length:(uint64_t)length {
    if (length == 0u) {
        return;
    }
    NVMTLTexture *root = [self rootTexture];
    if (root != self) {
        [root markDirtyByteRangeStart:start length:length];
        return;
    }
    if (_backingBuffer && !_usesLinearShadow) {
        [_backingBuffer markDirtyRange:NSMakeRange(static_cast<NSUInteger>([self bufferOffset] + start),
                                                   static_cast<NSUInteger>(length))];
        return;
    }
    const uint64_t total = _layout.size_bytes;
    if (start >= total) {
        return;
    }
    if (length > total - start) {
        length = total - start;
    }
    if (_parentHeap && _parentHeap.isDualBackedManaged) {
        [_parentHeap markDirtyRangeStart:(static_cast<uint64_t>(_heapOffset) + start) length:length];
        return;
    }
    if (!_isDualBackedManaged) {
        return;
    }
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev notifyDirtyBufferRangeForResource:self offset:start length:length];
    }
}

- (void)notifyDirtyLinearShadowSlice:(uint32_t)slice
                               level:(uint32_t)level
                                   x:(uint32_t)x
                                   y:(uint32_t)y
                                   w:(uint32_t)w
                                   h:(uint32_t)h {
    NVMTLTexture *root = [self rootTexture];
    if (root != self) {
        [root notifyDirtyLinearShadowSlice:slice level:level x:x y:y w:w h:h];
        return;
    }
    if (!_usesLinearShadow || !_isDualBackedManaged || w == 0u || h == 0u) {
        return;
    }
    NVMTLDevice *dev = _nvDevice;
    if (!dev) {
        return;
    }
    if (slice <= 0xFFFFu &&
        level < NVMTL_MAX_MIP_LEVELS &&
        x <= 0xFFFFu &&
        y <= 0xFFFFu &&
        w <= 0xFFFFu &&
        h <= 0xFFFFu) {
        const uint32_t opcode = kNVDirtyVendorTexRectBase | (level << 16) | (slice & 0xFFFFu);
        const uint64_t payload = static_cast<uint64_t>(x) |
                                 (static_cast<uint64_t>(y) << 16) |
                                 (static_cast<uint64_t>(w) << 32) |
                                 (static_cast<uint64_t>(h) << 48);
        [dev notifyDirtyVendorCommandForResource:self opcode:opcode payload:payload];
    } else {
        [dev notifyDirtyFaceLevelsForResource:self face:(slice < 6u ? slice : 0u) levelMask:(1u << (level & 15u))];
    }
}

static MTLTextureSwizzle composeSingleSwizzle(MTLTextureSwizzleChannels parent, MTLTextureSwizzle child) {
    switch (child) {
    case MTLTextureSwizzleZero:
        return MTLTextureSwizzleZero;
    case MTLTextureSwizzleOne:
        return MTLTextureSwizzleOne;
    case MTLTextureSwizzleRed:
        return parent.red;
    case MTLTextureSwizzleGreen:
        return parent.green;
    case MTLTextureSwizzleBlue:
        return parent.blue;
    case MTLTextureSwizzleAlpha:
        return parent.alpha;
    default:
        return child;
    }
}

static MTLTextureSwizzleChannels composeSwizzleChannels(MTLTextureSwizzleChannels parent,
                                                        MTLTextureSwizzleChannels child) {
    MTLTextureSwizzleChannels out {
        composeSingleSwizzle(parent, child.red),
        composeSingleSwizzle(parent, child.green),
        composeSingleSwizzle(parent, child.blue),
        composeSingleSwizzle(parent, child.alpha),
    };
    return out;
}

- (void)registerTicWithDevice:(NVMTLDevice *)device
                  pixelFormat:(MTLPixelFormat)fmt
                  textureType:(MTLTextureType)texType
                    baseLevel:(uint32_t)baseLevel
                    numLevels:(uint32_t)numLevels
                    baseSlice:(uint32_t)baseSlice
                   sliceCount:(uint32_t)sliceCount
                      swizzle:(MTLTextureSwizzleChannels)swizzle {
    _ticPixelFormat = fmt;
    _ticTextureType = texType;
    _ticBaseLevel = baseLevel;
    _ticNumLevels = numLevels;
    _ticBaseSlice = baseSlice;
    _ticSliceCount = sliceCount;
    _ticSwizzle = swizzle;

    NVMTLTicDesc tic {};
    if (texType == MTLTextureTypeTextureBuffer || (_layout.is_linear && texType == MTLTextureType1D)) {
        if (nvmtl_buffer_pack_tic(device.hwInfo, _baseGpuVa, static_cast<uint64_t>(fmt), _layout.width, &tic)) {
            _ticSlot = [device allocTicSlotWithDescriptor:&tic];
            if (_ticSlot != 0u) {
                [device registerTexture:self forTicSlot:_ticSlot];
            }
        }
        return;
    }

    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = static_cast<uint64_t>(fmt);
    if (_layout.dim == NVMTL_TEX_DIM_3D && (texType == MTLTextureType2D || texType == MTLTextureType2DArray)) {
        view.view_type = NVMTL_VIEW_3D_SLICED;
    } else {
        view.view_type = toHwViewType(texType);
    }
    view.storage_access = false;
    view.base_level = baseLevel;
    view.num_levels = numLevels;
    view.base_array_layer = baseSlice;
    view.array_len = sliceCount;
    view.swizzle[0] = toHwSwizzle(swizzle.red);
    view.swizzle[1] = toHwSwizzle(swizzle.green);
    view.swizzle[2] = toHwSwizzle(swizzle.blue);
    view.swizzle[3] = toHwSwizzle(swizzle.alpha);
    view.min_lod_clamp = 0.0f;

    if (nvmtl_texture_pack_tic(device.hwInfo, &_layout, &view, _baseGpuVa, &tic)) {
        _ticSlot = [device allocTicSlotWithDescriptor:&tic];
        if (_ticSlot != 0u) {
            [device registerTexture:self forTicSlot:_ticSlot];
        }
    }
    if (_layout.sample_count > 1u && _layout.dim == NVMTL_TEX_DIM_2D) {
        NVMTLTextureViewDesc stView = view;
        stView.storage_access = true;
        stView.base_level = 0u;
        stView.num_levels = 1u;
        NVMTLTicDesc stTic {};
        if (nvmtl_texture_pack_tic(device.hwInfo, &_layout, &stView, _baseGpuVa, &stTic)) {
            _storageTicSlot = [device allocTicSlotWithDescriptor:&stTic];
        }
    }
}

- (void)refreshTicWithDevice:(NVMTLDevice *)device {
    if (!device || _ticSlot == 0u) {
        return;
    }
    NVMTLTicDesc tic {};
    if (_ticTextureType == MTLTextureTypeTextureBuffer || (_layout.is_linear && _ticTextureType == MTLTextureType1D)) {
        if (nvmtl_buffer_pack_tic(
                device.hwInfo, [self textureGpuVa], static_cast<uint64_t>(_ticPixelFormat), _layout.width, &tic)) {
            [device updateTicSlot:_ticSlot descriptor:&tic];
        }
        return;
    }

    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = static_cast<uint64_t>(_ticPixelFormat);
    if (_layout.dim == NVMTL_TEX_DIM_3D &&
        (_ticTextureType == MTLTextureType2D || _ticTextureType == MTLTextureType2DArray)) {
        view.view_type = NVMTL_VIEW_3D_SLICED;
    } else {
        view.view_type = toHwViewType(_ticTextureType);
    }
    view.storage_access = false;
    view.base_level = _ticBaseLevel;
    view.num_levels = _ticNumLevels;
    view.base_array_layer = _ticBaseSlice;
    view.array_len = _ticSliceCount;
    view.swizzle[0] = toHwSwizzle(_ticSwizzle.red);
    view.swizzle[1] = toHwSwizzle(_ticSwizzle.green);
    view.swizzle[2] = toHwSwizzle(_ticSwizzle.blue);
    view.swizzle[3] = toHwSwizzle(_ticSwizzle.alpha);
    view.min_lod_clamp = 0.0f;

    if (nvmtl_texture_pack_tic(device.hwInfo, &_layout, &view, [self textureGpuVa], &tic)) {
        [device updateTicSlot:_ticSlot descriptor:&tic];
    }
    if (_storageTicSlot != 0u && _layout.sample_count > 1u && _layout.dim == NVMTL_TEX_DIM_2D) {
        NVMTLTextureViewDesc stView = view;
        stView.storage_access = true;
        stView.base_level = 0u;
        stView.num_levels = 1u;
        NVMTLTicDesc stTic {};
        if (nvmtl_texture_pack_tic(device.hwInfo, &_layout, &stView, [self textureGpuVa], &stTic)) {
            [device updateTicSlot:_storageTicSlot descriptor:&stTic];
        }
    }
}

static BOOL canUseCompressedVramTexture(NVMTLDevice *device,
                                        MTLTextureDescriptor *descriptor,
                                        const NVMTLTextureLayout &layout,
                                        BOOL allowManagedLinearShadow) {
    static constexpr uint64_t kMinCompressibleBytes = 65536ull;
    if (!device ||
        !descriptor ||
        !device.compressionSupported ||
        layout.is_linear ||
        layout.size_bytes < kMinCompressibleBytes) {
        return NO;
    }
    (void)allowManagedLinearShadow;
    const MTLStorageMode mode = descriptor.storageMode;
    if (mode != MTLStorageModePrivate) {
        return NO;
    }
    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(device.hwInfo, layout.mtl_pixel_format, &fi) ||
        fi.is_compressed ||
        fi.block_width != 1u ||
        fi.block_height != 1u) {
        return NO;
    }
    // Reject MTLTextureUsageUnknown (0), PixelFormatView, and ShaderWrite across ALL formats (including depth/stencil)
    // so Ada CBC metadata cannot be corrupted by incompatible views or SM SUST stores.
    const MTLTextureUsage usage = descriptor.usage;
    if (usage == MTLTextureUsageUnknown || ((usage & (MTLTextureUsagePixelFormatView | MTLTextureUsageShaderWrite)) != 0u)) {
        return NO;
    }
    const BOOL isDs = (fi.is_depth || fi.is_stencil);
    const BOOL isRenderColor = (!isDs && (usage & MTLTextureUsageRenderTarget) != 0u);
    if (!isDs && !isRenderColor) {
        return NO;
    }
    // On Turing/Ampere/Ada (SM < 100), enable 1-mip 2D single-sample color compression by default
    // for non-WindowServer processes at >= 256 KiB (keeping small transient RTs in the private pool
    // and multi-mip/View/ShaderWrite targets uncompressed). WindowServer stays opt-in via
    // NVMTL_WS_COLOR_COMPRESSION=1; NVMTL_COLOR_COMPRESSION=0 disables globally, =1 uses 64 KiB floor.
    if (device.hwInfo->sm < 100u && isRenderColor && layout.sample_count > 1u) {
        return NO;
    }
    if (device.hwInfo->sm < 100u && isRenderColor && layout.sample_count <= 1u) {
        static const uint64_t sColorCompMinBytes = []() -> uint64_t {
            const char *e = getenv("NVMTL_COLOR_COMPRESSION");
            if (e != nullptr && e[0] == '0') {
                return UINT64_MAX;
            }
            const char *prog = getprogname();
            if (prog != nullptr && strcmp(prog, "WindowServer") == 0) {
                const char *ws = getenv("NVMTL_WS_COLOR_COMPRESSION");
                if (ws == nullptr || ws[0] != '1') {
                    return UINT64_MAX;
                }
                return (e != nullptr && e[0] == '1') ? 65536ull : (256ull * 1024ull);
            }
            if (e != nullptr && e[0] == '1') {
                return 65536ull;
            }
            return 256ull * 1024ull;
        }();
        if (layout.size_bytes < sColorCompMinBytes ||
            layout.dim != NVMTL_TEX_DIM_2D ||
            layout.mip_levels != 1u ||
            layout.array_len != 1u ||
            fi.rt_format == 0u ||
            layout.mtl_pixel_format == 31u ||
            layout.mtl_pixel_format == NVMTL_PIXEL_FORMAT_ARGB8_UNORM ||
            (layout.mtl_pixel_format >= 552u && layout.mtl_pixel_format <= 555u)) {
            return NO;
        }
    }
    // Turing/Ampere/Ada use GENERIC_MEMORY_COMPRESSIBLE for color and Depth32Float,
    // and RM-selected NVOS32_TYPE_DEPTH compressible PTE kinds for Z16/Z24S8/Z32FS8/S8;
    // Blackwell uses GENERIC_MEMORY_COMPRESSIBLE for all formats.
    if (device.hwInfo->sm < 100u &&
        (fi.is_stencil || (fi.is_depth && descriptor.pixelFormat != MTLPixelFormatDepth32Float)) &&
        depthResFlagForPixelFormat(descriptor.pixelFormat) == 0u) {
        return NO;
    }
    return YES;
}

static void fillLinearShadowArgs(NVAccelNewTextureResourceArgs &extArgs,
                                 const NVMTLTextureLayout &layout,
                                 const NVMTLLinearShadowLayout &linearShadow,
                                 uint64_t baseOffset) {
    extArgs.header.nvFlags |= kNVResFlagLinearShadow;
    extArgs.linearShadow.tiledArrayStrideBytes = layout.array_stride_bytes;
    extArgs.linearShadow.linearSliceStrideBytes = baseOffset + linearShadow.slice_stride_bytes;
    extArgs.linearShadow.bpp = linearShadow.bpp;
    extArgs.linearShadow.mipLevels = static_cast<uint16_t>(linearShadow.mip_levels);
    extArgs.linearShadow.arrayLen = static_cast<uint16_t>(linearShadow.array_len);
    extArgs.linearShadow.blockWidth = linearShadow.block_width;
    extArgs.linearShadow.blockHeight = linearShadow.block_height;
    extArgs.linearShadow.is3D = linearShadow.is_3d ? 1u : 0u;
    for (uint32_t l = 0u; l < linearShadow.mip_levels; ++l) {
        NVTexLinearLevelInfo &lv = extArgs.linearShadow.levels[l];
        lv.tiledOffsetBytes = layout.levels[l].offset_bytes;
        lv.linearOffsetBytes = baseOffset + linearShadow.level_offset_bytes[l];
        lv.tiledRowStrideBytes = layout.levels[l].row_stride_bytes;
        lv.linearRowPitch = linearShadow.level_row_pitch[l];
        lv.linearSliceStrideBytes = linearShadow.level_slice_stride_bytes[l];
        lv.widthEl = linearShadow.level_width_el[l];
        lv.heightEl = linearShadow.level_height_el[l];
        lv.depthEl = linearShadow.level_depth_el[l];
        lv.yLog2 = layout.levels[l].y_log2;
        lv.zLog2 = layout.levels[l].z_log2;
        lv.blackwellGobKind = nvmtl_texture_level_bw_gob_kind(&layout, l);
    }
}

static BOOL validateTextureDescriptorForDevice(MTLTextureDescriptor *descriptor, NVMTLDevice *device) {
    if (!descriptor || !device || descriptor.storageMode == MTLStorageModeMemoryless) {
        return NO;
    }
    SEL sel = sel_registerName("validateWithDevice:");
    return ![descriptor respondsToSelector:sel] ||
           reinterpret_cast<BOOL (*)(id, SEL, id)>(objc_msgSend)(descriptor, sel, device);
}

+ (BOOL)isDescriptorEligibleForPrivatePool:(MTLTextureDescriptor *)descriptor
                                    device:(NVMTLDevice *)device
                                   outSize:(NSUInteger *)outSize
                                  outAlign:(NSUInteger *)outAlign {
    if (!descriptor || !device || descriptor.storageMode != MTLStorageModePrivate) {
        return NO;
    }
    const uint64_t vramBytes = device.hwInfo ? device.hwInfo->vram_bytes : 0ull;
    const uint64_t kMaxPooledPrivTexBytes =
        (vramBytes >= (12ull << 30)) ? (68ull << 20)
                                     : ((vramBytes > (4ull << 30)) ? (36ull << 20) : (16ull << 20));
    if (descriptor.sampleCount > 1u) {
        return NO;
    }
    const uint64_t pf = static_cast<uint64_t>(descriptor.pixelFormat);
    if (pf >= 552u && pf <= 555u) {
        return NO;
    }
    if (!validateTextureDescriptorForDevice(descriptor, device)) {
        return NO;
    }
    NVMTLTextureDesc td {};
    td.mtl_pixel_format = pf;
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    const uint32_t faces =
        (descriptor.textureType == MTLTextureTypeCube || descriptor.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    td.array_len = static_cast<uint32_t>((descriptor.arrayLength ? descriptor.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    td.sample_count = 1u;
    td.linear = false;

    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout) ||
        layout.size_bytes == 0u ||
        layout.size_bytes > kMaxPooledPrivTexBytes ||
        layout.is_linear ||
        layout.has_separate_stencil) {
        return NO;
    }
    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(device.hwInfo, pf, &fi) || fi.is_compressed || fi.is_depth || fi.is_stencil) {
        return NO;
    }
    if (depthResFlagForPixelFormat(descriptor.pixelFormat) != 0u ||
        canUseCompressedVramTexture(device, descriptor, layout, NO)) {
        return NO;
    }
    if (outSize) {
        *outSize = static_cast<NSUInteger>(layout.size_bytes);
    }
    if (outAlign) {
        *outAlign = layout.align_bytes ? static_cast<NSUInteger>(layout.align_bytes) : 256u;
    }
    return YES;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLTextureDescriptor *)descriptor {
    if (!device || !descriptor) {
        return nil;
    }
    if (!validateTextureDescriptorForDevice(descriptor, device)) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    uint32_t faces =
        (descriptor.textureType == MTLTextureTypeCube || descriptor.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    td.array_len = static_cast<uint32_t>((descriptor.arrayLength ? descriptor.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    td.sample_count = static_cast<uint32_t>(descriptor.sampleCount ? descriptor.sampleCount : 1u);
    td.linear = false;

    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        return nil;
    }

    BOOL isPrivate = (descriptor.storageMode == MTLStorageModePrivate);
    BOOL isManaged = (descriptor.storageMode == MTLStorageModeManaged);
    BOOL useVidMem = (isPrivate || isManaged);

    BOOL canLinearShadow = NO;
    NVMTLLinearShadowLayout linearShadow {};
    if (isManaged &&
        !layout.is_linear &&
        !layout.has_separate_stencil &&
        (layout.dim == NVMTL_TEX_DIM_2D || layout.dim == NVMTL_TEX_DIM_3D) &&
        layout.sample_count <= 1u &&
        layout.mip_levels >= 1u &&
        layout.mip_levels <= NVMTL_MAX_MIP_LEVELS &&
        layout.array_len >= 1u) {
        NVMTLFormatInfo fi {};
        if (nvmtl_format_lookup_for_device(device.hwInfo, layout.mtl_pixel_format, &fi) &&
            (!fi.is_depth || !fi.is_stencil || fi.block_bytes == 4u) &&
            (fi.block_width == 1u || fi.block_width == 2u || fi.block_width == 4u) &&
            (fi.block_height == 1u || fi.block_height == 4u) &&
            (fi.block_bytes == 1u ||
             fi.block_bytes == 2u ||
             fi.block_bytes == 4u ||
             fi.block_bytes == 8u ||
             fi.block_bytes == 16u)) {
            const bool is3D = (layout.dim == NVMTL_TEX_DIM_3D);
            const uint32_t bw = fi.block_width;
            const uint32_t bh = fi.block_height;
            linearShadow.bpp = fi.block_bytes;
            linearShadow.mip_levels = layout.mip_levels;
            linearShadow.array_len = is3D ? 1u : layout.array_len;
            linearShadow.block_width = static_cast<uint8_t>(bw);
            linearShadow.block_height = static_cast<uint8_t>(bh);
            linearShadow.is_3d = is3D;
            uint64_t cursor = 0ull;
            bool layoutOk = true;
            for (uint32_t l = 0u; l < layout.mip_levels; ++l) {
                uint32_t mw = layout.width >> l;
                uint32_t mh = layout.height >> l;
                uint32_t md = is3D ? (layout.depth >> l) : 1u;
                if (mw == 0u)
                    mw = 1u;
                if (mh == 0u)
                    mh = 1u;
                if (md == 0u)
                    md = 1u;
                const uint32_t wEl = (mw + bw - 1u) / bw;
                const uint32_t hEl = (mh + bh - 1u) / bh;
                if (wEl > 0xFFFFu || hEl > 0xFFFFu || md > 0xFFFFu) {
                    layoutOk = false;
                    break;
                }
                const uint32_t pitch = (wEl * fi.block_bytes + 63u) & ~63u;
                const uint64_t sliceBytes64 = (static_cast<uint64_t>(pitch) * hEl + 255ull) & ~255ull;
                if (sliceBytes64 == 0ull || sliceBytes64 > 0xFFFFFFFFull) {
                    layoutOk = false;
                    break;
                }
                linearShadow.level_offset_bytes[l] = cursor;
                linearShadow.level_row_pitch[l] = pitch;
                linearShadow.level_slice_stride_bytes[l] = static_cast<uint32_t>(sliceBytes64);
                linearShadow.level_width_el[l] = static_cast<uint16_t>(wEl);
                linearShadow.level_height_el[l] = static_cast<uint16_t>(hEl);
                linearShadow.level_depth_el[l] = static_cast<uint16_t>(md);
                cursor += sliceBytes64 * static_cast<uint64_t>(md);
            }
            linearShadow.slice_stride_bytes = cursor;
            linearShadow.total_bytes = cursor * static_cast<uint64_t>(linearShadow.array_len);
            if (layoutOk && linearShadow.total_bytes > 0ull) {
                canLinearShadow = YES;
            }
        }
    }

    const BOOL reqCompressed = (useVidMem && canUseCompressedVramTexture(device, descriptor, layout, canLinearShadow));
    const uint64_t pageMask = reqCompressed ? 65535ull : 4095ull;
    if (layout.size_bytes > UINT64_MAX - pageMask) {
        return nil;
    }
    const uint64_t vidAlignedSize = useVidMem ? ((layout.size_bytes + pageMask) & ~pageMask) : 0ull;
    const uint64_t sysRawSize = canLinearShadow ? linearShadow.total_bytes : layout.size_bytes;
    const uint64_t sysAlignedSize =
        useVidMem ? (isManaged ? pageAlign4K(sysRawSize) : vidAlignedSize) : pageAlign4K(sysRawSize);
    const uint32_t depthFlag = useVidMem ? depthResFlagForPixelFormat(descriptor.pixelFormat) : 0u;
    const BOOL useVendorExt = (reqCompressed || canLinearShadow || depthFlag != 0u);

    NVAccelNewTextureResourceArgs extArgs {};
    extArgs.header.base.data.type = useVidMem ? 0x40u : 0x00u;
    extArgs.header.base.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    extArgs.header.base.data.plane_width = static_cast<uint16_t>(layout.width);
    extArgs.header.base.data.plane_height = static_cast<uint16_t>(layout.height);
    extArgs.header.base.data.plane_pitch =
        canLinearShadow ? linearShadow.level_row_pitch[0] : layout.levels[0].row_stride_bytes;
    extArgs.header.base.data.version_tag = 1u;
    extArgs.header.base.data.virtual_size = useVidMem ? vidAlignedSize : sysAlignedSize;
    extArgs.header.base.data.resident_size = sysAlignedSize;
    uint32_t argsSize = sizeof(extArgs.header.base);
    if (useVendorExt) {
        extArgs.header.nvMagic = kNVResArgsMagic;
        if (reqCompressed) {
            extArgs.header.nvFlags |= kNVResFlagCompressed;
        }
        extArgs.header.nvFlags |= depthFlag;
        argsSize = sizeof(extArgs.header);
        if (canLinearShadow) {
            fillLinearShadowArgs(extArgs, layout, linearShadow, 0u);
            argsSize = sizeof(extArgs);
        }
    }

    self = [super initWithDevice:device
                      descriptor:descriptor
                      sysMemSize:static_cast<NSUInteger>(sysAlignedSize)
                  sysMemRowBytes:extArgs.header.base.data.plane_pitch
                      vidMemSize:(useVidMem ? static_cast<NSUInteger>(vidAlignedSize) : 0u)vidMemRowBytes
                                :(useVidMem ? layout.levels[0].row_stride_bytes : 0u)args:&extArgs.header.base
                        argsSize:argsSize];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _isVramBacked = useVidMem;
    _isDualBackedManaged = (isManaged && useVidMem);
    _baseGpuVa = [super gpuAddress];
    if (_isDualBackedManaged) {
        (void)[device ensureDirtyRingReady];
        if (canLinearShadow) {
            _linearShadow = linearShadow;
            _usesLinearShadow = YES;
        }
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = resolveIOAccelResourceRef(self);
    if (reqCompressed && resRef && abi->resourceGetInfo) {
        NVResourceInfoReturn info {};
        if (abi->resourceGetInfo(resRef, &info, sizeof(info)) &&
            info.magic == kNVResInfoMagic &&
            (info.flags & kNVResInfoFlagCompressed) != 0u) {
            _isCompressedVram = YES;
        }
    }
    if (!isPrivate) {
        if ([self respondsToSelector:@selector(virtualAddress)]) {
            _cpuBase = [self virtualAddress];
        }
        if (!_cpuBase && resRef && abi->resourceGetDataBytes) {
            _cpuBase = abi->resourceGetDataBytes(resRef);
        }
    }
    if (_baseGpuVa == 0u && resRef && abi->resourceGetGpuVa) {
        _baseGpuVa = abi->resourceGetGpuVa(resRef);
    }

    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:_layout.mip_levels
                      baseSlice:0u
                     sliceCount:_layout.array_len
                        swizzle:descriptor.swizzle];
    return self;
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(NVMTLDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor
                         isVramBacked:(BOOL)isVramBacked {
    return [self initWithHeap:heap
                     resource:resource
                       offset:offset
                       length:length
                       device:device
                   descriptor:descriptor
                 isVramBacked:isVramBacked
                       pooled:NO
                  privTexSlab:nil
                   poolOffset:0u
                     poolSize:0u];
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(NVMTLDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor
                         isVramBacked:(BOOL)isVramBacked
                               pooled:(BOOL)pooled
                          privTexSlab:(nullable NVMTLPrivTexPoolSlab *)privTexSlab
                           poolOffset:(NSUInteger)poolOffset
                             poolSize:(NSUInteger)poolSize {
    if (!heap || !resource || !device || !descriptor) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    uint32_t faces =
        (descriptor.textureType == MTLTextureTypeCube || descriptor.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    td.array_len = static_cast<uint32_t>((descriptor.arrayLength ? descriptor.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    td.sample_count = static_cast<uint32_t>(descriptor.sampleCount ? descriptor.sampleCount : 1u);
    td.linear = false;

    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        return nil;
    }

    self = [super initWithHeap:heap resource:resource offset:offset length:length device:device descriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _parentHeap = heap;
    _heapOffset = offset;
    _isPooledTexture = pooled;
    _privTexPoolSlab = privTexSlab;
    _privTexPoolOffset = poolOffset;
    _privTexPoolSize = poolSize;
    _isVramBacked = isVramBacked;
    _isDualBackedManaged = heap.isDualBackedManaged;
    if (!layout.is_linear && isVramBacked && device.hwInfo->sm < 100u &&
        depthResFlagForPixelFormat(descriptor.pixelFormat) != 0u) {
        // Turing/Ampere/Ada ZROP forbids Z16/Z24S8/Z32FS8/S8 on GENERIC_MEMORY PTEs.
        // Allocate a dedicated RM depth-PTE-kind backing while preserving heap ownership.
        MTLTextureDescriptor *backingDesc = [descriptor copy];
        backingDesc.storageMode = MTLStorageModePrivate;
        NVMTLTexture *backing = [[NVMTLTexture alloc] initWithDevice:device descriptor:backingDesc];
        if (!backing) {
            return nil;
        }
        _depthPteBacking = backing;
        _isCompressedVram = backing.isCompressedVram;
        _baseGpuVa = [backing textureGpuVa];
        [heap registerDepthPteBacking:backing];
    } else {
        _baseGpuVa = [heap gpuAddress] + static_cast<uint64_t>(offset);
    }

    if (descriptor.storageMode != MTLStorageModePrivate) {
        void *heapCpu = heap.backingCpuBase;
        if (heapCpu) {
            _cpuBase = static_cast<uint8_t *>(heapCpu) + offset;
        } else if ([self respondsToSelector:@selector(virtualAddress)]) {
            _cpuBase = [self virtualAddress];
        }
    }

    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:_layout.mip_levels
                      baseSlice:0u
                     sliceCount:_layout.array_len
                        swizzle:descriptor.swizzle];
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                  plane:(NSUInteger)plane {
    if (!device || !descriptor || !iosurface) {
        return nil;
    }
    if (!validateTextureDescriptorForDevice(descriptor, device)) {
        return nil;
    }

    const size_t planes = IOSurfaceGetPlaneCount(iosurface);
    if (planes ? plane >= planes : plane != 0u) {
        return nil;
    }
    const size_t rowBytes =
        planes ? IOSurfaceGetBytesPerRowOfPlane(iosurface, plane) : IOSurfaceGetBytesPerRow(iosurface);
    if (!rowBytes || rowBytes > UINT32_MAX) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = 1u;
    td.array_len = 1u;
    td.mip_levels = 1u;
    td.sample_count = 1u;
    td.linear = true;
    td.explicit_row_stride_bytes = static_cast<uint32_t>(rowBytes);

    NVMTLTextureLayout layout {};
    bool needsLinearSubRectShadow = false;
    bool requireLinearSubRectShadow = false;
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        NVMTLFormatInfo linFi {};
        if ((rowBytes & 0x1fu) != 0u &&
            nvmtl_format_lookup_for_device(device.hwInfo, td.mtl_pixel_format, &linFi) &&
            !linFi.is_compressed &&
            !linFi.is_depth &&
            !linFi.is_stencil &&
            linFi.block_width == 1u &&
            linFi.block_height == 1u &&
            linFi.block_bytes > 0u &&
            rowBytes >= static_cast<size_t>(td.width) * linFi.block_bytes) {
            memset(&layout, 0, sizeof(layout));
            layout.mtl_pixel_format = td.mtl_pixel_format;
            layout.pipe_format = linFi.pipe_format;
            layout.dim = NVMTL_TEX_DIM_2D;
            layout.width = td.width;
            layout.height = td.height;
            layout.depth = 1u;
            layout.array_len = 1u;
            layout.mip_levels = 1u;
            layout.sample_count = 1u;
            layout.is_linear = true;
            layout.levels[0].row_stride_bytes = static_cast<uint32_t>(rowBytes);
            layout.size_bytes = static_cast<uint64_t>(rowBytes) * td.height;
            layout.array_stride_bytes = layout.size_bytes;
            needsLinearSubRectShadow = true;
            requireLinearSubRectShadow = true;
        } else {
            return nil;
        }
    }

    size_t surfAlloc = IOSurfaceGetAllocSize(iosurface);
    uint64_t minSize = (surfAlloc > layout.size_bytes) ? static_cast<uint64_t>(surfAlloc) : layout.size_bytes;
    uint64_t alignedSize = (minSize + 4095ull) & ~4095ull;
    IOAccelNewResourceArgs args {};
    args.data.type = 0x82u;
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = static_cast<uint32_t>(rowBytes);
    args.data.version_tag = 1u;
    args.data.surface_id = IOSurfaceGetID(iosurface);
    args.data.surface_plane = static_cast<uint32_t>(plane);
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    self = [super initWithDevice:device
                      descriptor:descriptor
                       iosurface:iosurface
                           plane:plane
                           field:0u
                            args:&args
                        argsSize:sizeof(args)];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    CFRetain(iosurface);
    _surfaceRef = iosurface;
    _baseGpuVa = [super gpuAddress];

    NVMTLFormatInfo fi {};
    bool hasFlatColorFi = false;
    if (nvmtl_format_lookup(static_cast<uint64_t>(descriptor.pixelFormat), &fi) &&
        !fi.is_compressed &&
        fi.block_width == 1u &&
        fi.block_height == 1u) {
        _surfaceBpp = fi.block_bytes;
        hasFlatColorFi = (!fi.is_depth && !fi.is_stencil && _surfaceBpp > 0u);
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = resolveIOAccelResourceRef(self);
    if (_baseGpuVa == 0u && resRef && abi && abi->resourceGetGpuVa) {
        _baseGpuVa = abi->resourceGetGpuVa(resRef);
    }
    if (resRef && abi && abi->resourceGetInfo) {
        NVResourceInfoReturn info {};
        if (abi->resourceGetInfo(resRef, &info, sizeof(info)) &&
            info.magic == kNVResInfoMagic &&
            (info.flags & kNVResInfoFlagVram) != 0u &&
            (info.flags & kNVResInfoFlagBlockLinear) != 0u) {
            const uint32_t infoTiledStride = info.reserved[0];
            const uint8_t infoYLog2 = static_cast<uint8_t>(info.reserved[1] & 0xFFu);
            const uint8_t infoZLog2 = static_cast<uint8_t>((info.reserved[1] >> 8) & 0xFFu);
            const uint8_t infoBwGobKind = static_cast<uint8_t>((info.reserved[1] >> 16) & 0xFFu);
            const uint32_t infoBpp = (info.reserved[1] >> 24) & 0xFFu;
            const uint32_t infoW = info.reserved[2];
            const uint32_t infoH = info.reserved[3];

            NVMTLTextureDesc blTd = td;
            blTd.linear = false;
            blTd.explicit_row_stride_bytes = 0u;
            NVMTLTextureLayout blLayout {};
            const bool validSubDims = (_surfaceBpp == infoBpp &&
                                       td.width > 0u &&
                                       td.height > 0u &&
                                       td.width <= infoW &&
                                       td.height <= infoH);
            if (validSubDims &&
                nvmtl_texture_layout_init(device.hwInfo, &blTd, &blLayout) &&
                !blLayout.is_linear &&
                blLayout.levels[0].y_log2 == infoYLog2 &&
                blLayout.levels[0].z_log2 == infoZLog2 &&
                blLayout.levels[0].row_stride_bytes == infoTiledStride &&
                nvmtl_texture_level_bw_gob_kind(&blLayout, 0u) == infoBwGobKind &&
                pageAlign4K(blLayout.size_bytes) <= info.sizeBytes) {
                _layout = blLayout;
                _usesLockedSurfaceAccess = (td.width == infoW && td.height == infoH) &&
                                           rowBytes == info.reserved[4] &&
                                           supportsLockedSurfaceAccess(iosurface, plane, descriptor, rowBytes, infoBpp);
                _isVramBacked = YES;
                _isCompressedVram = ((info.flags & kNVResInfoFlagCompressed) != 0u);
                needsLinearSubRectShadow = false;
            } else if (validSubDims && _baseGpuVa != 0u) {
                NVMTLTextureDesc backingTd = blTd;
                backingTd.width = infoW;
                backingTd.height = infoH;
                NVMTLTextureLayout backingLayout {};
                if (nvmtl_texture_layout_init(device.hwInfo, &backingTd, &backingLayout) &&
                    !backingLayout.is_linear &&
                    backingLayout.levels[0].y_log2 == infoYLog2 &&
                    backingLayout.levels[0].z_log2 == infoZLog2 &&
                    backingLayout.levels[0].row_stride_bytes == infoTiledStride &&
                    nvmtl_texture_level_bw_gob_kind(&backingLayout, 0u) == infoBwGobKind &&
                    pageAlign4K(backingLayout.size_bytes) <= info.sizeBytes) {
                    MTLTextureDescriptor *shDesc = [descriptor copy];
                    shDesc.storageMode = MTLStorageModePrivate;
                    shDesc.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    shDesc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    shDesc.allowGPUOptimizedContents = NO;
                    shDesc.swizzle = MTLTextureSwizzleChannelsDefault;
                    shDesc.usage = (shDesc.usage ? shDesc.usage : (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead)) |
                                   MTLTextureUsagePixelFormatView;
                    NVMTLTexture *shadow = nil;
                    if (shDesc.textureType == MTLTextureType2D && shDesc.mipmapLevelCount <= 1u &&
                        shDesc.arrayLength <= 1u && shDesc.sampleCount <= 1u) {
                        shadow = [device acquireExactShadowTextureWithFormat:shDesc.pixelFormat
                                                                       width:static_cast<uint32_t>(shDesc.width)
                                                                      height:static_cast<uint32_t>(shDesc.height)
                                                                 textureType:MTLTextureType2D
                                                                   needUsage:shDesc.usage];
                    }
                    if (!shadow) {
                        id<MTLTexture> pooled = [device newTextureWithDescriptor:shDesc];
                        if (pooled && [pooled isKindOfClass:[NVMTLTexture class]]) {
                            shadow = static_cast<NVMTLTexture *>(pooled);
                        }
                    }
                    if (shadow && shadow.hwLayout && !shadow.hwLayout->is_linear && shadow.textureGpuVa != 0u) {
                        _subRectShadowTex = shadow;
                        _subRectBackingGpuVa = _baseGpuVa;
                        _subRectBackingLayout = backingLayout;
                        _baseGpuVa = shadow.textureGpuVa;
                        _layout = *shadow.hwLayout;
                        _usesLockedSurfaceAccess = false;
                        _isVramBacked = shadow.isVramBacked;
                        _isCompressedVram = shadow.isCompressedVram;
                        _subRectShadowSynced = NO;
                        _subRectLastSeed = 0u;
                        needsLinearSubRectShadow = false;
                    } else {
                        return nil;
                    }
                } else {
                    return nil;
                }
            } else {
                return nil;
            }
        }
    }
    if (!needsLinearSubRectShadow &&
        !_isVramBacked &&
        !_subRectShadowTex &&
        layout.is_linear &&
        hasFlatColorFi &&
        (descriptor.usage & MTLTextureUsageShaderWrite) != 0u) {
        // Multi-planar YUV and sysmem-only IOSurfaces remain pitch-linear in SYS_COH host memory.
        // Strided shader writes (e.g. VideoToolbox's 4x2-pixel-per-thread VTMTSComputeFunction to
        // x420/xf20/420f/420v) trigger uncoalesced partial-sector PCIe write-through storms (~50 ms
        // for 720p x420) and can stall concurrent NVDEC decode. Shadow into a pooled block-linear
        // VRAM texture and flush back via Copy Engine.
        needsLinearSubRectShadow = true;
    }
    if (needsLinearSubRectShadow) {
        if (_baseGpuVa == 0u) {
            if (requireLinearSubRectShadow) {
                return nil;
            }
        } else {
            MTLTextureDescriptor *shDesc = [descriptor copy];
            shDesc.storageMode = MTLStorageModePrivate;
            shDesc.cpuCacheMode = MTLCPUCacheModeDefaultCache;
            shDesc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            shDesc.allowGPUOptimizedContents = NO;
            shDesc.swizzle = MTLTextureSwizzleChannelsDefault;
            shDesc.usage = (shDesc.usage ? shDesc.usage : (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead)) |
                           MTLTextureUsagePixelFormatView;
            NVMTLTexture *shadow = nil;
            if (shDesc.textureType == MTLTextureType2D && shDesc.mipmapLevelCount <= 1u &&
                shDesc.arrayLength <= 1u && shDesc.sampleCount <= 1u) {
                shadow = [device acquireExactShadowTextureWithFormat:shDesc.pixelFormat
                                                               width:static_cast<uint32_t>(shDesc.width)
                                                              height:static_cast<uint32_t>(shDesc.height)
                                                         textureType:MTLTextureType2D
                                                           needUsage:shDesc.usage];
            }
            if (!shadow) {
                id<MTLTexture> pooled = [device newTextureWithDescriptor:shDesc];
                if (pooled && [pooled isKindOfClass:[NVMTLTexture class]]) {
                    shadow = static_cast<NVMTLTexture *>(pooled);
                }
            }
            const bool usable = shadow && shadow.hwLayout && !shadow.hwLayout->is_linear && shadow.textureGpuVa != 0u &&
                                (requireLinearSubRectShadow || shadow.isVramBacked);
            if (!usable) {
                if (requireLinearSubRectShadow) {
                    return nil;
                }
            } else {
                _subRectShadowTex = shadow;
                _subRectBackingGpuVa = _baseGpuVa;
                _subRectBackingLayout = layout;
                _baseGpuVa = shadow.textureGpuVa;
                _layout = *shadow.hwLayout;
                _usesLockedSurfaceAccess = false;
                _isVramBacked = NO;
                _isCompressedVram = shadow.isCompressedVram;
                _subRectShadowSynced = NO;
                _subRectLastSeed = 0u;
            }
        }
    }

    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:1u
                      baseSlice:0u
                     sliceCount:1u
                        swizzle:descriptor.swizzle];
    return self;
}

- (nullable instancetype)initTiledWithBuffer:(NVMTLBuffer *)buffer
                                  descriptor:(MTLTextureDescriptor *)descriptor
                                      offset:(NSUInteger)offset
                                 bytesPerRow:(NSUInteger)bytesPerRow {
    NVMTLDevice *device = static_cast<NVMTLDevice *>(buffer.device);
    if (!buffer ||
        !device ||
        !descriptor ||
        buffer.isVramBacked ||
        buffer.parentHeap ||
        descriptor.textureType != MTLTextureType2D ||
        descriptor.sampleCount != 1u ||
        descriptor.arrayLength != 1u ||
        descriptor.depth != 1u ||
        !descriptor.width ||
        descriptor.width > UINT16_MAX ||
        !descriptor.height ||
        descriptor.height > UINT16_MAX ||
        !descriptor.mipmapLevelCount ||
        descriptor.mipmapLevelCount > NVMTL_MAX_MIP_LEVELS ||
        !bytesPerRow ||
        bytesPerRow > UINT32_MAX ||
        !validateTextureDescriptorForDevice(descriptor, device)) {
        return nil;
    }

    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(descriptor.pixelFormat), &fi) ||
        fi.is_depth ||
        fi.is_stencil ||
        fi.is_compressed ||
        !fi.block_bytes ||
        fi.block_width != 1u ||
        fi.block_height != 1u) {
        return nil;
    }
    auto *contents = static_cast<uint8_t *>([buffer contents]);
    const uint64_t length = buffer.length;
    const uint64_t minRowBytes = descriptor.width * fi.block_bytes;
    const uint64_t sliceBytes = bytesPerRow * descriptor.height;
    if (!contents ||
        bytesPerRow < minRowBytes ||
        sliceBytes > UINT32_MAX ||
        offset > length ||
        sliceBytes - bytesPerRow + minRowBytes > length - offset) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height);
    td.depth = 1u;
    td.array_len = 1u;
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount);
    td.sample_count = 1u;
    td.linear = false;
    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout) ||
        layout.is_linear ||
        !layout.size_bytes ||
        layout.size_bytes > UINT64_MAX - 4095ull) {
        return nil;
    }

    // Only the base level aliases the CPU backing. Generated mips belong to the tiled allocation.
    NVMTLLinearShadowLayout shadow {};
    shadow.bpp = fi.block_bytes;
    shadow.mip_levels = 1u;
    shadow.array_len = 1u;
    shadow.block_width = fi.block_width;
    shadow.block_height = fi.block_height;
    shadow.slice_stride_bytes = sliceBytes;
    shadow.total_bytes = sliceBytes;
    shadow.level_row_pitch[0] = static_cast<uint32_t>(bytesPerRow);
    shadow.level_slice_stride_bytes[0] = static_cast<uint32_t>(sliceBytes);
    shadow.level_width_el[0] = static_cast<uint16_t>(td.width);
    shadow.level_height_el[0] = static_cast<uint16_t>(td.height);
    shadow.level_depth_el[0] = 1u;

    // The kernel maps the parent from its page boundary. CPU access starts at the tile itself.
    const uint64_t pageOffset = reinterpret_cast<uintptr_t>(contents) & 4095ull;
    if (offset > UINT64_MAX - pageOffset - sliceBytes) {
        return nil;
    }
    const uint64_t vidAlignedSize = pageAlign4K(layout.size_bytes);
    NVAccelNewTextureResourceArgs extArgs {};
    auto &data = extArgs.header.base.data;
    data.type = 0xC0u;
    data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    data.plane_width = shadow.level_width_el[0];
    data.plane_height = shadow.level_height_el[0];
    data.plane_pitch = shadow.level_row_pitch[0];
    data.version_tag = 1u;
    data.virtual_size = vidAlignedSize;
    data.resident_size = sliceBytes;
    extArgs.header.nvMagic = kNVResArgsMagic;
    fillLinearShadowArgs(extArgs, layout, shadow, offset + pageOffset);

    self = [super initWithBuffer:buffer
                      descriptor:descriptor
                    sysMemOffset:offset
                  sysMemRowBytes:bytesPerRow
                      vidMemSize:static_cast<NSUInteger>(vidAlignedSize)
                  vidMemRowBytes:layout.levels[0].row_stride_bytes
                            args:&extArgs.header.base
                        argsSize:sizeof(extArgs)
                 isStrideTexture:NO];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _linearShadow = shadow;
    _usesLinearShadow = YES;
    _backingBuffer = buffer;
    _backingBufferOffset = offset;
    _isVramBacked = YES;
    _isDualBackedManaged = YES;
    _baseGpuVa = [super gpuAddress];
    if (!_baseGpuVa) {
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        IOAccelResourceRef resource = resolveIOAccelResourceRef(self);
        if (resource && abi->resourceGetGpuVa) {
            _baseGpuVa = abi->resourceGetGpuVa(resource);
        }
        if (!_baseGpuVa) {
            return nil;
        }
    }
    _cpuBase = contents + offset;
    (void)[device ensureDirtyRingReady];
    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:_layout.mip_levels
                      baseSlice:0u
                     sliceCount:1u
                        swizzle:descriptor.swizzle];
    [self didModifyData];
    return self;
}

- (nullable instancetype)initWithBuffer:(NVMTLBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow {
    NVMTLDevice *device = static_cast<NVMTLDevice *>(buffer.device);
    if (!buffer || !device || !descriptor) {
        return nil;
    }
    MTLTextureDescriptor *effDesc = descriptor;
    if (effDesc.storageMode != buffer.storageMode) {
        effDesc = [descriptor copy];
        effDesc.storageMode = buffer.storageMode;
    }
    if (!validateTextureDescriptorForDevice(effDesc, device)) {
        return nil;
    }

    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(effDesc.pixelFormat), &fi) ||
        fi.block_bytes == 0u || fi.block_width == 0u || fi.block_height == 0u) {
        return nil;
    }

    NVMTLTextureLayout layout {};
    const BOOL isTexBuf =
        (effDesc.textureType == MTLTextureTypeTextureBuffer || effDesc.textureType == MTLTextureType1D);
    if (isTexBuf) {
        if (effDesc.width == 0u) {
            return nil;
        }
        layout.mtl_pixel_format = static_cast<uint64_t>(effDesc.pixelFormat);
        layout.pipe_format = fi.pipe_format;
        layout.dim = NVMTL_TEX_DIM_1D;
        layout.width = static_cast<uint32_t>(effDesc.width);
        layout.height = 1u;
        layout.depth = 1u;
        layout.array_len = 1u;
        layout.mip_levels = 1u;
        layout.sample_count = 1u;
        layout.is_linear = true;
        layout.size_bytes = static_cast<uint64_t>(effDesc.width) * fi.block_bytes;
        layout.levels[0].row_stride_bytes = static_cast<uint32_t>(bytesPerRow ? bytesPerRow : layout.size_bytes);
    } else {
        if (effDesc.textureType != MTLTextureType2D ||
            effDesc.mipmapLevelCount != 1u ||
            effDesc.depth != 1u ||
            effDesc.arrayLength != 1u ||
            effDesc.sampleCount != 1u ||
            fi.is_compressed ||
            fi.is_depth ||
            fi.is_stencil) {
            return nil;
        }
        const uint64_t texGpuVa = [buffer gpuAddress] + static_cast<uint64_t>(offset);
        if ((texGpuVa & 0x1full) != 0ull || (bytesPerRow & 0x1fu) != 0u || bytesPerRow == 0u) {
            return nil;
        }
        NVMTLTextureDesc td {};
        td.mtl_pixel_format = static_cast<uint64_t>(effDesc.pixelFormat);
        td.dim = toHwTexDim(effDesc.textureType);
        td.width = static_cast<uint32_t>(effDesc.width);
        td.height = static_cast<uint32_t>(effDesc.height ? effDesc.height : 1u);
        td.depth = 1u;
        td.array_len = 1u;
        td.mip_levels = 1u;
        td.sample_count = 1u;
        td.linear = true;
        td.explicit_row_stride_bytes = static_cast<uint32_t>(bytesPerRow);

        if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
            return nil;
        }
    }

    const uint64_t bufLen = static_cast<uint64_t>([buffer length]);
    if (static_cast<uint64_t>(offset) > bufLen || layout.size_bytes > (bufLen - static_cast<uint64_t>(offset))) {
        return nil;
    }

    NSUInteger strideAlign = [device linearTextureAlignmentBytes];
    const NSUInteger devAlign = [device deviceLinearTextureAlignmentBytes];
    const NSUInteger roAlign = [device deviceLinearReadOnlyTextureAlignmentBytes];
    if (devAlign > strideAlign) {
        strideAlign = devAlign;
    }
    if (roAlign > strideAlign) {
        strideAlign = roAlign;
    }
    if (strideAlign == 0u) {
        strideAlign = 256u;
    }
    const uint64_t rowBlocks =
        (static_cast<uint64_t>(layout.width) + static_cast<uint64_t>(fi.block_width) - 1ull) /
        static_cast<uint64_t>(fi.block_width);
    const uint64_t minRowBytes = rowBlocks * static_cast<uint64_t>(fi.block_bytes);
    const BOOL strictStrideValid =
        !isTexBuf &&
        bytesPerRow >= minRowBytes &&
        (bytesPerRow % strideAlign) == 0u &&
        (offset % strideAlign) == 0u &&
        (([buffer internalHeapOffset] + offset) % strideAlign) == 0u;
    if (!isTexBuf && !strictStrideValid) {
        return nil;
    }

    uint64_t alignedSize = (layout.size_bytes + 4095ull) & ~4095ull;
    IOAccelNewResourceArgs args {};
    args.data.type = 0x40u;
    args.data.cache_mode = resourceCacheMode(effDesc.resourceOptions);
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = static_cast<uint32_t>(bytesPerRow);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    self = [super initWithBuffer:buffer
                      descriptor:effDesc
                    sysMemOffset:offset
                  sysMemRowBytes:bytesPerRow
                      vidMemSize:0u
                  vidMemRowBytes:0u
                            args:&args
                        argsSize:sizeof(args)
                 isStrideTexture:YES];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _backingBuffer = buffer;
    _backingBufferOffset = offset;
    _isVramBacked = buffer.isVramBacked;
    _baseGpuVa = [buffer gpuAddress] + offset;
    void *bufPtr = [buffer contents];
    _cpuBase = bufPtr ? (static_cast<uint8_t *>(bufPtr) + offset) : nullptr;

    [self registerTicWithDevice:device
                    pixelFormat:effDesc.pixelFormat
                    textureType:effDesc.textureType
                      baseLevel:0u
                      numLevels:1u
                      baseSlice:0u
                     sliceCount:1u
                        swizzle:effDesc.swizzle];
    return self;
}

static uint64_t stripSrgbPixelFormatRes(MTLPixelFormat fmt) {
    switch (static_cast<uint64_t>(fmt)) {
    case 11u:
        return 10u; // R8Unorm_sRGB -> R8Unorm
    case 31u:
        return 70u; // RG8Unorm_sRGB (backed by 4B/px RGBA8_SRGB) -> RGBA8Unorm
    case 71u:
        return 70u; // RGBA8Unorm_sRGB -> RGBA8Unorm
    case 81u:
        return 80u; // BGRA8Unorm_sRGB -> BGRA8Unorm
    default:
        return static_cast<uint64_t>(fmt);
    }
}

- (nullable instancetype)initWithParentTexture:(NVMTLTexture *)parent
                                   pixelFormat:(MTLPixelFormat)pixelFormat
                                   textureType:(MTLTextureType)textureType
                                        levels:(NSRange)levelRange
                                        slices:(NSRange)sliceRange
                                       swizzle:(MTLTextureSwizzleChannels)swizzle {
    NVMTLDevice *device = static_cast<NVMTLDevice *>(parent.device);
    if (!parent || !device) {
        return nil;
    }
    if (pixelFormat != parent.pixelFormat) {
        NVMTLFormatInfo pfi {};
        NVMTLFormatInfo vfi {};
        const bool hasPfi =
            nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(parent.pixelFormat), &pfi);
        const bool hasVfi = nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(pixelFormat), &vfi);
        if (hasPfi && hasVfi && !pfi.is_depth && !pfi.is_stencil && !vfi.is_depth && !vfi.is_stencil &&
            (pfi.block_bytes != vfi.block_bytes || pfi.block_width != vfi.block_width ||
             pfi.block_height != vfi.block_height)) {
            return nil;
        }
        if (parent.isCompressedVram &&
            stripSrgbPixelFormatRes(pixelFormat) != stripSrgbPixelFormatRes(parent.pixelFormat) &&
            (parent.usage & MTLTextureUsagePixelFormatView) == 0u &&
            (!hasPfi || (!pfi.is_depth && !pfi.is_stencil))) {
            return nil;
        }
    }

    self = [super initWithTexture:parent
                      pixelFormat:pixelFormat
                      textureType:textureType
                           levels:levelRange
                           slices:sliceRange];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _parentTex = parent;
    _layout = *parent.hwLayout;
    {
        NVMTLFormatInfo viewFi {};
        if (nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(pixelFormat), &viewFi)) {
            _layout.mtl_pixel_format = static_cast<uint64_t>(pixelFormat);
            _layout.pipe_format = viewFi.pipe_format;
        }
    }
    _isVramBacked = parent.isVramBacked;
    _isDualBackedManaged = parent.isDualBackedManaged;
    _isCompressedVram = parent.isCompressedVram;
    _baseGpuVa = parent.textureGpuVa;
    _cpuBase = parent.mappedCpuBase;

    const uint32_t absBaseLevel = parent.ticBaseLevel + static_cast<uint32_t>(levelRange.location);
    const uint32_t absBaseSlice = parent.ticBaseSlice + static_cast<uint32_t>(sliceRange.location);
    const MTLTextureSwizzleChannels effSwizzle = composeSwizzleChannels(parent.ticSwizzle, swizzle);

    [self registerTicWithDevice:device
                    pixelFormat:pixelFormat
                    textureType:textureType
                      baseLevel:absBaseLevel
                      numLevels:static_cast<uint32_t>(levelRange.length)
                      baseSlice:absBaseSlice
                     sliceCount:static_cast<uint32_t>(sliceRange.length)
                        swizzle:effSwizzle];
    return self;
}

- (void)dealloc {
    NVMTLDevice *dev = _nvDevice;
    if (dev && !_parentTex) {
        if (_subRectShadowTex &&
            _subRectShadowTex.storageMode == MTLStorageModePrivate &&
            _subRectShadowTex.ticSwizzle.red == MTLTextureSwizzleRed &&
            _subRectShadowTex.ticSwizzle.green == MTLTextureSwizzleGreen &&
            _subRectShadowTex.ticSwizzle.blue == MTLTextureSwizzleBlue &&
            _subRectShadowTex.ticSwizzle.alpha == MTLTextureSwizzleAlpha) {
            [dev deferRecycleShadowTexture:_subRectShadowTex];
        }
        _subRectShadowTex = nil;
        if (_alignedRtShadowTex) {
            [dev deferRecycleShadowTexture:_alignedRtShadowTex];
            _alignedRtShadowTex = nil;
        }
        if (_xrFloatShadowTex &&
            _xrFloatShadowTex.storageMode == MTLStorageModePrivate &&
            _xrFloatShadowTex.ticSwizzle.red == MTLTextureSwizzleRed &&
            _xrFloatShadowTex.ticSwizzle.green == MTLTextureSwizzleGreen &&
            _xrFloatShadowTex.ticSwizzle.blue == MTLTextureSwizzleBlue &&
            _xrFloatShadowTex.ticSwizzle.alpha == MTLTextureSwizzleAlpha) {
            [dev deferRecycleShadowTexture:_xrFloatShadowTex];
            _xrFloatShadowTex = nil;
        }
    }
    if (dev && _ticSlot != 0u) {
        [dev freeTicSlot:_ticSlot];
        _ticSlot = 0u;
    }
    if (dev && _storageTicSlot != 0u) {
        [dev freeTicSlot:_storageTicSlot];
        _storageTicSlot = 0u;
    }
    if (_surfaceRef) {
        CFRelease(_surfaceRef);
        _surfaceRef = nullptr;
    }
    NVMTLPrivTexPoolSlab *ptSlab = _privTexPoolSlab;
    const NSUInteger ptOff = _privTexPoolOffset;
    const NSUInteger ptSz = _privTexPoolSize;
    const BOOL retiredNow = (_privTexRetiredNow.load(std::memory_order_acquire) &&
                             _inFlightGpuRefs.load(std::memory_order_acquire) <= 0);
    _privTexPoolSlab = nil;
    if (ptSlab && dev) {
        [dev releasePooledPrivateTextureSlab:ptSlab offset:ptOff size:ptSz retiredNow:retiredNow];
    }
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    if (_parentTex) {
        return [_parentTex setPurgeableState:state];
    }
    if (_isPooledTexture) {
        return MTLPurgeableStateNonVolatile;
    }
    const MTLPurgeableState prev =
        _backingBuffer.isBar1Vram ? MTLPurgeableStateNonVolatile : [super setPurgeableState:state];
    if (state == MTLPurgeableStateEmpty || prev == MTLPurgeableStateEmpty) {
        _xrShadowValid = NO;
    }
    return prev;
}

// CoreAnimation on macOS 26 Tahoe uploads only mip level 0 of mipmapped 2D icon/widget textures
// and samples them trilinear when minified (~32x32). Auto-fill levels 1..N with a 2x2 box filter
// until the caller explicitly writes any higher level or invokes generateMipmapsForTexture:.
- (void)autofillMipmapsFromLevel0Bytes:(const void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow {
    static const bool sEnabled = []() {
        const char *e = getenv("NVMTL_MIP_AUTOFILL");
        return !(e != nullptr && e[0] == '0');
    }();
    if (!sEnabled) {
        return;
    }
    NVMTLTexture *root = [self rootTexture];
    if (!pixelBytes || _parentTex || _surfaceRef ||
        _layout.dim != NVMTL_TEX_DIM_2D ||
        _layout.sample_count > 1u ||
        _layout.array_len != 1u ||
        _layout.mip_levels <= 1u ||
        _layout.width == 0u || _layout.height == 0u ||
        _layout.width > 1024u || _layout.height > 1024u ||
        root->_explicitHigherMipWritten.load(std::memory_order_acquire)) {
        return;
    }
    uint32_t bpp = 0u;
    uint32_t channels = 0u;
    bool isFp16 = false;
    switch ([self pixelFormat]) {
    case MTLPixelFormatA8Unorm:
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatR8Unorm_sRGB:
        bpp = 1u; channels = 1u; break;
    case MTLPixelFormatRG8Unorm:
        bpp = 2u; channels = 2u; break;
    case MTLPixelFormatRG8Unorm_sRGB: // replaceRegion: expands 2B/px input to 4B/px RGBA8_SRGB before calling here.
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB:
        bpp = 4u; channels = 4u; break;
    case MTLPixelFormatR16Float:
        bpp = 2u; channels = 1u; isFp16 = true; break;
    case MTLPixelFormatRG16Float:
        bpp = 4u; channels = 2u; isFp16 = true; break;
    case MTLPixelFormatRGBA16Float:
        bpp = 8u; channels = 4u; isFp16 = true; break;
    default:
        return;
    }
    uint32_t sw = _layout.width;
    uint32_t sh = _layout.height;
    const size_t tight0 = static_cast<size_t>(sw) * bpp;
    size_t srow = bytesPerRow ? static_cast<size_t>(bytesPerRow) : tight0;
    if (srow < tight0) {
        return;
    }
    const bool useShadow = (root.usesLinearShadow && root.mappedCpuBase);
    const NVMTLLinearShadowLayout *ls = useShadow ? root.linearShadowLayout : nullptr;
    if (useShadow && (!ls || ls->mip_levels <= 1u || ls->is_3d)) {
        return;
    }
    if (!useShadow && !_cpuBase) {
        return;
    }

    const size_t cap = static_cast<size_t>((sw + 1u) / 2u) * static_cast<size_t>((sh + 1u) / 2u) * bpp;
    std::vector<uint8_t> bufA(cap);
    std::vector<uint8_t> bufB(cap);
    const uint8_t *src = static_cast<const uint8_t *>(pixelBytes);
    uint8_t *cur = bufA.data();
    uint8_t *nxt = bufB.data();

    const uint32_t maxLevels = useShadow ? std::min<uint32_t>(_layout.mip_levels, ls->mip_levels) : _layout.mip_levels;
    for (uint32_t l = 1u; l < maxLevels; ++l) {
        const uint32_t dw = sw > 1u ? (sw >> 1) : 1u;
        const uint32_t dh = sh > 1u ? (sh >> 1) : 1u;
        const size_t drow = static_cast<size_t>(dw) * bpp;
        if (!isFp16) {
            for (uint32_t y = 0u; y < dh; ++y) {
                const uint32_t y0 = 2u * y;
                const uint32_t y1 = (y0 + 1u < sh) ? (y0 + 1u) : y0;
                const uint8_t *r0 = src + static_cast<size_t>(y0) * srow;
                const uint8_t *r1 = src + static_cast<size_t>(y1) * srow;
                uint8_t *dstRow = nxt + static_cast<size_t>(y) * drow;
                for (uint32_t x = 0u; x < dw; ++x) {
                    const uint32_t x0 = 2u * x;
                    const uint32_t x1 = (x0 + 1u < sw) ? (x0 + 1u) : x0;
                    const uint8_t *p00 = r0 + static_cast<size_t>(x0) * bpp;
                    const uint8_t *p01 = r0 + static_cast<size_t>(x1) * bpp;
                    const uint8_t *p10 = r1 + static_cast<size_t>(x0) * bpp;
                    const uint8_t *p11 = r1 + static_cast<size_t>(x1) * bpp;
                    uint8_t *d = dstRow + static_cast<size_t>(x) * bpp;
                    for (uint32_t c = 0u; c < channels; ++c) {
                        d[c] = static_cast<uint8_t>((static_cast<uint32_t>(p00[c]) + p01[c] + p10[c] + p11[c] + 2u) >> 2);
                    }
                }
            }
        } else {
            for (uint32_t y = 0u; y < dh; ++y) {
                const uint32_t y0 = 2u * y;
                const uint32_t y1 = (y0 + 1u < sh) ? (y0 + 1u) : y0;
                const uint8_t *r0 = src + static_cast<size_t>(y0) * srow;
                const uint8_t *r1 = src + static_cast<size_t>(y1) * srow;
                uint16_t *dstRow = reinterpret_cast<uint16_t *>(nxt + static_cast<size_t>(y) * drow);
                for (uint32_t x = 0u; x < dw; ++x) {
                    const uint32_t x0 = 2u * x;
                    const uint32_t x1 = (x0 + 1u < sw) ? (x0 + 1u) : x0;
                    const uint16_t *p00 = reinterpret_cast<const uint16_t *>(r0 + static_cast<size_t>(x0) * bpp);
                    const uint16_t *p01 = reinterpret_cast<const uint16_t *>(r0 + static_cast<size_t>(x1) * bpp);
                    const uint16_t *p10 = reinterpret_cast<const uint16_t *>(r1 + static_cast<size_t>(x0) * bpp);
                    const uint16_t *p11 = reinterpret_cast<const uint16_t *>(r1 + static_cast<size_t>(x1) * bpp);
                    uint16_t *d = dstRow + static_cast<size_t>(x) * channels;
                    for (uint32_t c = 0u; c < channels; ++c) {
                        const float avg = 0.25f * (nvmtlF16ToF32(p00[c]) + nvmtlF16ToF32(p01[c]) +
                                                   nvmtlF16ToF32(p10[c]) + nvmtlF16ToF32(p11[c]));
                        d[c] = nvmtlF32ToF16(avg);
                    }
                }
            }
        }

        if (useShadow) {
            const uint32_t dstPitch = ls->level_row_pitch[l];
            uint8_t *lvlDst = static_cast<uint8_t *>(root.mappedCpuBase) + ls->level_offset_bytes[l];
            if (drow == dstPitch) {
                memcpy(lvlDst, nxt, drow * dh);
            } else {
                for (uint32_t y = 0u; y < dh; ++y) {
                    memcpy(lvlDst + static_cast<size_t>(y) * dstPitch, nxt + static_cast<size_t>(y) * drow, drow);
                }
            }
            [root notifyDirtyLinearShadowSlice:0u level:l x:0u y:0u w:dw h:dh];
        } else {
            nvmtl_texture_cpu_upload(&_layout, _cpuBase, l, 0u, 0u, 0u, 0u, dw, dh, 1u, nxt, drow, 0u);
            if (_layout.size_bytes > 0u) {
                const uint64_t sliceStride =
                    _layout.array_stride_bytes ? _layout.array_stride_bytes : _layout.size_bytes;
                const uint64_t lvlOff = _layout.levels[l].offset_bytes;
                const uint64_t nextOff =
                    (l + 1u < _layout.mip_levels) ? _layout.levels[l + 1u].offset_bytes : sliceStride;
                if (lvlOff < _layout.size_bytes && nextOff > lvlOff) {
                    [self markDirtyByteRangeStart:lvlOff length:(nextOff - lvlOff)];
                }
            }
        }
        std::swap(cur, nxt);
        src = cur;
        srow = drow;
        sw = dw;
        sh = dh;
    }
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    if (!pixelBytes) {
        return;
    }
    if (static_cast<uint64_t>([self pixelFormat]) >= 552u && static_cast<uint64_t>([self pixelFormat]) <= 555u) {
        self.rootTexture.xrShadowValid = NO;
    }
    // RG8Unorm_sRGB (31) is backed by 4B/px R8G8B8A8_SRGB storage; expand caller's 2B/px [R,G] input.
    std::vector<uint8_t> rg8srgbExpanded;
    if (static_cast<uint64_t>([self pixelFormat]) == 31u && !_surfaceRef &&
        region.size.width > 0u && region.size.height > 0u) {
        const NSUInteger rw = region.size.width;
        const NSUInteger rh = region.size.height;
        const NSUInteger rd = region.size.depth ? region.size.depth : 1u;
        const size_t srcRowPitch = bytesPerRow ? bytesPerRow : (static_cast<size_t>(rw) * 2u);
        const size_t srcImgPitch = bytesPerImage ? bytesPerImage : (srcRowPitch * rh);
        const size_t dstRowPitch = static_cast<size_t>(rw) * 4u;
        const size_t dstImgPitch = dstRowPitch * rh;
        rg8srgbExpanded.resize(dstImgPitch * rd);
        const uint8_t *sBase = static_cast<const uint8_t *>(pixelBytes);
        for (NSUInteger z = 0u; z < rd; ++z) {
            for (NSUInteger y = 0u; y < rh; ++y) {
                const uint8_t *sr = sBase + z * srcImgPitch + y * srcRowPitch;
                uint8_t *dr = rg8srgbExpanded.data() + z * dstImgPitch + y * dstRowPitch;
                for (NSUInteger x = 0u; x < rw; ++x) {
                    dr[x * 4u + 0u] = sr[x * 2u + 0u];
                    dr[x * 4u + 1u] = sr[x * 2u + 1u];
                    dr[x * 4u + 2u] = 0u;
                    dr[x * 4u + 3u] = 255u;
                }
            }
        }
        pixelBytes = rg8srgbExpanded.data();
        bytesPerRow = dstRowPitch;
        bytesPerImage = dstImgPitch;
    }
    if (!_surfaceRef) {
        NVMTLTexture *root = [self rootTexture];
        if (root && root != self && root.surfaceRef) {
            [root replaceRegion:region
                    mipmapLevel:(level + _ticBaseLevel)
                          slice:(slice + _ticBaseSlice)
                      withBytes:pixelBytes
                    bytesPerRow:bytesPerRow
                  bytesPerImage:bytesPerImage];
            return;
        }
    }
    if (_surfaceRef) {
        if (_usesLockedSurfaceAccess &&
            !validLockedSurfaceRegion(_layout, region, level, slice, bytesPerRow, _surfaceBpp)) {
            return;
        }
        const bool needsStaging = !_usesLockedSurfaceAccess && _isVramBacked && _nvDevice;
        const bool isFull2D = (level == 0u && slice == 0u &&
                               region.origin.x == 0u && region.origin.y == 0u &&
                               region.size.width >= _layout.width && region.size.height >= _layout.height);
        if (needsStaging && !isFull2D && ![_nvDevice syncVramIOSurfaceTexture:self toSysmem:YES]) {
            return;
        }
        const NSUInteger plane = [self iosurfacePlane];
        if (IOSurfaceLock(_surfaceRef, 0, nullptr) != kIOReturnSuccess) {
            return;
        }
        void *base = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBaseAddressOfPlane(_surfaceRef, plane)
                                                         : IOSurfaceGetBaseAddress(_surfaceRef);
        const size_t dstPitch = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBytesPerRowOfPlane(_surfaceRef, plane)
                                                                    : IOSurfaceGetBytesPerRow(_surfaceRef);
        if (base) {
            if (_surfaceBpp > 0u && dstPitch > 0u) {
                const size_t copyRowBytes = static_cast<size_t>(region.size.width) * _surfaceBpp;
                const size_t srcPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                uint8_t *dst = static_cast<uint8_t *>(base) +
                               static_cast<size_t>(region.origin.y) * dstPitch +
                               static_cast<size_t>(region.origin.x) * _surfaceBpp;
                const uint8_t *src = static_cast<const uint8_t *>(pixelBytes);
                for (NSUInteger y = 0u; y < region.size.height; ++y) {
                    memcpy(dst + y * dstPitch, src + y * srcPitch, copyRowBytes);
                }
            } else if (_layout.is_linear) {
                nvmtl_texture_cpu_upload(&_layout,
                                         base,
                                         static_cast<uint32_t>(level),
                                         static_cast<uint32_t>(slice),
                                         static_cast<uint32_t>(region.origin.x),
                                         static_cast<uint32_t>(region.origin.y),
                                         static_cast<uint32_t>(region.origin.z),
                                         static_cast<uint32_t>(region.size.width),
                                         static_cast<uint32_t>(region.size.height),
                                         static_cast<uint32_t>(region.size.depth),
                                         pixelBytes,
                                         bytesPerRow,
                                         bytesPerImage);
            }
        }
        if (IOSurfaceUnlock(_surfaceRef, 0, nullptr) == kIOReturnSuccess) {
            if (_subRectShadowTex) {
                _subRectShadowSynced = NO;
            }
            if (base && needsStaging) {
                if (!isFull2D && level == 0u && slice == 0u) {
                    (void)[_nvDevice syncVramIOSurfaceTexture:self toSysmem:NO region:region];
                } else {
                    (void)[_nvDevice syncVramIOSurfaceTexture:self toSysmem:NO];
                }
            }
        }
        return;
    }

    if (_cpuBase) {
        const uint32_t absLevel = static_cast<uint32_t>(level) + _ticBaseLevel;
        const uint32_t absSlice = static_cast<uint32_t>(slice) + _ticBaseSlice;
        NVMTLTexture *root = [self rootTexture];
        if (absLevel > 0u) {
            root->_explicitHigherMipWritten.store(true, std::memory_order_release);
        }
        if (root.usesLinearShadow && root.mappedCpuBase) {
            const NVMTLLinearShadowLayout *ls = root.linearShadowLayout;
            if (absLevel < ls->mip_levels &&
                (ls->is_3d ? (absSlice == 0u) : (absSlice < ls->array_len)) &&
                region.size.width > 0u &&
                region.size.height > 0u) {
                const uint32_t bw = ls->block_width ? ls->block_width : 1u;
                const uint32_t bh = ls->block_height ? ls->block_height : 1u;
                const uint32_t rx = static_cast<uint32_t>(region.origin.x);
                const uint32_t ry = static_cast<uint32_t>(region.origin.y);
                const uint32_t rw = static_cast<uint32_t>(region.size.width);
                const uint32_t rh = static_cast<uint32_t>(region.size.height);
                const uint32_t ex = rx / bw;
                const uint32_t ey = ry / bh;
                const uint32_t ew = (rw + bw - 1u) / bw;
                const uint32_t eh = (rh + bh - 1u) / bh;
                const uint32_t rzStart = ls->is_3d ? static_cast<uint32_t>(region.origin.z) : 0u;
                const uint32_t rzCount =
                    ls->is_3d ? (region.size.depth ? static_cast<uint32_t>(region.size.depth) : 1u) : 1u;
                const uint32_t levelDepth = ls->level_depth_el[absLevel] ? ls->level_depth_el[absLevel] : 1u;
                const uint32_t dstPitch = ls->level_row_pitch[absLevel];
                const size_t copyRowBytes = static_cast<size_t>(ew) * ls->bpp;
                const size_t srcPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                const size_t srcSlicePitch = bytesPerImage ? bytesPerImage : (srcPitch * eh);
                const uint64_t dstSliceStride = ls->level_slice_stride_bytes[absLevel];
                const uint8_t *srcBase = static_cast<const uint8_t *>(pixelBytes);
                uint8_t *lvlBase = static_cast<uint8_t *>(root.mappedCpuBase) +
                                   (ls->is_3d ? 0ull : (static_cast<uint64_t>(absSlice) * ls->slice_stride_bytes)) +
                                   ls->level_offset_bytes[absLevel];
                for (uint32_t z = 0u; z < rzCount; ++z) {
                    const uint32_t absZ = rzStart + z;
                    if (ls->is_3d && absZ >= levelDepth) {
                        break;
                    }
                    uint8_t *dst = lvlBase +
                                   (ls->is_3d ? (static_cast<uint64_t>(absZ) * dstSliceStride) : 0ull) +
                                   static_cast<uint64_t>(ey) * dstPitch +
                                   static_cast<uint64_t>(ex) * ls->bpp;
                    const uint8_t *src = srcBase + static_cast<size_t>(z) * srcSlicePitch;
                    if (srcPitch == dstPitch && copyRowBytes == dstPitch) {
                        memcpy(dst, src, static_cast<size_t>(dstPitch) * eh);
                    } else {
                        for (uint32_t y = 0u; y < eh; ++y) {
                            memcpy(dst + static_cast<size_t>(y) * dstPitch,
                                   src + static_cast<size_t>(y) * srcPitch,
                                   copyRowBytes);
                        }
                    }
                }
                if (ls->is_3d) {
                    if (rzCount <= 8u) {
                        for (uint32_t z = 0u; z < rzCount && (rzStart + z) < levelDepth; ++z) {
                            [root notifyDirtyLinearShadowSlice:(rzStart + z) level:absLevel x:rx y:ry w:rw h:rh];
                        }
                    } else if (_nvDevice) {
                        [_nvDevice notifyDirtyFaceLevelsForResource:root face:0u levelMask:(1u << (absLevel & 15u))];
                    }
                } else {
                    [root notifyDirtyLinearShadowSlice:absSlice level:absLevel x:rx y:ry w:rw h:rh];
                }
                if (absLevel == 0u && absSlice == 0u && !ls->is_3d &&
                    rx == 0u && ry == 0u && rw == _layout.width && rh == _layout.height) {
                    [self autofillMipmapsFromLevel0Bytes:pixelBytes bytesPerRow:bytesPerRow];
                }
            }
            return;
        }
        nvmtl_texture_cpu_upload(&_layout,
                                 _cpuBase,
                                 absLevel,
                                 absSlice,
                                 static_cast<uint32_t>(region.origin.x),
                                 static_cast<uint32_t>(region.origin.y),
                                 static_cast<uint32_t>(region.origin.z),
                                 static_cast<uint32_t>(region.size.width),
                                 static_cast<uint32_t>(region.size.height),
                                 static_cast<uint32_t>(region.size.depth),
                                 pixelBytes,
                                 bytesPerRow,
                                 bytesPerImage);

        if (_layout.size_bytes > 0u) {
            uint64_t dirtyStart = 0u;
            uint64_t dirtyLen = _layout.size_bytes;
            if (absLevel < _layout.mip_levels && _layout.dim != NVMTL_TEX_DIM_3D) {
                const uint64_t sliceStride =
                    _layout.array_stride_bytes ? _layout.array_stride_bytes : _layout.size_bytes;
                const uint64_t sliceBase = static_cast<uint64_t>(absSlice) * sliceStride;
                const uint64_t lvlOff = _layout.levels[absLevel].offset_bytes;
                const uint64_t nextOff =
                    (absLevel + 1u < _layout.mip_levels) ? _layout.levels[absLevel + 1u].offset_bytes : sliceStride;
                if (sliceBase + lvlOff < _layout.size_bytes && nextOff > lvlOff) {
                    dirtyStart = sliceBase + lvlOff;
                    dirtyLen = nextOff - lvlOff;
                }
            }
            [self markDirtyByteRangeStart:dirtyStart length:dirtyLen];
        }
        if (absLevel == 0u && absSlice == 0u &&
            region.origin.x == 0u && region.origin.y == 0u && region.origin.z == 0u &&
            region.size.width == _layout.width && region.size.height == _layout.height && region.size.depth == 1u) {
            [self autofillMipmapsFromLevel0Bytes:pixelBytes bytesPerRow:bytesPerRow];
        }
    }
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region
            mipmapLevel:level
                  slice:0u
              withBytes:pixelBytes
            bytesPerRow:bytesPerRow
          bytesPerImage:0u];
}

- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice {
    if (!pixelBytes) {
        return;
    }
    // RG8Unorm_sRGB (31) is backed by 4B/px R8G8B8A8_SRGB storage; pack back to caller's 2B/px [R,G].
    void *origRg8Dst = nullptr;
    NSUInteger origRg8Bpr = 0u;
    NSUInteger origRg8Bpi = 0u;
    std::vector<uint8_t> rg8srgbTmp;
    if (static_cast<uint64_t>([self pixelFormat]) == 31u && !_surfaceRef &&
        region.size.width > 0u && region.size.height > 0u) {
        const NSUInteger rw = region.size.width;
        const NSUInteger rh = region.size.height;
        const NSUInteger rd = region.size.depth ? region.size.depth : 1u;
        origRg8Dst = pixelBytes;
        origRg8Bpr = bytesPerRow ? bytesPerRow : (rw * 2u);
        origRg8Bpi = bytesPerImage ? bytesPerImage : (origRg8Bpr * rh);
        const size_t tmpRowPitch = static_cast<size_t>(rw) * 4u;
        const size_t tmpImgPitch = tmpRowPitch * rh;
        rg8srgbTmp.resize(tmpImgPitch * rd);
        pixelBytes = rg8srgbTmp.data();
        bytesPerRow = tmpRowPitch;
        bytesPerImage = tmpImgPitch;
    }
    auto finishRg8srgbPack = [&]() {
        if (!origRg8Dst) {
            return;
        }
        const NSUInteger rw = region.size.width;
        const NSUInteger rh = region.size.height;
        const NSUInteger rd = region.size.depth ? region.size.depth : 1u;
        const size_t tmpRowPitch = static_cast<size_t>(rw) * 4u;
        const size_t tmpImgPitch = tmpRowPitch * rh;
        uint8_t *dBase = static_cast<uint8_t *>(origRg8Dst);
        for (NSUInteger z = 0u; z < rd; ++z) {
            for (NSUInteger y = 0u; y < rh; ++y) {
                const uint8_t *sr = rg8srgbTmp.data() + z * tmpImgPitch + y * tmpRowPitch;
                uint8_t *dr = dBase + z * origRg8Bpi + y * origRg8Bpr;
                for (NSUInteger x = 0u; x < rw; ++x) {
                    dr[x * 2u + 0u] = sr[x * 4u + 0u];
                    dr[x * 2u + 1u] = sr[x * 4u + 1u];
                }
            }
        }
    };
    if (!_surfaceRef) {
        NVMTLTexture *root = [self rootTexture];
        if (root && root != self && root.surfaceRef) {
            [root getBytes:pixelBytes
               bytesPerRow:bytesPerRow
             bytesPerImage:bytesPerImage
                fromRegion:region
               mipmapLevel:(level + _ticBaseLevel)
                     slice:(slice + _ticBaseSlice)];
            finishRg8srgbPack();
            return;
        }
    }
    if (_surfaceRef) {
        if (_usesLockedSurfaceAccess &&
            !validLockedSurfaceRegion(_layout, region, level, slice, bytesPerRow, _surfaceBpp)) {
            return;
        }
        const bool needsStaging = !_usesLockedSurfaceAccess && _isVramBacked && _nvDevice;
        if (needsStaging && ![_nvDevice syncVramIOSurfaceTexture:self toSysmem:YES]) {
            return;
        }
        const NSUInteger plane = [self iosurfacePlane];
        if (IOSurfaceLock(_surfaceRef, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
            return;
        }
        const void *base = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBaseAddressOfPlane(_surfaceRef, plane)
                                                               : IOSurfaceGetBaseAddress(_surfaceRef);
        const size_t srcPitch = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBytesPerRowOfPlane(_surfaceRef, plane)
                                                                    : IOSurfaceGetBytesPerRow(_surfaceRef);
        if (base) {
            if (_surfaceBpp > 0u && srcPitch > 0u) {
                const size_t copyRowBytes = static_cast<size_t>(region.size.width) * _surfaceBpp;
                const size_t dstPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                const uint8_t *src = static_cast<const uint8_t *>(base) +
                                     static_cast<size_t>(region.origin.y) * srcPitch +
                                     static_cast<size_t>(region.origin.x) * _surfaceBpp;
                uint8_t *dst = static_cast<uint8_t *>(pixelBytes);
                for (NSUInteger y = 0u; y < region.size.height; ++y) {
                    memcpy(dst + y * dstPitch, src + y * srcPitch, copyRowBytes);
                }
            } else if (_layout.is_linear) {
                nvmtl_texture_cpu_download(&_layout,
                                           base,
                                           static_cast<uint32_t>(level),
                                           static_cast<uint32_t>(slice),
                                           static_cast<uint32_t>(region.origin.x),
                                           static_cast<uint32_t>(region.origin.y),
                                           static_cast<uint32_t>(region.origin.z),
                                           static_cast<uint32_t>(region.size.width),
                                           static_cast<uint32_t>(region.size.height),
                                           static_cast<uint32_t>(region.size.depth),
                                           pixelBytes,
                                           bytesPerRow,
                                           bytesPerImage);
            }
        }
        (void)IOSurfaceUnlock(_surfaceRef, kIOSurfaceLockReadOnly, nullptr);
        finishRg8srgbPack();
        return;
    }

    if (_cpuBase) {
        const uint32_t absLevel = static_cast<uint32_t>(level) + _ticBaseLevel;
        const uint32_t absSlice = static_cast<uint32_t>(slice) + _ticBaseSlice;
        NVMTLTexture *root = [self rootTexture];
        if (root.usesLinearShadow && root.mappedCpuBase) {
            const NVMTLLinearShadowLayout *ls = root.linearShadowLayout;
            if (absLevel < ls->mip_levels &&
                (ls->is_3d ? (absSlice == 0u) : (absSlice < ls->array_len)) &&
                region.size.width > 0u &&
                region.size.height > 0u) {
                const uint32_t bw = ls->block_width ? ls->block_width : 1u;
                const uint32_t bh = ls->block_height ? ls->block_height : 1u;
                const uint32_t ex = static_cast<uint32_t>(region.origin.x) / bw;
                const uint32_t ey = static_cast<uint32_t>(region.origin.y) / bh;
                const uint32_t ew = (static_cast<uint32_t>(region.size.width) + bw - 1u) / bw;
                const uint32_t eh = (static_cast<uint32_t>(region.size.height) + bh - 1u) / bh;
                const uint32_t rzStart = ls->is_3d ? static_cast<uint32_t>(region.origin.z) : 0u;
                const uint32_t rzCount =
                    ls->is_3d ? (region.size.depth ? static_cast<uint32_t>(region.size.depth) : 1u) : 1u;
                const uint32_t levelDepth = ls->level_depth_el[absLevel] ? ls->level_depth_el[absLevel] : 1u;
                const uint32_t srcPitch = ls->level_row_pitch[absLevel];
                const size_t copyRowBytes = static_cast<size_t>(ew) * ls->bpp;
                const size_t dstPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                const size_t dstSlicePitch = bytesPerImage ? bytesPerImage : (dstPitch * eh);
                const uint64_t srcSliceStride = ls->level_slice_stride_bytes[absLevel];
                const uint8_t *lvlBase =
                    static_cast<const uint8_t *>(root.mappedCpuBase) +
                    (ls->is_3d ? 0ull : (static_cast<uint64_t>(absSlice) * ls->slice_stride_bytes)) +
                    ls->level_offset_bytes[absLevel];
                uint8_t *dstBase = static_cast<uint8_t *>(pixelBytes);
                for (uint32_t z = 0u; z < rzCount; ++z) {
                    const uint32_t absZ = rzStart + z;
                    if (ls->is_3d && absZ >= levelDepth) {
                        break;
                    }
                    const uint8_t *src = lvlBase +
                                         (ls->is_3d ? (static_cast<uint64_t>(absZ) * srcSliceStride) : 0ull) +
                                         static_cast<uint64_t>(ey) * srcPitch +
                                         static_cast<uint64_t>(ex) * ls->bpp;
                    uint8_t *dst = dstBase + static_cast<size_t>(z) * dstSlicePitch;
                    if (srcPitch == dstPitch && copyRowBytes == srcPitch) {
                        memcpy(dst, src, static_cast<size_t>(srcPitch) * eh);
                    } else {
                        for (uint32_t y = 0u; y < eh; ++y) {
                            memcpy(dst + static_cast<size_t>(y) * dstPitch,
                                   src + static_cast<size_t>(y) * srcPitch,
                                   copyRowBytes);
                        }
                    }
                }
            }
            finishRg8srgbPack();
            return;
        }
        nvmtl_texture_cpu_download(&_layout,
                                   _cpuBase,
                                   absLevel,
                                   absSlice,
                                   static_cast<uint32_t>(region.origin.x),
                                   static_cast<uint32_t>(region.origin.y),
                                   static_cast<uint32_t>(region.origin.z),
                                   static_cast<uint32_t>(region.size.width),
                                   static_cast<uint32_t>(region.size.height),
                                   static_cast<uint32_t>(region.size.depth),
                                   pixelBytes,
                                   bytesPerRow,
                                   bytesPerImage);
        finishRg8srgbPack();
    }
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0u fromRegion:region mipmapLevel:level slice:0u];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    MTLTextureSwizzleChannels defSwizzle {
        MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha};
    const NSUInteger numLevels = [self mipmapLevelCount] ? [self mipmapLevelCount] : _layout.mip_levels;
    const NSUInteger numSlices = [self arrayLength] ? [self arrayLength] : _layout.array_len;
    const NSUInteger faceMult =
        ([self textureType] == MTLTextureTypeCube || [self textureType] == MTLTextureTypeCubeArray) ? 6u : 1u;
    const NSUInteger totalSlices = numSlices * faceMult;
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:[self textureType]
                                        levels:NSMakeRange(0u, numLevels)
                                        slices:NSMakeRange(0u, totalSlices)
                                       swizzle:defSwizzle];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange {
    MTLTextureSwizzleChannels defSwizzle {
        MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha};
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:defSwizzle];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle {
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithParentTexture:self
                                                                       pixelFormat:pixelFormat
                                                                       textureType:textureType
                                                                            levels:levelRange
                                                                            slices:sliceRange
                                                                           swizzle:swizzle]);
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                           resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                           resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat textureType:textureType levels:levelRange slices:sliceRange];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle
                                           resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:swizzle];
}

#if defined(__MAC_26_0)
- (nullable id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor *)descriptor
    API_AVAILABLE(macos(26.0)) {
    if (@available(macOS 26.0, *)) {
    } else {
        return nil;
    }
    if (!descriptor) {
        return nil;
    }
    return [self newTextureViewWithPixelFormat:descriptor.pixelFormat
                                   textureType:descriptor.textureType
                                        levels:descriptor.levelRange
                                        slices:descriptor.sliceRange
                                       swizzle:descriptor.swizzle];
}
#endif

- (NSUInteger)sparseSurfaceDefaultValue {
    return 0u;
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {self.shaderTextureHandle};
    return rid;
}

@end

@implementation NVMTLSamplerState {
    __weak NVMTLDevice *_nvDevice;
    uint32_t _tscSlot;
    NVMTLTscDesc _tscDesc;
    NVMTLSamplerDesc _samplerDesc;
}

- (uint32_t)tscSlot {
    return _tscSlot;
}
- (NVMTLTscDesc)tscDesc {
    return _tscDesc;
}
- (NVMTLSamplerDesc)samplerDesc {
    return _samplerDesc;
}
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {static_cast<uint64_t>((_tscSlot & 0xfffu) << 20u)};
    return rid;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLSamplerDescriptor *)descriptor {
    if (!device || !descriptor) {
        return nil;
    }
    self = [super initWithDevice:device samplerDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;

    NVMTLSamplerDesc sd {};
    sd.addr_u = toHwAddressMode(descriptor.sAddressMode);
    sd.addr_v = toHwAddressMode(descriptor.tAddressMode);
    sd.addr_w = toHwAddressMode(descriptor.rAddressMode);
    sd.mag_filter = (descriptor.magFilter == MTLSamplerMinMagFilterLinear) ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.min_filter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear) ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    if (descriptor.mipFilter == MTLSamplerMipFilterLinear) {
        sd.mip_filter = NVMTL_MIP_FILTER_LINEAR;
    } else if (descriptor.mipFilter == MTLSamplerMipFilterNearest) {
        sd.mip_filter = NVMTL_MIP_FILTER_NEAREST;
    } else {
        sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    }
    sd.max_anisotropy = static_cast<uint32_t>(descriptor.maxAnisotropy ? descriptor.maxAnisotropy : 1u);
    sd.lod_min_clamp = descriptor.lodMinClamp;
    sd.lod_max_clamp = descriptor.lodMaxClamp;
    sd.normalized_coords = descriptor.normalizedCoordinates ? true : false;
    sd.compare_enable = (descriptor.compareFunction != MTLCompareFunctionNever);
    sd.compare_func = toHwCompareFunc(descriptor.compareFunction);
    SEL borderSpiSel = sel_registerName("borderColorSPI");
    NSUInteger borderColorVal = static_cast<NSUInteger>(descriptor.borderColor);
    if ([descriptor respondsToSelector:borderSpiSel]) {
        borderColorVal = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, borderSpiSel);
    }
    if (borderColorVal == 3u) { // MTLSamplerBorderColorCustom
        sd.border_color = NVMTL_BORDER_CUSTOM;
        SEL c0 = sel_registerName("customBorderColorValue_0");
        SEL c1 = sel_registerName("customBorderColorValue_1");
        SEL c2 = sel_registerName("customBorderColorValue_2");
        SEL c3 = sel_registerName("customBorderColorValue_3");
        if ([descriptor respondsToSelector:c0]) {
            sd.custom_border_u32[0] = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(descriptor, c0);
        }
        if ([descriptor respondsToSelector:c1]) {
            sd.custom_border_u32[1] = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(descriptor, c1);
        }
        if ([descriptor respondsToSelector:c2]) {
            sd.custom_border_u32[2] = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(descriptor, c2);
        }
        if ([descriptor respondsToSelector:c3]) {
            sd.custom_border_u32[3] = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(descriptor, c3);
        }
    } else if (borderColorVal == static_cast<NSUInteger>(MTLSamplerBorderColorOpaqueWhite)) {
        sd.border_color = NVMTL_BORDER_OPAQUE_WHITE;
    } else if (borderColorVal == static_cast<NSUInteger>(MTLSamplerBorderColorOpaqueBlack)) {
        sd.border_color = NVMTL_BORDER_OPAQUE_BLACK;
    } else {
        sd.border_color = NVMTL_BORDER_TRANSPARENT_BLACK;
    }
    SEL seamsSel = sel_registerName("forceSeamsOnCubemapFiltering");
    if ([descriptor respondsToSelector:seamsSel]) {
        sd.force_seams_on_cubemaps =
            reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, seamsSel) ? true : false;
    }

    _samplerDesc = sd;
    nvmtl_sampler_pack_tsc(device.hwInfo, &sd, &_tscDesc);
    _tscSlot = [device allocTscSlotWithDescriptor:&_tscDesc];
    return _tscSlot ? self : nil;
}

- (void)dealloc {
    NVMTLDevice *dev = _nvDevice;
    if (dev && _tscSlot != 0u) {
        [dev freeTscSlot:_tscSlot];
        _tscSlot = 0u;
    }
}

@end

@implementation NVMTLDepthStencilState {
    NVMTLDepthStencilStateHW _hwState;
}

- (NVMTLDepthStencilStateHW)hwState {
    return _hwState;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLDepthStencilDescriptor *)descriptor {
    if (!device || !descriptor) {
        return nil;
    }
    self = [super initWithDevice:device depthStencilDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    memset(&_hwState, 0, sizeof(_hwState));
    _hwState.depth_compare = toHwCompareFunc(descriptor.depthCompareFunction);
    _hwState.depth_write_enable = descriptor.depthWriteEnabled ? true : false;
    _hwState.depth_test_enable =
        (descriptor.depthCompareFunction != MTLCompareFunctionAlways) || descriptor.depthWriteEnabled;

    MTLStencilDescriptor *f = descriptor.frontFaceStencil;
    MTLStencilDescriptor *b = descriptor.backFaceStencil;
    _hwState.stencil_enable = (f != nil || b != nil);

    if (f) {
        _hwState.front.compare = toHwCompareFunc(f.stencilCompareFunction);
        _hwState.front.stencil_fail = toHwStencilOp(f.stencilFailureOperation);
        _hwState.front.depth_fail = toHwStencilOp(f.depthFailureOperation);
        _hwState.front.depth_pass = toHwStencilOp(f.depthStencilPassOperation);
        _hwState.front.read_mask = static_cast<uint8_t>(f.readMask & 0xffu);
        _hwState.front.write_mask = static_cast<uint8_t>(f.writeMask & 0xffu);
    } else {
        _hwState.front.compare = NVMTL_CMP_ALWAYS;
        _hwState.front.stencil_fail = NVMTL_STENCIL_KEEP;
        _hwState.front.depth_fail = NVMTL_STENCIL_KEEP;
        _hwState.front.depth_pass = NVMTL_STENCIL_KEEP;
        _hwState.front.read_mask = 0xffu;
        _hwState.front.write_mask = 0x00u;
    }

    if (b) {
        _hwState.back.compare = toHwCompareFunc(b.stencilCompareFunction);
        _hwState.back.stencil_fail = toHwStencilOp(b.stencilFailureOperation);
        _hwState.back.depth_fail = toHwStencilOp(b.depthFailureOperation);
        _hwState.back.depth_pass = toHwStencilOp(b.depthStencilPassOperation);
        _hwState.back.read_mask = static_cast<uint8_t>(b.readMask & 0xffu);
        _hwState.back.write_mask = static_cast<uint8_t>(b.writeMask & 0xffu);
    } else {
        // Metal spec: a nil backFaceStencil disables stencil test/write for back-facing primitives.
        _hwState.back.compare = NVMTL_CMP_ALWAYS;
        _hwState.back.stencil_fail = NVMTL_STENCIL_KEEP;
        _hwState.back.depth_fail = NVMTL_STENCIL_KEEP;
        _hwState.back.depth_pass = NVMTL_STENCIL_KEEP;
        _hwState.back.read_mask = 0xffu;
        _hwState.back.write_mask = 0x00u;
    }
    return self;
}

@end

@implementation NVMTLHeap {
    NVMTLDevice *_nvDevice;
    __unsafe_unretained MTLIOAccelResource *_backingResource;
    void *_backingCpuBase;
    BOOL _isVramBacked;
    BOOL _isDualBackedManaged;
    std::mutex _depthBackingLock;
    std::atomic<bool> _hasDepthPteBackings;
    NSHashTable<NVMTLTexture *> *_depthPteBackings;
    void *_gpuVaNode;
    NSUInteger _virginOffset;
}

- (void)dealloc {
    if (_gpuVaNode != nullptr && _nvDevice) {
        [_nvDevice unregisterGpuVaNode:_gpuVaNode isHeap:YES];
        _gpuVaNode = nullptr;
    }
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (nullable MTLIOAccelResource *)backingResource {
    return _backingResource;
}
- (nullable void *)backingCpuBase {
    return _backingCpuBase;
}
- (BOOL)isVramBacked {
    return _isVramBacked;
}
- (BOOL)isDualBackedManaged {
    return _isDualBackedManaged;
}

- (uint64_t)gpuAddress {
    return [super gpuAddress];
}

- (void)markDirtyRangeStart:(uint64_t)start length:(uint64_t)length {
    if (!_isDualBackedManaged || length == 0u || !_backingResource || !_nvDevice) {
        return;
    }
    const uint64_t total = static_cast<uint64_t>([self size]);
    if (start >= total) {
        return;
    }
    if (length > total - start) {
        length = total - start;
    }
    [_nvDevice notifyDirtyBufferRangeForResource:_backingResource offset:start length:length];
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return [super setPurgeableState:state];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLHeapDescriptor *)descriptor {
    if (!device || !descriptor || descriptor.size == 0u || descriptor.storageMode == MTLStorageModeMemoryless) {
        return nil;
    }

    const MTLStorageMode sm = descriptor.storageMode;
    const BOOL isPrivate = (sm == MTLStorageModePrivate);
    const BOOL isManaged = (sm == MTLStorageModeManaged);
    const BOOL useVidMem = (isPrivate || isManaged);
    const NSUInteger alignedSize = static_cast<NSUInteger>(pageAlign4K(static_cast<uint64_t>(descriptor.size)));

    IOAccelNewResourceArgs args {};
    args.data.type = useVidMem ? 0x40u : 0x00u;
    args.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    if ([MTLIOAccelHeap instancesRespondToSelector:@selector(initWithDevice:size:options:args:argsSize:desc:)]) {
        self = [super initWithDevice:device
                                size:alignedSize
                             options:descriptor.resourceOptions
                                args:&args
                            argsSize:sizeof(args)
                                desc:descriptor];
    } else {
        self = [super initWithDevice:device
                                size:alignedSize
                             options:descriptor.resourceOptions
                                args:&args
                            argsSize:sizeof(args)];
    }
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _isVramBacked = useVidMem;
    _isDualBackedManaged = (isManaged && useVidMem);
    _hasDepthPteBackings.store(false, std::memory_order_relaxed);
    if (_isDualBackedManaged) {
        (void)[device ensureDirtyRingReady];
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarHeapResource >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)self);
        _backingResource =
            *reinterpret_cast<__unsafe_unretained MTLIOAccelResource *const *>(raw + abi->ivarHeapResource);
    }
    if (!isPrivate && _backingResource) {
        if ([_backingResource respondsToSelector:@selector(virtualAddress)]) {
            _backingCpuBase = [_backingResource virtualAddress];
        }
        if (!_backingCpuBase) {
            IOAccelResourceRef ref = resolveIOAccelResourceRef(_backingResource);
            if (ref && abi->resourceGetDataBytes) {
                _backingCpuBase = abi->resourceGetDataBytes(ref);
            }
        }
    }
    const uint64_t heapVa = [self gpuAddress];
    if (heapVa != 0u && alignedSize > 0u) {
        _gpuVaNode = [device registerGpuVa:heapVa length:static_cast<uint64_t>(alignedSize) resource:self priority:0u isHeap:YES];
    }
    return self;
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (length == 0u || !_nvDevice || (options & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    MTLResourceOptions effOpts = (options & ~MTLResourceStorageModeMask) |
                                 (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift);
    MTLSizeAndAlign sa = [_nvDevice heapBufferSizeAndAlignWithLength:length options:effOpts];
    NSUInteger offset = 0u;
    MTLIOAccelResource *subRes = [self newSubResourceWithLength:sa.size
                                                      alignment:sa.align
                                                        options:effOpts
                                                         offset:&offset];
    if (!subRes) {
        return nil;
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithHeap:self
                                                               resource:subRes
                                                                 offset:offset
                                                                 length:length
                                                           isVramBacked:_isVramBacked]);
}

- (nullable NVMTLBuffer *)newPooledBufferWithLength:(NSUInteger)length
                                            options:(MTLResourceOptions)options
                                          zeroBytes:(nullable NSUInteger *)outZeroBytes {
    if (length == 0u || !_nvDevice || (options & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    MTLResourceOptions effOpts = (options & ~MTLResourceStorageModeMask) |
                                 (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift);
    // Align pooled standalone buffers to 256 bytes so HW constant buffers and buffer-backed textures
    // always hit the zero-copy aligned path.
    const NSUInteger alignedSize = (length + 255u) & ~static_cast<NSUInteger>(255u);
    if (alignedSize < length) {
        return nil;
    }
    NSUInteger offset = 0u;
    MTLIOAccelResource *subRes = [self newSubResourceWithLength:alignedSize
                                                      alignment:256u
                                                        options:effOpts
                                                         offset:&offset];
    if (!subRes) {
        return nil;
    }
    // Shared heap backing memory is OS-allocated demand-zeroed sysmem. Slices strictly above
    // _virginOffset have never been handed out before, so callers do not need to memset them
    // (avoiding eager 4KB page faults on untouched regions).
    NSUInteger zeroBytes = 0u;
    if (offset < _virginOffset) {
        const NSUInteger overlap = _virginOffset - offset;
        zeroBytes = (overlap < length) ? overlap : length;
    }
    if (offset + alignedSize > _virginOffset) {
        _virginOffset = offset + alignedSize;
    }
    if (outZeroBytes) {
        *outZeroBytes = zeroBytes;
    }
    return [[NVMTLBuffer alloc] initWithHeap:self
                                    resource:subRes
                                      offset:offset
                                      length:length
                                isVramBacked:_isVramBacked
                                      pooled:YES];
}

- (nullable NVMTLBuffer *)newPooledBufferAtOffset:(NSUInteger)offset
                                           length:(NSUInteger)length
                                          options:(MTLResourceOptions)options
                                             slab:(nullable NVMTLPrivatePoolSlab *)slab {
    if (length == 0u || !_nvDevice || (options & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    const NSUInteger alignedSize = (length + 255u) & ~static_cast<NSUInteger>(255u);
    if (alignedSize < length) {
        return nil;
    }
    MTLResourceOptions effOpts =
        (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift) |
        (static_cast<MTLResourceOptions>([self cpuCacheMode]) << MTLResourceCPUCacheModeShift) |
        (static_cast<MTLResourceOptions>([self hazardTrackingMode]) << MTLResourceHazardTrackingModeShift);
    MTLIOAccelResource *subRes = [self newSubResourceAtOffset:offset
                                                   withLength:alignedSize
                                                    alignment:256u
                                                      options:effOpts];
    if (!subRes) {
        return nil;
    }
    return [[NVMTLBuffer alloc] initWithHeap:self
                                    resource:subRes
                                      offset:offset
                                      length:length
                                isVramBacked:_isVramBacked
                                      pooled:YES
                                    privSlab:slab];
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
                                       offset:(NSUInteger)offset {
    if (length == 0u || !_nvDevice || (options & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    MTLResourceOptions effOpts = (options & ~MTLResourceStorageModeMask) |
                                 (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift);
    MTLSizeAndAlign sa = [_nvDevice heapBufferSizeAndAlignWithLength:length options:effOpts];
    MTLIOAccelResource *subRes = [self newSubResourceAtOffset:offset
                                                   withLength:sa.size
                                                    alignment:sa.align
                                                      options:effOpts];
    if (!subRes) {
        return nil;
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithHeap:self
                                                               resource:subRes
                                                                 offset:offset
                                                                 length:length
                                                           isVramBacked:_isVramBacked]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!descriptor || !_nvDevice || descriptor.storageMode == MTLStorageModeMemoryless) {
        return nil;
    }
    MTLTextureDescriptor *effDesc = descriptor;
    if (descriptor.storageMode != [self storageMode]) {
        effDesc = [descriptor copy];
        effDesc.storageMode = [self storageMode];
    }
    if (!validateTextureDescriptorForDevice(effDesc, _nvDevice)) {
        return nil;
    }
    MTLSizeAndAlign sa = [_nvDevice heapTextureSizeAndAlignWithDescriptor:effDesc];
    NSUInteger offset = 0u;
    MTLIOAccelResource *subRes = [self newSubResourceWithLength:sa.size
                                                      alignment:sa.align
                                                        options:effDesc.resourceOptions
                                                         offset:&offset];
    if (!subRes) {
        return nil;
    }
    NVMTLTexture *tex = [[NVMTLTexture alloc] initWithHeap:self
                                                  resource:subRes
                                                    offset:offset
                                                    length:sa.size
                                                    device:_nvDevice
                                                descriptor:effDesc
                                              isVramBacked:_isVramBacked];
    return static_cast<id<MTLTexture>>(tex);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset {
    if (!descriptor || !_nvDevice || descriptor.storageMode == MTLStorageModeMemoryless) {
        return nil;
    }
    MTLTextureDescriptor *effDesc = descriptor;
    if (descriptor.storageMode != [self storageMode]) {
        effDesc = [descriptor copy];
        effDesc.storageMode = [self storageMode];
    }
    if (!validateTextureDescriptorForDevice(effDesc, _nvDevice)) {
        return nil;
    }
    MTLSizeAndAlign sa = [_nvDevice heapTextureSizeAndAlignWithDescriptor:effDesc];
    MTLIOAccelResource *subRes = [self newSubResourceAtOffset:offset
                                                   withLength:sa.size
                                                    alignment:sa.align
                                                      options:effDesc.resourceOptions];
    if (!subRes) {
        return nil;
    }
    NVMTLTexture *tex = [[NVMTLTexture alloc] initWithHeap:self
                                                  resource:subRes
                                                    offset:offset
                                                    length:sa.size
                                                    device:_nvDevice
                                                descriptor:effDesc
                                              isVramBacked:_isVramBacked];
    return static_cast<id<MTLTexture>>(tex);
}

- (nullable NVMTLTexture *)newPooledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                                   offset:(NSUInteger)offset
                                                     size:(NSUInteger)size
                                                    align:(NSUInteger)align
                                                     slab:(NVMTLPrivTexPoolSlab *)slab
                                                 poolSize:(NSUInteger)poolSize {
    if (!descriptor || !_nvDevice || size == 0u || !slab) {
        return nil;
    }
    const MTLResourceOptions effOpts =
        (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift) |
        (static_cast<MTLResourceOptions>([self cpuCacheMode]) << MTLResourceCPUCacheModeShift) |
        (static_cast<MTLResourceOptions>([self hazardTrackingMode]) << MTLResourceHazardTrackingModeShift);
    MTLIOAccelResource *subRes = [self newSubResourceAtOffset:offset
                                                   withLength:size
                                                    alignment:align
                                                      options:effOpts];
    if (!subRes) {
        return nil;
    }
    return [[NVMTLTexture alloc] initWithHeap:self
                                     resource:subRes
                                       offset:offset
                                       length:size
                                       device:_nvDevice
                                   descriptor:descriptor
                                 isVramBacked:_isVramBacked
                                       pooled:YES
                                  privTexSlab:slab
                                   poolOffset:offset
                                     poolSize:poolSize];
}

- (void)registerDepthPteBacking:(NVMTLTexture *)tex {
    if (!tex) {
        return;
    }
    std::lock_guard<std::mutex> lock(_depthBackingLock);
    if (!_depthPteBackings) {
        _depthPteBackings = [NSHashTable weakObjectsHashTable];
    }
    [_depthPteBackings addObject:tex];
    _hasDepthPteBackings.store(true, std::memory_order_release);
}

- (nullable NSArray<NVMTLTexture *> *)depthPteBackingsSnapshot {
    if (!_hasDepthPteBackings.load(std::memory_order_acquire)) {
        return nil;
    }
    std::lock_guard<std::mutex> lock(_depthBackingLock);
    if (!_depthPteBackings || _depthPteBackings.count == 0u) {
        return nil;
    }
    return _depthPteBackings.allObjects;
}

- (NSArray<id<MTLResource>> *)trackedResources {
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:1];
    if (_backingResource) {
        [arr addObject:_backingResource];
    }
    NSArray<NVMTLTexture *> *extra = [self depthPteBackingsSnapshot];
    if (extra.count > 0u) {
        [arr addObjectsFromArray:extra];
    }
    return arr;
}

@end

@implementation NVMTLResidencySet {
    __weak NVMTLDevice *_nvDevice;
    NSString *_label;
    std::mutex _lock;
    NSMutableSet<id> *_pendingSet;
    NSArray<id> *_committedArray;
    uint64_t _committedAllocatedSize;
    uint64_t _currentGeneration;
    uint64_t _expiredGeneration;
    std::unordered_map<const void *, uint64_t> _allocGenerations;
    BOOL _resident;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLResidencySetDescriptor *)descriptor API_AVAILABLE(macos(15.0)) {
    if (!device || !descriptor) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _label = [descriptor.label copy];
    NSUInteger cap = descriptor.initialCapacity ? descriptor.initialCapacity : 16u;
    _pendingSet = [NSMutableSet setWithCapacity:cap];
    _committedArray = @[];
    _committedAllocatedSize = 0u;
    _currentGeneration = 0u;
    _expiredGeneration = 0u;
    _resident = NO;
    return self;
}

- (void)dealloc {
    NVMTLDevice *dev = _nvDevice;
    if (_resident && dev) {
        [dev unregisterActiveResidencySet:self];
    }
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}

- (uint64_t)allocatedSize {
    std::lock_guard<std::mutex> lock(_lock);
    return _committedAllocatedSize;
}

- (NSUInteger)allocationCount {
    std::lock_guard<std::mutex> lock(_lock);
    return _pendingSet.count;
}

- (uint64_t)currentGeneration {
    std::lock_guard<std::mutex> lock(_lock);
    return _currentGeneration;
}

- (void)setCurrentGeneration:(uint64_t)gen {
    std::lock_guard<std::mutex> lock(_lock);
    _currentGeneration = gen;
}

- (uint64_t)expiredGeneration {
    std::lock_guard<std::mutex> lock(_lock);
    return _expiredGeneration;
}

- (void)setExpiredGeneration:(uint64_t)gen {
    std::lock_guard<std::mutex> lock(_lock);
    _expiredGeneration = gen;
}

- (uint64_t)generationForAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(allocation);
    if (!unwrapped) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_lock);
    auto it = _allocGenerations.find((__bridge const void *)unwrapped);
    return (it != _allocGenerations.end()) ? it->second : 0u;
}

- (void)requestResidency {
    NVMTLDevice *dev = nil;
    {
        std::lock_guard<std::mutex> lock(_lock);
        _resident = YES;
        dev = _nvDevice;
    }
    if (dev) {
        [dev registerActiveResidencySet:self];
    }
}

- (void)endResidency {
    NVMTLDevice *dev = nil;
    {
        std::lock_guard<std::mutex> lock(_lock);
        _resident = NO;
        dev = _nvDevice;
    }
    if (dev) {
        [dev unregisterActiveResidencySet:self];
    }
}

- (void)addAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(allocation);
    if (!unwrapped) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    [_pendingSet addObject:unwrapped];
}

- (void)addAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                 count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!allocations || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(allocations[i]);
        if (unwrapped) {
            [_pendingSet addObject:unwrapped];
        }
    }
}

- (void)removeAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(allocation);
    if (!unwrapped) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    [_pendingSet removeObject:unwrapped];
}

- (void)removeAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                    count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!allocations || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(allocations[i]);
        if (unwrapped) {
            [_pendingSet removeObject:unwrapped];
        }
    }
}

- (void)removeAllAllocations {
    std::lock_guard<std::mutex> lock(_lock);
    [_pendingSet removeAllObjects];
}

- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(anAllocation);
    if (!unwrapped) {
        return NO;
    }
    std::lock_guard<std::mutex> lock(_lock);
    return [_pendingSet containsObject:unwrapped];
}

- (NSArray<id<MTLAllocation>> *)allAllocations API_AVAILABLE(macos(15.0)) {
    std::lock_guard<std::mutex> lock(_lock);
    return [_pendingSet allObjects];
}

- (NSArray<id<MTLAllocation>> *)allCommittedAllocations API_AVAILABLE(macos(15.0)) {
    std::lock_guard<std::mutex> lock(_lock);
    return _committedArray ? _committedArray : @[];
}

- (void)commit {
    std::lock_guard<std::mutex> lock(_lock);
    NSArray<id> *snap = [_pendingSet allObjects];
    uint64_t total = 0u;
    ++_currentGeneration;
    _allocGenerations.clear();
    for (id alloc in snap) {
        _allocGenerations[(__bridge const void *)alloc] = _currentGeneration;
        if ([alloc respondsToSelector:@selector(allocatedSize)]) {
            total += static_cast<uint64_t>([alloc allocatedSize]);
        } else if ([alloc respondsToSelector:@selector(currentAllocatedSize)]) {
            total += static_cast<uint64_t>([alloc currentAllocatedSize]);
        }
    }
    _committedArray = snap;
    _committedAllocatedSize = total;
}

- (NSArray *)committedAllocationsSnapshot NS_RETURNS_RETAINED {
    std::lock_guard<std::mutex> lock(_lock);
    return _committedArray ? _committedArray : @[];
}

@end

@implementation NVMTLFence {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    std::atomic<uint32_t> _stageMask;
    std::atomic<uint32_t> _signalValue;
    uint32_t _semSlot;
    uint64_t _semGpuVa;
    NVMTLBuffer *_semBackingBuf;
    BOOL _hasSemSlot;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _stageMask.store(0u, std::memory_order_relaxed);
    _signalValue.store(0u, std::memory_order_relaxed);
    _semSlot = 0u;
    _semGpuVa = 0u;
    _semBackingBuf = nil;
    NVMTLBuffer *backingBuf = nil;
    _hasSemSlot = [device allocFenceSemSlot:&_semSlot gpuVa:&_semGpuVa backingBuffer:&backingBuf];
    _semBackingBuf = backingBuf;
    return self;
}

- (void)dealloc {
    if (_hasSemSlot && _nvDevice) {
        [_nvDevice freeFenceSemSlot:_semSlot];
        _hasSemSlot = NO;
    }
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (uint64_t)semGpuVa {
    return _semGpuVa;
}
- (nullable NVMTLBuffer *)semBackingBuffer {
    return _semBackingBuf;
}

- (void)markUpdatedByStages:(uint32_t)stageMask {
    _stageMask.store(stageMask, std::memory_order_release);
}

- (uint32_t)advanceSignalValueForStages:(uint32_t)stageMask {
    _stageMask.store(stageMask, std::memory_order_release);
    uint32_t v = _signalValue.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    if (v == 0u) {
        v = _signalValue.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    }
    return v;
}

- (uint32_t)currentSignalValue {
    return _signalValue.load(std::memory_order_acquire);
}

- (uint32_t)lastUpdatedStages {
    return _stageMask.load(std::memory_order_acquire);
}

@end

@implementation NVMTLCounter {
    NSString *_name;
}

- (instancetype)initWithName:(NSString *)name {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = [name copy];
    return self;
}

- (NSString *)name {
    return _name;
}

- (BOOL)isEqual:(id)object {
    if (self == object) {
        return YES;
    }
    if (!object || ![object respondsToSelector:@selector(name)]) {
        return NO;
    }
    return [_name isEqualToString:[object name]];
}

- (NSUInteger)hash {
    return [_name hash];
}

@end

@implementation NVMTLCounterSet {
    NSString *_name;
    NSArray<id<MTLCounter>> *_counters;
}

- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = [name copy];
    _counters = [counters copy];
    return self;
}

- (NSString *)name {
    return _name;
}
- (NSArray<id<MTLCounter>> *)counters {
    return _counters;
}

- (BOOL)isEqual:(id)object {
    if (self == object) {
        return YES;
    }
    if (!object || ![object respondsToSelector:@selector(name)]) {
        return NO;
    }
    return [_name isEqualToString:[object name]];
}

- (NSUInteger)hash {
    return [_name hash];
}

@end

@implementation NVMTLCounterSampleBuffer {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _sampleCount;
    MTLStorageMode _storageMode;
    NVMTLBuffer *_backingBuffer;
    uint64_t _backingGpuVa;
    BOOL _isStatistic;
    NSUInteger _recordStride;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (NSString *)label {
    return _label ? _label : @"";
}
- (NSUInteger)sampleCount {
    return _sampleCount;
}
- (MTLStorageMode)storageMode {
    return _storageMode;
}
- (NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (uint64_t)backingGpuVa {
    return _backingGpuVa;
}
- (BOOL)isStatistic {
    return _isStatistic;
}
- (NSUInteger)recordStride {
    return _recordStride;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLCounterSampleBufferDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    const BOOL isTimestamp = (descriptor && descriptor.counterSet &&
                              [descriptor.counterSet.name isEqualToString:MTLCommonCounterSetTimestamp]);
    const BOOL isStatistic = (descriptor && descriptor.counterSet &&
                              [descriptor.counterSet.name isEqualToString:MTLCommonCounterSetStatistic]);
    if (!device || !descriptor || descriptor.sampleCount == 0u || (!isTimestamp && !isStatistic)) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLCounterErrorDomain
                                    code:MTLCounterSampleBufferErrorInvalid
                                userInfo:@{NSLocalizedDescriptionKey : @"Invalid counter sample buffer descriptor"}];
        }
        return nil;
    }

    if (descriptor.storageMode != MTLStorageModeShared && descriptor.storageMode != MTLStorageModePrivate) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLCounterErrorDomain
                           code:MTLCounterSampleBufferErrorInvalid
                       userInfo:@{NSLocalizedDescriptionKey : @"Unsupported storage mode for counter sample buffer"}];
        }
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }

    const NSUInteger strideBytes = isStatistic ? 128u : 16u;
    const NSUInteger totalBytes = descriptor.sampleCount * strideBytes;
    const MTLResourceOptions resOpts = (descriptor.storageMode == MTLStorageModePrivate) ? MTLResourceStorageModePrivate
                                                                                         : MTLResourceStorageModeShared;
    NVMTLBuffer *buf = [[NVMTLBuffer alloc] initWithDevice:device
                                                    length:totalBytes
                                                   options:resOpts
                                                     bytes:nullptr
                                                    noCopy:NO
                                               deallocator:nil];
    if (!buf || [buf gpuAddress] == 0u) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLCounterErrorDomain
                                    code:MTLCounterSampleBufferErrorOutOfMemory
                                userInfo:@{NSLocalizedDescriptionKey : @"Failed to allocate counter sample buffer"}];
        }
        return nil;
    }

    // Fill with 0xFF so unsampled entries resolve to MTLCounterErrorValue on both CPU and GPU paths.
    if (descriptor.storageMode == MTLStorageModeShared && [buf contents]) {
        memset([buf contents], 0xff, totalBytes);
    } else if (descriptor.storageMode != MTLStorageModePrivate || ![device fillPrivateBuffer:buf
                                                                                       value:0xffu
                                                                                      length:totalBytes]) {
        if (error) {
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorInternal
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to initialize counter samples"}];
        }
        return nil;
    }

    _nvDevice = device;
    _label = descriptor.label ? [descriptor.label copy] : @"";
    _sampleCount = descriptor.sampleCount;
    _storageMode = descriptor.storageMode;
    _backingBuffer = buf;
    _backingGpuVa = [buf gpuAddress];
    _isStatistic = isStatistic;
    _recordStride = strideBytes;
    if (isStatistic) {
        [device markStatisticsCountersEnabled];
    }
    return self;
}

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (_storageMode == MTLStorageModePrivate || !_backingBuffer || ![_backingBuffer contents]) {
        return nil;
    }
    if (range.location > _sampleCount || range.length > _sampleCount - range.location) {
        return nil;
    }
    const uint8_t *base = static_cast<const uint8_t *>([_backingBuffer contents]);
    if (_isStatistic) {
        NSMutableData *out = [NSMutableData dataWithLength:range.length * sizeof(MTLCounterResultStatistic)];
        if (!out) {
            return nil;
        }
        MTLCounterResultStatistic *dst = static_cast<MTLCounterResultStatistic *>(out.mutableBytes);
        for (NSUInteger i = 0u; i < range.length; ++i) {
            const uint8_t *rec = base + (range.location + i) * 128u;
            uint32_t valid = 0u;
            memcpy(&valid, rec + 96u, sizeof(valid));
            MTLCounterResultStatistic s;
            if (valid == 1u) {
                memcpy(&s.tessellationInputPatches, rec + 0u, sizeof(uint64_t));
                memcpy(&s.vertexInvocations, rec + 16u, sizeof(uint64_t));
                memcpy(&s.postTessellationVertexInvocations, rec + 32u, sizeof(uint64_t));
                memcpy(&s.clipperInvocations, rec + 48u, sizeof(uint64_t));
                memcpy(&s.clipperPrimitivesOut, rec + 64u, sizeof(uint64_t));
                memcpy(&s.fragmentInvocations, rec + 80u, sizeof(uint64_t));
                s.fragmentsPassed = MTLCounterErrorValue;
                s.computeKernelInvocations = MTLCounterErrorValue;
            } else {
                memset(&s, 0xff, sizeof(s));
            }
            dst[i] = s;
        }
        return out;
    }

    NSMutableData *out = [NSMutableData dataWithLength:range.length * sizeof(uint64_t)];
    if (!out) {
        return nil;
    }
    uint64_t *dst = static_cast<uint64_t *>(out.mutableBytes);
    for (NSUInteger i = 0u; i < range.length; ++i) {
        const uint8_t *rec = base + (range.location + i) * 16u;
        uint32_t payload = 0u;
        uint64_t ts = MTLCounterErrorValue;
        memcpy(&payload, rec, sizeof(payload));
        memcpy(&ts, rec + 8u, sizeof(ts));
        dst[i] = (payload == 1u) ? ts : MTLCounterErrorValue;
    }
    return out;
}

@end

static void mtlDataTypeSizeAndAlign(MTLDataType dt, NSUInteger *outSize, NSUInteger *outAlign) {
    NSUInteger sz = 4u;
    NSUInteger al = 4u;
    switch (dt) {
    case MTLDataTypeBool:
    case MTLDataTypeChar:
    case MTLDataTypeUChar:
        sz = 1u;
        al = 1u;
        break;
    case MTLDataTypeBool2:
    case MTLDataTypeChar2:
    case MTLDataTypeUChar2:
        sz = 2u;
        al = 2u;
        break;
    case MTLDataTypeBool3:
    case MTLDataTypeChar3:
    case MTLDataTypeUChar3:
    case MTLDataTypeBool4:
    case MTLDataTypeChar4:
    case MTLDataTypeUChar4:
        sz = 4u;
        al = 4u;
        break;
    case MTLDataTypeShort:
    case MTLDataTypeUShort:
    case MTLDataTypeHalf:
        sz = 2u;
        al = 2u;
        break;
    case MTLDataTypeShort2:
    case MTLDataTypeUShort2:
    case MTLDataTypeHalf2:
        sz = 4u;
        al = 4u;
        break;
    case MTLDataTypeShort3:
    case MTLDataTypeUShort3:
    case MTLDataTypeHalf3:
    case MTLDataTypeShort4:
    case MTLDataTypeUShort4:
    case MTLDataTypeHalf4:
        sz = 8u;
        al = 8u;
        break;
    case MTLDataTypeInt:
    case MTLDataTypeUInt:
    case MTLDataTypeFloat:
        sz = 4u;
        al = 4u;
        break;
    case MTLDataTypeInt2:
    case MTLDataTypeUInt2:
    case MTLDataTypeFloat2:
    case MTLDataTypeLong:
    case MTLDataTypeULong:
    case MTLDataTypePointer:
    case MTLDataTypeTexture:
    case MTLDataTypeSampler:
    case MTLDataTypeRenderPipeline:
    case MTLDataTypeComputePipeline:
    case MTLDataTypeIndirectCommandBuffer:
    case MTLDataTypeVisibleFunctionTable:
    case MTLDataTypeIntersectionFunctionTable:
    case MTLDataTypePrimitiveAccelerationStructure:
    case MTLDataTypeInstanceAccelerationStructure:
        sz = 8u;
        al = 8u;
        break;
    case MTLDataTypeInt3:
    case MTLDataTypeUInt3:
    case MTLDataTypeFloat3:
    case MTLDataTypeInt4:
    case MTLDataTypeUInt4:
    case MTLDataTypeFloat4:
    case MTLDataTypeLong2:
    case MTLDataTypeULong2:
        sz = 16u;
        al = 16u;
        break;
    case MTLDataTypeLong3:
    case MTLDataTypeULong3:
    case MTLDataTypeLong4:
    case MTLDataTypeULong4:
        sz = 32u;
        al = 32u;
        break;
    case MTLDataTypeFloat2x2:
        sz = 16u;
        al = 8u;
        break;
    case MTLDataTypeFloat2x3:
        sz = 32u;
        al = 16u;
        break;
    case MTLDataTypeFloat2x4:
        sz = 32u;
        al = 16u;
        break;
    case MTLDataTypeFloat3x2:
        sz = 24u;
        al = 8u;
        break;
    case MTLDataTypeFloat3x3:
        sz = 48u;
        al = 16u;
        break;
    case MTLDataTypeFloat3x4:
        sz = 48u;
        al = 16u;
        break;
    case MTLDataTypeFloat4x2:
        sz = 32u;
        al = 8u;
        break;
    case MTLDataTypeFloat4x3:
        sz = 64u;
        al = 16u;
        break;
    case MTLDataTypeFloat4x4:
        sz = 64u;
        al = 16u;
        break;
    case MTLDataTypeHalf2x2:
        sz = 8u;
        al = 4u;
        break;
    case MTLDataTypeHalf2x3:
        sz = 16u;
        al = 8u;
        break;
    case MTLDataTypeHalf2x4:
        sz = 16u;
        al = 8u;
        break;
    case MTLDataTypeHalf3x2:
        sz = 12u;
        al = 4u;
        break;
    case MTLDataTypeHalf3x3:
        sz = 24u;
        al = 8u;
        break;
    case MTLDataTypeHalf3x4:
        sz = 24u;
        al = 8u;
        break;
    case MTLDataTypeHalf4x2:
        sz = 16u;
        al = 4u;
        break;
    case MTLDataTypeHalf4x3:
        sz = 32u;
        al = 8u;
        break;
    case MTLDataTypeHalf4x4:
        sz = 32u;
        al = 8u;
        break;
    default:
        sz = 8u;
        al = 8u;
        break;
    }
    if (outSize)
        *outSize = sz;
    if (outAlign)
        *outAlign = al;
}

struct NVMTLArgSlot {
    NSUInteger offset;
    NSUInteger size;
    MTLDataType dataType;
};

static NSUInteger countStructArgSlots(MTLStructType *structType, int depth);
static NSUInteger countArrayArgSlots(MTLArrayType *arr, int depth);
static void structByteSizeAndAlign(MTLStructType *structType, NSUInteger *outSize, NSUInteger *outAlign, int depth);
static void arrayByteSizeAndAlign(MTLArrayType *arr, NSUInteger *outSize, NSUInteger *outAlign, int depth);

static NSUInteger countArrayArgSlots(MTLArrayType *arr, int depth) {
    if (!arr || depth > 16) {
        return 0u;
    }
    const NSUInteger count = arr.arrayLength;
    if (count == 0u) {
        return 0u;
    }
    if (arr.argumentIndexStride > 0u) {
        return count * arr.argumentIndexStride;
    }
    NSUInteger perElem = 1u;
    if (arr.elementType == MTLDataTypeStruct) {
        perElem = countStructArgSlots([arr elementStructType], depth + 1);
    } else if (arr.elementType == MTLDataTypeArray) {
        perElem = countArrayArgSlots([arr elementArrayType], depth + 1);
    }
    return count * (perElem ? perElem : 1u);
}

static NSUInteger countStructArgSlots(MTLStructType *structType, int depth) {
    if (!structType || depth > 16) {
        return 0u;
    }
    NSUInteger maxSlotEnd = 0u;
    NSUInteger sum = 0u;
    for (MTLStructMember *member in structType.members) {
        NSUInteger span = 1u;
        if (member.dataType == MTLDataTypeArray) {
            span = countArrayArgSlots([member arrayType], depth + 1);
        } else if (member.dataType == MTLDataTypeStruct) {
            span = countStructArgSlots([member structType], depth + 1);
        }
        if (span == 0u) {
            span = 1u;
        }
        if (member.argumentIndex != NSNotFound) {
            NSUInteger end = member.argumentIndex + span;
            if (end > maxSlotEnd) {
                maxSlotEnd = end;
            }
        }
        sum += span;
    }
    return maxSlotEnd ? maxSlotEnd : sum;
}

static void arrayByteSizeAndAlign(MTLArrayType *arr, NSUInteger *outSize, NSUInteger *outAlign, int depth) {
    NSUInteger sz = 8u;
    NSUInteger al = 8u;
    if (arr && depth <= 16) {
        NSUInteger elemSz = 8u;
        NSUInteger elemAl = 8u;
        if (arr.elementType == MTLDataTypeStruct) {
            structByteSizeAndAlign([arr elementStructType], &elemSz, &elemAl, depth + 1);
        } else if (arr.elementType == MTLDataTypeArray) {
            arrayByteSizeAndAlign([arr elementArrayType], &elemSz, &elemAl, depth + 1);
        } else {
            mtlDataTypeSizeAndAlign(arr.elementType, &elemSz, &elemAl);
        }
        NSUInteger stride = arr.stride ? arr.stride : ((elemSz + elemAl - 1u) & ~(elemAl - 1u));
        if (stride == 0u) {
            stride = 8u;
        }
        sz = arr.arrayLength * stride;
        al = elemAl;
    }
    if (outSize)
        *outSize = sz;
    if (outAlign)
        *outAlign = al;
}

static void structByteSizeAndAlign(MTLStructType *structType, NSUInteger *outSize, NSUInteger *outAlign, int depth) {
    NSUInteger endOff = 0u;
    NSUInteger maxAl = 1u;
    if (structType && depth <= 16) {
        for (MTLStructMember *member in structType.members) {
            NSUInteger mSz = 8u;
            NSUInteger mAl = 8u;
            if (member.dataType == MTLDataTypeArray) {
                arrayByteSizeAndAlign([member arrayType], &mSz, &mAl, depth + 1);
            } else if (member.dataType == MTLDataTypeStruct) {
                structByteSizeAndAlign([member structType], &mSz, &mAl, depth + 1);
            } else {
                mtlDataTypeSizeAndAlign(member.dataType, &mSz, &mAl);
            }
            if (mAl > maxAl) {
                maxAl = mAl;
            }
            if (member.offset + mSz > endOff) {
                endOff = member.offset + mSz;
            }
        }
    }
    NSUInteger sz = endOff ? ((endOff + maxAl - 1u) & ~(maxAl - 1u)) : maxAl;
    if (outSize)
        *outSize = sz;
    if (outAlign)
        *outAlign = maxAl;
}

static void populateSlotsFromStruct(MTLStructType *structType,
                                    NVMTLDevice *device,
                                    NSUInteger baseOffset,
                                    NSUInteger baseArgIndex,
                                    std::unordered_map<NSUInteger, NVMTLArgSlot> &slots,
                                    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *nestedLayouts,
                                    NSUInteger *ioEndOffset,
                                    NSUInteger *ioMaxAlign,
                                    int depth);

static void populateSlotsFromArray(MTLArrayType *arr,
                                   NVMTLDevice *device,
                                   NSUInteger baseOffset,
                                   NSUInteger baseArgIndex,
                                   BOOL hasArgIndex,
                                   std::unordered_map<NSUInteger, NVMTLArgSlot> &slots,
                                   NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *nestedLayouts,
                                   NSUInteger *ioEndOffset,
                                   NSUInteger *ioMaxAlign,
                                   int depth) {
    if (!arr || depth > 16) {
        return;
    }
    const NSUInteger count = arr.arrayLength;
    const MTLDataType elemType = arr.elementType;
    NSUInteger elemSz = 8u;
    NSUInteger elemAl = 8u;
    if (elemType == MTLDataTypeStruct) {
        structByteSizeAndAlign([arr elementStructType], &elemSz, &elemAl, depth + 1);
    } else if (elemType == MTLDataTypeArray) {
        arrayByteSizeAndAlign([arr elementArrayType], &elemSz, &elemAl, depth + 1);
    } else {
        mtlDataTypeSizeAndAlign(elemType, &elemSz, &elemAl);
    }
    if (elemAl > *ioMaxAlign) {
        *ioMaxAlign = elemAl;
    }

    NSUInteger stride = arr.stride ? arr.stride : ((elemSz + elemAl - 1u) & ~(elemAl - 1u));
    if (stride == 0u) {
        stride = 8u;
    }

    NSUInteger argStride = arr.argumentIndexStride;
    if (argStride == 0u) {
        if (elemType == MTLDataTypeStruct) {
            argStride = countStructArgSlots([arr elementStructType], depth + 1);
        } else if (elemType == MTLDataTypeArray) {
            argStride = countArrayArgSlots([arr elementArrayType], depth + 1);
        }
        if (argStride == 0u) {
            argStride = 1u;
        }
    }

    NVMTLIndirectArgumentBufferLayout *sharedNestedLayout = nil;
    if (elemType == MTLDataTypePointer && nestedLayouts && hasArgIndex) {
        MTLPointerType *pt = [arr elementPointerType];
        if (pt && pt.elementType == MTLDataTypeStruct && [pt elementStructType]) {
            sharedNestedLayout = [[NVMTLIndirectArgumentBufferLayout alloc] initWithStructType:[pt elementStructType]
                                                                                        device:device];
        }
    }

    for (NSUInteger k = 0u; k < count; ++k) {
        const NSUInteger elemOff = baseOffset + k * stride;
        const NSUInteger elemArg = baseArgIndex + k * argStride;
        if (elemType == MTLDataTypeStruct) {
            populateSlotsFromStruct([arr elementStructType],
                                    device,
                                    elemOff,
                                    elemArg,
                                    slots,
                                    nestedLayouts,
                                    ioEndOffset,
                                    ioMaxAlign,
                                    depth + 1);
        } else if (elemType == MTLDataTypeArray) {
            populateSlotsFromArray([arr elementArrayType],
                                   device,
                                   elemOff,
                                   elemArg,
                                   hasArgIndex,
                                   slots,
                                   nestedLayouts,
                                   ioEndOffset,
                                   ioMaxAlign,
                                   depth + 1);
        } else {
            if (hasArgIndex) {
                slots[elemArg] = NVMTLArgSlot {elemOff, elemSz, elemType};
                if (sharedNestedLayout) {
                    nestedLayouts[@(elemArg)] = sharedNestedLayout;
                }
            }
            if (elemOff + elemSz > *ioEndOffset) {
                *ioEndOffset = elemOff + elemSz;
            }
        }
    }
    if (baseOffset + count * stride > *ioEndOffset) {
        *ioEndOffset = baseOffset + count * stride;
    }
}

static void populateSlotsFromStruct(MTLStructType *structType,
                                    NVMTLDevice *device,
                                    NSUInteger baseOffset,
                                    NSUInteger baseArgIndex,
                                    std::unordered_map<NSUInteger, NVMTLArgSlot> &slots,
                                    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *nestedLayouts,
                                    NSUInteger *ioEndOffset,
                                    NSUInteger *ioMaxAlign,
                                    int depth) {
    if (!structType || depth > 16) {
        return;
    }
    for (MTLStructMember *member in structType.members) {
        const NSUInteger off = baseOffset + member.offset;
        const BOOL hasArgIdx = (member.argumentIndex != NSNotFound);
        const NSUInteger argIdx = hasArgIdx ? (baseArgIndex + member.argumentIndex) : baseArgIndex;
        const MTLDataType dt = member.dataType;

        if (dt == MTLDataTypeArray) {
            populateSlotsFromArray([member arrayType],
                                   device,
                                   off,
                                   argIdx,
                                   hasArgIdx,
                                   slots,
                                   nestedLayouts,
                                   ioEndOffset,
                                   ioMaxAlign,
                                   depth + 1);
        } else if (dt == MTLDataTypeStruct) {
            populateSlotsFromStruct(
                [member structType], device, off, argIdx, slots, nestedLayouts, ioEndOffset, ioMaxAlign, depth + 1);
        } else {
            NSUInteger sz = 8u;
            NSUInteger al = 8u;
            mtlDataTypeSizeAndAlign(dt, &sz, &al);
            if (al > *ioMaxAlign) {
                *ioMaxAlign = al;
            }
            if (hasArgIdx) {
                slots[argIdx] = NVMTLArgSlot {off, sz, dt};
                if (dt == MTLDataTypePointer && nestedLayouts) {
                    MTLPointerType *pt = [member pointerType];
                    if (pt && pt.elementType == MTLDataTypeStruct && [pt elementStructType]) {
                        NVMTLIndirectArgumentBufferLayout *subLayout =
                            [[NVMTLIndirectArgumentBufferLayout alloc] initWithStructType:[pt elementStructType]
                                                                                   device:device];
                        if (subLayout) {
                            nestedLayouts[@(argIdx)] = subLayout;
                        }
                    }
                }
            }
            if (off + sz > *ioEndOffset) {
                *ioEndOffset = off + sz;
            }
        }
    }
}

static MTLDataType airSlotKindToMtlDataType(NVAirArgSlotKind kind) {
    switch (kind) {
    case NVAIR_ARG_SLOT_BUFFER:
    case NVAIR_ARG_SLOT_INDIRECT_BUFFER:
        return MTLDataTypePointer;
    case NVAIR_ARG_SLOT_TEXTURE:
        return MTLDataTypeTexture;
    case NVAIR_ARG_SLOT_SAMPLER:
        return MTLDataTypeSampler;
    case NVAIR_ARG_SLOT_ICB:
        return MTLDataTypeIndirectCommandBuffer;
    case NVAIR_ARG_SLOT_RENDER_PIPELINE:
        return MTLDataTypeRenderPipeline;
    case NVAIR_ARG_SLOT_COMPUTE_PIPELINE:
        return MTLDataTypeComputePipeline;
    case NVAIR_ARG_SLOT_VISIBLE_FUNC_TABLE:
        return MTLDataTypeVisibleFunctionTable;
    case NVAIR_ARG_SLOT_INTERSECTION_FUNC_TABLE:
        return MTLDataTypeIntersectionFunctionTable;
    case NVAIR_ARG_SLOT_CONSTANT:
    default:
        return MTLDataTypeUInt;
    }
}

@implementation NVMTLIndirectArgumentBufferLayout {
    NVMTLDevice *_nvDevice;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::unordered_map<NSUInteger, NVMTLArgSlot> _slots;
    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *_nestedLayouts;
}

- (const std::unordered_map<NSUInteger, NVMTLArgSlot> &)slots {
    return _slots;
}
- (BOOL)bufferLayoutMatchesFrontEndLayout {
    return YES;
}
- (NSUInteger)encodedLength {
    return _encodedLength;
}
- (NSUInteger)alignment {
    return _alignment;
}
- (uint32_t)hashValue {
    return 0u;
}
- (uint32_t)hashOffset {
    return 0u;
}
- (uint32_t)hashMask {
    return 0u;
}
- (uint32_t)hashSignature {
    return 0u;
}

- (nullable instancetype)initWithStructType:(MTLStructType *)structType device:(NVMTLDevice *)device {
    if (!structType || !device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _alignment = 8u;
    _nestedLayouts = [NSMutableDictionary dictionary];
    if ([super respondsToSelector:@selector(setStructType:withDevice:)]) {
        [super setStructType:structType withDevice:static_cast<id<MTLDevice>>(device)];
    }

    NSUInteger endOff = 0u;
    populateSlotsFromStruct(structType, device, 0u, 0u, _slots, _nestedLayouts, &endOff, &_alignment, 0);
    _encodedLength = endOff ? ((endOff + _alignment - 1u) & ~(_alignment - 1u)) : _alignment;
    return self;
}

- (nullable instancetype)initWithAirReflection:(const NVAirArgBufferReflection *)reflection
                                   layoutIndex:(uint32_t)layoutIndex
                                        device:(NVMTLDevice *)device {
    if (!reflection || !device || layoutIndex >= reflection->num_layouts) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _nestedLayouts = [NSMutableDictionary dictionary];

    const NVAirArgBufferLayout &lay = reflection->layouts[layoutIndex];
    _alignment = lay.alignment ? lay.alignment : 8u;
    _encodedLength = lay.encoded_length ? lay.encoded_length : _alignment;

    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *subCache = [NSMutableDictionary dictionary];
    for (uint32_t i = 0u; i < lay.num_slots; ++i) {
        const uint32_t si = lay.first_slot + i;
        if (si >= reflection->num_slots) {
            break;
        }
        const NVAirArgBufferSlot &s = reflection->slots[si];
        _slots[s.arg_index] = NVMTLArgSlot {static_cast<NSUInteger>(s.byte_offset),
                                            static_cast<NSUInteger>(s.byte_size ? s.byte_size : 8u),
                                            airSlotKindToMtlDataType(s.kind)};
        if (s.nested_layout_index >= 0 &&
            static_cast<uint32_t>(s.nested_layout_index) < reflection->num_layouts &&
            static_cast<uint32_t>(s.nested_layout_index) != layoutIndex) {
            NSNumber *key = @(s.nested_layout_index);
            NVMTLIndirectArgumentBufferLayout *sub = subCache[key];
            if (!sub) {
                sub = [[NVMTLIndirectArgumentBufferLayout alloc]
                    initWithAirReflection:reflection
                              layoutIndex:static_cast<uint32_t>(s.nested_layout_index)
                                   device:device];
                if (sub) {
                    subCache[key] = sub;
                }
            }
            if (sub) {
                _nestedLayouts[@(s.arg_index)] = sub;
            }
        }
    }
    return self;
}

- (nullable id)bufferLayoutForResourceAtIndex:(NSUInteger)index {
    return _nestedLayouts[@(index)];
}

- (NSUInteger)constantOffsetAtIndex:(NSUInteger)index {
    auto it = _slots.find(index);
    return (it != _slots.end()) ? it->second.offset : NSNotFound;
}

- (uint64_t)readU64AtIndex:(NSUInteger)index inBuffer:(id<MTLBuffer>)buffer atOffset:(NSUInteger)offset {
    if (!buffer) {
        return 0ull;
    }
    auto it = _slots.find(index);
    if (it == _slots.end()) {
        return 0ull;
    }
    const uint8_t *base = static_cast<const uint8_t *>([buffer contents]);
    if (!base || offset + it->second.offset + sizeof(uint64_t) > [buffer length]) {
        return 0ull;
    }
    uint64_t val = 0ull;
    memcpy(&val, base + offset + it->second.offset, sizeof(val));
    return val;
}

- (void *)virtualAddressForBufferAtIndex:(NSUInteger)index
                inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                atOffset:(NSUInteger)offset {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self readU64AtIndex:index
                                                                       inBuffer:buffer
                                                                       atOffset:offset]));
}

- (uint64_t)uniqueIdentifierForTextureAtIndex:(NSUInteger)index
                     inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                     atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForSamplerAtIndex:(NSUInteger)index
                     inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                     atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForComputePipelineAtIndex:(NSUInteger)index
                             inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                             atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForRenderPipelineAtIndex:(NSUInteger)index
                            inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                            atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForIndirectCommandBufferAtIndex:(NSUInteger)index
                                   inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                   atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForVisibleFunctionTableAtIndex:(NSUInteger)index
                                  inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                  atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForIntersectionFunctionTableAtIndex:(NSUInteger)index
                                       inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                       atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForDepthStencilStateAtIndex:(NSUInteger)index
                               inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                               atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForPrimitiveAccelerationStructureAtIndex:(NSUInteger)index
                                            inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                            atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForInstanceAccelerationStructureAtIndex:(NSUInteger)index
                                           inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                           atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

@end

@protocol NVMTLResourceHandleSPI <NSObject>
@optional
- (MTLResourceID)gpuResourceID;
@end

@implementation NVMTLArgumentEncoder {
    NVMTLDevice *_nvDevice;
    NVMTLIndirectArgumentBufferLayout *_nvLayout;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::unordered_map<NSUInteger, NVMTLArgSlot> _slots;
    id<MTLBuffer> _argBuffer;
    NSUInteger _argOffset;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (NSUInteger)encodedLength {
    return _encodedLength;
}
- (NSUInteger)alignment {
    return _alignment;
}
- (nullable NVMTLIndirectArgumentBufferLayout *)layout {
    return _nvLayout;
}

- (nullable instancetype)initWithLayout:(NVMTLIndirectArgumentBufferLayout *)layout device:(NVMTLDevice *)device {
    return [self initWithDevice:device layout:layout];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device layout:(NVMTLIndirectArgumentBufferLayout *)layout {
    if (!device || !layout) {
        return nil;
    }
    self = [super initWithLayout:layout device:static_cast<id<MTLDevice>>(device)];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _nvLayout = layout;
    _encodedLength = layout.encodedLength;
    _alignment = layout.alignment;
    _slots = [layout slots];
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device arguments:(NSArray<MTLArgumentDescriptor *> *)arguments {
    if (!device) {
        return nil;
    }
    self = [super initWithLayout:nil device:static_cast<id<MTLDevice>>(device)];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _alignment = 8u;

    NSArray<MTLArgumentDescriptor *> *sorted =
        [arguments sortedArrayUsingComparator:^NSComparisonResult(MTLArgumentDescriptor *a, MTLArgumentDescriptor *b) {
            if (a.index < b.index)
                return NSOrderedAscending;
            if (a.index > b.index)
                return NSOrderedDescending;
            return NSOrderedSame;
        }];

    NSUInteger cursor = 0u;
    for (MTLArgumentDescriptor *desc in sorted) {
        NSUInteger elemSz = 8u;
        NSUInteger elemAl = 8u;
        mtlDataTypeSizeAndAlign(desc.dataType, &elemSz, &elemAl);
        if (desc.constantBlockAlignment > elemAl) {
            elemAl = desc.constantBlockAlignment;
        }
        if (elemAl > _alignment) {
            _alignment = elemAl;
        }
        NSUInteger count = desc.arrayLength ? desc.arrayLength : 1u;
        NSUInteger stride = (elemSz + elemAl - 1u) & ~(elemAl - 1u);
        for (NSUInteger k = 0u; k < count; ++k) {
            cursor = (cursor + elemAl - 1u) & ~(elemAl - 1u);
            _slots[desc.index + k] = NVMTLArgSlot {cursor, elemSz, desc.dataType};
            cursor += stride;
        }
    }
    _encodedLength = cursor ? ((cursor + _alignment - 1u) & ~(_alignment - 1u)) : _alignment;
    return self;
}

- (void)setArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    _argBuffer = argumentBuffer;
    _argOffset = offset;
}

- (void)setIndirectArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    [self setArgumentBuffer:argumentBuffer offset:offset];
}

- (void)setArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement {
    _argBuffer = argumentBuffer;
    _argOffset = startOffset + arrayElement * _encodedLength;
}

- (nullable uint8_t *)slotPtrForIndex:(NSUInteger)index outSize:(NSUInteger *)outSize {
    if (!_argBuffer) {
        return nullptr;
    }
    auto it = _slots.find(index);
    if (it == _slots.end()) {
        return nullptr;
    }
    uint8_t *base = static_cast<uint8_t *>([_argBuffer contents]);
    if (!base) {
        return nullptr;
    }
    NSUInteger off = _argOffset + it->second.offset;
    if (off + it->second.size > [_argBuffer length]) {
        return nullptr;
    }
    if (outSize) {
        *outSize = it->second.size;
    }
    return base + off;
}

- (void)writeU64:(uint64_t)val atIndex:(NSUInteger)index {
    NSUInteger sz = 0u;
    uint8_t *dst = [self slotPtrForIndex:index outSize:&sz];
    if (!dst || sz < sizeof(uint64_t)) {
        return;
    }
    memcpy(dst, &val, sizeof(val));
}

- (void)writeResourceIdOfObject:(nullable id)obj atIndex:(NSUInteger)index {
    uint64_t handle = 0ull;
    if (obj && [obj respondsToSelector:@selector(gpuResourceID)]) {
        handle = [static_cast<id<NVMTLResourceHandleSPI>>(obj) gpuResourceID]._impl;
    }
    [self writeU64:handle atIndex:index];
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    uint64_t va = (buffer && [buffer respondsToSelector:@selector(gpuAddress)])
                      ? ([buffer gpuAddress] + static_cast<uint64_t>(offset))
                      : 0ull;
    [self writeU64:va atIndex:index];
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    if (!buffers || !offsets) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    uint64_t handle = 0ull;
    if (texture && [texture isKindOfClass:[NVMTLTexture class]]) {
        handle = static_cast<uint64_t>(static_cast<NVMTLTexture *>(texture).shaderTextureHandle);
    } else if (texture && [texture respondsToSelector:@selector(gpuResourceID)]) {
        handle = [texture gpuResourceID]._impl;
    }
    [self writeU64:handle atIndex:index];
}

- (void)setTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    if (!textures) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    uint64_t handle = 0ull;
    if (sampler && [sampler isKindOfClass:[NVMTLSamplerState class]]) {
        handle = static_cast<uint64_t>((static_cast<NVMTLSamplerState *>(sampler).tscSlot & 0xfffu) << 20u);
    } else if (sampler && [sampler respondsToSelector:@selector(gpuResourceID)]) {
        handle = [sampler gpuResourceID]._impl;
    }
    [self writeU64:handle atIndex:index];
}

- (void)setSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    if (!samplers) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setRenderPipelineState:(nullable id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:pipeline atIndex:index];
}

- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> _Nullable *_Nonnull)pipelines
                      withRange:(NSRange)range {
    if (!pipelines) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setRenderPipelineState:pipelines[i] atIndex:range.location + i];
    }
}

- (void)setComputePipelineState:(nullable id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:pipeline atIndex:index];
}

- (void)setComputePipelineStates:(const id<MTLComputePipelineState> _Nullable *_Nonnull)pipelines
                       withRange:(NSRange)range {
    if (!pipelines) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setComputePipelineState:pipelines[i] atIndex:range.location + i];
    }
}

- (void)setIndirectCommandBuffer:(nullable id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                         atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:indirectCommandBuffer atIndex:index];
}

- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> _Nullable *_Nonnull)buffers
                        withRange:(NSRange)range {
    if (!buffers) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setIndirectCommandBuffer:buffers[i] atIndex:range.location + i];
    }
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:visibleFunctionTable atIndex:index];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                       withRange:(NSRange)range {
    if (!visibleFunctionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVisibleFunctionTable:visibleFunctionTables[i] atIndex:range.location + i];
    }
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)index {
    [self setVisibleFunctionTable:visibleFunctionTable atIndex:index];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                 withBufferRange:(NSRange)range {
    [self setVisibleFunctionTables:visibleFunctionTables withRange:range];
}

- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:intersectionFunctionTable atIndex:index];
}

- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> _Nullable *_Nonnull)intersectionFunctionTables
                            withRange:(NSRange)range {
    if (!intersectionFunctionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setIntersectionFunctionTable:intersectionFunctionTables[i] atIndex:range.location + i];
    }
}

- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                       atBufferIndex:(NSUInteger)index {
    [self setIntersectionFunctionTable:intersectionFunctionTable atIndex:index];
}

- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> _Nullable *_Nonnull)intersectionFunctionTables
                      withBufferRange:(NSRange)range {
    [self setIntersectionFunctionTables:intersectionFunctionTables withRange:range];
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:depthStencilState atIndex:index];
}

- (void)setDepthStencilStates:(const id<MTLDepthStencilState> _Nullable *_Nonnull)depthStencilStates
                    withRange:(NSRange)range {
    if (!depthStencilStates) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setDepthStencilState:depthStencilStates[i] atIndex:range.location + i];
    }
}

- (void)setAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                         atIndex:(NSUInteger)index {
    [self writeResourceIdOfObject:accelerationStructure atIndex:index];
}

- (nullable void *)constantDataAtIndex:(NSUInteger)index {
    return [self slotPtrForIndex:index outSize:nullptr];
}

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index {
    if (_nvLayout) {
        id subLayout = [_nvLayout bufferLayoutForResourceAtIndex:index];
        if (subLayout && [subLayout isKindOfClass:[NVMTLIndirectArgumentBufferLayout class]]) {
            return static_cast<id<MTLArgumentEncoder>>([[NVMTLArgumentEncoder alloc]
                initWithDevice:_nvDevice
                        layout:static_cast<NVMTLIndirectArgumentBufferLayout *>(subLayout)]);
        }
    }
    return nil;
}

@end

static constexpr NSUInteger kNVMTLAttributeStrideStatic = ~static_cast<NSUInteger>(0u);

static inline uint8_t *icbSlotCpuPtr(NVMTLBuffer *buf, NSUInteger index) {
    auto *base = static_cast<uint8_t *>([buf contents]);
    const NSUInteger length = buf.length;
    if (!base || length < NV_ICB_HEADER_BYTES || index >= (length - NV_ICB_HEADER_BYTES) / NV_ICB_SLOT_BYTES) {
        return nullptr;
    }
    return base + NV_ICB_HEADER_BYTES + index * NV_ICB_SLOT_BYTES;
}

static inline uint8_t *icbSlotCpuPtrMut(NVMTLBuffer *buf, NSUInteger index) {
    uint8_t *slot = icbSlotCpuPtr(buf, index);
    if (slot)
        [buf markDirtyRange:NSMakeRange(NV_ICB_HEADER_BYTES + index * NV_ICB_SLOT_BYTES, NV_ICB_SLOT_BYTES)];
    return slot;
}

static inline void icbWriteU32(uint8_t *slot, uint32_t off, uint32_t val) { memcpy(slot + off, &val, sizeof(val)); }

static inline uint32_t icbReadU32(const uint8_t *slot, uint32_t off) {
    uint32_t val = 0u;
    memcpy(&val, slot + off, sizeof(val));
    return val;
}

static inline void icbWriteU64(uint8_t *slot, uint32_t off, uint64_t val) { memcpy(slot + off, &val, sizeof(val)); }

static inline uint64_t icbReadU64(const uint8_t *slot, uint32_t off) {
    uint64_t val = 0ull;
    memcpy(&val, slot + off, sizeof(val));
    return val;
}

static uint64_t resolveIcbBufferVa(id<MTLBuffer> _Nullable buffer, NSUInteger offset) {
    if (!buffer || ![buffer respondsToSelector:@selector(gpuAddress)]) {
        return 0ull;
    }
    uint64_t base = [buffer gpuAddress];
    return base ? (base + static_cast<uint64_t>(offset)) : 0ull;
}

@implementation NVMTLIndirectComputeCommand {
    NVMTLBuffer *_backing;
    NSUInteger _index;
}

- (instancetype)initWithBuffer:(NVMTLBuffer *)backingBuffer commandIndex:(NSUInteger)index {
    self = [super init];
    if (self) {
        _backing = backingBuffer;
        _index = index;
    }
    return self;
}

- (void)reset {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        memset(slot, 0, NV_ICB_SLOT_BYTES);
    }
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    uint64_t pid = [pipelineState isKindOfClass:[NVMTLComputePipelineState class]]
                       ? static_cast<NVMTLComputePipelineState *>(pipelineState).icbTemplateGpuVa
                       : 0ull;
    icbWriteU64(slot, NV_ICB_OFF_PIPELINE_ID, pid);
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_HAS_PIPELINE);
}

- (void)setKernelBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setKernelBuffer:buffer offset:offset attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setKernelBuffer:(nullable id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    icbWriteU64(slot, NV_ICB_OFF_BUFS_A + static_cast<uint32_t>(index) * 8u, resolveIcbBufferVa(buffer, offset));
    icbWriteU32(slot, NV_ICB_OFF_BUF_MASK_A, icbReadU32(slot, NV_ICB_OFF_BUF_MASK_A) | (1u << index));
    uint32_t s32 =
        (stride != kNVMTLAttributeStrideStatic && stride <= 0xffffffffu) ? static_cast<uint32_t>(stride) : 0u;
    icbWriteU32(slot, NV_ICB_OFF_VTX_STRIDES + static_cast<uint32_t>(index) * 4u, s32);
}

- (void)setKernelArgument:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setKernelBuffer:buffer offset:offset atIndex:index];
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        return;
    }
    icbWriteU32(slot,
                NV_ICB_OFF_TG_MEM_LENS + static_cast<uint32_t>(index) * 4u,
                length <= UINT32_MAX ? static_cast<uint32_t>(length) : 0u);
    icbWriteU32(slot, NV_ICB_OFF_TG_MEM_MASK, icbReadU32(slot, NV_ICB_OFF_TG_MEM_MASK) | (1u << index));
}

- (void)setStageInRegion:(MTLRegion)region {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(region.origin.x));
    icbWriteU32(slot, NV_ICB_OFF_P7, static_cast<uint32_t>(region.origin.y));
    icbWriteU32(slot, NV_ICB_OFF_P8, static_cast<uint32_t>(region.origin.z));
    icbWriteU32(slot, NV_ICB_OFF_P9, static_cast<uint32_t>(region.size.width));
    icbWriteU32(slot, NV_ICB_OFF_P10, static_cast<uint32_t>(region.size.height));
    icbWriteU32(slot, NV_ICB_OFF_P11, static_cast<uint32_t>(region.size.depth));
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_HAS_STAGE_IN);
}

- (void)setBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_BARRIER);
    }
}

- (void)clearBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) & ~NV_ICB_FLAG_BARRIER);
    }
}

- (void)encodeDispatch:(uint32_t)kind grid:(MTLSize)grid group:(MTLSize)group {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    const NSUInteger dims[] {grid.width, grid.height, grid.depth, group.width, group.height, group.depth};
    for (unsigned i = 0; i < 6; ++i) {
        if (dims[i] > UINT32_MAX) {
            icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, 0u);
            return;
        }
        icbWriteU32(slot, NV_ICB_OFF_P0 + i * 4u, static_cast<uint32_t>(dims[i]));
    }
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, kind);
}

- (void)concurrentDispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    [self encodeDispatch:NV_ICB_CMD_DISPATCH_GROUPS grid:groups group:threads];
}

- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    [self encodeDispatch:NV_ICB_CMD_DISPATCH_THREADS grid:grid group:threads];
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width;
    (void)height;
}

- (NSUInteger)getCommandType {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot)
        return 0u;
    uint32_t ct = icbReadU32(slot, NV_ICB_OFF_CMD_TYPE);
    if (ct == NV_ICB_CMD_DISPATCH_GROUPS)
        return MTLIndirectCommandTypeConcurrentDispatch;
    if (ct == NV_ICB_CMD_DISPATCH_THREADS)
        return MTLIndirectCommandTypeConcurrentDispatchThreads;
    return 0u;
}

- (BOOL)hasBarrier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return (slot && (icbReadU32(slot, NV_ICB_OFF_FLAGS) & NV_ICB_FLAG_BARRIER)) ? YES : NO;
}

- (uint64_t)getPipelineStateUniqueIdentifier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return slot ? icbReadU64(slot, NV_ICB_OFF_PIPELINE_ID) : 0ull;
}

- (uint64_t)getKernelBufferAddressAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return 0ull;
    return icbReadU64(slot, NV_ICB_OFF_BUFS_A + static_cast<uint32_t>(index) * 8u);
}

- (void *)getKernelBufferAtIndex:(NSUInteger)index {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self getKernelBufferAddressAtIndex:index]));
}

- (NSUInteger)getThreadgroupMemoryLengthAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_TG_BUFFERS)
        return 0u;
    return icbReadU32(slot, NV_ICB_OFF_TG_MEM_LENS + static_cast<uint32_t>(index) * 4u);
}

- (MTLRegion)getStageInRegion {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot)
        return MTLRegionMake3D(0, 0, 0, 0, 0, 0);
    return MTLRegionMake3D(icbReadU32(slot, NV_ICB_OFF_P6),
                           icbReadU32(slot, NV_ICB_OFF_P7),
                           icbReadU32(slot, NV_ICB_OFF_P8),
                           icbReadU32(slot, NV_ICB_OFF_P9),
                           icbReadU32(slot, NV_ICB_OFF_P10),
                           icbReadU32(slot, NV_ICB_OFF_P11));
}

- (NSUInteger)getKernelAttributeStrideAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return kNVMTLAttributeStrideStatic;
    uint32_t s = icbReadU32(slot, NV_ICB_OFF_VTX_STRIDES + static_cast<uint32_t>(index) * 4u);
    return s ? static_cast<NSUInteger>(s) : kNVMTLAttributeStrideStatic;
}

- (NSUInteger)getOptimizedStatus {
    return 0u;
}

@end

@implementation NVMTLIndirectRenderCommand {
    NVMTLBuffer *_backing;
    __weak NVMTLIndirectCommandBuffer *_icb;
    NSUInteger _index;
}

- (instancetype)initWithBuffer:(NVMTLBuffer *)backingBuffer commandIndex:(NSUInteger)index {
    self = [super init];
    if (self) {
        _backing = backingBuffer;
        _index = index;
    }
    return self;
}

- (instancetype)initWithIndirectCommandBuffer:(NVMTLIndirectCommandBuffer *)icb commandIndex:(NSUInteger)index {
    self = [self initWithBuffer:icb.backingBuffer commandIndex:index];
    if (self) {
        _icb = icb;
    }
    return self;
}

- (void)reset {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        memset(slot, 0, NV_ICB_SLOT_BYTES);
    }
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    uint64_t pid = 0ull;
    if (pipelineState && [pipelineState isKindOfClass:[NVMTLRenderPipelineState class]]) {
        NVMTLRenderPipelineState *pso = static_cast<NVMTLRenderPipelineState *>(pipelineState);
        pid = pso.icbTemplateGpuVa;
        if (_icb) {
            [_icb recordRequiredSlmBytesPerLane:pso.maxSlmBytesPerLane crsBytesPerWarp:pso.maxCrsBytesPerWarp];
        }
    } else if (pipelineState && [pipelineState respondsToSelector:@selector(gpuResourceID)]) {
        pid = [static_cast<id<NVMTLResourceHandleSPI>>(pipelineState) gpuResourceID]._impl;
    }
    icbWriteU64(slot, NV_ICB_OFF_PIPELINE_ID, pid);
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_HAS_PIPELINE);
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    icbWriteU64(slot, NV_ICB_OFF_BUFS_A + static_cast<uint32_t>(index) * 8u, resolveIcbBufferVa(buffer, offset));
    icbWriteU32(slot, NV_ICB_OFF_BUF_MASK_A, icbReadU32(slot, NV_ICB_OFF_BUF_MASK_A) | (1u << index));
    uint32_t s32 =
        (stride != kNVMTLAttributeStrideStatic && stride <= 0xffffffffu) ? static_cast<uint32_t>(stride) : 0u;
    icbWriteU32(slot, NV_ICB_OFF_VTX_STRIDES + static_cast<uint32_t>(index) * 4u, s32);
}

- (void)setFragmentBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    icbWriteU64(slot, NV_ICB_OFF_BUFS_B + static_cast<uint32_t>(index) * 8u, resolveIcbBufferVa(buffer, offset));
    icbWriteU32(slot, NV_ICB_OFF_BUF_MASK_B, icbReadU32(slot, NV_ICB_OFF_BUF_MASK_B) | (1u << index));
}

- (void)setObjectBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset atIndex:index];
}

- (void)setMeshBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset atIndex:index];
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        return;
    }
    icbWriteU32(slot,
                NV_ICB_OFF_TG_MEM_LENS + static_cast<uint32_t>(index) * 4u,
                length <= UINT32_MAX ? static_cast<uint32_t>(length) : 0u);
    icbWriteU32(slot, NV_ICB_OFF_TG_MEM_MASK, icbReadU32(slot, NV_ICB_OFF_TG_MEM_MASK) | (1u << index));
}

- (void)setBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_BARRIER);
    }
}

- (void)clearBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) & ~NV_ICB_FLAG_BARRIER);
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    icbWriteU32(slot, NV_ICB_OFF_P0, static_cast<uint32_t>(primitiveType));
    icbWriteU32(slot, NV_ICB_OFF_P1, 0u);
    icbWriteU32(slot, NV_ICB_OFF_P2, static_cast<uint32_t>(vertexStart));
    icbWriteU32(slot, NV_ICB_OFF_P3, static_cast<uint32_t>(vertexCount));
    icbWriteU32(slot, NV_ICB_OFF_P4, static_cast<uint32_t>(instanceCount));
    icbWriteU32(slot, NV_ICB_OFF_P5, 0u);
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(baseInstance));
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, NV_ICB_CMD_DRAW);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    uint64_t idxVa = resolveIcbBufferVa(indexBuffer, indexBufferOffset);
    uint64_t idxSz = (indexBuffer && indexBuffer.length > indexBufferOffset)
                         ? static_cast<uint64_t>(indexBuffer.length - indexBufferOffset)
                         : 0ull;
    icbWriteU32(slot, NV_ICB_OFF_P0, static_cast<uint32_t>(primitiveType));
    icbWriteU32(slot, NV_ICB_OFF_P1, (indexType == MTLIndexTypeUInt16) ? 0u : 1u);
    icbWriteU32(slot, NV_ICB_OFF_P2, static_cast<uint32_t>(indexCount));
    icbWriteU32(slot, NV_ICB_OFF_P3, 0u);
    icbWriteU32(slot, NV_ICB_OFF_P4, static_cast<uint32_t>(instanceCount));
    icbWriteU32(slot, NV_ICB_OFF_P5, static_cast<uint32_t>(static_cast<int32_t>(baseVertex)));
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(baseInstance));
    icbWriteU64(slot, NV_ICB_OFF_INDEX_VA, idxVa);
    icbWriteU64(slot, NV_ICB_OFF_INDEX_SIZE, idxSz);
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, NV_ICB_CMD_DRAW_INDEXED);
}

- (NSUInteger)getCommandType {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot)
        return 0u;
    uint32_t ct = icbReadU32(slot, NV_ICB_OFF_CMD_TYPE);
    if (ct == NV_ICB_CMD_DRAW)
        return MTLIndirectCommandTypeDraw;
    if (ct == NV_ICB_CMD_DRAW_INDEXED)
        return MTLIndirectCommandTypeDrawIndexed;
    return 0u;
}

- (BOOL)hasBarrier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return (slot && (icbReadU32(slot, NV_ICB_OFF_FLAGS) & NV_ICB_FLAG_BARRIER)) ? YES : NO;
}

- (uint64_t)getPipelineStateUniqueIdentifier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return slot ? icbReadU64(slot, NV_ICB_OFF_PIPELINE_ID) : 0ull;
}

- (uint64_t)getVertexBufferAddressAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return 0ull;
    return icbReadU64(slot, NV_ICB_OFF_BUFS_A + static_cast<uint32_t>(index) * 8u);
}

- (void *)getVertexBufferAtIndex:(NSUInteger)index {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self getVertexBufferAddressAtIndex:index]));
}

- (uint64_t)getFragmentBufferAddressAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return 0ull;
    return icbReadU64(slot, NV_ICB_OFF_BUFS_B + static_cast<uint32_t>(index) * 8u);
}

- (void *)getFragmentBufferAtIndex:(NSUInteger)index {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self getFragmentBufferAddressAtIndex:index]));
}

- (NSUInteger)getVertexAttributeStrideAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return kNVMTLAttributeStrideStatic;
    uint32_t s = icbReadU32(slot, NV_ICB_OFF_VTX_STRIDES + static_cast<uint32_t>(index) * 4u);
    return s ? static_cast<NSUInteger>(s) : kNVMTLAttributeStrideStatic;
}

- (NSUInteger)getOptimizedStatus {
    return 0u;
}

@end

@implementation NVMTLIndirectCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLBuffer *_backingBuffer;
    uint64_t _backingGpuVa;
    NSUInteger _maxCommandCount;
    MTLIndirectCommandBufferDescriptor *_icbDescriptor;
    std::atomic<uint32_t> _maxSlmBytesPerLane;
    std::atomic<uint32_t> _maxCrsBytesPerWarp;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (uint64_t)backingGpuVa {
    return _backingGpuVa;
}
- (NSUInteger)maxCommandCount {
    return _maxCommandCount;
}
- (MTLIndirectCommandBufferDescriptor *)icbDescriptor {
    return _icbDescriptor;
}
- (uint32_t)maxSlmBytesPerLane {
    return _maxSlmBytesPerLane.load(std::memory_order_acquire);
}
- (uint32_t)maxCrsBytesPerWarp {
    return _maxCrsBytesPerWarp.load(std::memory_order_acquire);
}

- (void)recordRequiredSlmBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    uint32_t curSlm = _maxSlmBytesPerLane.load(std::memory_order_relaxed);
    while (slmBytesPerLane > curSlm &&
           !_maxSlmBytesPerLane.compare_exchange_weak(
               curSlm, slmBytesPerLane, std::memory_order_release, std::memory_order_relaxed)) {
    }
    uint32_t curCrs = _maxCrsBytesPerWarp.load(std::memory_order_relaxed);
    while (crsBytesPerWarp > curCrs &&
           !_maxCrsBytesPerWarp.compare_exchange_weak(
               curCrs, crsBytesPerWarp, std::memory_order_release, std::memory_order_relaxed)) {
    }
}
- (NSUInteger)size {
    return _maxCommandCount;
}
- (MTLIndirectCommandBufferDescriptor *)descriptor {
    return _icbDescriptor;
}
- (MTLIOAccelBuffer *)privateICBuffer {
    return _backingBuffer;
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_backingGpuVa};
    return rid;
}

- (uint64_t)gpuHandle {
    return _backingGpuVa;
}
- (uint64_t)uniqueIdentifier {
    return _backingGpuVa;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                        maxCommandCount:(NSUInteger)maxCount
                                options:(MTLResourceOptions)options {
    if (!device || !descriptor || maxCount == 0u || maxCount > UINT32_MAX) {
        return nil;
    }

    const size_t totalBytes = NV_ICB_HEADER_BYTES + static_cast<size_t>(maxCount) * NV_ICB_SLOT_BYTES;
    NVMTLBuffer *backing = [[NVMTLBuffer alloc] initWithDevice:device
                                                        length:totalBytes
                                                       options:options
                                                         bytes:nullptr
                                                        noCopy:NO
                                                   deallocator:nil];
    if (!backing || [backing gpuAddress] == 0u) {
        return nil;
    }

    if ([backing contents]) {
        memset([backing contents], 0, totalBytes);
        uint32_t hdr[4] {
            0x4E564943u,
            static_cast<uint32_t>(descriptor.commandTypes),
            static_cast<uint32_t>(maxCount),
            NV_ICB_SLOT_BYTES,
        };
        memcpy([backing contents], hdr, sizeof(hdr));
        [backing markDirtyRange:NSMakeRange(0u, totalBytes)];
    }

    self = [super initWithBuffer:backing descriptor:descriptor maxCommandCount:maxCount];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _backingBuffer = backing;
    _backingGpuVa = [backing gpuAddress];
    _maxCommandCount = maxCount;
    _icbDescriptor = [descriptor copy];
    return self;
}

- (void)resetWithRange:(NSRange)range {
    if (!_backingBuffer || ![_backingBuffer contents] || range.location >= _maxCommandCount) {
        return;
    }
    const NSUInteger count = MIN(range.length, _maxCommandCount - range.location);
    if (count == 0u) {
        return;
    }
    uint8_t *base = static_cast<uint8_t *>([_backingBuffer contents]);
    const size_t off = NV_ICB_HEADER_BYTES + range.location * NV_ICB_SLOT_BYTES;
    const size_t len = count * NV_ICB_SLOT_BYTES;
    memset(base + off, 0, len);
    [_backingBuffer markDirtyRange:NSMakeRange(off, len)];
}

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex {
    return static_cast<id<MTLIndirectRenderCommand>>(
        [[NVMTLIndirectRenderCommand alloc] initWithIndirectCommandBuffer:self commandIndex:commandIndex]);
}

- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex {
    return static_cast<id<MTLIndirectComputeCommand>>(
        [[NVMTLIndirectComputeCommand alloc] initWithBuffer:_backingBuffer commandIndex:commandIndex]);
}

@end

@implementation NVMTLFunctionHandle {
    uint64_t _functionId;
}

- (uint64_t)functionId {
    return _functionId;
}
- (NSUInteger)resourceIndex {
    return static_cast<NSUInteger>(_functionId);
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_functionId};
    return rid;
}

- (nullable instancetype)initWithFunctionType:(MTLFunctionType)type
                                         name:(NSString *)name
                                       device:(NVMTLDevice *)device
                                   functionId:(uint64_t)functionId {
    if (!device || !name) {
        return nil;
    }
    self = [super initWithFunctionType:type name:name device:static_cast<id<MTLDevice>>(device)];
    if (!self) {
        return nil;
    }
    _functionId = functionId;
    return self;
}

@end

@implementation NVMTLVisibleFunctionTable {
    NVMTLDevice *_nvDevice;
    NVMTLBuffer *_backingBuffer;
    uint64_t _backingGpuVa;
    NSUInteger _functionCount;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (uint64_t)backingGpuVa {
    return _backingGpuVa;
}
- (NSUInteger)functionCount {
    return _functionCount;
}
- (uint64_t)gpuAddress {
    return _backingGpuVa;
}
- (uint64_t)gpuHandle {
    return _backingGpuVa;
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_backingGpuVa};
    return rid;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    if (!device || !descriptor) {
        return nil;
    }
    const NSUInteger count = descriptor.functionCount;
    const size_t totalBytes = (count > 0u ? static_cast<size_t>(count) : 1u) * sizeof(uint64_t);
    NVMTLBuffer *backing = [[NVMTLBuffer alloc] initWithDevice:device
                                                        length:totalBytes
                                                       options:MTLResourceStorageModeShared
                                                         bytes:nullptr
                                                        noCopy:NO
                                                   deallocator:nil];
    if (!backing || ![backing contents] || [backing gpuAddress] == 0u) {
        return nil;
    }
    memset([backing contents], 0, totalBytes);

    self = [super initWithResource:backing];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _backingBuffer = backing;
    _backingGpuVa = [backing gpuAddress];
    _functionCount = count;
    return self;
}

- (void)setValue:(uint64_t)value atIndex:(NSUInteger)index {
    if (!_backingBuffer || index >= _functionCount) {
        return;
    }
    uint64_t *slots = static_cast<uint64_t *>([_backingBuffer contents]);
    if (!slots) {
        return;
    }
    slots[index] = value;
}

- (void)setValue:(uint64_t)value withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setValue:value atIndex:range.location + i];
    }
}

- (void)setFunction:(nullable id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    uint64_t fid = 0ull;
    if (function && [function isKindOfClass:[NVMTLFunctionHandle class]]) {
        fid = static_cast<NVMTLFunctionHandle *>(function).functionId;
    } else if (function && [function respondsToSelector:@selector(gpuResourceID)]) {
        fid = [static_cast<id<NVMTLResourceHandleSPI>>(function) gpuResourceID]._impl;
    }
    [self setValue:fid atIndex:index];
}

- (void)setFunctions:(const id<MTLFunctionHandle> _Nullable *_Nonnull)functions withRange:(NSRange)range {
    if (!functions) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFunction:functions[i] atIndex:range.location + i];
    }
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)buffer;
    (void)offset;
    (void)index;
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    (void)buffers;
    (void)offsets;
    (void)range;
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                  atBufferIndex:(NSUInteger)bufferIndex {
    (void)functionTable;
    (void)bufferIndex;
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                 withBufferRange:(NSRange)range {
    (void)functionTables;
    (void)range;
}

@end

@implementation NVMTLDynamicLibrary {
    NSData *_nvMetallibData;
}

- (nullable NSData *)nvMetallibData {
    return _nvMetallibData ? _nvMetallibData : ([self binaryData] ? [self binaryData] : [self airData]);
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                library:(id<MTLLibrary>)library
                           metallibData:(NSData *)metallibData
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !library || !metallibData || metallibData.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid dynamic library payload"}];
        }
        return nil;
    }
    self = [super initWithLibrary:library
                       binaryData:metallibData
                           device:static_cast<id<MTLDevice>>(device)
                            error:error];
    if (!self) {
        return nil;
    }
    _nvMetallibData = [metallibData copy];
    return self;
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url options:0u error:error];
}

- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    NSData *payload = [self nvMetallibData];
    if (!url || !payload || payload.length == 0u) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLDynamicLibraryDomain
                           code:MTLDynamicLibraryErrorInvalidFile
                       userInfo:@{NSLocalizedDescriptionKey : @"No dynamic library payload available to serialize"}];
        }
        return NO;
    }
    return [payload writeToURL:url options:NSDataWritingAtomic error:error];
}

@end
