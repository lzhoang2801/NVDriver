//
// NVMTLCommandQueue.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"

#include <cstring>
#include <memory>

static constexpr size_t kCmdBufPushBytes = 64u * 1024u;
static constexpr size_t kCmdBufPushBytesMid = 128u * 1024u;
static constexpr size_t kCmdBufPushBytesLarge = 256u * 1024u;
static constexpr size_t kTransientSlabMid = 512u * 1024u;
static constexpr size_t kTransientSlabLarge = 1024u * 1024u;

static MTLIOAccelCommandBufferStorage *resolveCmdBufStorage(MTLIOAccelCommandBuffer *cb) {
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarCmdBufStorage >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)cb);
        MTLIOAccelCommandBufferStorage *s =
            *reinterpret_cast<MTLIOAccelCommandBufferStorage *const *>(raw + abi->ivarCmdBufStorage);
        if (s) {
            return s;
        }
    }
    if ([cb respondsToSelector:@selector(commandBufferStorage)]) {
        MTLIOAccelCommandBufferStorage *s = [cb commandBufferStorage];
        if (s) {
            return s;
        }
    }
    return nullptr;
}

// Side-effect-free check for whether Metal's storage still holds an open segment list.
// Do NOT call MTLIOAccelCommandBufferStorageGetSegmentListPointers here: when storage+0x58
// is NULL (after BeginKernelCommands or Reset), GetSegmentListPointers mutates storage by
// opening a new segment list chunk.
static inline bool nvmtlStorageHasOpenSegment(const MTLIOAccelCommandBufferStorage *storage) {
    if (!storage) {
        return false;
    }
    const uint8_t *raw = reinterpret_cast<const uint8_t *>(storage);
    const void *segHdr = *reinterpret_cast<void *const *>(raw + kNVMTLStorageSegmentListHeaderOff);
    const void *segCur = *reinterpret_cast<void *const *>(raw + kNVMTLStorageSegmentListCurOff);
    const void *segRes = *reinterpret_cast<void *const *>(raw + kNVMTLStorageSegmentListResListOff);
    return segHdr != nullptr && segCur != nullptr && segRes != nullptr;
}

static void *extractResourceInfoPtr(id resource) {
    if (!resource) {
        return nullptr;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    static Class sResCls = objc_lookUpClass("MTLIOAccelResource");
    if (abi->ivarResourceRes >= 0 && sResCls && [resource isKindOfClass:sResCls]) {
        uint8_t *raw = reinterpret_cast<uint8_t *>((__bridge void *)resource);
        return raw + abi->ivarResourceRes + kNVMTLResourceInfoOff;
    }
    return nullptr;
}

static uint32_t extractResourceId(id resource) {
    void *resInfo = extractResourceInfoPtr(resource);
    if (!resInfo) {
        return 0u;
    }
    uint32_t resId = 0u;
    memcpy(&resId, static_cast<const uint8_t *>(resInfo) + 0x10u, sizeof(resId));
    return resId;
}

static size_t alignUpQueue(size_t val, size_t align) { return (val + align - 1u) & ~(align - 1u); }

struct NVMTLSlmAllocation {
    NVMTLBuffer *buffer;
    uint64_t gpuVa;
    uint64_t sizeBytes;
    uint64_t bytesPerTpc;
    uint32_t bytesPerWarp;
};

struct NVMTLChannelState {
    bool initialized;
    uint64_t resetGen;
    uint64_t shaderGen;
    uint64_t ticGen;
    uint64_t tscGen;
    uint64_t slmGpuVa;
    uint64_t slmSizeBytes;
    uint64_t slmBytesPerTpc;
    uint32_t slmBytesPerWarp;
};

struct NVMTLPendingPacket {
    size_t offset;
    uint32_t type;
    uint32_t size;
    uint32_t operand;
    NVMTLGpuSlabAlloc prologue;
    NVMTLSlmAllocation slm;
    bool hasInitSlot;
};

static bool validatePendingPackets(const uint8_t *start, size_t bytes, const std::vector<NVMTLPendingPacket> &packets) {
    size_t end = 0;
    for (const auto &packet : packets) {
        if (packet.offset < end || packet.offset > bytes || packet.size > bytes - packet.offset || packet.size < 16u) {
            return false;
        }
        uint32_t header[3];
        memcpy(header, start + packet.offset, sizeof(header));
        if (header[0] != packet.type || header[1] != packet.size || !packet.operand) {
            return false;
        }
        if (packet.type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT) {
            if (header[2] != UINT32_MAX || packet.operand > (packet.size - 16u) / sizeof(NVMTLGpfifoWireEntry)) {
                return false;
            }
        } else if (packet.type != NVMTL_KERNEL_CMD_SYNC_RESOURCE || packet.size != 48u || header[2] != 0u) {
            return false;
        }
        end = packet.offset + packet.size;
    }
    return true;
}

static void publishPackets(uint8_t *start, const std::vector<NVMTLPendingPacket> &packets, uint32_t flags) {
    for (const auto &packet : packets) {
        uint8_t *dst = start + packet.offset;
        if (packet.type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT) {
            memcpy(dst + 12u, &flags, sizeof(flags));
        }
        memcpy(dst + 8u, &packet.operand, sizeof(packet.operand));
    }
}

@implementation NVMTLCommandQueue {
    NVMTLDevice *_nvDevice;
    BOOL _isAsyncCopyQueue;
    BOOL _hasUsedGraphicsEngine;
    std::mutex _queueLock;
    std::mutex _slmLock;
    std::mutex _residencyLock;
    NSMutableSet<NVMTLResidencySet *> *_residencySets;
    std::atomic<uint32_t> _residencySetCount;
    NVMTLChannelState _graphicsChannel;
    NVMTLChannelState _computeChannel;
    std::atomic<uint64_t> _graphicsReadyResetGen;
    std::atomic<uint64_t> _computeReadyResetGen;
    NVMTLSlmAllocation _activeSlm;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (BOOL)isAsyncCopyQueue {
    return _isAsyncCopyQueue;
}
- (BOOL)hasUsedGraphicsEngine {
    return _hasUsedGraphicsEngine;
}
- (BOOL)activeChannelReadyForInlineBlitLocked {
    const auto &state = _hasUsedGraphicsEngine ? _graphicsChannel : _computeChannel;
    return state.initialized && state.resetGen == _nvDevice.liveChannelResetGeneration;
}

- (void)initQueueCommonStateWithDevice:(NVMTLDevice *)device asyncCopy:(BOOL)asyncCopy {
    _nvDevice = device;
    _isAsyncCopyQueue = asyncCopy;
    _hasUsedGraphicsEngine = NO;
    _residencySets = [[NSMutableSet alloc] init];
    _residencySetCount.store(0u, std::memory_order_relaxed);
    _graphicsChannel = NVMTLChannelState {};
    _computeChannel = NVMTLChannelState {};
    _graphicsReadyResetGen.store(UINT64_MAX, std::memory_order_relaxed);
    _computeReadyResetGen.store(UINT64_MAX, std::memory_order_relaxed);
    if (device) {
        [device commandQueueDidInit];
    }
}

- (void)dealloc {
    [_nvDevice commandQueueDidDealloc];
}

- (void)setIsOpenGLQueue:(BOOL)isOpenGL {
    (void)isOpenGL;
}

- (BOOL)isPrologueSmallFastPathForGraphics:(BOOL)usedGraphicsEngine {
    const uint64_t curReset = _nvDevice ? _nvDevice.liveChannelResetGeneration : UINT64_MAX;
    const uint64_t readyGen = usedGraphicsEngine ? _graphicsReadyResetGen.load(std::memory_order_acquire)
                                                 : _computeReadyResetGen.load(std::memory_order_acquire);
    return readyGen == curReset && curReset != UINT64_MAX;
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped && [unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets removeObject:static_cast<NVMTLResidencySet *>(unwrapped)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped && [unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets removeObject:static_cast<NVMTLResidencySet *>(unwrapped)];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)addInternalResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    [self addResidencySet:residencySet];
}
- (void)addInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                           count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    [self addResidencySets:residencySets count:count];
}
- (void)removeInternalResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    [self removeResidencySet:residencySet];
}
- (void)removeInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                              count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    [self removeResidencySets:residencySets count:count];
}

- (BOOL)hasResidencySets {
    return _residencySetCount.load(std::memory_order_acquire) != 0u;
}

- (NSArray<NVMTLResidencySet *> *)residencySetsSnapshot NS_RETURNS_RETAINED {
    if (_residencySetCount.load(std::memory_order_acquire) == 0u) {
        return @[];
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    return _residencySets.count ? [_residencySets allObjects] : @[];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device maxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    if (!device) {
        return nil;
    }
    NSUInteger count = maxCommandBufferCount ? maxCommandBufferCount : 64u;
    self = [super initWithDevice:device maxCommandBufferCount:count];
    if (!self) {
        return nil;
    }
    [self initQueueCommonStateWithDevice:device asyncCopy:NO];
    return self;
}

- (nullable instancetype)initAsyncCopyQueueWithDevice:(NVMTLDevice *)device
                                maxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    self = [self initWithDevice:device maxCommandBufferCount:maxCommandBufferCount];
    if (self) {
        _isAsyncCopyQueue = YES;
    }
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTLCommandQueueDescriptor *)descriptor API_AVAILABLE(macos(15.0)) {
    if (!device) {
        return nil;
    }
    if (descriptor && [MTLIOAccelCommandQueue instancesRespondToSelector:@selector(initWithDevice:descriptor:)]) {
        self = [super initWithDevice:device descriptor:descriptor];
        if (!self) {
            return nil;
        }
        [self initQueueCommonStateWithDevice:device asyncCopy:NO];
        return self;
    }
    NSUInteger count = descriptor ? descriptor.maxCommandBufferCount : 64u;
    return [self initWithDevice:device maxCommandBufferCount:(count ? count : 64u)];
}

- (NVMTLSlmAllocation)ensureSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    uint64_t perWarp = 0, perTpc = 0, total = 0;
    if (!nvmtl_compute_slm_layout(_nvDevice.hwInfo, slmBytesPerLane, crsBytesPerWarp, &perWarp, &perTpc, &total)) {
        return {};
    }

    std::unique_lock<std::mutex> lock(_slmLock);
    if (total > _activeSlm.sizeBytes) {
        lock.unlock();
        const size_t bytes = alignUpQueue(total, 2u * 1024u * 1024u);
        NVMTLBuffer *buffer = [[NVMTLBuffer alloc] initWithDevice:_nvDevice
                                                           length:bytes
                                                          options:MTLResourceStorageModePrivate
                                                            bytes:nullptr
                                                           noCopy:NO
                                                      deallocator:nil];
        const uint64_t gpuVa = buffer.gpuAddress;
        lock.lock();
        if (total > _activeSlm.sizeBytes) {
            if (!gpuVa) {
                return {};
            }
            _activeSlm.buffer = buffer;
            _activeSlm.gpuVa = gpuVa;
            _activeSlm.sizeBytes = bytes;
        }
    }
    _activeSlm.bytesPerTpc = std::max(_activeSlm.bytesPerTpc, perTpc);
    _activeSlm.bytesPerWarp = std::max(_activeSlm.bytesPerWarp, static_cast<uint32_t>(perWarp));
    return _activeSlm;
}

- (BOOL)emitQueuePrologueLockedIntoSlice:(NVMTLGpuSlabAlloc)slice
                                 scratch:(const NVMTLSlmAllocation &)slm
                      usedGraphicsEngine:(BOOL)usedGraphicsEngine
                       usedComputeEngine:(BOOL)usedComputeEngine
                          needSysmemRead:(BOOL)needSysmemRead
                            outInitEntry:(NVMTLGpfifoWireEntry *_Nullable)outInitEntry
                                outEntry:(NVMTLGpfifoWireEntry *)outEntry {
    if (!outEntry || !slice.valid || !slice.cpuPtr || slice.gpuVa == 0u) {
        return NO;
    }
    if (outInitEntry) {
        *outInitEntry = NVMTLGpfifoWireEntry {};
    }

    NVMTLPushBuf prologue {};
    nvmtl_push_init(&prologue, static_cast<uint32_t *>(slice.cpuPtr), slice.size / sizeof(uint32_t), slice.gpuVa);

    _hasUsedGraphicsEngine |= usedGraphicsEngine;
    const bool isComputeOnly = !_hasUsedGraphicsEngine;
    auto &state = isComputeOnly ? _computeChannel : _graphicsChannel;
    const uint64_t devResetGen = _nvDevice.liveChannelResetGeneration;
    const uint64_t devShaderGen = _nvDevice.shaderSlabGeneration;
    const uint64_t devTicGen = _nvDevice.ticPoolGeneration;
    const uint64_t devTscGen = _nvDevice.tscPoolGeneration;
    const bool needInit = !state.initialized || state.resetGen != devResetGen;
    const bool needIcache = needInit || state.shaderGen != devShaderGen;
    const bool needTic = needInit || state.ticGen != devTicGen;
    const bool needTsc = needInit || state.tscGen != devTscGen;
    if (needInit) {
        if (outInitEntry) {
            const uint64_t initVa = isComputeOnly ? _nvDevice.compInitGpuVa : _nvDevice.gfxInitGpuVa;
            const uint32_t initDw = isComputeOnly ? _nvDevice.compInitDwords : _nvDevice.gfxInitDwords;
            if (initVa == 0ull || initDw == 0u) {
                return NO;
            }
            outInitEntry->gpu_va = initVa;
            outInitEntry->dword_count = initDw;
            outInitEntry->flags = NVMTL_GPFIFO_FLAG_SYNC;
        } else {
            const bool initOk = isComputeOnly ? nvmtl_emit_compute_channel_init(_nvDevice.hwInfo,
                                                                                &prologue,
                                                                                _nvDevice.ticPoolGpuVa,
                                                                                _nvDevice.ticPoolCapacity,
                                                                                _nvDevice.tscPoolGpuVa,
                                                                                _nvDevice.tscPoolCapacity,
                                                                                0u,
                                                                                0u)
                                              : nvmtl_emit_channel_init(_nvDevice.hwInfo,
                                                                        &prologue,
                                                                        _nvDevice.ticPoolGpuVa,
                                                                        _nvDevice.ticPoolCapacity,
                                                                        _nvDevice.tscPoolGpuVa,
                                                                        _nvDevice.tscPoolCapacity,
                                                                        _nvDevice.zeroPageGpuVa,
                                                                        _nvDevice.drawCb0GpuVa,
                                                                        0u,
                                                                        0u);
            if (!initOk) {
                return NO;
            }
        }
    }
    bool emittedSlm = false;
    if (slm.buffer) {
        const bool slmUnchanged = !needInit && state.slmGpuVa == slm.gpuVa && state.slmSizeBytes == slm.sizeBytes &&
                                  state.slmBytesPerTpc == slm.bytesPerTpc &&
                                  (isComputeOnly || state.slmBytesPerWarp == slm.bytesPerWarp) &&
                                  ![_nvDevice hasSharedFallbackChannel];
        if (!slmUnchanged) {
            emittedSlm = true;
            const bool slmOk =
                isComputeOnly
                    ? nvmtl_emit_slm_state_compute(_nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc)
                    : nvmtl_emit_slm_state(
                          _nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc, slm.bytesPerWarp);
            if (!slmOk) {
                return NO;
            }
            state.slmGpuVa = slm.gpuVa;
            state.slmSizeBytes = slm.sizeBytes;
            state.slmBytesPerTpc = slm.bytesPerTpc;
            if (!isComputeOnly) {
                state.slmBytesPerWarp = slm.bytesPerWarp;
            }
        }
    }

    // Reused QMD and CB0 slots can still be resident in the scheduler and shader caches.
    const bool invalSked = true;
    const bool invalData = true;
    const bool invalConst = true;
    const bool proOk =
        isComputeOnly
            ? nvmtl_emit_cb_prologue_compute(
                  _nvDevice.hwInfo, &prologue, invalSked, invalData, invalConst, needIcache, needTic, needTsc)
            : nvmtl_emit_cb_prologue_scoped(_nvDevice.hwInfo,
                                            &prologue,
                                            invalSked,
                                            invalData,
                                            invalConst,
                                            needIcache,
                                            needTic,
                                            needTsc,
                                            usedComputeEngine ? true : false);
    const size_t dw = nvmtl_push_dwords(&prologue);
    if (!proOk || prologue.overflowed || !dw) {
        return NO;
    }

    state.initialized = true;
    state.resetGen = devResetGen;
    state.shaderGen = devShaderGen;
    state.ticGen = devTicGen;
    state.tscGen = devTscGen;
    if (isComputeOnly) {
        _computeReadyResetGen.store(devResetGen, std::memory_order_release);
    } else {
        _graphicsReadyResetGen.store(devResetGen, std::memory_order_release);
    }
    outEntry->gpu_va = slice.gpuVa;
    outEntry->dword_count = static_cast<uint32_t>(dw);
    // Steady-state dedicated-queue CBs are already separated by kernel epilogue WFI and
    // sync-marked prologues (barriers, sysmem reads, inter-segment WFI); drop redundant
    // GP_ENTRY1_SYNC_WAIT unless init/sysmem/gen-bump/SLM/shared-channel applies (NVMTL_CB_NO_SYNC=0 forces sync).
    static const bool sRelaxCbSync = []() {
        const char *e = getenv("NVMTL_CB_NO_SYNC");
        return !(e && e[0] == '0');
    }();
    const bool needSync = !sRelaxCbSync || needInit || needSysmemRead || needIcache || needTic || needTsc ||
                          emittedSlm || [_nvDevice hasSharedFallbackChannel];
    outEntry->flags = needSync ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
    return YES;
}

- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count {
    std::lock_guard<std::mutex> lock(_queueLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        __unsafe_unretained id cb = nvmtlUnwrapProxyUnretained(commandBuffers[i]);
        if (cb && (__builtin_expect(object_getClass(cb) == gNVMTLCbClass, 1) ||
                   [cb isKindOfClass:[NVMTLCommandBuffer class]])) {
            NVMTLCommandBuffer *nvCb = static_cast<NVMTLCommandBuffer *>(cb);
            if (![nvCb prepareForHardwareSubmissionLockedOnQueue:self flushFence:NO]) {
                // A failed later segment also discards any earlier prologue in this command buffer.
                _graphicsChannel.initialized = false;
                _computeChannel.initialized = false;
                _graphicsReadyResetGen.store(UINT64_MAX, std::memory_order_release);
                _computeReadyResetGen.store(UINT64_MAX, std::memory_order_release);
                [nvCb markPushBufferError];
            }
        }
    }
    if (count > 0u) {
        // Drain x86-64 Write-Combining fill buffers once per submitted batch before kernel handoff.
#if defined(__x86_64__)
        __builtin_ia32_sfence();
#endif
        std::atomic_thread_fence(std::memory_order_release);
        [super submitCommandBuffers:commandBuffers count:count];
    }
}

- (nullable id<MTLCommandBuffer>)commandBuffer {
    return static_cast<id<MTLCommandBuffer>>([[NVMTLCommandBuffer alloc] initWithQueue:self
                                                                    retainedReferences:YES
                                                                  synchronousDebugMode:NO]);
}

- (nullable id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    return static_cast<id<MTLCommandBuffer>>([[NVMTLCommandBuffer alloc] initWithQueue:self
                                                                    retainedReferences:NO
                                                                  synchronousDebugMode:NO]);
}

- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    BOOL retained = descriptor ? descriptor.retainedReferences : YES;
    return static_cast<id<MTLCommandBuffer>>([[NVMTLCommandBuffer alloc] initWithQueue:self
                                                                    retainedReferences:retained
                                                                  synchronousDebugMode:NO]);
}

@end

enum class NVMTLEncoderKind : uint8_t {
    None = 0,
    Render,
    Compute,
    Blit,
};

struct NVMTLTrackedResSlot {
    const void *ptr;
    uint8_t access;
};

static constexpr uint32_t kNVMTLTrackedResCacheSize = 256u;
static std::atomic<uint64_t> gNextBusyCbId {1ull};

struct NVMTLCbRtSnapEntry {
    __strong NVMTLTexture *snap = nil;
    uint64_t effVa = 0ull;
    uint64_t rootVa = 0ull;
    uint32_t surfId = 0u;
    uint32_t surfPlane = 0u;
    uint32_t lvl = 0u;
    uint32_t slice = 0u;
    uint32_t rtW = 0u;
    uint32_t rtH = 0u;
    uint32_t snapW = 0u;
    uint32_t snapH = 0u;
    uint32_t mips = 1u;
    uint32_t pixelFormat = 0u;
    uint64_t sizeBytes = 0ull;
    uint64_t lastUseTick = 0ull;
    bool hasFullBase = false;
    bool fullDirty = true;
    bool inUse = false;
    uint32_t dirtyCount = 0u;
    NVMTLRtSnapRect dirtyRects[kNVMTLRtSnapMaxRects] {};
};

static inline bool nvmtlRtSnapMatchesTex(const NVMTLCbRtSnapEntry &e, NVMTLTexture *tex) {
    if (!tex) {
        return false;
    }
    const uint64_t tva = tex.textureGpuVa;
    NVMTLTexture *root = tex.rootTexture;
    const uint64_t rva = root.textureGpuVa;
    const uint32_t sid = root.surfaceRef ? IOSurfaceGetID(root.surfaceRef) : 0u;
    const uint32_t splane = root.surfaceRef ? static_cast<uint32_t>([root iosurfacePlane]) : 0u;
    return (tva != 0ull && (tva == e.effVa || tva == e.rootVa)) ||
           (rva != 0ull && (rva == e.rootVa || rva == e.effVa)) ||
           (sid != 0u && sid == e.surfId && splane == e.surfPlane);
}

struct NVMTLSubRectPullEntry {
    uint64_t backingKey;
    const void *rootPtr;
    uint32_t seed;
};

uint64_t nvmtlSubRectBackingKey(NVMTLTexture *root) {
    if (!root) {
        return 0ull;
    }
    if (root.surfaceRef) {
        const IOSurfaceID sid = IOSurfaceGetID(root.surfaceRef);
        if (sid != 0u) {
            const uint64_t plane = static_cast<uint64_t>([root iosurfacePlane] & 0xFFFFu);
            return (1ull << 62) | (plane << 32) | static_cast<uint64_t>(sid);
        }
    }
    if (root.subRectBackingGpuVa != 0ull) {
        return (2ull << 62) | (root.subRectBackingGpuVa & ((1ull << 62) - 1ull));
    }
    if (root.isPooledTexture && root.textureGpuVa != 0ull) {
        return (3ull << 62) | (root.textureGpuVa & ((1ull << 62) - 1ull));
    }
    return reinterpret_cast<uintptr_t>((__bridge const void *)root);
}

static constexpr uint32_t kNVMTLMaxPendingRtKeys = 16u;

@implementation NVMTLCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLCommandQueue *_nvQueue;
    BOOL _retainedRefs;
    BOOL _segmentActive;
    uint32_t _nextSegmentGen;
    BOOL _hasEncodedWork;
    BOOL _needEndOfSegmentFlush;
    BOOL _hadRenderStorageWrites;
    BOOL _lastComputeWasConcurrent;
    BOOL _usedNonCopyEngine;
    BOOL _usedGraphicsEngine;
    BOOL _usedComputeEngine;
    NVMTLPendingRtKey _pendingWrittenRt[kNVMTLMaxPendingRtKeys];
    uint32_t _pendingWrittenRtCount;
    NVMTLPendingRtKey _curRenderWrittenRt[10u];
    uint32_t _curRenderWrittenRtCount;
    BOOL _curRenderHazardUnknown;
    uint64_t _pendingSampledRtKeys[kNVMTLMaxPendingRtKeys];
    uint32_t _pendingSampledRtCount;
    BOOL _pendingRtHazardUnknown;
    BOOL _needSysmemRead;
    BOOL _needSysmemWrite;
    BOOL _pbOverflowError;
    BOOL _computePipelineError;
    NSString *_replayErrorMessage;
    NVMTLEncoderKind _lastEncoderKind;
    std::mutex _releaseLock;
    BOOL _resourcesReleased;
    BOOL _preparedForCommit;
    std::atomic<bool> _countedInFlight;
    uint64_t _commitSeq;
    uint64_t _busyCbId;
    NSMutableArray *_retainedObjects;
    NSMutableArray<NVMTLBuffer *> *_gpuBusyBufs;
    NSMutableArray<NVMTLTexture *> *_gpuBusyTexs;
    __unsafe_unretained NVMTLBuffer *_inlineWriteBufs[8];
    uint32_t _inlineWriteBufCount;
    __unsafe_unretained NVMTLTexture *_inlineWriteTexs[8];
    uint32_t _inlineWriteTexCount;
    std::vector<__unsafe_unretained NVMTLBuffer *> _gpuWriteBufPtrs;
    std::vector<__unsafe_unretained NVMTLTexture *> _gpuWriteTexPtrs;
    BOOL _gpuBusyRefsRaised;
    NSMutableArray<NVMTLResidencySet *> *_cbResidencySets;
    BOOL _trackedResidencySets;
    NSMutableArray<NVMTLBuffer *> *_transientSlabs;
    NSMutableArray<NVMTLTexture *> *_copyStagingTexs;
    NSMutableArray<NVMTLTexture *> *_freeExactStagingTexs;
    std::vector<NVMTLCbRtSnapEntry> _rtSnapEntries;
    uint64_t _rtSnapTick;
    uint8_t *_curSlabCpu;
    uint64_t _curSlabGpu;
    size_t _curSlabCap;
    size_t _curSlabCursor;
    NVMTLGpuSlabAlloc _pushSlab;
    std::vector<NVMTLPendingPacket> _packets;
    NVMTLPushBuf _pb;
    size_t _flushedDwords;
    std::vector<NVMTLGpfifoWireEntry> _pendingGpfifo;
    std::vector<uint32_t> _deferredFreeTicSlots;
    std::vector<uint32_t> _deferredFreeTscSlots;
    uint32_t _reqSlmBytesPerLane;
    uint32_t _reqCrsBytesPerWarp;
    NVMTLComputeHazardState _computeHazardState;
    std::vector<NVMTLSubRectPullEntry> _pulledSubRectRoots;
    uint64_t _blitByteVolume;
    NVMTLTrackedResSlot _trackedResCache[kNVMTLTrackedResCacheSize];
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLCommandQueue *)nvQueue {
    return _nvQueue;
}
- (BOOL)needSysmemWrite {
    return _needSysmemWrite;
}
- (NVMTLPushBuf *)pushBuffer {
    if (!_pb.base) {
        [self allocateFreshPushSlabForDwords:0u];
    }
    return &_pb;
}
- (void)markNeedsSysmemWrite {
    _needSysmemWrite = YES;
}
- (void)markRenderStorageWrite {
    _hadRenderStorageWrites = YES;
}
- (void)clearPendingRenderStorageWrite {
    _hadRenderStorageWrites = NO;
}
- (BOOL)hasPendingRenderStorageWrite {
    return _hadRenderStorageWrites;
}
- (BOOL)hasAnyResidencySets {
    return [_nvDevice hasActiveResidencySets] || [_nvQueue hasResidencySets] ||
           (_cbResidencySets && _cbResidencySets.count > 0u);
}
- (void)markComputePipelineError {
    _computePipelineError = YES;
}
- (void)markPushBufferError {
    _pbOverflowError = YES;
}
- (void)markReplayError:(NSString *)message {
    if (!_replayErrorMessage) {
        _replayErrorMessage = message ? [message copy] : @"Metal 4 command replay error";
    }
}
- (void)keepSampler:(id<MTLSamplerState>)sampler {
    if (sampler) {
        if (!_retainedObjects) {
            _retainedObjects = [[NSMutableArray alloc] initWithCapacity:16];
        }
        if (_retainedObjects.lastObject != sampler) {
            [_retainedObjects addObject:sampler];
        }
    }
}
- (void)deferFreeTscSlot:(uint32_t)slot {
    if (slot == 0u) {
        return;
    }
    NVMTLDevice *immediateDev = nil;
    {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (!_resourcesReleased) {
            _deferredFreeTscSlots.push_back(slot);
        } else {
            immediateDev = _nvDevice;
        }
    }
    if (immediateDev) {
        [immediateDev freeTscSlot:slot];
    }
}
- (void)markUsedNonCopyEngine {
    _usedNonCopyEngine = YES;
}
- (void)markUsedGraphicsEngine {
    _usedGraphicsEngine = YES;
    _usedNonCopyEngine = YES;
}
- (void)markUsedComputeEngine {
    _usedComputeEngine = YES;
    _usedNonCopyEngine = YES;
}
- (void)clearPendingRenderHazardState {
    _pendingWrittenRtCount = 0u;
    _pendingSampledRtCount = 0u;
    _pendingRtHazardUnknown = NO;
}
- (void)promoteCurrentRenderPassHazards {
    if (_curRenderHazardUnknown) {
        _pendingRtHazardUnknown = YES;
    } else if (_curRenderWrittenRtCount > 0u) {
        for (uint32_t i = 0u; i < _curRenderWrittenRtCount; ++i) {
            const NVMTLPendingRtKey &cw = _curRenderWrittenRt[i];
            bool matched = false;
            for (uint32_t j = 0u; j < _pendingWrittenRtCount; ++j) {
                const NVMTLPendingRtKey &pw = _pendingWrittenRt[j];
                if (pw.key == cw.key) {
                    if (pw.fmt != cw.fmt || pw.level != cw.level || pw.slice != cw.slice) {
                        _pendingRtHazardUnknown = YES;
                    }
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                if (_pendingWrittenRtCount < kNVMTLMaxPendingRtKeys) {
                    _pendingWrittenRt[_pendingWrittenRtCount++] = cw;
                } else {
                    _pendingRtHazardUnknown = YES;
                }
            }
        }
    }
    _curRenderWrittenRtCount = 0u;
    _curRenderHazardUnknown = NO;
}
- (void)markPendingRenderHazardUnknown {
    _pendingRtHazardUnknown = YES;
}
- (BOOL)flushPendingRenderBarrierIfNeeded {
    if (_pendingWrittenRtCount == 0u && !_pendingRtHazardUnknown && !_hadRenderStorageWrites) {
        return NO;
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
    if (pb) {
        nvmtl_emit_render_to_render_barrier(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
    }
    _hadRenderStorageWrites = NO;
    [self clearPendingRenderHazardState];
    return YES;
}
- (BOOL)beginRenderPassWithWrittenKeys:(const NVMTLPendingRtKey *)keys
                                 count:(uint32_t)count
                               unknown:(BOOL)unknown
                       checkPrevRender:(BOOL)checkPrevRender {
    BOOL emitted = NO;
    if (checkPrevRender) {
        BOOL needBarrier = _hadRenderStorageWrites || _pendingRtHazardUnknown || unknown;
        for (uint32_t i = 0u; !needBarrier && i < count; ++i) {
            const NVMTLPendingRtKey &cw = keys[i];
            for (uint32_t j = 0u; j < _pendingSampledRtCount; ++j) {
                if (_pendingSampledRtKeys[j] == cw.key) {
                    needBarrier = YES;
                    break;
                }
            }
            for (uint32_t j = 0u; !needBarrier && j < _pendingWrittenRtCount; ++j) {
                const NVMTLPendingRtKey &pw = _pendingWrittenRt[j];
                if (pw.key == cw.key && (pw.fmt != cw.fmt || pw.level != cw.level || pw.slice != cw.slice)) {
                    needBarrier = YES;
                    break;
                }
            }
        }
        if (needBarrier) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_render_to_render_barrier(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
            _hadRenderStorageWrites = NO;
            [self clearPendingRenderHazardState];
            emitted = YES;
        }
    }
    const uint32_t n = (keys && count <= 10u) ? count : 0u;
    _curRenderWrittenRtCount = n;
    for (uint32_t i = 0u; i < n; ++i) {
        _curRenderWrittenRt[i] = keys[i];
    }
    _curRenderHazardUnknown = unknown || (count > 10u);
    return emitted;
}
- (BOOL)noteAndFlushRenderReadTexture:(nullable id)texture {
    if (!texture) {
        return NO;
    }
    if (![texture isKindOfClass:[NVMTLTexture class]]) {
        const BOOL flushed = [self flushPendingRenderBarrierIfNeeded];
        _pendingRtHazardUnknown = YES;
        return flushed;
    }
    NVMTLTexture *tex = static_cast<NVMTLTexture *>(texture);
    NVMTLTexture *root = tex.rootTexture;
    const BOOL hasZeroSid = (root.surfaceRef != nullptr && IOSurfaceGetID(root.surfaceRef) == 0u);
    const BOOL isUserHeapTex = (root.parentHeap != nil && !root.isPooledTexture);
    if (isUserHeapTex || root.backingBuffer || hasZeroSid) {
        const BOOL flushed = [self flushPendingRenderBarrierIfNeeded];
        _pendingRtHazardUnknown = YES;
        return flushed;
    }
    const uint64_t key = nvmtlSubRectBackingKey(root);
    if (key == 0ull) {
        const BOOL flushed = [self flushPendingRenderBarrierIfNeeded];
        _pendingRtHazardUnknown = YES;
        return flushed;
    }
    BOOL needFlush = _pendingRtHazardUnknown || _hadRenderStorageWrites;
    for (uint32_t i = 0u; !needFlush && i < _pendingWrittenRtCount; ++i) {
        if (_pendingWrittenRt[i].key == key) {
            needFlush = YES;
        }
    }
    BOOL flushed = NO;
    if (needFlush) {
        flushed = [self flushPendingRenderBarrierIfNeeded];
    }
    bool found = false;
    for (uint32_t i = 0u; i < _pendingSampledRtCount; ++i) {
        if (_pendingSampledRtKeys[i] == key) {
            found = true;
            break;
        }
    }
    if (!found) {
        if (_pendingSampledRtCount < kNVMTLMaxPendingRtKeys) {
            _pendingSampledRtKeys[_pendingSampledRtCount++] = key;
        } else {
            _pendingRtHazardUnknown = YES;
        }
    }
    return flushed;
}
- (NVMTLComputeHazardState *)computeHazardState {
    return &_computeHazardState;
}
- (void)resetComputeHazardState {
    _computeHazardState.resetAll();
}
- (BOOL)subRectNeedsPullForRoot:(NVMTLTexture *)root outSeed:(uint32_t *)outSeed {
    if (!root || !root.subRectShadowTex) {
        return NO;
    }
    const uint32_t curSeed = root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u;
    if (outSeed) {
        *outSeed = curSeed;
    }
    const uint64_t bKey = nvmtlSubRectBackingKey(root);
    const void *rPtr = (__bridge const void *)root;
    for (const auto &entry : _pulledSubRectRoots) {
        if (entry.backingKey == bKey && entry.rootPtr == rPtr) {
            return (entry.seed != curSeed) ? YES : NO;
        }
    }
    // Always pull on first use in a command buffer so cross-process or cross-wrapper
    // GPU writes to the backing IOSurface (which do not increment IOSurfaceGetSeed)
    // are never shadowed by stale copy-shadow pixels.
    return YES;
}
- (void)markSubRectSyncedForRoot:(NVMTLTexture *)root seed:(uint32_t)seed {
    if (!root || !root.subRectShadowTex) {
        return;
    }
    root.subRectShadowSynced = YES;
    root.subRectLastSeed = seed;
    const uint64_t bKey = nvmtlSubRectBackingKey(root);
    const void *rPtr = (__bridge const void *)root;
    bool updated = false;
    for (auto it = _pulledSubRectRoots.begin(); it != _pulledSubRectRoots.end();) {
        if (it->backingKey == bKey && it->rootPtr != rPtr) {
            // Another wrapper aliasing this IOSurface must re-pull after writes through this wrapper.
            it = _pulledSubRectRoots.erase(it);
            continue;
        }
        if (it->backingKey == bKey && it->rootPtr == rPtr) {
            it->seed = seed;
            updated = true;
        }
        ++it;
    }
    if (!updated) {
        _pulledSubRectRoots.push_back(NVMTLSubRectPullEntry {bKey, rPtr, seed});
    }
}
- (void)invalidateSubRectBackingForRoot:(NVMTLTexture *)root {
    if (!root) {
        return;
    }
    const uint64_t bKey = nvmtlSubRectBackingKey(root);
    for (auto it = _pulledSubRectRoots.begin(); it != _pulledSubRectRoots.end();) {
        if (it->backingKey == bKey) {
            it = _pulledSubRectRoots.erase(it);
        } else {
            ++it;
        }
    }
}
- (void)addBlitBytes:(uint64_t)bytes {
    if (UINT64_MAX - _blitByteVolume < bytes) {
        _blitByteVolume = UINT64_MAX;
    } else {
        _blitByteVolume += bytes;
    }
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    if (!_cbResidencySets) {
        _cbResidencySets = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    if (!_cbResidencySets) {
        _cbResidencySets = [[NSMutableArray alloc] initWithCapacity:count];
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped && [unwrapped isKindOfClass:[NVMTLResidencySet class]]) {
            [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(unwrapped)];
        }
    }
}

- (void)useInternalResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    [self useResidencySet:residencySet];
}
- (void)useInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                           count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    [self useResidencySets:residencySets count:count];
}

- (NVMTLPushBuf *)ensurePushSpaceDwords:(size_t)needDwords {
    if (!_pb.base || _pb.overflowed || static_cast<size_t>(_pb.limit - _pb.cur) < needDwords) {
        [self flushPushBufferToGpfifoWithSync:NO];
        if (!_pb.base || _pb.overflowed || static_cast<size_t>(_pb.limit - _pb.cur) < needDwords) {
            [self allocateFreshPushSlabForDwords:needDwords];
        }
    }
    return &_pb;
}

- (void)allocateFreshPushSlabForDwords:(size_t)needDwords {
    // Constants and QMDs can occupy a transient slab before the first push packet.
    size_t pushBytes = kCmdBufPushBytes;
    if (_pushSlab.size >= kCmdBufPushBytesMid || needDwords > kCmdBufPushBytesMid / sizeof(uint32_t)) {
        pushBytes = kCmdBufPushBytesLarge;
    } else if (_pushSlab.size || needDwords > kCmdBufPushBytes / sizeof(uint32_t)) {
        pushBytes = kCmdBufPushBytesMid;
    }
    _pushSlab = [self allocTransientBytes:pushBytes align:256u];
    _flushedDwords = 0u;
    if (_pushSlab.valid && _pushSlab.cpuPtr && _pushSlab.gpuVa != 0u) {
        nvmtl_push_init(
            &_pb, static_cast<uint32_t *>(_pushSlab.cpuPtr), _pushSlab.size / sizeof(uint32_t), _pushSlab.gpuVa);
    } else {
        _pbOverflowError = YES;
        nvmtl_push_init(&_pb, nullptr, 0u, 0u);
    }
}

- (nullable instancetype)initWithQueue:(NVMTLCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode {
    if (!queue) {
        return nil;
    }
    self = [super initWithQueue:queue retainedReferences:retainedReferences synchronousDebugMode:synchronousDebugMode];
    if (!self) {
        return nil;
    }

    _nvQueue = queue;
    _nvDevice = queue.nvDevice;
    _retainedRefs = retainedReferences;
    if (_retainedRefs) {
        _retainedObjects = [[NSMutableArray alloc] initWithCapacity:32];
    }
    _transientSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    _curSlabCpu = nullptr;
    _curSlabGpu = 0u;
    _curSlabCap = 0u;
    _curSlabCursor = 0u;
    _reqSlmBytesPerLane = 0u;
    _reqCrsBytesPerWarp = 0u;
    _resourcesReleased = NO;
    _preparedForCommit = NO;
    _busyCbId = gNextBusyCbId.fetch_add(1ull, std::memory_order_relaxed);
    _gpuBusyBufs = nil;
    _gpuBusyTexs = nil;
    _inlineWriteBufCount = 0u;
    _inlineWriteTexCount = 0u;
    _gpuWriteBufPtrs.clear();
    _gpuWriteTexPtrs.clear();
    _gpuBusyRefsRaised = NO;
    _countedInFlight.store(false, std::memory_order_relaxed);
    _usedNonCopyEngine = NO;
    _usedGraphicsEngine = NO;
    _usedComputeEngine = NO;
    _pendingWrittenRtCount = 0u;
    _curRenderWrittenRtCount = 0u;
    _curRenderHazardUnknown = NO;
    _pendingSampledRtCount = 0u;
    _pendingRtHazardUnknown = NO;
    _needEndOfSegmentFlush = NO;
    _hadRenderStorageWrites = NO;
    _lastComputeWasConcurrent = NO;
    _trackedResidencySets = NO;
    _needSysmemRead = NO;
    _needSysmemWrite = NO;
    _pbOverflowError = NO;
    _computePipelineError = NO;
    _replayErrorMessage = nil;
    _blitByteVolume = 0u;
    _segmentGen = 0u;
    _nextSegmentGen = 0u;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));

    return self;
}

- (void)recordGpuBusyBuffer:(nullable NVMTLBuffer *)buf isWrite:(BOOL)isWrite {
    if (!buf) {
        return;
    }
    if (buf->_lastBusyCbId.load(std::memory_order_relaxed) != _busyCbId &&
        buf->_lastBusyCbId.exchange(_busyCbId, std::memory_order_relaxed) != _busyCbId) {
        if (!_gpuBusyBufs) {
            _gpuBusyBufs = [[NSMutableArray alloc] initWithCapacity:16];
        }
        [_gpuBusyBufs addObject:buf];
    }
    if (isWrite &&
        buf->_lastWriteCbId.load(std::memory_order_relaxed) != _busyCbId &&
        buf->_lastWriteCbId.exchange(_busyCbId, std::memory_order_relaxed) != _busyCbId) {
        if (_inlineWriteBufCount < 8u) {
            _inlineWriteBufs[_inlineWriteBufCount++] = buf;
        } else {
            _gpuWriteBufPtrs.push_back(buf);
        }
    }
}

- (void)recordGpuBusyTextureRoot:(nullable NVMTLTexture *)root isWrite:(BOOL)isWrite {
    if (!root) {
        return;
    }
    if (root->_lastBusyCbId.load(std::memory_order_relaxed) != _busyCbId &&
        root->_lastBusyCbId.exchange(_busyCbId, std::memory_order_relaxed) != _busyCbId) {
        if (!_gpuBusyTexs) {
            _gpuBusyTexs = [[NSMutableArray alloc] initWithCapacity:8];
        }
        [_gpuBusyTexs addObject:root];
    }
    if (isWrite &&
        root->_lastWriteCbId.load(std::memory_order_relaxed) != _busyCbId &&
        root->_lastWriteCbId.exchange(_busyCbId, std::memory_order_relaxed) != _busyCbId) {
        if (_inlineWriteTexCount < 8u) {
            _inlineWriteTexs[_inlineWriteTexCount++] = root;
        } else {
            _gpuWriteTexPtrs.push_back(root);
        }
    }
}

- (void)raiseInFlightGpuRefs {
    std::lock_guard<std::mutex> lock(_releaseLock);
    if (_resourcesReleased || _gpuBusyRefsRaised ||
        (_gpuBusyBufs.count == 0u && _gpuBusyTexs.count == 0u &&
         _inlineWriteBufCount == 0u && _inlineWriteTexCount == 0u &&
         _gpuWriteBufPtrs.empty() && _gpuWriteTexPtrs.empty())) {
        return;
    }
    _gpuBusyRefsRaised = YES;
    for (NVMTLBuffer *buf in _gpuBusyBufs) {
        buf->_inFlightGpuRefs.fetch_add(1, std::memory_order_acq_rel);
    }
    for (NVMTLTexture *tex in _gpuBusyTexs) {
        tex->_inFlightGpuRefs.fetch_add(1, std::memory_order_acq_rel);
        if (tex.surfaceRef) {
            nvmtlSurfaceGpuRefAdd(IOSurfaceGetID(tex.surfaceRef));
        }
    }
    for (uint32_t i = 0u; i < _inlineWriteBufCount; ++i) {
        _inlineWriteBufs[i]->_inFlightWriteRefs.fetch_add(1, std::memory_order_acq_rel);
    }
    for (NVMTLBuffer *buf : _gpuWriteBufPtrs) {
        buf->_inFlightWriteRefs.fetch_add(1, std::memory_order_acq_rel);
    }
    for (uint32_t i = 0u; i < _inlineWriteTexCount; ++i) {
        NVMTLTexture *tex = _inlineWriteTexs[i];
        tex->_inFlightWriteRefs.fetch_add(1, std::memory_order_acq_rel);
        if (tex.surfaceRef) {
            nvmtlSurfaceWriteRefAdd(IOSurfaceGetID(tex.surfaceRef));
        }
    }
    for (NVMTLTexture *tex : _gpuWriteTexPtrs) {
        tex->_inFlightWriteRefs.fetch_add(1, std::memory_order_acq_rel);
        if (tex.surfaceRef) {
            nvmtlSurfaceWriteRefAdd(IOSurfaceGetID(tex.surfaceRef));
        }
    }
}

- (void)releaseTransientAndRetainedResources {
    NSMutableArray<NVMTLBuffer *> *slabs = nil;
    NSMutableArray<NVMTLTexture *> *copyStages = nil;
    NSMutableArray<NVMTLTexture *> *freeExactStages = nil;
    std::vector<NVMTLCbRtSnapEntry> rtSnapEntries;
    std::vector<NVMTLPendingPacket> packets;
    std::vector<uint32_t> tics;
    std::vector<uint32_t> tscs;
    NSMutableArray *retained = nil;
    NSMutableArray<NVMTLBuffer *> *busyBufs = nil;
    NSMutableArray<NVMTLTexture *> *busyTexs = nil;
    __unsafe_unretained NVMTLBuffer *inlineWriteBufs[8];
    uint32_t inlineWriteBufCount = 0u;
    __unsafe_unretained NVMTLTexture *inlineWriteTexs[8];
    uint32_t inlineWriteTexCount = 0u;
    std::vector<__unsafe_unretained NVMTLBuffer *> writeBufPtrs;
    std::vector<__unsafe_unretained NVMTLTexture *> writeTexPtrs;
    bool releaseBusyRefs = false;
    NSMutableArray *resSets = nil;
    NVMTLDevice *dev = nil;
    {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (_resourcesReleased) {
            return;
        }
        _resourcesReleased = YES;
        dev = _nvDevice;
        slabs = _transientSlabs;
        _transientSlabs = nil;
        copyStages = _copyStagingTexs;
        _copyStagingTexs = nil;
        freeExactStages = _freeExactStagingTexs;
        _freeExactStagingTexs = nil;
        rtSnapEntries.swap(_rtSnapEntries);
        tics.swap(_deferredFreeTicSlots);
        tscs.swap(_deferredFreeTscSlots);
        retained = _retainedObjects;
        _retainedObjects = nil;
        busyBufs = _gpuBusyBufs;
        _gpuBusyBufs = nil;
        busyTexs = _gpuBusyTexs;
        _gpuBusyTexs = nil;
        inlineWriteBufCount = _inlineWriteBufCount;
        for (uint32_t i = 0u; i < inlineWriteBufCount; ++i) {
            inlineWriteBufs[i] = _inlineWriteBufs[i];
        }
        _inlineWriteBufCount = 0u;
        inlineWriteTexCount = _inlineWriteTexCount;
        for (uint32_t i = 0u; i < inlineWriteTexCount; ++i) {
            inlineWriteTexs[i] = _inlineWriteTexs[i];
        }
        _inlineWriteTexCount = 0u;
        writeBufPtrs.swap(_gpuWriteBufPtrs);
        writeTexPtrs.swap(_gpuWriteTexPtrs);
        releaseBusyRefs = _gpuBusyRefsRaised ? true : false;
        _gpuBusyRefsRaised = NO;
        resSets = _cbResidencySets;
        _cbResidencySets = nil;
        _pendingGpfifo.clear();
        _pulledSubRectRoots.clear();
        packets.swap(_packets);
        _curSlabCpu = nullptr;
        _curSlabGpu = 0u;
        _curSlabCap = 0u;
        _curSlabCursor = 0u;
        _segmentGen = 0u;
        memset(_trackedResCache, 0, sizeof(_trackedResCache));
    }
    if (releaseBusyRefs) {
        for (NVMTLBuffer *buf in busyBufs) {
            buf->_inFlightGpuRefs.fetch_sub(1, std::memory_order_acq_rel);
        }
        for (NVMTLTexture *tex in busyTexs) {
            tex->_inFlightGpuRefs.fetch_sub(1, std::memory_order_acq_rel);
            if (tex.surfaceRef) {
                nvmtlSurfaceGpuRefSub(IOSurfaceGetID(tex.surfaceRef));
            }
        }
        for (uint32_t i = 0u; i < inlineWriteBufCount; ++i) {
            inlineWriteBufs[i]->_inFlightWriteRefs.fetch_sub(1, std::memory_order_acq_rel);
        }
        for (NVMTLBuffer *buf : writeBufPtrs) {
            buf->_inFlightWriteRefs.fetch_sub(1, std::memory_order_acq_rel);
        }
        for (uint32_t i = 0u; i < inlineWriteTexCount; ++i) {
            NVMTLTexture *tex = inlineWriteTexs[i];
            tex->_inFlightWriteRefs.fetch_sub(1, std::memory_order_acq_rel);
            if (tex.surfaceRef) {
                nvmtlSurfaceWriteRefSub(IOSurfaceGetID(tex.surfaceRef));
            }
        }
        for (NVMTLTexture *tex : writeTexPtrs) {
            tex->_inFlightWriteRefs.fetch_sub(1, std::memory_order_acq_rel);
            if (tex.surfaceRef) {
                nvmtlSurfaceWriteRefSub(IOSurfaceGetID(tex.surfaceRef));
            }
        }
        nvmtlNotifyGpuCompletionWaiters();
    }
    writeBufPtrs.clear();
    writeTexPtrs.clear();
    [busyBufs removeAllObjects];
    busyBufs = nil;
    [busyTexs removeAllObjects];
    busyTexs = nil;
    // Drain collections explicitly outside _releaseLock so tracked GPU resources are freed immediately
    // even if a container is retained by an outer autoreleasepool.
    [retained removeAllObjects];
    retained = nil;
    [resSets removeAllObjects];
    resSets = nil;
    [freeExactStages removeAllObjects];
    freeExactStages = nil;
    rtSnapEntries.clear();
    if (dev) {
        if (slabs.count > 0u) {
            [dev recycleTransientSlabs:slabs];
        }
        if (copyStages.count > 0u) {
            [dev recycleCopyStagingTextures:copyStages];
        }
        for (uint32_t slot : tics) {
            [dev freeTicSlot:slot];
        }
        for (uint32_t slot : tscs) {
            [dev freeTscSlot:slot];
        }
        if (_countedInFlight.exchange(false, std::memory_order_acq_rel)) {
            const uint64_t seq = _commitSeq;
            _commitSeq = 0u;
            [dev commandBufferDidCompleteWithSeq:seq];
        }
    }
    [slabs removeAllObjects];
    slabs = nil;
    [copyStages removeAllObjects];
    copyStages = nil;
}

- (nullable NVMTLTexture *)acquireCopyStagingTextureForSource:(NVMTLTexture *)srcTex
                                                        width:(uint32_t)width
                                                       height:(uint32_t)height {
    if (!_nvDevice || !srcTex || !srcTex.hwLayout || width == 0u || height == 0u) {
        return nil;
    }
    const NVMTLTextureLayout *lay = srcTex.hwLayout;
    const MTLPixelFormat fmt = srcTex.pixelFormat;
    const uint32_t effH = (lay->dim == NVMTL_TEX_DIM_1D) ? 1u : height;
    const uint32_t sc = (lay->sample_count > 1u) ? lay->sample_count : 1u;
    const MTLTextureType ttype =
        (lay->dim == NVMTL_TEX_DIM_1D) ? MTLTextureType1D : ((sc > 1u) ? MTLTextureType2DMultisample : MTLTextureType2D);

    // All Copy Engine ops inside a single command buffer are serialized with copy barriers,
    // so reuse an already-owned staging texture of matching format/type and sufficient size.
    const uint64_t maxW = static_cast<uint64_t>(width) * 2ull;
    const uint64_t maxH = static_cast<uint64_t>(effH) * 2ull;
    for (NVMTLTexture *cand in _copyStagingTexs) {
        if (cand.pixelFormat == fmt && cand.sampleCount == sc && cand.textureType == ttype &&
            cand.width >= width && cand.height >= effH && cand.width <= maxW && cand.height <= maxH) {
            [self flushPendingRenderBarrierIfNeeded];
            return cand;
        }
    }

    NVMTLTexture *tex = [_nvDevice acquireCopyStagingTextureWithFormat:fmt
                                                                 width:width
                                                                height:effH
                                                           sampleCount:sc
                                                           textureType:ttype
                                                      needRenderTarget:NO];
    if (!tex) {
        // Bucket 2D staging dimensions to 64px multiples so smooth window resize hits the pool.
        const uint32_t allocW = (ttype == MTLTextureType2D) ? ((width + 63u) & ~63u) : width;
        const uint32_t allocH = (ttype == MTLTextureType2D) ? ((effH + 63u) & ~63u) : effH;
        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.pixelFormat = fmt;
        desc.width = allocW;
        desc.height = allocH;
        desc.depth = 1u;
        desc.mipmapLevelCount = 1u;
        desc.arrayLength = 1u;
        desc.sampleCount = sc;
        desc.textureType = ttype;
        desc.storageMode = MTLStorageModePrivate;
        // PixelFormatView guarantees uncompressed block-linear VRAM so Copy Engine never touches CBC metadata.
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> raw = [_nvDevice newTextureWithDescriptor:desc];
        if (!raw || ![raw isKindOfClass:[NVMTLTexture class]]) {
            return nil;
        }
        tex = static_cast<NVMTLTexture *>(raw);
    }
    if (!_copyStagingTexs) {
        _copyStagingTexs = [[NSMutableArray alloc] initWithCapacity:2];
    }
    [_copyStagingTexs addObject:tex];
    [self trackResource:tex access:kNVMTLResAccessReadWrite];
    return tex;
}

- (nullable NVMTLTexture *)acquireRenderCopyStagingTextureWithFormat:(MTLPixelFormat)format
                                                               width:(uint32_t)width
                                                              height:(uint32_t)height
                                                           excluding:(nullable NVMTLTexture *)excluded {
    if (!_nvDevice || width == 0u || height == 0u) {
        return nil;
    }
    const uint64_t maxW = static_cast<uint64_t>(width) * 2ull;
    const uint64_t maxH = static_cast<uint64_t>(height) * 2ull;
    for (NVMTLTexture *cand in _copyStagingTexs) {
        if (cand != excluded && cand.pixelFormat == format && cand.sampleCount == 1u &&
            cand.textureType == MTLTextureType2D && cand.mipmapLevelCount == 1u && !cand.isCompressedVram &&
            (cand.usage & MTLTextureUsageRenderTarget) != 0u &&
            cand.width >= width && cand.height >= height && cand.width <= maxW && cand.height <= maxH) {
            [self flushPendingRenderBarrierIfNeeded];
            return cand;
        }
    }
    NVMTLTexture *tex = [_nvDevice acquireCopyStagingTextureWithFormat:format
                                                                 width:width
                                                                height:height
                                                           sampleCount:1u
                                                           textureType:MTLTextureType2D
                                                      needRenderTarget:YES];
    if (!tex) {
        const uint32_t allocW = (width + 63u) & ~63u;
        const uint32_t allocH = (height + 63u) & ~63u;
        MTLTextureDescriptor *desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:allocW height:allocH mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        // PixelFormatView guarantees canUseCompressedVramTexture() returns NO (uncompressed block-linear VRAM).
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> raw = [_nvDevice newTextureWithDescriptor:desc];
        if (!raw || ![raw isKindOfClass:[NVMTLTexture class]]) {
            return nil;
        }
        tex = static_cast<NVMTLTexture *>(raw);
    }
    if (!_copyStagingTexs) {
        _copyStagingTexs = [[NSMutableArray alloc] initWithCapacity:2];
    }
    [_copyStagingTexs addObject:tex];
    [self trackResource:tex access:kNVMTLResAccessReadWrite];
    return tex;
}

- (nullable NVMTLTexture *)acquireExactCopyStagingTextureForSource:(NVMTLTexture *)srcTex
                                                             width:(uint32_t)width
                                                            height:(uint32_t)height
                                                         mipLevels:(uint32_t)mipLevels
                                                  needStorageWrite:(BOOL)needStorageWrite {
    if (!_nvDevice || !srcTex || !srcTex.hwLayout || width == 0u || height == 0u) {
        return nil;
    }
    if (mipLevels == 0u) {
        mipLevels = 1u;
    }
    const NVMTLTextureLayout *lay = srcTex.hwLayout;
    const MTLPixelFormat fmt = srcTex.pixelFormat;
    const uint32_t effH = (lay->dim == NVMTL_TEX_DIM_1D) ? 1u : height;
    const MTLTextureType ttype = (lay->dim == NVMTL_TEX_DIM_1D) ? MTLTextureType1D : MTLTextureType2D;

    // Reuse an exact-dimensions snapshot already owned by this command buffer whose prior
    // render encoder has finished (endEncoding). Sequential encoders share the same channel and
    // emit nvmtl_emit_barrier before overwriting the snapshot, while keeping active MRT slots distinct.
    if (_freeExactStagingTexs) {
        for (NSUInteger i = _freeExactStagingTexs.count; i > 0u; --i) {
            NVMTLTexture *cand = _freeExactStagingTexs[i - 1u];
            if (cand.pixelFormat == fmt && cand.sampleCount == 1u && cand.textureType == ttype &&
                cand.width == width && cand.height == effH && cand.mipmapLevelCount == mipLevels &&
                (!needStorageWrite || (cand.usage & MTLTextureUsageShaderWrite) != 0u)) {
                [self flushPendingRenderBarrierIfNeeded];
                [_freeExactStagingTexs removeObjectAtIndex:i - 1u];
                [self trackResource:cand access:kNVMTLResAccessReadWrite];
                return cand;
            }
        }
    }

    // Reclaim an invalidated (fullDirty) idle cached snapshot of identical shape before pooling/allocating.
    for (size_t i = _rtSnapEntries.size(); i > 0u; --i) {
        const NVMTLCbRtSnapEntry &e = _rtSnapEntries[i - 1u];
        if (!e.inUse && e.fullDirty && e.snap && e.snap.pixelFormat == fmt && e.snap.sampleCount == 1u &&
            e.snap.textureType == ttype && e.snapW == width && e.snapH == effH && e.mips == mipLevels &&
            (!needStorageWrite || (e.snap.usage & MTLTextureUsageShaderWrite) != 0u)) {
            [self flushPendingRenderBarrierIfNeeded];
            NVMTLTexture *cand = e.snap;
            _rtSnapEntries.erase(_rtSnapEntries.begin() + static_cast<ptrdiff_t>(i - 1u));
            [self trackResource:cand access:kNVMTLResAccessReadWrite];
            return cand;
        }
    }

    NVMTLTexture *tex = [_nvDevice acquireExactCopyStagingTextureWithFormat:fmt
                                                                      width:width
                                                                     height:effH
                                                                sampleCount:1u
                                                                textureType:ttype
                                                                  mipLevels:mipLevels
                                                           needStorageWrite:needStorageWrite];
    if (!tex) {
        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.pixelFormat = fmt;
        desc.width = width;
        desc.height = effH;
        desc.depth = 1u;
        desc.mipmapLevelCount = mipLevels;
        desc.arrayLength = 1u;
        desc.sampleCount = 1u;
        desc.textureType = ttype;
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView |
                     (needStorageWrite ? MTLTextureUsageShaderWrite : 0u);
        id<MTLTexture> raw = [_nvDevice newTextureWithDescriptor:desc];
        if (!raw || ![raw isKindOfClass:[NVMTLTexture class]]) {
            return nil;
        }
        tex = static_cast<NVMTLTexture *>(raw);
    }
    if (!_copyStagingTexs) {
        _copyStagingTexs = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_copyStagingTexs addObject:tex];
    [self trackResource:tex access:kNVMTLResAccessReadWrite];
    return tex;
}

- (void)releaseExactCopyStagingTexture:(nullable NVMTLTexture *)tex {
    if (!tex) {
        return;
    }
    if (!_freeExactStagingTexs) {
        _freeExactStagingTexs = [[NSMutableArray alloc] initWithCapacity:4];
    } else if ([_freeExactStagingTexs indexOfObjectIdenticalTo:tex] != NSNotFound) {
        return;
    }
    [_freeExactStagingTexs addObject:tex];
}

- (BOOL)hasCachedRtSnapshots {
    return !_rtSnapEntries.empty() ? YES : NO;
}

- (nullable NVMTLTexture *)checkoutCachedRtSnapshotForEffective:(NVMTLTexture *)eff
                                                          level:(uint32_t)lvl
                                                          slice:(uint32_t)slice
                                                          width:(uint32_t)w
                                                         height:(uint32_t)h
                                                      mipLevels:(uint32_t)mips
                                               needStorageWrite:(BOOL)needStorageWrite
                                                 outHasFullBase:(bool *)outHasFullBase
                                                   outFullDirty:(bool *)outFullDirty
                                                  outDirtyRects:(NVMTLRtSnapRect *)outRects
                                                  outDirtyCount:(uint32_t *)outCount {
    if (!eff || eff.textureGpuVa == 0ull || _rtSnapEntries.empty()) {
        return nil;
    }
    const uint64_t effVa = eff.textureGpuVa;
    const uint32_t fmt = static_cast<uint32_t>(eff.pixelFormat);
    for (NVMTLCbRtSnapEntry &e : _rtSnapEntries) {
        if (!e.inUse && e.snap && e.effVa == effVa && e.lvl == lvl && e.slice == slice &&
            e.rtW == w && e.rtH == h && e.snapW == w && e.snapH == h &&
            e.mips == mips && e.pixelFormat == fmt &&
            (!needStorageWrite || (e.snap.usage & MTLTextureUsageShaderWrite) != 0u)) {
            e.inUse = true;
            e.lastUseTick = ++_rtSnapTick;
            if (outHasFullBase) *outHasFullBase = e.hasFullBase;
            if (outFullDirty) *outFullDirty = e.fullDirty;
            if (outRects && outCount) {
                const uint32_t n = std::min<uint32_t>(e.dirtyCount, kNVMTLRtSnapMaxRects);
                for (uint32_t i = 0u; i < n; ++i) {
                    outRects[i] = e.dirtyRects[i];
                }
                *outCount = n;
            }
            [self trackResource:e.snap access:kNVMTLResAccessReadWrite];
            return e.snap;
        }
    }
    return nil;
}

- (void)returnCachedRtSnapshot:(NVMTLTexture *)snap
                  forEffective:(NVMTLTexture *)eff
                        attach:(nullable NVMTLTexture *)att
                         level:(uint32_t)lvl
                         slice:(uint32_t)slice
                           rtW:(uint32_t)rtW
                           rtH:(uint32_t)rtH
                     mipLevels:(uint32_t)mips
                   hasFullBase:(BOOL)hasFullBase
                     fullDirty:(BOOL)fullDirty
                    dirtyRects:(const NVMTLRtSnapRect *)rects
                    dirtyCount:(uint32_t)count
                      wroteAny:(BOOL)wroteAny {
    if (!snap) {
        return;
    }
    static constexpr size_t kMaxCachedSnaps = 4u;
    static constexpr uint64_t kMaxCachedSnapBytes = 48ull * 1024ull * 1024ull;
    const uint32_t safeCount = (rects && !fullDirty) ? std::min<uint32_t>(count, kNVMTLRtSnapMaxRects) : 0u;
    if (wroteAny && (eff || att)) {
        for (NVMTLCbRtSnapEntry &o : _rtSnapEntries) {
            if (o.snap == snap) {
                continue;
            }
            if (nvmtlRtSnapMatchesTex(o, eff) || nvmtlRtSnapMatchesTex(o, att)) {
                o.fullDirty = true;
                o.dirtyCount = 0u;
            }
        }
    }
    for (NVMTLCbRtSnapEntry &e : _rtSnapEntries) {
        if (e.snap == snap) {
            e.inUse = false;
            e.lastUseTick = ++_rtSnapTick;
            e.hasFullBase = hasFullBase ? true : false;
            e.fullDirty = (!hasFullBase || fullDirty) ? true : false;
            e.dirtyCount = e.fullDirty ? 0u : safeCount;
            for (uint32_t i = 0u; i < e.dirtyCount; ++i) {
                e.dirtyRects[i] = rects[i];
            }
            return;
        }
    }
    const uint64_t effVa = eff ? eff.textureGpuVa : 0ull;
    const uint64_t snapBytes = snap.hwLayout ? snap.hwLayout->size_bytes : 0ull;
    if (!eff || effVa == 0ull || !hasFullBase || mips != 1u || snap.width != rtW || snap.height != rtH ||
        snapBytes == 0ull || snapBytes > kMaxCachedSnapBytes) {
        [self releaseExactCopyStagingTexture:snap];
        return;
    }
    const uint32_t fmt = static_cast<uint32_t>(eff.pixelFormat);
    for (size_t i = _rtSnapEntries.size(); i > 0u; --i) {
        const NVMTLCbRtSnapEntry &e = _rtSnapEntries[i - 1u];
        if (!e.inUse && e.effVa == effVa && e.lvl == lvl && e.slice == slice &&
            e.snapW == rtW && e.snapH == rtH && e.mips == mips && e.pixelFormat == fmt) {
            NVMTLTexture *oldSnap = e.snap;
            _rtSnapEntries.erase(_rtSnapEntries.begin() + static_cast<ptrdiff_t>(i - 1u));
            [self releaseExactCopyStagingTexture:oldSnap];
        }
    }
    auto totalBytes = [&]() -> uint64_t {
        uint64_t s = 0ull;
        for (const NVMTLCbRtSnapEntry &e : _rtSnapEntries) {
            s += e.sizeBytes;
        }
        return s;
    };
    while (_rtSnapEntries.size() >= kMaxCachedSnaps || totalBytes() + snapBytes > kMaxCachedSnapBytes) {
        size_t victim = SIZE_MAX;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0u; i < _rtSnapEntries.size(); ++i) {
            if (!_rtSnapEntries[i].inUse && _rtSnapEntries[i].lastUseTick < oldest) {
                oldest = _rtSnapEntries[i].lastUseTick;
                victim = i;
            }
        }
        if (victim == SIZE_MAX) {
            [self releaseExactCopyStagingTexture:snap];
            return;
        }
        NVMTLTexture *oldSnap = _rtSnapEntries[victim].snap;
        _rtSnapEntries.erase(_rtSnapEntries.begin() + static_cast<ptrdiff_t>(victim));
        [self releaseExactCopyStagingTexture:oldSnap];
    }
    NVMTLTexture *root = (att ? att : eff).rootTexture;
    NVMTLCbRtSnapEntry ne {};
    ne.snap = snap;
    ne.effVa = effVa;
    ne.rootVa = root.textureGpuVa;
    ne.surfId = root.surfaceRef ? IOSurfaceGetID(root.surfaceRef) : 0u;
    ne.surfPlane = root.surfaceRef ? static_cast<uint32_t>([root iosurfacePlane]) : 0u;
    ne.lvl = lvl;
    ne.slice = slice;
    ne.rtW = rtW;
    ne.rtH = rtH;
    ne.snapW = static_cast<uint32_t>(snap.width);
    ne.snapH = static_cast<uint32_t>(snap.height);
    ne.mips = mips;
    ne.pixelFormat = fmt;
    ne.sizeBytes = snapBytes;
    ne.lastUseTick = ++_rtSnapTick;
    ne.hasFullBase = true;
    ne.fullDirty = fullDirty ? true : false;
    ne.inUse = false;
    ne.dirtyCount = ne.fullDirty ? 0u : safeCount;
    for (uint32_t i = 0u; i < ne.dirtyCount; ++i) {
        ne.dirtyRects[i] = rects[i];
    }
    _rtSnapEntries.push_back(std::move(ne));
}

- (void)noteRtWriteForEffective:(NVMTLTexture *)eff
                         attach:(nullable NVMTLTexture *)att
                          level:(uint32_t)lvl
                          slice:(uint32_t)slice
                            rtW:(uint32_t)rtW
                            rtH:(uint32_t)rtH
                      fullDirty:(BOOL)fullDirty
                     dirtyRects:(const NVMTLRtSnapRect *)rects
                     dirtyCount:(uint32_t)count {
    if (_rtSnapEntries.empty() || (!eff && !att)) {
        return;
    }
    const uint64_t effVa = eff ? eff.textureGpuVa : 0ull;
    const uint32_t fmt = eff ? static_cast<uint32_t>(eff.pixelFormat) : 0u;
    for (NVMTLCbRtSnapEntry &e : _rtSnapEntries) {
        if (e.fullDirty) {
            continue;
        }
        if (eff && effVa != 0ull && e.effVa == effVa && e.lvl == lvl && e.slice == slice &&
            e.rtW == rtW && e.rtH == rtH && e.snapW == rtW && e.snapH == rtH &&
            e.mips == 1u && e.pixelFormat == fmt) {
            if (fullDirty || !rects) {
                e.fullDirty = true;
                e.dirtyCount = 0u;
            } else {
                const uint32_t n = std::min<uint32_t>(count, kNVMTLRtSnapMaxRects);
                for (uint32_t i = 0u; i < n; ++i) {
                    nvmtlRtSnapAddDirtyRect(e.dirtyRects, &e.dirtyCount, &e.fullDirty,
                                            rects[i].x0, rects[i].y0, rects[i].x1, rects[i].y1,
                                            e.rtW, e.rtH);
                }
            }
        } else if (nvmtlRtSnapMatchesTex(e, eff) || nvmtlRtSnapMatchesTex(e, att)) {
            e.fullDirty = true;
            e.dirtyCount = 0u;
        }
    }
}

- (void)invalidateRtSnapshotsForTexture:(nullable NVMTLTexture *)tex {
    if (_rtSnapEntries.empty() || !tex) {
        return;
    }
    for (NVMTLCbRtSnapEntry &e : _rtSnapEntries) {
        if (!e.fullDirty && nvmtlRtSnapMatchesTex(e, tex)) {
            e.fullDirty = true;
            e.dirtyCount = 0u;
        }
    }
}

- (void)invalidateAllRtSnapshots {
    for (NVMTLCbRtSnapEntry &e : _rtSnapEntries) {
        e.fullDirty = true;
        e.dirtyCount = 0u;
    }
}

- (void)didCompleteWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error {
    // Release retained resources and recycle transient slabs upon GPU completion so completed
    // command buffers parked in an undrained autoreleasepool do not pin VRAM or host RAM.
    [self releaseTransientAndRetainedResources];
    NSError *effError = error;
    if (!effError && _replayErrorMessage) {
        effError = [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                       code:MTLCommandBufferErrorInternal
                                   userInfo:@{NSLocalizedDescriptionKey : _replayErrorMessage}];
    }
    if (!effError && _pbOverflowError && !_computePipelineError) {
        effError =
            [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                code:MTLCommandBufferErrorInternal
                            userInfo:@{NSLocalizedDescriptionKey : @"Failed to encode or prepare a GPU command"}];
    }
    if (!effError && _computePipelineError) {
        effError =
            [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                code:MTLCommandBufferErrorInternal
                            userInfo:@{NSLocalizedDescriptionKey : @"No valid compute pipeline variant for dispatch"}];
    }
    _computePipelineError = NO;
    _replayErrorMessage = nil;
    [super didCompleteWithStartTime:startTime endTime:endTime error:effError];
}

- (void)dealloc {
    [self releaseTransientAndRetainedResources];
}

- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align {
    NVMTLGpuSlabAlloc out {};
    if (size == 0u || !_nvDevice) {
        return out;
    }
    if (align < 16u) {
        align = 16u;
    }

    if ((align & (align - 1u)) || _curSlabCursor > SIZE_MAX - (align - 1u)) {
        _pbOverflowError = YES;
        return out;
    }
    size_t off = (_curSlabCursor + align - 1u) & ~(align - 1u);
    if (!_curSlabCpu || _curSlabGpu == 0u || off > _curSlabCap || size > _curSlabCap - off) {
        // Count the command buffer as active before acquiring a slab so concurrent completions
        // do not drop active CB count to zero and evict the BAR1 slab pool mid-burst.
        if (!_countedInFlight.exchange(true, std::memory_order_acq_rel)) {
            [_nvDevice commandBufferDidBeginActive];
        }
        const NSUInteger slabCount = _transientSlabs.count;
        size_t reqBytes = size;
        if (slabCount >= 2u && reqBytes < kTransientSlabLarge) {
            reqBytes = kTransientSlabLarge;
        } else if (slabCount == 1u && reqBytes < kTransientSlabMid) {
            reqBytes = kTransientSlabMid;
        }
        NVMTLBuffer *slab = [_nvDevice acquireTransientSlabMinBytes:reqBytes];
        if (!slab) {
            _pbOverflowError = YES;
            return out;
        }
        if (!slab.isBar1Vram) {
            _needSysmemRead = YES;
        }
        [_transientSlabs addObject:slab];
        if (_segmentActive) {
            MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
            if (storage) {
                if (nvmtlStorageHasOpenSegment(storage)) {
                    [self addResourceToActiveSegment:slab storage:storage access:kNVMTLResAccessRead];
                } else {
                    [self resetSegmentTrackingState];
                }
            }
        }
        _curSlabCpu = static_cast<uint8_t *>([slab contents]);
        _curSlabGpu = [slab gpuAddress];
        _curSlabCap = [slab length];
        _curSlabCursor = 0u;
        off = 0u;
    }

    _curSlabCursor = off + size;
    out.gpuVa = _curSlabGpu + off;
    out.cpuPtr = _curSlabCpu + off;
    out.size = size;
    out.valid = true;
    return out;
}

- (void)adoptTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs {
    if (!slabs || slabs.count == 0u) {
        return;
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (storage) {
        [self ensureSegmentBegunWithStorage:storage];
    }
    for (NVMTLBuffer *slab in slabs) {
        if (!slab.isBar1Vram) {
            _needSysmemRead = YES;
        }
        [_transientSlabs addObject:slab];
        if (storage) {
            [self addResourceToActiveSegment:slab storage:storage access:kNVMTLResAccessRead];
        }
    }
}

- (void)deferFreeTicSlot:(uint32_t)slot {
    if (slot == 0u) {
        return;
    }
    NVMTLDevice *immediateDev = nil;
    {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (!_resourcesReleased) {
            _deferredFreeTicSlots.push_back(slot);
        } else {
            immediateDev = _nvDevice;
        }
    }
    if (immediateDev) {
        [immediateDev freeTicSlot:slot];
    }
}

- (void)recordSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    if (slmBytesPerLane > _reqSlmBytesPerLane) {
        _reqSlmBytesPerLane = slmBytesPerLane;
    }
    if (crsBytesPerWarp > _reqCrsBytesPerWarp) {
        _reqCrsBytesPerWarp = crsBytesPerWarp;
    }
}

- (void)addResourceToActiveSegment:(nullable id)resource
                           storage:(MTLIOAccelCommandBufferStorage *)storage
                            access:(uint32_t)access {
    if (!resource || !storage) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    NVIOAccelResListAddFn addFn = abi->resourceListAddResourceNoThreshold ? abi->resourceListAddResourceNoThreshold
                                                                          : abi->resourceListAddResource;
    if (!addFn) {
        _pbOverflowError = YES;
        return;
    }
    void *resInfo = extractResourceInfoPtr(resource);
    if (!resInfo) {
        _pbOverflowError = YES;
        return;
    }
    void *resList = reinterpret_cast<uint8_t *>(storage) + kNVMTLStorageResourceListOff;
    // IOAccelResourceFlags: bit 0 = WRITE (0x1), bit 1 = READ (0x2).
    uint32_t usage = access ? (access & 0x3u) : kNVMTLResAccessRead;
    (void)addFn(resList, resInfo, usage);
}

- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access {
    if (!heap) {
        return;
    }
    [self retainDriverObject:heap];
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    if ([heap isKindOfClass:[NVMTLHeap class]]) {
        NVMTLHeap *nvHeap = static_cast<NVMTLHeap *>(heap);
        if (nvHeap.backingResource) {
            [self addResourceToActiveSegment:nvHeap.backingResource storage:storage access:access];
            if (!nvHeap.isVramBacked) {
                if ((access & kNVMTLResAccessRead)) {
                    _needSysmemRead = YES;
                }
                if (access & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
        NSArray<NVMTLTexture *> *extraBackings = [nvHeap depthPteBackingsSnapshot];
        for (NVMTLTexture *bk in extraBackings) {
            [self addResourceToActiveSegment:bk storage:storage access:access];
        }
    }
}

- (void)trackResource:(nullable __unsafe_unretained id)resource access:(uint32_t)access {
    __unsafe_unretained id raw = nvmtlUnwrapProxyUnretained(resource);
    if (!raw) {
        return;
    }
    const uint8_t reqAcc = static_cast<uint8_t>(access ? (access & 0x3u) : kNVMTLResAccessRead);
    const void *rawPtr = (__bridge const void *)raw;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(rawPtr);
    const uint32_t slot = static_cast<uint32_t>(((bits >> 4) ^ (bits >> 11)) & (kNVMTLTrackedResCacheSize - 1u));
    const bool sameSlotPtr = (_segmentActive && _trackedResCache[slot].ptr == rawPtr);
    if (sameSlotPtr && (_trackedResCache[slot].access & reqAcc) == reqAcc) {
        return;
    }
    id strongRes = raw;
    const uint8_t mergedAcc = sameSlotPtr ? static_cast<uint8_t>(_trackedResCache[slot].access | reqAcc) : reqAcc;

    if (_retainedRefs && _retainedObjects && !sameSlotPtr) {
        [_retainedObjects addObject:strongRes];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];

    Class resCls = object_getClass(strongRes);
    static Class sClsBuf = [NVMTLBuffer class];
    static Class sClsTex = [NVMTLTexture class];
    static Class sClsHeap = [NVMTLHeap class];
    static Class sClsIcb = [NVMTLIndirectCommandBuffer class];
    static Class sClsVft = [NVMTLVisibleFunctionTable class];
    static Class sClsCsb = [NVMTLCounterSampleBuffer class];

    const BOOL isWrite = (reqAcc & kNVMTLResAccessWrite) != 0u;
    if (resCls == sClsBuf || [strongRes isKindOfClass:sClsBuf]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(strongRes);
        [self recordGpuBusyBuffer:buf isWrite:isWrite];
        if (buf.parentHeap) {
            [self trackHeap:static_cast<id<MTLHeap>>(buf.parentHeap) access:reqAcc];
        } else {
            [self addResourceToActiveSegment:buf storage:storage access:reqAcc];
            if (!buf.isVramBacked) {
                if ((reqAcc & kNVMTLResAccessRead)) {
                    _needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    } else if (resCls == sClsTex || [strongRes isKindOfClass:sClsTex]) {
        NVMTLTexture *tex = static_cast<NVMTLTexture *>(strongRes);
        NVMTLTexture *root = tex.rootTexture;
        if (!_retainedRefs && !sameSlotPtr && tex != root) {
            [self retainDriverObject:tex];
        }
        [self recordGpuBusyTextureRoot:root isWrite:isWrite];
        if (root.backingBuffer && root.usesLinearShadow) {
            [self recordGpuBusyBuffer:root.backingBuffer isWrite:isWrite];
        }
        if (root.backingBuffer && !root.usesLinearShadow) {
            [self trackResource:root.backingBuffer access:reqAcc];
        } else if (root.parentHeap) {
            [self trackHeap:static_cast<id<MTLHeap>>(root.parentHeap) access:reqAcc];
            if (root.depthPteBacking) {
                [self addResourceToActiveSegment:root.depthPteBacking storage:storage access:reqAcc];
            }
        } else {
            [self addResourceToActiveSegment:root storage:storage access:reqAcc];
            if (root.subRectShadowTex && root.subRectShadowTex != root) {
                [self trackResource:root.subRectShadowTex access:reqAcc];
            }
            if (!root.isVramBacked) {
                if ((reqAcc & kNVMTLResAccessRead)) {
                    _needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    } else if ([strongRes isKindOfClass:sClsHeap]) {
        [self trackHeap:static_cast<id<MTLHeap>>(strongRes) access:reqAcc];
    } else if ([strongRes isKindOfClass:sClsIcb]) {
        NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(strongRes);
        if (icb.backingBuffer) {
            [self trackResource:icb.backingBuffer access:reqAcc];
        }
    } else if ([strongRes isKindOfClass:sClsVft]) {
        NVMTLVisibleFunctionTable *vft = static_cast<NVMTLVisibleFunctionTable *>(strongRes);
        if (vft.backingBuffer) {
            [self trackResource:vft.backingBuffer access:reqAcc];
        }
    } else if ([strongRes isKindOfClass:sClsCsb]) {
        NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(strongRes);
        if (csb.backingBuffer) {
            [self trackResource:csb.backingBuffer access:reqAcc];
        }
    } else {
        [self addResourceToActiveSegment:strongRes storage:storage access:reqAcc];
        if (reqAcc & kNVMTLResAccessRead)
            _needSysmemRead = YES;
        if (reqAcc & kNVMTLResAccessWrite)
            _needSysmemWrite = YES;
    }

    if (_segmentActive) {
        _trackedResCache[slot].ptr = rawPtr;
        _trackedResCache[slot].access = mergedAcc;
    }
}

- (void)retainDriverObject:(nullable id)obj {
    if (!obj) {
        return;
    }
    if (!_retainedObjects) {
        _retainedObjects = [[NSMutableArray alloc] initWithCapacity:8];
    }
    if (_retainedObjects.lastObject != obj) {
        [_retainedObjects addObject:obj];
    }
}

- (void)trackRawResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    const BOOL isWrite = (access == 0u || (access & kNVMTLResAccessWrite) != 0u);
    if ([resource isKindOfClass:[NVMTLBuffer class]]) {
        [self recordGpuBusyBuffer:static_cast<NVMTLBuffer *>(resource) isWrite:isWrite];
    } else if ([resource isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *tex = static_cast<NVMTLTexture *>(resource);
        NVMTLTexture *root = tex.rootTexture;
        if (!_retainedRefs && tex != root) {
            [self retainDriverObject:tex];
        }
        [self recordGpuBusyTextureRoot:root isWrite:isWrite];
        if (root.backingBuffer) {
            [self recordGpuBusyBuffer:root.backingBuffer isWrite:isWrite];
        }
    }
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:resource];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self addResourceToActiveSegment:resource storage:storage access:access];
    if ([resource isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *root = static_cast<NVMTLTexture *>(resource).rootTexture;
        if (root && root.subRectShadowTex && root.subRectShadowTex != root) {
            [self trackResource:root.subRectShadowTex access:access];
        }
    }
}

- (void)trackResource:(nullable id)resource {
    [self trackResource:resource access:kNVMTLResAccessReadWrite];
}

- (void)resetSegmentTrackingState {
    _segmentActive = NO;
    _segmentGen = 0u;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));
}

- (void)ensureSegmentBegunWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!storage) {
        return;
    }
    if (_segmentActive) {
        if (nvmtlStorageHasOpenSegment(storage)) {
            return;
        }
        // Metal's superclass closed the segment list (e.g. BeginKernelCommands);
        // reset stale tracking state and open a fresh segment below.
        [self resetSegmentTrackingState];
    }
    void *start = nullptr;
    void *cur = nullptr;
    void *end = nullptr;
    if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        [self getCurrentKernelCommandBufferStart:&start current:&cur end:&end];
    } else {
        uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
        cur = *reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdCurOff);
    }
    if ([self respondsToSelector:@selector(beginSegment:)]) {
        [self beginSegment:cur];
        _segmentActive = YES;
    } else {
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        if (abi->beginSegment) {
            abi->beginSegment(storage, cur);
            _segmentActive = YES;
        }
    }
    if (_segmentActive) {
        if (++_nextSegmentGen == 0u) {
            _nextSegmentGen = 1u;
        }
        _segmentGen = _nextSegmentGen;
        for (NVMTLBuffer *slab in _transientSlabs) {
            [self addResourceToActiveSegment:slab storage:storage access:kNVMTLResAccessRead];
        }
    }
}

- (void)finishActiveSegmentWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!_segmentActive || !storage) {
        return;
    }
    if (nvmtlStorageHasOpenSegment(storage)) {
        if ([self respondsToSelector:@selector(endCurrentSegment)]) {
            [self endCurrentSegment];
        } else {
            const NVMTLDynamicABI *abi = nvmtl_get_abi();
            if (abi->endSegment) {
                abi->endSegment(storage);
            }
        }
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        if (abi->getSegmentListPointers && abi->growSegmentList) {
            void *segStart = nullptr;
            void *segCur = nullptr;
            void *segEnd = nullptr;
            abi->getSegmentListPointers(storage, &segStart, &segCur, &segEnd);
            if (segCur &&
                segEnd &&
                static_cast<size_t>(static_cast<uint8_t *>(segEnd) - static_cast<uint8_t *>(segCur)) <= 0x3ffu) {
                abi->growSegmentList(storage);
            }
        }
    }
    [self resetSegmentTrackingState];
}

- (void)flushPushBufferToGpfifoWithSync:(BOOL)sync {
    if (!_pb.base) {
        return;
    }
    if (_pb.overflowed) {
        _pbOverflowError = YES;
        [self allocateFreshPushSlabForDwords:0u];
        return;
    }
    size_t totalDw = nvmtl_push_dwords(&_pb);
    if (totalDw <= _flushedDwords || _pb.gpu_va == 0u) {
        return;
    }

    size_t pendingDw = totalDw - _flushedDwords;
    NVMTLGpfifoWireEntry entry {};
    entry.gpu_va = _pb.gpu_va + static_cast<uint64_t>(_flushedDwords) * sizeof(uint32_t);
    entry.dword_count = static_cast<uint32_t>(pendingDw);
    entry.flags = sync ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
    _pendingGpfifo.push_back(entry);

    _flushedDwords = totalDw;
    _computeHazardState.gdqHeadVa = 0u;
    if (_pb.limit - _pb.cur < 4096) {
        [self allocateFreshPushSlabForDwords:0u];
    }
}

- (void)appendIndirectPushGpuVa:(uint64_t)gpuVa dwordCount:(uint32_t)dwords syncWait:(BOOL)syncWait {
    if (gpuVa == 0u || dwords == 0u) {
        return;
    }
    [self flushPushBufferToGpfifoWithSync:NO];
    // Split into chunks under the 21-bit GP_ENTRY1 dword count field limit.
    static constexpr uint32_t kMaxChunkDw = 0x100000u;
    uint32_t rem = dwords;
    uint64_t curVa = gpuVa;
    BOOL first = YES;
    while (rem > 0u) {
        uint32_t chunk = (rem > kMaxChunkDw) ? kMaxChunkDw : rem;
        NVMTLGpfifoWireEntry entry {};
        entry.gpu_va = curVa;
        entry.dword_count = chunk;
        entry.flags = (first && syncWait) ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        _pendingGpfifo.push_back(entry);
        curVa += static_cast<uint64_t>(chunk) * sizeof(uint32_t);
        rem -= chunk;
        first = NO;
    }
}

- (void)getPacketStart:(uint8_t **)start current:(uint8_t **)cur storage:(MTLIOAccelCommandBufferStorage *)storage {
    if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        void *first = nullptr;
        void *current = nullptr;
        void *end = nullptr;
        [self getCurrentKernelCommandBufferStart:&first current:&current end:&end];
        *start = static_cast<uint8_t *>(first);
        *cur = static_cast<uint8_t *>(current);
    } else {
        auto *raw = reinterpret_cast<uint8_t *>(storage);
        *start = *reinterpret_cast<uint8_t **>(raw + kNVMTLStorageKernelCmdStartOff);
        *cur = *reinterpret_cast<uint8_t **>(raw + kNVMTLStorageKernelCmdCurOff);
    }
}

- (void)stagePacket:(uint8_t *)bytes size:(size_t)size storage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!bytes || size < 16u || size > UINT32_MAX || !storage || _pbOverflowError) {
        _pbOverflowError = YES;
        return;
    }
    uint32_t type;
    uint32_t operand;
    memcpy(&type, bytes, sizeof(type));
    memcpy(&operand, bytes + 8u, sizeof(operand));
    // IOAccel owns submission and completion. Keep every packet invalid until the entire batch is ready.
    const uint32_t pending = type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT ? UINT32_MAX : 0u;
    memcpy(bytes + 8u, &pending, sizeof(pending));
    uint8_t *dst = nullptr;
    if ([self respondsToSelector:@selector(_reserveKernelCommandBufferSpace:)]) {
        dst = static_cast<uint8_t *>([self _reserveKernelCommandBufferSpace:size]);
    } else {
        auto *raw = reinterpret_cast<uint8_t *>(storage);
        auto **cur = reinterpret_cast<uint8_t **>(raw + kNVMTLStorageKernelCmdCurOff);
        auto **end = reinterpret_cast<uint8_t **>(raw + kNVMTLStorageKernelCmdEndOff);
        const auto fits = [&] { return *cur && *end >= *cur && static_cast<size_t>(*end - *cur) >= size; };
        if (!fits()) {
            if (auto grow = nvmtl_get_abi()->growKernelCommandBuffer) {
                grow(storage, static_cast<uint32_t>(size < 1024u ? 1024u : size));
            }
        }
        if (fits()) {
            dst = *cur;
            *cur += size;
        }
    }
    if (!dst) {
        _pbOverflowError = YES;
        return;
    }
    memcpy(dst, bytes, size);
    uint8_t *start = nullptr;
    uint8_t *cur = nullptr;
    [self getPacketStart:&start current:&cur storage:storage];
    if (!start || !cur || dst < start || cur < dst || static_cast<size_t>(cur - dst) < size) {
        _pbOverflowError = YES;
        return;
    }
    _packets.push_back(
        NVMTLPendingPacket {static_cast<size_t>(dst - start), type, static_cast<uint32_t>(size), operand, {}, {}});
}

- (void)emitKernelSyncPacketForRawResource:(id)rawResource
                                        op:(uint32_t)op
                                     flags:(uint32_t)flags
                                     slice:(uint32_t)slice
                                     level:(uint32_t)level
                                    offset:(uint64_t)offset
                                    length:(uint64_t)length
                                   storage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!rawResource || !storage) {
        _pbOverflowError = YES;
        return;
    }
    if (_retainedObjects) {
        [_retainedObjects addObject:rawResource];
    }
    const uint32_t access = (op == NVMTL_SYNC_OP_SYS_TO_VID) ? kNVMTLResAccessWrite : kNVMTLResAccessRead;
    [self addResourceToActiveSegment:rawResource storage:storage access:access];
    const uint32_t resId = extractResourceId(rawResource);
    if (resId == 0u) {
        _pbOverflowError = YES;
        return;
    }
    uint8_t pkt[48] {};
    const size_t pktSize =
        nvmtl_encode_sync_resource_kernel_cmd(pkt, sizeof(pkt), resId, op, flags, slice, level, offset, length);
    [self stagePacket:pkt size:pktSize storage:storage];
}

- (void)encodeKernelSyncResource:(id)rawResource
                              op:(uint32_t)op
                           flags:(uint32_t)flags
                           slice:(uint32_t)slice
                           level:(uint32_t)level
                          offset:(uint64_t)offset
                          length:(uint64_t)length {
    if (!rawResource) {
        return;
    }
    [self flushPendingGpfifoToStorage];
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self emitKernelSyncPacketForRawResource:rawResource
                                          op:op
                                       flags:flags
                                       slice:slice
                                       level:level
                                      offset:offset
                                      length:length
                                     storage:storage];
    _hasEncodedWork = YES;
    _computeHazardState.resetAll();
}

- (void)trackPendingResidencySets {
    if (_trackedResidencySets) {
        return;
    }
    _trackedResidencySets = YES;
    const BOOL devHas = [_nvDevice hasActiveResidencySets];
    const BOOL qHas = [_nvQueue hasResidencySets];
    const BOOL cbHas = (_cbResidencySets && _cbResidencySets.count > 0u);
    if (!devHas && !qHas && !cbHas) {
        return;
    }
    auto trackSet = ^(NVMTLResidencySet *rs) {
        if (!rs) {
            return;
        }
        for (id rawAlloc in [rs committedAllocationsSnapshot]) {
            id alloc = nvmtlUnwrapProxy(rawAlloc);
            if (!alloc) {
                continue;
            }
            [self trackResource:alloc access:kNVMTLResAccessReadWrite];
        }
    };
    if (devHas) {
        NSArray<NVMTLResidencySet *> *dSets = [_nvDevice activeResidencySetsSnapshot];
        for (NVMTLResidencySet *rs in dSets) {
            trackSet(rs);
        }
    }
    if (qHas) {
        NSArray<NVMTLResidencySet *> *qSets = [_nvQueue residencySetsSnapshot];
        for (NVMTLResidencySet *rs in qSets) {
            trackSet(rs);
        }
    }
    if (cbHas) {
        for (NVMTLResidencySet *rs in _cbResidencySets) {
            trackSet(rs);
        }
    }
}

- (void)flushPendingGpfifoToStorage {
    if (_needEndOfSegmentFlush && _hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:16u];
        if (pb) {
            if ((_nvQueue.isAsyncCopyQueue && !_usedNonCopyEngine) || _lastEncoderKind == NVMTLEncoderKind::Blit) {
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            } else if (_lastEncoderKind == NVMTLEncoderKind::Render) {
                nvmtl_emit_render_epilogue_flush(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
            } else if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
                nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false);
            }
        }
        _needEndOfSegmentFlush = NO;
        _hadRenderStorageWrites = NO;
    }
    [self promoteCurrentRenderPassHazards];
    [self clearPendingRenderHazardState];
    [self flushPushBufferToGpfifoWithSync:NO];
    if (_pendingGpfifo.empty()) {
        return;
    }

    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self trackPendingResidencySets];

    // An event can split one command buffer into segments with different scratch requirements.
    NVMTLSlmAllocation slm {};
    NVMTLGpuSlabAlloc prologue {};
    bool usePrebakedInitSlot = false;
    if (_usedNonCopyEngine) {
        NVMTLBuffer *descriptors = _nvDevice.descriptorBuffer;
        if (!descriptors) {
            _pbOverflowError = YES;
            return;
        }
        [self addResourceToActiveSegment:descriptors storage:storage access:kNVMTLResAccessRead];
        if (!descriptors.isBar1Vram) {
            _needSysmemRead = YES;
        }
        if (_reqSlmBytesPerLane || _reqCrsBytesPerWarp || _usedGraphicsEngine) {
            slm = [_nvQueue ensureSlmForBytesPerLane:_reqSlmBytesPerLane crsBytesPerWarp:_reqCrsBytesPerWarp];
            if (!slm.buffer) {
                _pbOverflowError = YES;
                return;
            }
            [self addResourceToActiveSegment:slm.buffer storage:storage access:kNVMTLResAccessWrite];
        }
        // When _descriptorBuffer holds pre-baked immutable channel-init pushbuffers, reserve a
        // zero-initialized placeholder slot for optional init (skipped by kernel when dwordCount==0)
        // and only allocate 512 B for SLM + per-CB cache invalidation (vs 8 KiB fallback).
        usePrebakedInitSlot = _nvDevice.hasPrebakedChannelInit &&
                              [_nvQueue isPrologueSmallFastPathForGraphics:(_usedGraphicsEngine ||
                                                                            [_nvQueue hasUsedGraphicsEngine])];
        const size_t proBytes = usePrebakedInitSlot ? 512u : 8192u;
        prologue = [self allocTransientBytes:proBytes align:256u];
        if (!prologue.valid || _pbOverflowError) {
            _pbOverflowError = YES;
            return;
        }
    }
    const bool reservePrologueSlot = prologue.valid;
    const size_t prologueSlots = reservePrologueSlot ? (usePrebakedInitSlot ? 2u : 1u) : 0u;
    const size_t totalEntries = _pendingGpfifo.size() + prologueSlots;
    static constexpr size_t kStackGpfifoCap = 32u;
    if (totalEntries <= kStackGpfifoCap) {
        NVMTLGpfifoWireEntry stackBatch[kStackGpfifoCap];
        size_t idx = 0u;
        for (size_t s = 0u; s < prologueSlots; ++s) {
            stackBatch[idx++] = NVMTLGpfifoWireEntry {};
        }
        for (const auto &e : _pendingGpfifo) {
            stackBatch[idx++] = e;
        }
        _pendingGpfifo.clear();
        uint8_t stackPkt[16u + kStackGpfifoCap * sizeof(NVMTLGpfifoWireEntry)];
        const size_t pktSize = nvmtl_encode_gpfifo_kernel_cmd(
            stackPkt, sizeof(stackPkt), stackBatch, static_cast<uint32_t>(totalEntries));
        [self stagePacket:stackPkt size:pktSize storage:storage];
    } else {
        std::vector<NVMTLGpfifoWireEntry> batch;
        batch.reserve(totalEntries);
        for (size_t s = 0u; s < prologueSlots; ++s) {
            batch.push_back(NVMTLGpfifoWireEntry {});
        }
        batch.insert(batch.end(), _pendingGpfifo.begin(), _pendingGpfifo.end());
        _pendingGpfifo.clear();

        const size_t pktCap = 16u + batch.size() * sizeof(NVMTLGpfifoWireEntry);
        std::vector<uint8_t> packet(pktCap);
        const size_t pktSize =
            nvmtl_encode_gpfifo_kernel_cmd(packet.data(), packet.size(), batch.data(), static_cast<uint32_t>(batch.size()));
        [self stagePacket:packet.data() size:pktSize storage:storage];
    }
    if (!_pbOverflowError && reservePrologueSlot) {
        _packets.back().slm = slm;
        _packets.back().prologue = prologue;
        _packets.back().hasInitSlot = usePrebakedInitSlot;
    }
}

- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue flushFence:(BOOL)flushFence {
    if (_pbOverflowError || _computePipelineError || _replayErrorMessage != nil || !queue) {
        return NO;
    }
    if (_packets.empty()) {
        return YES;
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        return NO;
    }
    uint8_t *start = nullptr;
    uint8_t *cur = nullptr;
    [self getPacketStart:&start current:&cur storage:storage];
    if (!start || !cur || cur <= start || !validatePendingPackets(start, static_cast<size_t>(cur - start), _packets)) {
        return NO;
    }
    for (const auto &packet : _packets) {
        if (packet.type != NVMTL_KERNEL_CMD_GPFIFO_SUBMIT) {
            continue;
        }
        uint8_t *firstEntry = start + packet.offset + 16u;
        NVMTLGpfifoWireEntry entry {};
        if (packet.prologue.valid) {
            NVMTLGpfifoWireEntry initEntry {};
            if (![queue emitQueuePrologueLockedIntoSlice:packet.prologue
                                                 scratch:packet.slm
                                      usedGraphicsEngine:_usedGraphicsEngine
                                       usedComputeEngine:_usedComputeEngine
                                          needSysmemRead:_needSysmemRead
                                            outInitEntry:(packet.hasInitSlot ? &initEntry : nullptr)
                                                outEntry:&entry]) {
                return NO;
            }
            if (packet.hasInitSlot) {
                memcpy(firstEntry, &initEntry, sizeof(initEntry));
                memcpy(firstEntry + sizeof(NVMTLGpfifoWireEntry), &entry, sizeof(entry));
                continue;
            }
        } else if (_needSysmemRead) {
            memcpy(&entry, firstEntry, sizeof(entry));
            entry.flags |= NVMTL_GPFIFO_FLAG_SYNC;
        } else {
            continue;
        }
        memcpy(firstEntry, &entry, sizeof(entry));
    }

    uint32_t submitFlags = NVMTL_SUBMIT_FLAG_EXPLICIT_COH;
    if (_needSysmemRead) {
        submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
    }
    if (_needSysmemWrite) {
        submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
    }
    if (!_usedComputeEngine) {
        submitFlags |= NVMTL_SUBMIT_FLAG_NO_COMPUTE;
    }
    static constexpr uint64_t kInlineSmallBlitMaxBytes = 1ULL << 20;
    const BOOL inlineSmallBlit = !queue.isAsyncCopyQueue &&
                                 !_usedNonCopyEngine &&
                                 _hasEncodedWork &&
                                 [queue activeChannelReadyForInlineBlitLocked] &&
                                 _blitByteVolume < kInlineSmallBlitMaxBytes;
    if (!_usedNonCopyEngine && (queue.isAsyncCopyQueue || (_hasEncodedWork && !inlineSmallBlit))) {
        submitFlags |= NVMTL_SUBMIT_FLAG_ASYNC_COPY;
    } else if ((_usedNonCopyEngine || inlineSmallBlit) && !queue.hasUsedGraphicsEngine) {
        submitFlags |= NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
    }

    if (flushFence) {
        // Drain x86-64 Write-Combining fill buffers before exposing pushbuf/QMD/CB0 addresses to the GPU.
#if defined(__x86_64__)
        __builtin_ia32_sfence();
#endif
        std::atomic_thread_fence(std::memory_order_release);
    }

    publishPackets(start, _packets, submitFlags);
    return YES;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    // Idempotently promote the prior render pass's outputs before checking hazards.
    [self promoteCurrentRenderPassHazards];
    static const bool sLazyRpBarrier = []() {
        const char *e = getenv("NVMTL_LAZY_RP_BARRIER");
        return !(e && e[0] == '0');
    }();
    const BOOL recordHazards = (sLazyRpBarrier && renderPassDescriptor != nil) ? YES : NO;
    BOOL hadEntryBarrier = NO;
    BOOL checkPrevRender = NO;
    if (_hasEncodedWork) {
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, pb, true);
            [self clearPendingRenderHazardState];
            hadEntryBarrier = YES;
        } else if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false);
            nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, pb, true);
            [self clearPendingRenderHazardState];
            hadEntryBarrier = YES;
        } else if (!recordHazards) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            nvmtl_emit_render_to_render_barrier(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
            _hadRenderStorageWrites = NO;
            [self clearPendingRenderHazardState];
            hadEntryBarrier = YES;
        } else {
            checkPrevRender = YES;
        }
    }
    _curRenderWrittenRtCount = 0u;
    _curRenderHazardUnknown = recordHazards ? NO : YES;
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _needEndOfSegmentFlush = YES;
    _lastComputeWasConcurrent = NO;
    _usedNonCopyEngine = YES;
    _usedGraphicsEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Render;
    NVMTLRenderCommandEncoder *enc = [[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   descriptor:renderPassDescriptor
                                                                              hadEntryBarrier:hadEntryBarrier
                                                                                recordHazards:recordHazards
                                                                              checkPrevRender:checkPrevRender];
    static const BOOL sHasSetCurEnc =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setCurrentCommandEncoder:)];
    if (enc && sHasSetCurEnc) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLRenderCommandEncoder>>(enc);
}

- (void)prepareTransitionToComputeWithDispatchType:(MTLDispatchType)dispatchType {
    if (!_hasEncodedWork) {
        return;
    }
    if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
        if (_computeHazardState.hasDispatched &&
            (dispatchType == MTLDispatchTypeConcurrent || _lastComputeWasConcurrent ||
             _computeHazardState.anyUnknownWrite)) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            const bool invTex = _computeHazardState.wroteAnyTex || _computeHazardState.anyUnknownWrite;
            const bool invConst =
                _computeHazardState.dirtyConstUnknown || !_computeHazardState.dirtyConstBufRanges.empty();
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, invTex, invConst);
            _computeHazardState.resetAfterBarrier(invTex, invConst);
        }
        return;
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
    if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, true, true, true);
    } else {
        nvmtl_emit_render_to_compute_barrier(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
        _hadRenderStorageWrites = NO;
    }
    [self promoteCurrentRenderPassHazards];
    [self clearPendingRenderHazardState];
    _computeHazardState.resetAll();
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    [self prepareTransitionToComputeWithDispatchType:dispatchType];
    [self invalidateAllRtSnapshots];
    _hasEncodedWork = YES;
    _needEndOfSegmentFlush = YES;
    _lastComputeWasConcurrent = (dispatchType == MTLDispatchTypeConcurrent);
    _usedNonCopyEngine = YES;
    _usedComputeEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Compute;
    NVMTLComputeCommandEncoder *enc = [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   dispatchType:dispatchType];
    static const BOOL sHasSetCurEnc =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setCurrentCommandEncoder:)];
    if (enc && sHasSetCurEnc) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLComputeCommandEncoder>>(enc);
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor {
    const MTLDispatchType dt = computePassDescriptor ? computePassDescriptor.dispatchType : MTLDispatchTypeSerial;
    [self prepareTransitionToComputeWithDispatchType:dt];
    [self invalidateAllRtSnapshots];
    _hasEncodedWork = YES;
    _needEndOfSegmentFlush = YES;
    _lastComputeWasConcurrent = (dt == MTLDispatchTypeConcurrent);
    _usedNonCopyEngine = YES;
    _usedComputeEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Compute;
    NVMTLComputeCommandEncoder *enc = [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                                                     descriptor:computePassDescriptor];
    static const BOOL sHasSetCurEnc =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setCurrentCommandEncoder:)];
    if (enc && sHasSetCurEnc) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLComputeCommandEncoder>>(enc);
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return [self blitCommandEncoderWithDescriptor:nil];
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor {
    if (_hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        } else if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false);
        } else {
            nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
            _hadRenderStorageWrites = NO;
        }
        [self promoteCurrentRenderPassHazards];
        [self clearPendingRenderHazardState];
    }
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _needEndOfSegmentFlush = YES;
    _lastComputeWasConcurrent = NO;
    _lastEncoderKind = NVMTLEncoderKind::Blit;
    NVMTLBlitCommandEncoder *enc = [[NVMTLBlitCommandEncoder alloc] initWithCommandBuffer:self
                                                                               descriptor:blitPassDescriptor];
    static const BOOL sHasSetCurEnc =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setCurrentCommandEncoder:)];
    if (enc && sHasSetCurEnc) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLBlitCommandEncoder>>(enc);
}

- (nullable id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    if (!renderPassDescriptor) {
        return nil;
    }
    if (_hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, pb, true);
        } else if (_lastEncoderKind == NVMTLEncoderKind::Compute) {
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false);
            nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, pb, true);
        } else {
            nvmtl_emit_render_to_render_barrier(_nvDevice.hwInfo, pb, _hadRenderStorageWrites ? true : false);
            _hadRenderStorageWrites = NO;
        }
        [self promoteCurrentRenderPassHazards];
        [self clearPendingRenderHazardState];
    }
    _curRenderWrittenRtCount = 0u;
    _curRenderHazardUnknown = YES;
    _computeHazardState.resetAll();
    [self invalidateAllRtSnapshots];
    _hasEncodedWork = YES;
    _needEndOfSegmentFlush = YES;
    _lastComputeWasConcurrent = NO;
    _usedNonCopyEngine = YES;
    _usedGraphicsEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Render;
    NVMTLParallelRenderCommandEncoder *enc =
        [[NVMTLParallelRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                    renderPassDescriptor:renderPassDescriptor];
    static const BOOL sHasSetCurEnc =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setCurrentCommandEncoder:)];
    if (enc && sHasSetCurEnc) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLParallelRenderCommandEncoder>>(enc);
}

- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder {
    return nil;
}

- (void)didEndCommandEncoder {
    if (_lastEncoderKind == NVMTLEncoderKind::Render) {
        [self promoteCurrentRenderPassHazards];
    }
    static const bool sCoalesceEncoders = []() {
        const char *e = getenv("NVMTL_COALESCE_ENCODERS");
        return !(e && e[0] == '0');
    }();
    if (!sCoalesceEncoders || _pendingGpfifo.size() >= 64u) {
        [self flushPendingGpfifoToStorage];
        [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    }
}

- (void)commitEncoder {
    [self didEndCommandEncoder];
    [super commitEncoder];
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    // Flush and close any open vendor segment before MTLIOAccelCommandBuffer emits its own event segment.
    [self trackPendingResidencySets];
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super encodeSignalEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    [self invalidateAllRtSnapshots];
    [super encodeWaitForEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    [self invalidateAllRtSnapshots];
    [super encodeWaitForEvent:event value:value timeout:timeout];
}

- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    [super encodeConditionalAbortEvent:event];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if (drawable) {
        [self retainDriverObject:drawable];
    }
    [super presentDrawable:drawable];
}

- (void)flushAndFinishSegmentForKernelCommand {
    [self flushPendingGpfifoToStorage];
    if (_segmentActive) {
        [self trackPendingResidencySets];
        [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    }
}

- (void)setProtectionOptions:(uint64_t)protectionOptions {
    // MTLIOAccelCommandBuffer writes a kernel command packet via BeginKernelCommands/EndKernelCommands,
    // which closes any open segment list and zeroes storage+0x58..+0x68. Flush and end our active
    // vendor segment first so staged work is preserved and finishActiveSegmentWithStorage: never
    // calls EndSegment on a NULL segmentListPointer.
    [self flushAndFinishSegmentForKernelCommand];
    static const BOOL sSuperHas =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setProtectionOptions:)];
    if (sSuperHas) {
        [super setProtectionOptions:protectionOptions];
    }
}

- (void)encodeSubmitSleepMS:(unsigned int)ms {
    [self flushAndFinishSegmentForKernelCommand];
    static const BOOL sSuperHas =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(encodeSubmitSleepMS:)];
    if (sSuperHas) {
        [super encodeSubmitSleepMS:ms];
    }
}

- (void)setSegmentListLockedPeerIndex:(unsigned int)peerIndex {
    [self flushAndFinishSegmentForKernelCommand];
    static const BOOL sSuperHas =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(setSegmentListLockedPeerIndex:)];
    if (sSuperHas) {
        [super setSegmentListLockedPeerIndex:peerIndex];
    }
}

- (void)_debugBytes:(nullable const char *)bytes length:(NSUInteger)length output_type:(unsigned int)outputType {
    [self flushAndFinishSegmentForKernelCommand];
    static const BOOL sSuperHas =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(_debugBytes:length:output_type:)];
    if (sSuperHas) {
        [super _debugBytes:bytes length:length output_type:outputType];
    }
}

- (void)kernelCommandCollectTimeStamp {
    [self flushAndFinishSegmentForKernelCommand];
    static const BOOL sSuperHas =
        [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(kernelCommandCollectTimeStamp)];
    if (sSuperHas) {
        [super kernelCommandCollectTimeStamp];
    }
}

- (void)prepareForCommitOnce {
    if (_preparedForCommit) {
        return;
    }
    _preparedForCommit = YES;
    [self trackPendingResidencySets];
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if (_nvDevice) {
        if (!_countedInFlight.exchange(true, std::memory_order_acq_rel)) {
            _commitSeq = [_nvDevice commandBufferDidCommit];
        } else if (_commitSeq == 0u) {
            _commitSeq = [_nvDevice commandBufferAssignCommitSeq];
        }
    }
    [self raiseInFlightGpuRefs];
}

- (void)commitAndReset {
    [self prepareForCommitOnce];
    [super commitAndReset];
    const MTLCommandBufferStatus st = [static_cast<id<MTLCommandBuffer>>(self) status];
    if (st >= MTLCommandBufferStatusCommitted && st < MTLCommandBufferStatusCompleted) {
        [static_cast<id<MTLCommandBuffer>>(self) waitUntilCompleted];
    }
    [self releaseTransientAndRetainedResources];
    std::lock_guard<std::mutex> lock(_releaseLock);
    _resourcesReleased = NO;
    _preparedForCommit = NO;
    [self resetSegmentTrackingState];
    _hasEncodedWork = NO;
    _needEndOfSegmentFlush = NO;
    _hadRenderStorageWrites = NO;
    _lastComputeWasConcurrent = NO;
    _usedNonCopyEngine = NO;
    _usedGraphicsEngine = NO;
    _usedComputeEngine = NO;
    _pendingWrittenRtCount = 0u;
    _curRenderWrittenRtCount = 0u;
    _curRenderHazardUnknown = NO;
    _pendingSampledRtCount = 0u;
    _pendingRtHazardUnknown = NO;
    _needSysmemRead = NO;
    _needSysmemWrite = NO;
    _pbOverflowError = NO;
    _computePipelineError = NO;
    _replayErrorMessage = nil;
    _trackedResidencySets = NO;
    _countedInFlight.store(false, std::memory_order_release);
    _commitSeq = 0u;
    _busyCbId = gNextBusyCbId.fetch_add(1ull, std::memory_order_relaxed);
    _pushSlab = {};
    _pb = {};
    _flushedDwords = 0u;
    _reqSlmBytesPerLane = 0u;
    _reqCrsBytesPerWarp = 0u;
    _blitByteVolume = 0u;
    _computeHazardState.resetAll();
    if (!_transientSlabs) {
        _transientSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    }
    if (_retainedRefs && !_retainedObjects) {
        _retainedObjects = [[NSMutableArray alloc] initWithCapacity:32];
    }
}

- (void)commit {
    [self prepareForCommitOnce];
    [super commit];
}

- (void)commitAndHold {
    [self commit];
}

- (BOOL)commitAndWaitUntilSubmitted {
    [self prepareForCommitOnce];
    return [super commitAndWaitUntilSubmitted];
}

- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline {
    [self prepareForCommitOnce];
    return [super commitAndWaitUntilSubmittedWithDeadline:deadline];
}

- (void)nvEncodeTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier {
    if (reportVa == 0u) {
        return;
    }
    if (res) {
        [self trackResource:res access:kNVMTLResAccessWrite];
    }
    nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [self ensurePushSpaceDwords:16u], reportVa, barrier ? true : false);
}

- (void)nvEncodeResolveTimestampsFromVa:(uint64_t)srcVa
                                   toVa:(uint64_t)dstVa
                                  count:(uint32_t)count
                             backingRes:(nullable id)srcRes {
    if (srcVa == 0u || dstVa == 0u || count == 0u) {
        return;
    }
    [self markUsedGraphicsEngine];
    if (srcRes) {
        [self trackResource:srcRes access:kNVMTLResAccessRead];
    }
    id dstRes = [_nvDevice resolveResourceForGpuVa:dstVa outOffset:nullptr outRemainingLength:nullptr];
    if (dstRes) {
        [self trackResource:dstRes access:kNVMTLResAccessWrite];
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:32u];
    nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    nvmtl_emit_resolve_timestamps(_nvDevice.hwInfo, pb, srcVa, dstVa, count);
}

@end
