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
    if ([cb respondsToSelector:@selector(commandBufferStorage)]) {
        return [cb commandBufferStorage];
    }
    return nullptr;
}

static bool extractResourceInfo(id resource, NVIOAccelResourceInfo *outInfo) {
    if (!resource || !outInfo) {
        return false;
    }
    static Class sResCls = objc_lookUpClass("MTLIOAccelResource");
    if (!sResCls || ![resource isKindOfClass:sResCls]) {
        return false;
    }
    MTLIOAccelResource *res = static_cast<MTLIOAccelResource *>(resource);
    if (![res respondsToSelector:@selector(resourceID)]) {
        return false;
    }
    const uint32_t resId = [res resourceID];
    if (resId == 0u) {
        return false;
    }
    const uint64_t size = [res respondsToSelector:@selector(resourceSize)] ? [res resourceSize] : [res allocatedSize];
    IOSurfaceRef surface = [res respondsToSelector:@selector(iosurface)] ? [res iosurface] : nullptr;
    NVIOAccelResourceInfo info {};
    info.iosurface = surface;
    info.resourceSize = size & 0x00FFFFFFFFFFFFFFull;
    info.resourceID = resId;
    *outInfo = info;
    return true;
}

static uint32_t extractResourceId(id resource) {
    if (!resource) {
        return 0u;
    }
    static Class sResCls = objc_lookUpClass("MTLIOAccelResource");
    if (!sResCls || ![resource isKindOfClass:sResCls] || ![resource respondsToSelector:@selector(resourceID)]) {
        return 0u;
    }
    return [static_cast<MTLIOAccelResource *>(resource) resourceID];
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
};

struct NVMTLPendingPacket {
    size_t offset;
    uint32_t type;
    uint32_t size;
    uint32_t operand;
    NVMTLGpuSlabAlloc prologue;
    NVMTLSlmAllocation slm;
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
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets addObject:static_cast<NVMTLResidencySet *>(residencySet)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets addObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    [_residencySets removeObject:static_cast<NVMTLResidencySet *>(residencySet)];
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!residencySets || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_residencyLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_residencySets removeObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
    _residencySetCount.store(static_cast<uint32_t>(_residencySets.count), std::memory_order_release);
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
                          needSysmemRead:(BOOL)needSysmemRead
                                outEntry:(NVMTLGpfifoWireEntry *)outEntry {
    if (!outEntry || !slice.valid || !slice.cpuPtr || slice.gpuVa == 0u) {
        return NO;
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
    // A fallback channel can switch queues between segments, invalidating queue-local scratch state.
    if (slm.buffer) {
        const bool slmOk =
            isComputeOnly
                ? nvmtl_emit_slm_state_compute(_nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc)
                : nvmtl_emit_slm_state(
                      _nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc, slm.bytesPerWarp);
        if (!slmOk) {
            return NO;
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
            : nvmtl_emit_cb_prologue(
                  _nvDevice.hwInfo, &prologue, invalSked, invalData, invalConst, needIcache, needTic, needTsc);
    const size_t dw = nvmtl_push_dwords(&prologue);
    if (!proOk || prologue.overflowed || !dw) {
        return NO;
    }

    state.initialized = true;
    state.resetGen = devResetGen;
    state.shaderGen = devShaderGen;
    state.ticGen = devTicGen;
    state.tscGen = devTscGen;
    outEntry->gpu_va = slice.gpuVa;
    outEntry->dword_count = static_cast<uint32_t>(dw);
    outEntry->flags = needSysmemRead ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
    return YES;
}

- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count {
    std::lock_guard<std::mutex> lock(_queueLock);
    for (NSUInteger i = 0u; i < count; ++i) {
        id<MTLCommandBuffer> cb = commandBuffers[i];
        if (cb && [cb isKindOfClass:[NVMTLCommandBuffer class]]) {
            NVMTLCommandBuffer *nvCb = static_cast<NVMTLCommandBuffer *>(cb);
            if (![nvCb prepareForHardwareSubmissionLockedOnQueue:self]) {
                // A failed later segment also discards any earlier prologue in this command buffer.
                _graphicsChannel.initialized = false;
                _computeChannel.initialized = false;
                [nvCb markPushBufferError];
            }
        }
    }
    if (count > 0u) {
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

static constexpr uint32_t kNVMTLTrackedResCacheSize = 64u;

@implementation NVMTLCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLCommandQueue *_nvQueue;
    BOOL _retainedRefs;
    BOOL _segmentActive;
    BOOL _hasEncodedWork;
    BOOL _usedNonCopyEngine;
    BOOL _usedGraphicsEngine;
    BOOL _needSysmemRead;
    BOOL _needSysmemWrite;
    BOOL _pbOverflowError;
    BOOL _computePipelineError;
    NVMTLEncoderKind _lastEncoderKind;
    std::mutex _releaseLock;
    BOOL _resourcesReleased;
    std::atomic<bool> _countedInFlight;
    NSMutableArray *_retainedObjects;
    NSMutableArray<NVMTLResidencySet *> *_cbResidencySets;
    BOOL _trackedResidencySets;
    NSMutableArray<NVMTLBuffer *> *_transientSlabs;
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
    uint64_t _blitByteVolume;
    void *_segmentResourceList;
    uint8_t *_packetBase;
    NVMTLTrackedResSlot _trackedResCache[kNVMTLTrackedResCacheSize];
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLCommandQueue *)nvQueue {
    return _nvQueue;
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
- (void)markComputePipelineError {
    _computePipelineError = YES;
}
- (void)markPushBufferError {
    _pbOverflowError = YES;
}
- (void)keepSampler:(id<MTLSamplerState>)sampler {
    if (sampler && _retainedObjects.lastObject != sampler)
        [_retainedObjects addObject:sampler];
}
- (void)deferFreeTscSlot:(uint32_t)slot {
    if (slot != 0u) {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (!_resourcesReleased) {
            _deferredFreeTscSlots.push_back(slot);
        }
    }
}
- (void)markUsedNonCopyEngine {
    _usedNonCopyEngine = YES;
}
- (void)markUsedGraphicsEngine {
    _usedGraphicsEngine = YES;
    _usedNonCopyEngine = YES;
}
- (NVMTLComputeHazardState *)computeHazardState {
    return &_computeHazardState;
}
- (void)resetComputeHazardState {
    _computeHazardState.resetAll();
}
- (void)addBlitBytes:(uint64_t)bytes {
    if (UINT64_MAX - _blitByteVolume < bytes) {
        _blitByteVolume = UINT64_MAX;
    } else {
        _blitByteVolume += bytes;
    }
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    if (!_cbResidencySets) {
        _cbResidencySets = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(residencySet)];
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
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_cbResidencySets addObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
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
    _countedInFlight.store(false, std::memory_order_relaxed);
    _usedNonCopyEngine = NO;
    _usedGraphicsEngine = NO;
    _trackedResidencySets = NO;
    _needSysmemRead = NO;
    _needSysmemWrite = NO;
    _pbOverflowError = NO;
    _computePipelineError = NO;
    _blitByteVolume = 0u;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));

    return self;
}

- (void)releaseTransientAndRetainedResources {
    NSMutableArray<NVMTLBuffer *> *slabs = nil;
    std::vector<NVMTLPendingPacket> packets;
    std::vector<uint32_t> tics;
    std::vector<uint32_t> tscs;
    NSMutableArray *retained = nil;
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
        tics.swap(_deferredFreeTicSlots);
        tscs.swap(_deferredFreeTscSlots);
        retained = _retainedObjects;
        _retainedObjects = nil;
        resSets = _cbResidencySets;
        _cbResidencySets = nil;
        _pendingGpfifo.clear();
        packets.swap(_packets);
        _curSlabCpu = nullptr;
        _curSlabGpu = 0u;
        _curSlabCap = 0u;
        _curSlabCursor = 0u;
        memset(_trackedResCache, 0, sizeof(_trackedResCache));
    }
    // Drain collections explicitly outside _releaseLock so tracked GPU resources are freed immediately
    // even if a container is retained by an outer autoreleasepool.
    [retained removeAllObjects];
    retained = nil;
    [resSets removeAllObjects];
    resSets = nil;
    if (dev) {
        if (slabs.count > 0u) {
            [dev recycleTransientSlabs:slabs];
        }
        for (uint32_t slot : tics) {
            [dev freeTicSlot:slot];
        }
        for (uint32_t slot : tscs) {
            [dev freeTscSlot:slot];
        }
        if (_countedInFlight.exchange(false, std::memory_order_acq_rel)) {
            [dev commandBufferDidComplete];
        }
    }
    [slabs removeAllObjects];
    slabs = nil;
}

- (void)didCompleteWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error {
    // Release retained resources and recycle transient slabs upon GPU completion so completed
    // command buffers parked in an undrained autoreleasepool do not pin VRAM or host RAM.
    [self releaseTransientAndRetainedResources];
    NSError *effError = error;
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
            [_nvDevice commandBufferDidCommit];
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
            [self addResourceToActiveSegment:slab access:kNVMTLResAccessRead];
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
            [self addResourceToActiveSegment:slab access:kNVMTLResAccessRead];
        }
    }
}

- (void)deferFreeTicSlot:(uint32_t)slot {
    if (slot != 0u) {
        _deferredFreeTicSlots.push_back(slot);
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

- (void)addResourceToActiveSegment:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    NVIOAccelResListAddFn addFn = abi->resourceListAddResourceNoThreshold ? abi->resourceListAddResourceNoThreshold
                                                                          : abi->resourceListAddResource;
    if (!addFn) {
        _pbOverflowError = YES;
        return;
    }
    NVIOAccelResourceInfo resInfo {};
    if (!extractResourceInfo(resource, &resInfo)) {
        _pbOverflowError = YES;
        return;
    }
    void *resList = _segmentResourceList;
    if (!resList && [self respondsToSelector:@selector(ioAccelResourceList)]) {
        resList = [self ioAccelResourceList];
        _segmentResourceList = resList;
    }
    if (!resList) {
        _pbOverflowError = YES;
        return;
    }
    // IOAccelResourceFlags: bit 0 = WRITE (0x1), bit 1 = READ (0x2).
    uint32_t usage = access ? (access & 0x3u) : kNVMTLResAccessRead;
    (void)addFn(resList, &resInfo, usage);
}

- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access {
    if (!heap) {
        return;
    }
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:heap];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    if ([heap isKindOfClass:[NVMTLHeap class]]) {
        NVMTLHeap *nvHeap = static_cast<NVMTLHeap *>(heap);
        if (nvHeap.backingResource) {
            [self addResourceToActiveSegment:nvHeap.backingResource access:access];
            if (!nvHeap.isVramBacked) {
                if ((access & kNVMTLResAccessRead)) {
                    _needSysmemRead = YES;
                }
                if (access & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    }
}

- (void)trackResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    const uint8_t reqAcc = static_cast<uint8_t>(access ? (access & 0x3u) : kNVMTLResAccessRead);
    const void *rawPtr = (__bridge const void *)resource;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(rawPtr);
    const uint32_t slot = static_cast<uint32_t>(((bits >> 4) ^ (bits >> 11)) & (kNVMTLTrackedResCacheSize - 1u));
    const bool sameSlotPtr = (_segmentActive && _trackedResCache[slot].ptr == rawPtr);
    if (sameSlotPtr && (_trackedResCache[slot].access & reqAcc) == reqAcc) {
        return;
    }
    const uint8_t mergedAcc = sameSlotPtr ? static_cast<uint8_t>(_trackedResCache[slot].access | reqAcc) : reqAcc;

    if (_retainedRefs && _retainedObjects && !sameSlotPtr) {
        [_retainedObjects addObject:resource];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];

    static Class sClsBuf = [NVMTLBuffer class];
    static Class sClsTex = [NVMTLTexture class];
    static Class sClsHeap = [NVMTLHeap class];
    static Class sClsIcb = [NVMTLIndirectCommandBuffer class];
    static Class sClsVft = [NVMTLVisibleFunctionTable class];
    static Class sClsCsb = [NVMTLCounterSampleBuffer class];

    if ([resource isKindOfClass:sClsBuf]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(resource);
        if (buf.parentHeap) {
            [self trackHeap:static_cast<id<MTLHeap>>(buf.parentHeap) access:reqAcc];
        } else {
            [self addResourceToActiveSegment:buf access:reqAcc];
            if (!buf.isVramBacked) {
                if ((reqAcc & kNVMTLResAccessRead)) {
                    _needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    } else if ([resource isKindOfClass:sClsTex]) {
        NVMTLTexture *tex = static_cast<NVMTLTexture *>(resource);
        NVMTLTexture *root = tex.rootTexture;
        if (root.backingBuffer && !root.usesLinearShadow) {
            [self trackResource:root.backingBuffer access:reqAcc];
        } else if (root.parentHeap) {
            [self trackHeap:static_cast<id<MTLHeap>>(root.parentHeap) access:reqAcc];
        } else {
            [self addResourceToActiveSegment:root access:reqAcc];
            if (!root.isVramBacked) {
                if ((reqAcc & kNVMTLResAccessRead)) {
                    _needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _needSysmemWrite = YES;
            }
        }
    } else if ([resource isKindOfClass:sClsHeap]) {
        [self trackHeap:static_cast<id<MTLHeap>>(resource) access:reqAcc];
    } else if ([resource isKindOfClass:sClsIcb]) {
        NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(resource);
        if (icb.backingBuffer) {
            [self trackResource:icb.backingBuffer access:reqAcc];
        }
    } else if ([resource isKindOfClass:sClsVft]) {
        NVMTLVisibleFunctionTable *vft = static_cast<NVMTLVisibleFunctionTable *>(resource);
        if (vft.backingBuffer) {
            [self trackResource:vft.backingBuffer access:reqAcc];
        }
    } else if ([resource isKindOfClass:sClsCsb]) {
        NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(resource);
        if (csb.backingBuffer) {
            [self trackResource:csb.backingBuffer access:reqAcc];
        }
    } else {
        [self addResourceToActiveSegment:resource access:reqAcc];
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

- (void)trackRawResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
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
    [self addResourceToActiveSegment:resource access:access];
}

- (void)trackResource:(nullable id)resource {
    [self trackResource:resource access:kNVMTLResAccessReadWrite];
}

- (void)ensureSegmentBegunWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (_segmentActive || !storage) {
        return;
    }
    void *start = nullptr;
    void *cur = nullptr;
    void *end = nullptr;
    if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        [self getCurrentKernelCommandBufferStart:&start current:&cur end:&end];
    } else if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferPointer:end:)]) {
        [self getCurrentKernelCommandBufferPointer:&cur end:&end];
    } else {
        _pbOverflowError = YES;
        return;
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
        _segmentResourceList =
            [self respondsToSelector:@selector(ioAccelResourceList)] ? [self ioAccelResourceList] : nullptr;
        for (NVMTLBuffer *slab in _transientSlabs) {
            [self addResourceToActiveSegment:slab access:kNVMTLResAccessRead];
        }
    }
}

- (void)finishActiveSegmentWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!_segmentActive || !storage) {
        return;
    }
    if ([self respondsToSelector:@selector(endCurrentSegment)]) {
        [self endCurrentSegment];
    } else {
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        if (abi->endSegment) {
            abi->endSegment(storage);
        }
    }
    void *segStart = nullptr;
    void *segCur = nullptr;
    void *segEnd = nullptr;
    if ([self respondsToSelector:@selector(getSegmentListPointerStart:current:end:)] &&
        [self respondsToSelector:@selector(growSegmentList)]) {
        [self getSegmentListPointerStart:&segStart current:&segCur end:&segEnd];
        if (segCur &&
            segEnd &&
            static_cast<size_t>(static_cast<uint8_t *>(segEnd) - static_cast<uint8_t *>(segCur)) <= 0x3ffu) {
            [self growSegmentList];
        }
    } else {
        const NVMTLDynamicABI *abi = nvmtl_get_abi();
        if (abi->getSegmentListPointers && abi->growSegmentList) {
            abi->getSegmentListPointers(storage, &segStart, &segCur, &segEnd);
            if (segCur &&
                segEnd &&
                static_cast<size_t>(static_cast<uint8_t *>(segEnd) - static_cast<uint8_t *>(segCur)) <= 0x3ffu) {
                abi->growSegmentList(storage);
            }
        }
    }
    _segmentResourceList = nullptr;
    _segmentActive = NO;
    memset(_trackedResCache, 0, sizeof(_trackedResCache));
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

- (void)getPacketStart:(uint8_t **)start current:(uint8_t **)cur {
    if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        void *first = nullptr;
        void *current = nullptr;
        void *end = nullptr;
        [self getCurrentKernelCommandBufferStart:&first current:&current end:&end];
        *start = static_cast<uint8_t *>(first);
        *cur = static_cast<uint8_t *>(current);
    } else if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferPointer:end:)]) {
        void *current = nullptr;
        void *end = nullptr;
        [self getCurrentKernelCommandBufferPointer:&current end:&end];
        *start = _packetBase;
        *cur = static_cast<uint8_t *>(current);
    } else {
        *start = nullptr;
        *cur = nullptr;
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
    const BOOL hasStartApi = [self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)];
    const BOOL hasPtrApi = [self respondsToSelector:@selector(getCurrentKernelCommandBufferPointer:end:)];
    size_t usedBefore = 0u;
    if (!hasStartApi) {
        if (!hasPtrApi) {
            _pbOverflowError = YES;
            return;
        }
        void *preCur = nullptr;
        void *preEnd = nullptr;
        [self getCurrentKernelCommandBufferPointer:&preCur end:&preEnd];
        if (!preCur) {
            _pbOverflowError = YES;
            return;
        }
        auto *preCurBytes = static_cast<uint8_t *>(preCur);
        if (!_packetBase) {
            _packetBase = preCurBytes;
        } else if (preCurBytes < _packetBase) {
            _pbOverflowError = YES;
            return;
        }
        usedBefore = static_cast<size_t>(preCurBytes - _packetBase);
    }
    uint8_t *dst = nullptr;
    if ([self respondsToSelector:@selector(_reserveKernelCommandBufferSpace:)]) {
        dst = static_cast<uint8_t *>([self _reserveKernelCommandBufferSpace:size]);
    } else if (hasPtrApi && [self respondsToSelector:@selector(setCurrentKernelCommandBufferPointer:)]) {
        void *curPtr = nullptr;
        void *endPtr = nullptr;
        [self getCurrentKernelCommandBufferPointer:&curPtr end:&endPtr];
        const auto fits = [&] {
            return curPtr &&
                   endPtr >= curPtr &&
                   static_cast<size_t>(static_cast<uint8_t *>(endPtr) - static_cast<uint8_t *>(curPtr)) >= size;
        };
        if (!fits()) {
            const NSUInteger growBytes = static_cast<NSUInteger>(size < 1024u ? 1024u : size);
            if ([self respondsToSelector:@selector(growKernelCommandBuffer:)]) {
                [self growKernelCommandBuffer:growBytes];
            } else if (auto grow = nvmtl_get_abi()->growKernelCommandBuffer) {
                grow(storage, static_cast<uint32_t>(growBytes));
            }
            [self getCurrentKernelCommandBufferPointer:&curPtr end:&endPtr];
        }
        if (fits()) {
            dst = static_cast<uint8_t *>(curPtr);
            [self setCurrentKernelCommandBufferPointer:dst + size];
        }
    }
    if (!dst) {
        _pbOverflowError = YES;
        return;
    }
    if (!hasStartApi) {
        if (reinterpret_cast<uintptr_t>(dst) < usedBefore) {
            _pbOverflowError = YES;
            return;
        }
        // Rebase after a potential grow reallocation because the prefix before dst moved verbatim.
        _packetBase = dst - usedBefore;
    }
    memcpy(dst, bytes, size);
    uint8_t *start = nullptr;
    uint8_t *cur = nullptr;
    [self getPacketStart:&start current:&cur];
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
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:rawResource];
    }
    const uint32_t access = (op == NVMTL_SYNC_OP_SYS_TO_VID) ? kNVMTLResAccessWrite : kNVMTLResAccessRead;
    [self addResourceToActiveSegment:rawResource access:access];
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

- (void)flushPendingGpfifoToStorage {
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

    if (!_trackedResidencySets) {
        _trackedResidencySets = YES;
        if ([_nvQueue hasResidencySets]) {
            NSArray<NVMTLResidencySet *> *qSets = [_nvQueue residencySetsSnapshot];
            for (NVMTLResidencySet *rs in qSets) {
                for (id alloc in [rs committedAllocationsSnapshot]) {
                    [self trackResource:alloc access:kNVMTLResAccessReadWrite];
                }
            }
        }
        if (_cbResidencySets) {
            for (NVMTLResidencySet *rs in _cbResidencySets) {
                for (id alloc in [rs committedAllocationsSnapshot]) {
                    [self trackResource:alloc access:kNVMTLResAccessReadWrite];
                }
            }
        }
    }

    // An event can split one command buffer into segments with different scratch requirements.
    NVMTLSlmAllocation slm {};
    NVMTLGpuSlabAlloc prologue {};
    if (_usedNonCopyEngine && !_nvQueue.isAsyncCopyQueue) {
        NVMTLBuffer *descriptors = _nvDevice.descriptorBuffer;
        if (!descriptors) {
            _pbOverflowError = YES;
            return;
        }
        [self addResourceToActiveSegment:descriptors access:kNVMTLResAccessRead];
        if (!descriptors.isBar1Vram) {
            _needSysmemRead = YES;
        }
        if (_reqSlmBytesPerLane || _reqCrsBytesPerWarp || _usedGraphicsEngine) {
            slm = [_nvQueue ensureSlmForBytesPerLane:_reqSlmBytesPerLane crsBytesPerWarp:_reqCrsBytesPerWarp];
            if (!slm.buffer) {
                _pbOverflowError = YES;
                return;
            }
            [self addResourceToActiveSegment:slm.buffer access:kNVMTLResAccessWrite];
        }
        prologue = [self allocTransientBytes:8192u align:256u];
        if (!prologue.valid || _pbOverflowError) {
            _pbOverflowError = YES;
            return;
        }
    }
    const bool reservePrologueSlot = prologue.valid;
    std::vector<NVMTLGpfifoWireEntry> batch;
    batch.reserve(_pendingGpfifo.size() + (reservePrologueSlot ? 1u : 0u));
    if (reservePrologueSlot) {
        NVMTLGpfifoWireEntry placeholder {};
        batch.push_back(placeholder);
    }
    batch.insert(batch.end(), _pendingGpfifo.begin(), _pendingGpfifo.end());
    _pendingGpfifo.clear();

    const size_t pktCap = 16u + batch.size() * sizeof(NVMTLGpfifoWireEntry);
    std::vector<uint8_t> packet(pktCap);
    const size_t pktSize =
        nvmtl_encode_gpfifo_kernel_cmd(packet.data(), packet.size(), batch.data(), static_cast<uint32_t>(batch.size()));
    [self stagePacket:packet.data() size:pktSize storage:storage];
    if (!_pbOverflowError && reservePrologueSlot) {
        _packets.back().slm = slm;
        _packets.back().prologue = prologue;
    }
}

- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue {
    if (_pbOverflowError || _computePipelineError || !queue) {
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
    [self getPacketStart:&start current:&cur];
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
            if (![queue emitQueuePrologueLockedIntoSlice:packet.prologue
                                                 scratch:packet.slm
                                      usedGraphicsEngine:_usedGraphicsEngine
                                          needSysmemRead:_needSysmemRead
                                                outEntry:&entry]) {
                return NO;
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
    static constexpr uint64_t kInlineSmallBlitMaxBytes = 1ULL << 20;
    const BOOL inlineSmallBlit = !queue.isAsyncCopyQueue &&
                                 !_usedNonCopyEngine &&
                                 _hasEncodedWork &&
                                 [queue activeChannelReadyForInlineBlitLocked] &&
                                 _blitByteVolume < kInlineSmallBlitMaxBytes;
    if (queue.isAsyncCopyQueue || (!_usedNonCopyEngine && _hasEncodedWork && !inlineSmallBlit)) {
        submitFlags |= NVMTL_SUBMIT_FLAG_ASYNC_COPY;
    } else if ((_usedNonCopyEngine || inlineSmallBlit) && !queue.hasUsedGraphicsEngine) {
        submitFlags |= NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
    }

    // Drain x86-64 Write-Combining fill buffers before exposing pushbuf/QMD/CB0 addresses to the GPU.
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#endif
    std::atomic_thread_fence(std::memory_order_release);

    publishPackets(start, _packets, submitFlags);
    return YES;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    if (_hasEncodedWork) {
        NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
        if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        }
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _usedNonCopyEngine = YES;
    _usedGraphicsEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Render;
    NVMTLRenderCommandEncoder *enc = [[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   descriptor:renderPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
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
            (dispatchType == MTLDispatchTypeConcurrent || _computeHazardState.anyUnknownWrite)) {
            NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
            const bool invTex = _computeHazardState.wroteAnyTex || _computeHazardState.anyUnknownWrite;
            const bool invConst =
                _computeHazardState.dirtyConstUnknown || !_computeHazardState.dirtyConstBufRanges.empty();
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, invTex, invConst);
            _computeHazardState.resetAfterBarrier(invConst);
        }
        return;
    }
    NVMTLPushBuf *pb = [self ensurePushSpaceDwords:24u];
    if (_lastEncoderKind == NVMTLEncoderKind::Blit) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, true, true, true);
    } else {
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    _computeHazardState.resetAll();
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    [self prepareTransitionToComputeWithDispatchType:dispatchType];
    _hasEncodedWork = YES;
    _usedNonCopyEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Compute;
    NVMTLComputeCommandEncoder *enc = [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   dispatchType:dispatchType];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLComputeCommandEncoder>>(enc);
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor {
    const MTLDispatchType dt = computePassDescriptor ? computePassDescriptor.dispatchType : MTLDispatchTypeSerial;
    [self prepareTransitionToComputeWithDispatchType:dt];
    _hasEncodedWork = YES;
    _usedNonCopyEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Compute;
    NVMTLComputeCommandEncoder *enc = [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                                                     descriptor:computePassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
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
            nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
        }
    }
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _lastEncoderKind = NVMTLEncoderKind::Blit;
    NVMTLBlitCommandEncoder *enc = [[NVMTLBlitCommandEncoder alloc] initWithCommandBuffer:self
                                                                               descriptor:blitPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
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
        }
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    _computeHazardState.resetAll();
    _hasEncodedWork = YES;
    _usedNonCopyEngine = YES;
    _usedGraphicsEngine = YES;
    _lastEncoderKind = NVMTLEncoderKind::Render;
    NVMTLParallelRenderCommandEncoder *enc =
        [[NVMTLParallelRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                    renderPassDescriptor:renderPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLParallelRenderCommandEncoder>>(enc);
}

- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder {
    return nil;
}

- (void)commitEncoder {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if ([MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]) {
        [super commitEncoder];
    }
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    // Flush and close any open vendor segment before MTLIOAccelCommandBuffer emits its own event segment.
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super encodeSignalEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    [super encodeWaitForEvent:event value:value];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    if ([MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]) {
        [super encodeWaitForEvent:event value:value timeout:timeout];
    } else {
        [super encodeWaitForEvent:event value:value];
    }
}

- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _computeHazardState.resetAll();
    if ([MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]) {
        [super encodeConditionalAbortEvent:event];
    }
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    [self flushPendingGpfifoToStorage];
    if (drawable && _retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:drawable];
    }
    [super presentDrawable:drawable];
}

- (void)commitAndReset {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if ([MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]) {
        [super commitAndReset];
    } else {
        [super commit];
    }
}

- (void)commit {
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    if (_nvDevice && !_countedInFlight.exchange(true, std::memory_order_acq_rel)) {
        [_nvDevice commandBufferDidCommit];
    }
    [super commit];
}

@end
