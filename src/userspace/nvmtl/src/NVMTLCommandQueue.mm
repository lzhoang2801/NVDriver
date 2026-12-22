//
// NVMTLCommandQueue.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLRenderPass.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>

static constexpr size_t kScratchAlignment = 2u * 1024u * 1024u;
static constexpr size_t kEncoderTransitionDwords = 24u;
static constexpr size_t kPrologueBytes = 8u * 1024u;
static constexpr size_t kCmdBufPushBytes = 64u * 1024u;
static constexpr size_t kCmdBufPushBytesMid = 128u * 1024u;
static constexpr size_t kCmdBufPushBytesLarge = 256u * 1024u;
// Use the same power-of-two chunk bound for inline and indirect pushes in the 21-bit GP_ENTRY1 length field.
static constexpr uint32_t kMaxGpfifoChunkDwords = 1u << 20;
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
    uint64_t confirmedSequence;
    uint64_t resetGen;
    uint64_t shaderGen;
    uint64_t ticGen;
    uint64_t tscGen;
};

struct NVMTLSubmissionState {
    uint64_t sequence;
    bool usedGraphics;
    NVMTLChannelState graphics;
    NVMTLChannelState compute;
};

@interface NVMTLCommandBuffer ()
@property(nonatomic, strong) NVMTLCommandBuffer *nextRejected;
- (void)rejectSubmission;
- (BOOL)patchFenceOperations __attribute__((objc_direct));
- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue
                                        candidate:(NVMTLSubmissionState &)candidate;
@end

struct NVMTLPacketPrefix {
    NVMTLKernelCmdHeader header;
    uint32_t operand;
    uint32_t flags;
};

struct NVMTLPteRequirement {
    uint32_t resourceId;
    uint32_t kind;
};
static_assert(sizeof(NVMTLPacketPrefix) == 16 && sizeof(NVMTLPteRequirement) == 8);

struct NVMTLSyncPacket {
    NVMTLPacketPrefix prefix;
    uint32_t flags, slice, level, reserved;
    uint64_t offset, length;
};

struct NVMTLTimestampCommand {
    NVMTLKernelCmdHeader header;
    uint64_t time;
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
        if (packet.offset < end ||
            packet.offset > bytes ||
            packet.size > bytes - packet.offset ||
            packet.size < sizeof(NVMTLPacketPrefix)) {
            return false;
        }
        NVMTLPacketPrefix prefix {};
        memcpy(&prefix, start + packet.offset, sizeof(prefix));
        if (prefix.header.type != packet.type || prefix.header.size != packet.size || !packet.operand) {
            return false;
        }
        if (packet.type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT) {
            if (prefix.operand != UINT32_MAX ||
                prefix.flags ||
                packet.size != sizeof(prefix) + packet.operand * sizeof(NVMTLGpfifoWireEntry))
                return false;
            for (size_t index = 0; index < packet.operand; ++index) {
                NVMTLGpfifoWireEntry entry {};
                memcpy(&entry, start + packet.offset + sizeof(prefix) + index * sizeof(entry), sizeof(entry));
                if (!index && packet.prologue.valid) {
                    if (entry.gpu_va || entry.dword_count || entry.flags || packet.operand == 1)
                        return false;
                } else if (!entry.gpu_va ||
                           !entry.dword_count ||
                           (entry.flags & ~(NVMTL_GPFIFO_FLAG_SYNC | kNVGpfifoOptionalZcull))) {
                    return false;
                }
            }
        } else if (packet.type == NVMTL_KERNEL_CMD_REQUIRE_PTE_KINDS) {
            if (prefix.operand ||
                prefix.flags != NVMTL_PTE_REQUIREMENTS_VERSION ||
                packet.size != sizeof(prefix) + packet.operand * sizeof(NVMTLPteRequirement))
                return false;
        } else if (packet.type != NVMTL_KERNEL_CMD_SYNC_RESOURCE ||
                   packet.size != sizeof(NVMTLSyncPacket) ||
                   prefix.operand != 0u) {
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
            memcpy(dst + offsetof(NVMTLPacketPrefix, flags), &flags, sizeof(flags));
        }
        memcpy(dst + offsetof(NVMTLPacketPrefix, operand), &packet.operand, sizeof(packet.operand));
    }
}

static bool supportsRejectionCallbacks() {
    static const bool available = [] {
        Method schedule = class_getInstanceMethod([MTLIOAccelCommandBuffer class],
                                                  @selector(didScheduleWithStartTime:endTime:error:));
        Method complete = class_getInstanceMethod([MTLIOAccelCommandQueue class],
                                                  @selector(commandBufferDidComplete:startTime:completionTime:error:));
        return schedule &&
               complete &&
               !strcmp(method_getTypeEncoding(schedule), "v40@0:8Q16Q24@32") &&
               !strcmp(method_getTypeEncoding(complete), "v48@0:8@16Q24Q32@40");
    }();
    return available;
}

@implementation NVMTLCommandQueue {
    NVMTLDevice *_nvDevice;
    BOOL _isAsyncCopyQueue;
    NVMTLSubmissionState _channelState;
    uint64_t _submissionSequence;
    uint64_t _invalidatedSequence;
    dispatch_queue_t _rejectionQueue;
    std::mutex _submitLock;
    std::mutex _queueLock;
    std::mutex _slmLock;
    std::mutex _residencyLock;
    NSMutableSet<NVMTLResidencySet *> *_residencySets;
    std::atomic<uint32_t> _residencySetCount;
    NVMTLSlmAllocation _activeSlm;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (BOOL)isAsyncCopyQueue {
    return _isAsyncCopyQueue;
}
- (void)initQueueCommonStateWithDevice:(NVMTLDevice *)device asyncCopy:(BOOL)asyncCopy {
    _nvDevice = device;
    _isAsyncCopyQueue = asyncCopy;
    _rejectionQueue = dispatch_queue_create("com.lzhoang2801.NVMTLDriver.rejected", DISPATCH_QUEUE_SERIAL);
    _residencySets = [[NSMutableSet alloc] init];
    _residencySetCount.store(0u, std::memory_order_relaxed);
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
    if (!device || !supportsRejectionCallbacks()) {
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
    if (!device || !supportsRejectionCallbacks()) {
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
    if (!nvmtl_compute_slm_layout(_nvDevice.hwInfo, slmBytesPerLane, crsBytesPerWarp, &perWarp, &perTpc, &total) ||
        !total ||
        perWarp > UINT32_MAX ||
        total > SIZE_MAX - (kScratchAlignment - 1u)) {
        return {};
    }

    std::unique_lock<std::mutex> lock(_slmLock);
    if (total > _activeSlm.sizeBytes) {
        lock.unlock();
        const size_t bytes = alignUpQueue(total, kScratchAlignment);
        NVMTLBuffer *buffer = [[NVMTLBuffer alloc] initWithDevice:_nvDevice
                                                           length:bytes
                                                          options:MTLResourceStorageModePrivate
                                                            bytes:nullptr
                                                           noCopy:NO
                                                      deallocator:nil];
        const uint64_t gpuVa = buffer.gpuAddress;
        lock.lock();
        if (total > _activeSlm.sizeBytes) {
            if (!gpuVa || buffer.length < bytes) {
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

- (BOOL)emitQueuePrologueIntoSlice:(NVMTLGpuSlabAlloc)slice
                         candidate:(NVMTLSubmissionState &)candidate
                           scratch:(const NVMTLSlmAllocation &)slm
                usedGraphicsEngine:(BOOL)usedGraphicsEngine
                    needSysmemRead:(BOOL)needSysmemRead
                          outEntry:(NVMTLGpfifoWireEntry *)outEntry {
    if (!outEntry || !slice.valid || !slice.cpuPtr || slice.gpuVa == 0u) {
        return NO;
    }

    NVMTLPushBuf prologue {};
    nvmtl_push_init(&prologue, static_cast<uint32_t *>(slice.cpuPtr), slice.size / sizeof(uint32_t), slice.gpuVa);

    candidate.usedGraphics |= usedGraphicsEngine;
    const bool isComputeOnly = !candidate.usedGraphics;
    auto &state = isComputeOnly ? candidate.compute : candidate.graphics;
    const uint64_t devResetGen = _nvDevice.liveChannelResetGeneration;
    const uint64_t devShaderGen = _nvDevice.shaderSlabGeneration;
    const uint64_t devTicGen = _nvDevice.ticPoolGeneration;
    const uint64_t devTscGen = _nvDevice.tscPoolGeneration;
    const bool needInit = !state.initialized || state.resetGen != devResetGen;
    const bool needIcache = needInit || state.shaderGen != devShaderGen;
    const bool needTic = needInit || state.ticGen != devTicGen;
    const bool needTsc = needInit || state.tscGen != devTscGen;
    if (needInit && ![_nvDevice emitChannelInit:&prologue computeOnly:isComputeOnly])
        return NO;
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

- (void)completeSubmission:(const NVMTLSubmissionState &)candidate success:(BOOL)success {
    std::lock_guard<std::mutex> lock(_queueLock);
    if (candidate.sequence <= _invalidatedSequence)
        return;
    if (!success) {
        // A late error invalidates both engines through its submission, preserving newer confirmations.
        _invalidatedSequence = candidate.sequence;
        for (auto *channel : {&_channelState.graphics, &_channelState.compute}) {
            if (channel->confirmedSequence <= _invalidatedSequence)
                *channel = NVMTLChannelState {};
        }
        _channelState.usedGraphics = _channelState.graphics.initialized;
        return;
    }

    const auto &channel = candidate.usedGraphics ? candidate.graphics : candidate.compute;
    auto &confirmed = candidate.usedGraphics ? _channelState.graphics : _channelState.compute;
    if (!channel.initialized ||
        candidate.sequence <= confirmed.confirmedSequence ||
        channel.resetGen != _nvDevice.liveChannelResetGeneration)
        return;
    confirmed = channel;
    confirmed.confirmedSequence = candidate.sequence;
    _channelState.usedGraphics |= candidate.usedGraphics;
}

- (void)forwardPreparedCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)buffers count:(NSUInteger)count {
    BOOL patched = NO;
    for (NSUInteger i = 0; i < count; ++i) {
        if ([buffers[i] isKindOfClass:[NVMTLCommandBuffer class]])
            patched |= [static_cast<NVMTLCommandBuffer *>(buffers[i]) patchFenceOperations];
    }
    if (patched) {
        __builtin_ia32_sfence();
        std::atomic_thread_fence(std::memory_order_release);
    }
    [super submitCommandBuffers:buffers count:count];
}

- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count {
    NVMTLCommandBuffer *rejected = nil;
    NVMTLCommandBuffer *tail = nil;
    {
        // Keep submission order without holding the channel lock across native callbacks.
        std::lock_guard<std::mutex> submit(_submitLock);
        NSUInteger first = 0;
        for (NSUInteger i = 0; i < count; ++i) {
            id<MTLCommandBuffer> cb = commandBuffers[i];
            if (![cb isKindOfClass:[NVMTLCommandBuffer class]])
                continue;
            auto *buffer = static_cast<NVMTLCommandBuffer *>(cb);
            {
                std::lock_guard<std::mutex> lock(_queueLock);
                auto candidate = _channelState;
                candidate.sequence = ++_submissionSequence;
                if ([buffer prepareForHardwareSubmissionLockedOnQueue:self candidate:candidate])
                    continue;
            }
            [buffer rejectSubmission];
            if (i > first)
                [self forwardPreparedCommandBuffers:commandBuffers + first count:i - first];
            first = i + 1;
            if (tail)
                tail.nextRejected = buffer;
            else
                rejected = buffer;
            tail = buffer;
        }
        if (count > first)
            [self forwardPreparedCommandBuffers:commandBuffers + first count:count - first];
    }

    while (rejected) {
        NVMTLCommandBuffer *buffer = rejected;
        rejected = buffer.nextRejected;
        buffer.nextRejected = nil;
        // The submit thread may itself be waiting for the scheduled presentation handler.
        dispatch_async(_rejectionQueue, ^{
            @autoreleasepool {
                NSError *error =
                    [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                        code:MTLCommandBufferErrorInternal
                                    userInfo:@ {NSLocalizedDescriptionKey : @"GPU command preparation failed"}];
                [buffer didScheduleWithStartTime:0 endTime:0 error:error];
                [self commandBufferDidComplete:buffer startTime:0 completionTime:0 error:error];
            }
        });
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

enum class NVMTLGenerationPhase : uint8_t { Recording, Preparing, Prepared, Submitted, Rejected, Retired, Failed };

static bool canEncode(NVMTLGenerationPhase phase) {
    return phase == NVMTLGenerationPhase::Recording || phase == NVMTLGenerationPhase::Preparing;
}

struct NVMTLZcullState {
    NVMTLTexture *root;
    NVMTLBuffer *metadata;
    NVMTLZcullLayout layout;
    const NVMTLTextureLayout *depthLayout;
    uint64_t depthAddress;
    uint64_t metadataAddress;
    uint64_t resetGeneration;
    bool reverse;
    bool active;
    bool stored;

    bool backingMatches() const {
        return root &&
               root.hwLayout == depthLayout &&
               root.textureGpuVa == depthAddress &&
               (!metadata || (metadata.gpuAddress == metadataAddress && metadata.length >= layout.size));
    }
};

struct NVMTLSegmentState {
    NVMTLSegmentProvider provider;
    NVMTLZcullState zcull;
    void *resourceList;
    size_t firstPacket;
    uint32_t slmBytesPerLane;
    uint32_t crsBytesPerWarp;
    NVMTLTrackedResSlot cache[kNVMTLTrackedResCacheSize];
    std::vector<NVMTLPteRequirement> pteRequirements;
    std::vector<NVAirIcbRenderPrepParams *> templateDemand;

    bool active() const { return provider != NVMTLSegmentProvider::None; }
};

struct NVMTLSealedSegment {
    size_t firstPacket;
    size_t endPacket;
    uint32_t slmBytesPerLane;
    uint32_t crsBytesPerWarp;
    NVMTLSlmAllocation scratch;
    NVMTLRenderTemplateSnapshot frontier;
    NVMTLGpuSlabAlloc admitted;
    std::vector<NVAirIcbRenderPrepParams *> templateDemand;

    void mergeRequirements(const NVMTLRenderTemplateSnapshot &snapshot) {
        for (const auto &record : snapshot.records) {
            slmBytesPerLane = std::max(slmBytesPerLane, record.slmBytesPerLane);
            crsBytesPerWarp = std::max(crsBytesPerWarp, record.crsBytesPerWarp);
        }
    }
};

static bool coversBacking(NSArray<NVMTLBuffer *> *registered, NSArray<NVMTLBuffer *> *required) {
    for (NVMTLBuffer *buffer in required) {
        if (!registered || [registered indexOfObjectIdenticalTo:buffer] == NSNotFound)
            return false;
    }
    return true;
}

struct NVMTLKernelCursor {
    uintptr_t start, current, end;
    bool hasStart;
};

static bool readCursor(MTLIOAccelCommandBuffer *cb, NVMTLKernelCursor &cursor) {
    void *start = nullptr, *current = nullptr, *end = nullptr;
    cursor.hasStart = [cb respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)];
    if (cursor.hasStart)
        [cb getCurrentKernelCommandBufferStart:&start current:&current end:&end];
    else if ([cb respondsToSelector:@selector(getCurrentKernelCommandBufferPointer:end:)])
        [cb getCurrentKernelCommandBufferPointer:&current end:&end];
    else
        return false;
    cursor.start = reinterpret_cast<uintptr_t>(start);
    cursor.current = reinterpret_cast<uintptr_t>(current);
    cursor.end = reinterpret_cast<uintptr_t>(end);
    return cursor.current &&
           cursor.end >= cursor.current &&
           (!cursor.hasStart || (cursor.start && cursor.start <= cursor.current));
}

// An inherited protocol stub can have the right signature and still raise doesNotRecognizeSelector:.
struct NVMTLCommandHook {
    SEL selector;
    SEL wrapper;
    bool allowInherited = false;
};

static std::vector<SEL> unsupportedCommands;

static bool supportsCommand(SEL selector) {
    return std::find(unsupportedCommands.begin(), unsupportedCommands.end(), selector) == unsupportedCommands.end();
}

struct NVMTLRetirement {
    uint64_t generation;
    NVMTLDevice *device;
    NSMutableArray<NVMTLBuffer *> *slabs;
    NSMutableArray *retained;
    NSMutableArray *sets;
    std::vector<NVMTLPendingPacket> packets;
    std::vector<NVMTLFenceOp> fenceOps;
    std::vector<NVMTLSealedSegment> segments;
    std::vector<uint32_t> tics, tscs;
    bool counted;

    void drain() {
        [retained removeAllObjects];
        [sets removeAllObjects];
        packets.clear();
        fenceOps.clear();
        segments.clear();
        if (slabs.count)
            [device recycleTransientSlabs:slabs];
        [slabs removeAllObjects];
        for (uint32_t slot : tics)
            [device freeTicSlot:slot];
        for (uint32_t slot : tscs)
            [device freeTscSlot:slot];
        if (counted)
            [device commandBufferDidComplete];
    }
};

struct NVMTLResetCompletion {
    uint64_t generation;
    dispatch_group_t teardown = dispatch_group_create();
    bool completed = false;
};

struct NVMTLScheduledEvent {
    enum class Kind : uint8_t { Immediate, AtTime, AfterMinimumDuration, Options, Handler };
    Kind kind;
    id<MTLDrawable> drawable;
    CFTimeInterval time;
    id options;
    MTLCommandBufferHandler handler;
};

// A synchronous Metal call may issue one specific nested operation on its own buffer.
struct NVMTLNativeCall {
    enum class Kind : uint8_t { None, Presentation, Timestamp, PurgeReservation };
    static thread_local NVMTLNativeCall *current;
    static inline const void *metalImage;
    NVMTLNativeCall *previous;
    NVMTLCommandBuffer *__unsafe_unretained buffer;
    Kind kind;
    id<MTLDrawable> __unsafe_unretained remap;

    NVMTLNativeCall(NVMTLCommandBuffer *owner, Kind operation, id<MTLDrawable> drawable = nil)
        : previous(current), buffer(owner), kind(operation), remap(drawable) {
        current = this;
    }
    ~NVMTLNativeCall() { current = previous; }

    static bool fromMetal(const void *address) {
        Dl_info info {};
        return metalImage && dladdr(address, &info) && info.dli_fbase == metalImage;
    }

    static bool consume(NVMTLCommandBuffer *owner, Kind operation, MTLCommandBufferHandler handler = nil) {
        if (!current || current->buffer != owner || current->kind != operation)
            return false;
        if (operation == Kind::Presentation) {
            // A drawable can re-enter before Metal registers its block. Check the Clang block ABI invoke image first.
            if (!handler)
                return false;
            struct BlockPrefix {
                void *isa;
                int flags;
                int reserved;
                void (*invoke)(void *, id<MTLCommandBuffer>);
            } block;
            memcpy(&block, (__bridge const void *)handler, sizeof(block));
            if (!fromMetal(reinterpret_cast<const void *>(block.invoke)))
                return false;
        }
        current->kind = Kind::None;
        current->remap = nil;
        return true;
    }
};

thread_local NVMTLNativeCall *NVMTLNativeCall::current;

struct NVMTLCommandGeneration {
    NVMTLSubmissionState submission {};
    std::atomic<NVMTLGenerationPhase> phase;
    uint64_t number;
    std::shared_ptr<NVMTLResetCompletion> resetCompletion;
    MTLIOAccelCommandBufferStorage *storage;
    NVMTLSegmentState segment;
    std::vector<NVMTLSealedSegment> sealedSegments;
    __weak id liveEncoder;
    BOOL hasEncodedWork;
    BOOL usedNonCopyEngine;
    BOOL usedGraphicsEngine;
    BOOL needSysmemRead;
    BOOL needSysmemWrite;
    BOOL pbOverflowError;
    BOOL computePipelineError;
    NVMTLEncoderKind lastEncoderKind;
    bool clearOnly;
#ifdef DEBUG
    uint32_t zcullClears;
    uint32_t zcullLoads;
    uint32_t zcullStores;
    uint32_t compressedRoots;
    bool captureTransitions;
    uint32_t scopedTransitions;
    uint32_t fullTransitions;
#endif
    BOOL resourcesReleased;
    std::atomic<bool> countedInFlight;
    NSMutableArray *retainedObjects;
    NSMutableArray<NVMTLResidencySet *> *cbResidencySets;
    NSMutableArray<NVMTLBuffer *> *transientSlabs;
    uint8_t *curSlabCpu;
    uint64_t curSlabGpu;
    size_t curSlabCap;
    size_t curSlabCursor;
    NVMTLGpuSlabAlloc pushSlab;
    std::vector<NVMTLPendingPacket> packets;
    std::vector<NVMTLFenceOp> fenceOps;
    uint64_t fenceResetGen;
    std::map<NVMTLFence *, NVMTLFenceState> signals;
    NVMTLPushBuf pb;
    size_t flushedDwords;
    std::vector<NVMTLGpfifoWireEntry> pendingGpfifo;
    std::vector<uint32_t> deferredFreeTicSlots;
    std::vector<uint32_t> deferredFreeTscSlots;
    NVMTLComputeHazardState computeHazardState;
    uint64_t blitByteVolume;
    uintptr_t packetBase;
    NVMTLCommandBuffer *nextRejected;
    std::vector<NVMTLScheduledEvent> pendingScheduledEvents;
    bool pendingPurge;
    NSError *failure;
};

@implementation NVMTLCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLCommandQueue *_nvQueue;
    BOOL _retainedRefs;
    BOOL _nvSynchronousDebugMode;
    std::mutex _releaseLock;
    std::optional<NVMTLCommandGeneration> _generation;
}

- (BOOL)nv_isRecording {
    return _generation && _generation->phase == NVMTLGenerationPhase::Recording;
}

- (BOOL)canCreateEncoder {
    return [self nv_isRecording] && !_generation->pbOverflowError && !_generation->computePipelineError;
}

- (MTLCommandBufferStatus)status {
    if (_generation && _generation->phase == NVMTLGenerationPhase::Failed)
        return MTLCommandBufferStatusError;
    return [super status];
}

- (nullable NSError *)error {
    if (_generation && _generation->phase == NVMTLGenerationPhase::Failed)
        return [super error] ?: _generation->failure;
    return [super error];
}

- (NVMTLCommandBuffer *)nextRejected {
    return _generation->nextRejected;
}

- (void)setNextRejected:(NVMTLCommandBuffer *)next {
    _generation->nextRejected = next;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLCommandQueue *)nvQueue {
    return _nvQueue;
}
- (NVMTLPushBuf *)pushBuffer {
    if (!_generation->pb.base) {
        [self allocateFreshPushSlabForDwords:0u];
    }
    return &_generation->pb;
}
- (void)markNeedsSysmemWrite {
    _generation->needSysmemWrite = YES;
}
- (void)markComputePipelineError {
    _generation->computePipelineError = YES;
}
- (void)markPushBufferError {
    _generation->pbOverflowError = YES;
}

- (void)rejectSubmission {
    _generation->pbOverflowError = YES;
    _generation->phase = NVMTLGenerationPhase::Rejected;
}
- (void)keepSampler:(id<MTLSamplerState>)sampler {
    if (_retainedRefs && sampler && _generation->retainedObjects.lastObject != sampler)
        [_generation->retainedObjects addObject:sampler];
}
- (nullable NVMTLFenceOp *)recordFenceOperation:(const NVMTLFenceOp &)op {
    if (![self canCreateEncoder])
        return nullptr;
    [self trackResource:op.fence.semBackingBuffer access:op.releaseStages ? kNVMTLResAccessWrite : kNVMTLResAccessRead];
    // The operation owns the semaphore slot through retirement, including on unretained command buffers.
    if (_generation->pbOverflowError || !appendCommandRecord(_generation->fenceOps, op)) {
        _generation->pbOverflowError = YES;
        return nullptr;
    }
    return &_generation->fenceOps.back();
}

- (BOOL)patchFenceOperations {
    // In-buffer waits see private releases. Queue and resource stamps order work across command buffers.
    for (const auto &op : _generation->fenceOps) {
        auto &signal = _generation->signals.find(op.fence)->second;
        if (op.releaseStages)
            signal = NVMTLFenceState {[op.fence reserveSignal], op.releaseStages};
        *op.payload = signal.value ? signal.value : op.fence.currentSignalValue;
    }
    return !_generation->fenceOps.empty();
}

- (void)deferFreeTscSlot:(uint32_t)slot {
    if (slot != 0u) {
        std::lock_guard<std::mutex> lock(_releaseLock);
        if (!_generation->resourcesReleased && !appendCommandRecord(_generation->deferredFreeTscSlots, slot)) {
            _generation->pbOverflowError = YES;
            [_nvDevice freeTscSlot:slot];
        }
    }
}
- (void)markUsedNonCopyEngine {
    _generation->usedNonCopyEngine = YES;
}
- (void)markUsedGraphicsEngine {
    _generation->usedGraphicsEngine = YES;
    _generation->usedNonCopyEngine = YES;
}
- (NVMTLComputeHazardState *)computeHazardState {
    return &_generation->computeHazardState;
}
- (void)resetComputeHazardState {
    _generation->computeHazardState.resetAll();
}
- (void)addBlitBytes:(uint64_t)bytes {
    if (UINT64_MAX - _generation->blitByteVolume < bytes) {
        _generation->blitByteVolume = UINT64_MAX;
    } else {
        _generation->blitByteVolume += bytes;
    }
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    if (![self nv_isRecording])
        return;
    if (!residencySet || ![residencySet isKindOfClass:[NVMTLResidencySet class]]) {
        return;
    }
    if (!_generation->cbResidencySets) {
        _generation->cbResidencySets = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_generation->cbResidencySets addObject:static_cast<NVMTLResidencySet *>(residencySet)];
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (![self nv_isRecording])
        return;
    if (!residencySets || count == 0u) {
        return;
    }
    if (!_generation->cbResidencySets) {
        _generation->cbResidencySets = [[NSMutableArray alloc] initWithCapacity:count];
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        if (residencySets[i] && [residencySets[i] isKindOfClass:[NVMTLResidencySet class]]) {
            [_generation->cbResidencySets addObject:static_cast<NVMTLResidencySet *>(residencySets[i])];
        }
    }
}

static bool hasPushSpace(const NVMTLPushBuf *pb, size_t dwords) {
    return pb &&
           pb->base &&
           pb->gpu_va &&
           !pb->overflowed &&
           pb->cur >= pb->base &&
           pb->cur <= pb->limit &&
           static_cast<size_t>(pb->limit - pb->cur) >= dwords;
}

- (NVMTLPushBuf *)ensurePushSpaceDwords:(size_t)needDwords {
    // Any command after the pass header can introduce shader writes or explicit synchronization.
    if (_generation->liveEncoder)
        _generation->clearOnly = false;
    auto &pb = _generation->pb;
    if (!hasPushSpace(&pb, needDwords)) {
        [self flushPushBufferWithFlags:0];
        if (!_generation->pbOverflowError && !hasPushSpace(&pb, needDwords))
            [self allocateFreshPushSlabForDwords:needDwords];
    }
    return &pb;
}

- (void)allocateFreshPushSlabForDwords:(size_t)needDwords {
    if (needDwords > kMaxGpfifoChunkDwords) {
        _generation->pbOverflowError = YES;
        return;
    }
    // Constants and QMDs can occupy a transient slab before the first push packet.
    size_t pushBytes = kCmdBufPushBytes;
    if (_generation->pushSlab.size >= kCmdBufPushBytesMid || needDwords > kCmdBufPushBytesMid / sizeof(uint32_t)) {
        pushBytes = std::max(kCmdBufPushBytesLarge, needDwords * sizeof(uint32_t));
    } else if (_generation->pushSlab.size || needDwords > kCmdBufPushBytes / sizeof(uint32_t)) {
        pushBytes = kCmdBufPushBytesMid;
    }
    _generation->pushSlab = [self allocTransientBytes:pushBytes align:kNVMTLSlabAlignment];
    _generation->flushedDwords = 0u;
    if (_generation->pushSlab.valid && _generation->pushSlab.cpuPtr && _generation->pushSlab.gpuVa != 0u) {
        nvmtl_push_init(&_generation->pb,
                        static_cast<uint32_t *>(_generation->pushSlab.cpuPtr),
                        _generation->pushSlab.size / sizeof(uint32_t),
                        _generation->pushSlab.gpuVa);
    } else {
        _generation->pbOverflowError = YES;
        nvmtl_push_init(&_generation->pb, nullptr, 0u, 0u);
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
    _nvSynchronousDebugMode = synchronousDebugMode;
    [self armGeneration:resolveCmdBufStorage(self)];
    return self;
}

- (void)armGeneration:(MTLIOAccelCommandBufferStorage *)storage {
    const uint64_t next = _generation ? _generation->number + 1 : 1;
    auto &generation = _generation.emplace();
    generation.number = next;
    generation.storage = storage;
    if (_retainedRefs)
        generation.retainedObjects = [[NSMutableArray alloc] initWithCapacity:32];
    generation.transientSlabs = [[NSMutableArray alloc] initWithCapacity:4];
    generation.phase = NVMTLGenerationPhase::Recording;
}

- (BOOL)detachGeneration:(NVMTLRetirement &)retirement {
    std::lock_guard<std::mutex> lock(_releaseLock);
    if (!_generation || _generation->resourcesReleased)
        return NO;
    _generation->resourcesReleased = YES;
    if (_generation->phase != NVMTLGenerationPhase::Failed)
        _generation->phase = NVMTLGenerationPhase::Retired;
    retirement.generation = _generation->number;
    retirement.device = _nvDevice;
    retirement.slabs = _generation->transientSlabs;
    _generation->transientSlabs = nil;
    retirement.retained = _generation->retainedObjects;
    _generation->retainedObjects = nil;
    retirement.sets = _generation->cbResidencySets;
    _generation->cbResidencySets = nil;
    retirement.tics.swap(_generation->deferredFreeTicSlots);
    retirement.tscs.swap(_generation->deferredFreeTscSlots);
    retirement.packets.swap(_generation->packets);
    retirement.fenceOps.swap(_generation->fenceOps);
    retirement.segments.swap(_generation->sealedSegments);
    retirement.counted = _generation->countedInFlight.exchange(false, std::memory_order_acq_rel);
    _generation->pendingGpfifo.clear();
    _generation->curSlabCpu = nullptr;
    _generation->curSlabGpu = _generation->curSlabCap = _generation->curSlabCursor = 0;
    _generation->pb = NVMTLPushBuf {};
    _generation->pushSlab = NVMTLGpuSlabAlloc {};
    _generation->segment = NVMTLSegmentState {};
    return YES;
}

- (void)didScheduleWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error {
    if (error && _generation && _generation->phase == NVMTLGenerationPhase::Submitted) {
        {
            std::lock_guard<std::mutex> lock(_releaseLock);
            if (!_generation->resourcesReleased)
                _generation->failure = error;
        }
        [_nvQueue completeSubmission:_generation->submission success:NO];
    }
    [super didScheduleWithStartTime:startTime endTime:endTime error:error];
}

- (void)didCompleteWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error {
    const auto phase = _generation->phase.load();
    if (phase != NVMTLGenerationPhase::Submitted && phase != NVMTLGenerationPhase::Rejected)
        return;
    NVMTLRetirement retirement {};
    const auto reset = std::atomic_load(&_generation->resetCompletion);
    if (![self detachGeneration:retirement])
        return;
    NSError *effError = error ?: _generation->failure;
    if (!effError && _generation->pbOverflowError && !_generation->computePipelineError) {
        effError =
            [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                code:MTLCommandBufferErrorInternal
                            userInfo:@{NSLocalizedDescriptionKey : @"Failed to encode or prepare a GPU command"}];
    }
    if (!effError && _generation->computePipelineError) {
        effError =
            [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                code:MTLCommandBufferErrorInternal
                            userInfo:@{NSLocalizedDescriptionKey : @"No valid compute pipeline variant for dispatch"}];
    }
    if (phase == NVMTLGenerationPhase::Submitted) {
        if (!effError &&
            !_generation->signals.empty() &&
            _generation->fenceResetGen == _nvDevice.liveChannelResetGeneration) {
            for (const auto &[fence, signal] : _generation->signals) {
                if (signal.value)
                    [fence publishSignal:signal];
            }
        }
        [_nvQueue completeSubmission:_generation->submission success:!effError];
    }
    _generation->signals.clear();
    if (reset)
        dispatch_group_enter(reset->teardown);
    retirement.drain();
    [super didCompleteWithStartTime:startTime endTime:endTime error:effError];
    if (reset) {
        reset->completed = retirement.generation == reset->generation && !effError && !resolveCmdBufStorage(self);
        dispatch_group_leave(reset->teardown);
    }
}

- (void)waitUntilScheduled {
    if (_generation && _generation->phase == NVMTLGenerationPhase::Failed)
        return;
    [super waitUntilScheduled];
}

- (void)waitUntilCompleted {
    if (!_generation || _generation->phase == NVMTLGenerationPhase::Failed)
        return;
    const auto reset = std::atomic_load(&_generation->resetCompletion);
    [super waitUntilCompleted];
    // The native completion flag precedes return of the old storage to its pool.
    if (reset && _generation->phase == NVMTLGenerationPhase::Retired)
        dispatch_group_wait(reset->teardown, DISPATCH_TIME_FOREVER);
}

- (void)dealloc {
    NVMTLRetirement retirement {};
    if ([self detachGeneration:retirement])
        retirement.drain();
}

- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align {
    NVMTLGpuSlabAlloc out {};
    if (size == 0u || !_nvDevice || !canEncode(_generation->phase)) {
        return out;
    }
    if (align < 16u) {
        align = 16u;
    }

    if ((align & (align - 1u)) || _generation->curSlabCursor > SIZE_MAX - (align - 1u)) {
        _generation->pbOverflowError = YES;
        return out;
    }
    size_t off = (_generation->curSlabCursor + align - 1u) & ~(align - 1u);
    if (!_generation->curSlabCpu ||
        _generation->curSlabGpu == 0u ||
        off > _generation->curSlabCap ||
        size > _generation->curSlabCap - off) {
        // Count the command buffer as active before acquiring a slab so concurrent completions
        // do not drop active CB count to zero and evict the BAR1 slab pool mid-burst.
        if (!_generation->countedInFlight.exchange(true, std::memory_order_acq_rel)) {
            [_nvDevice commandBufferDidCommit];
        }
        const NSUInteger slabCount = _generation->transientSlabs.count;
        size_t reqBytes = size;
        if (slabCount >= 2u && reqBytes < kTransientSlabLarge) {
            reqBytes = kTransientSlabLarge;
        } else if (slabCount == 1u && reqBytes < kTransientSlabMid) {
            reqBytes = kTransientSlabMid;
        }
        NVMTLBuffer *slab = [_nvDevice acquireTransientSlabMinBytes:reqBytes];
        if (!slab) {
            _generation->pbOverflowError = YES;
            return out;
        }
        if (!slab.isBar1Vram) {
            _generation->needSysmemRead = YES;
        }
        [_generation->transientSlabs addObject:slab];
        if (_generation->segment.active()) {
            [self addResourceToActiveSegment:slab access:kNVMTLResAccessRead];
        }
        _generation->curSlabCpu = static_cast<uint8_t *>([slab contents]);
        _generation->curSlabGpu = [slab gpuAddress];
        _generation->curSlabCap = [slab length];
        _generation->curSlabCursor = 0u;
        if (!_generation->curSlabCpu || !_generation->curSlabGpu || _generation->curSlabCap < size) {
            _generation->pbOverflowError = YES;
            return out;
        }
        off = 0u;
    }

    _generation->curSlabCursor = off + size;
    out.gpuVa = _generation->curSlabGpu + off;
    out.cpuPtr = _generation->curSlabCpu + off;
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
            _generation->needSysmemRead = YES;
        }
        [_generation->transientSlabs addObject:slab];
        if (storage) {
            [self addResourceToActiveSegment:slab access:kNVMTLResAccessRead];
        }
    }
}

- (void)deferFreeTicSlot:(uint32_t)slot {
    if (slot && !appendCommandRecord(_generation->deferredFreeTicSlots, slot)) {
        _generation->pbOverflowError = YES;
        [_nvDevice freeTicSlot:slot];
    }
}

- (void)recordRenderTemplateDemand:(NVAirIcbRenderPrepParams *)params {
    if (!params || ![self ensureSegmentBegunWithStorage:resolveCmdBufStorage(self)]) {
        _generation->pbOverflowError = YES;
        return;
    }
    if (!appendCommandRecord(_generation->segment.templateDemand, params))
        _generation->pbOverflowError = YES;
}

- (void)recordSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    if (![self ensureSegmentBegunWithStorage:resolveCmdBufStorage(self)])
        return;
    if (slmBytesPerLane > _generation->segment.slmBytesPerLane) {
        _generation->segment.slmBytesPerLane = slmBytesPerLane;
    }
    if (crsBytesPerWarp > _generation->segment.crsBytesPerWarp) {
        _generation->segment.crsBytesPerWarp = crsBytesPerWarp;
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
        _generation->pbOverflowError = YES;
        return;
    }
    NVIOAccelResourceInfo resInfo {};
    if (!extractResourceInfo(resource, &resInfo)) {
        _generation->pbOverflowError = YES;
        return;
    }
    if (![self ownsOpenSegment:resolveCmdBufStorage(self)])
        return;
    const uint32_t usage = access ? (access & kNVMTLResAccessReadWrite) : kNVMTLResAccessRead;
    if (!usage || addFn(_generation->segment.resourceList, &resInfo, usage) < 0)
        _generation->pbOverflowError = YES;
}

- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access {
    if (!heap) {
        return;
    }
    if (_retainedRefs && _generation->retainedObjects) {
        [_generation->retainedObjects addObject:heap];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _generation->pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    if ([heap isKindOfClass:[NVMTLHeap class]]) {
        NVMTLHeap *nvHeap = static_cast<NVMTLHeap *>(heap);
        if (nvHeap.backingResource) {
            [self addResourceToActiveSegment:nvHeap.backingResource access:access];
            if (!nvHeap.isVramBacked) {
                if ((access & kNVMTLResAccessRead)) {
                    _generation->needSysmemRead = YES;
                }
                if (access & kNVMTLResAccessWrite)
                    _generation->needSysmemWrite = YES;
            }
        }
    }
}

- (BOOL)trackCompressedAttachment:(NVMTLTexture *)texture {
    NVMTLTexture *root = texture.rootTexture;
    if (!root.compressionCandidate || !_generation->segment.active() || _generation->pbOverflowError)
        return NO;
    const auto *layout = root.hwLayout;
    const auto format = texture.pixelFormat;
    if (format != root.pixelFormat &&
        !(format == MTLPixelFormatX24_Stencil8 && root.pixelFormat == MTLPixelFormatDepth24Unorm_Stencil8) &&
        !(format == MTLPixelFormatX32_Stencil8 && root.pixelFormat == MTLPixelFormatDepth32Float_Stencil8))
        return NO;
    const uint32_t resourceId = extractResourceId(root);
    if (!resourceId || !layout || !layout->compressed_pte_kind)
        return NO;
    auto &requirements = _generation->segment.pteRequirements;
    auto it = std::lower_bound(requirements.begin(),
                               requirements.end(),
                               resourceId,
                               [](const NVMTLPteRequirement &entry, uint32_t id) { return entry.resourceId < id; });
    // All uses in this segment share the same pinned root at admission.
    if (it != requirements.end() && it->resourceId == resourceId)
        return it->kind == layout->compressed_pte_kind;
    const auto *abi = nvmtl_get_abi();
    IOAccelResourceRef ref = nvmtl_resolve_resource_ref(root);
    NVResourceInfoReturn info {};
    constexpr uint32_t required = kNVResInfoFlagVram | kNVResInfoFlagCompressed | kNVResInfoFlagPteVerified;
    if (!ref ||
        !abi ||
        !abi->resourceGetInfo ||
        !abi->resourceGetInfo(ref, &info, sizeof(info)) ||
        info.magic != kNVResInfoMagic ||
        (info.flags & required) != required ||
        (info.flags & (kNVResInfoFlagBar1Mapped | kNVResInfoFlagStatusMapped)) ||
        info.sizeBytes < layout->size_bytes ||
        info.pteKind != layout->compressed_pte_kind)
        return NO;
    try {
        requirements.insert(it, NVMTLPteRequirement {resourceId, info.pteKind});
    } catch (const std::bad_alloc &) {
        return NO;
    } catch (const std::length_error &) {
        return NO;
    }
#ifdef DEBUG
    if (_generation->captureTransitions)
        ++_generation->compressedRoots;
#endif
    return YES;
}

- (void)trackResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    if (![self ensureSegmentBegunWithStorage:resolveCmdBufStorage(self)])
        return;
    const uint8_t reqAcc = static_cast<uint8_t>(access ? (access & kNVMTLResAccessReadWrite) : kNVMTLResAccessRead);
    const auto &zcull = _generation->segment.zcull;
    if (zcull.root && [resource isKindOfClass:[NVMTLTexture class]]) {
        auto *texture = static_cast<NVMTLTexture *>(resource);
        const bool externalWrite = (reqAcc & kNVMTLResAccessWrite) && !(access & kNVMTLDepthAttachment);
        if (texture.rootTexture == zcull.root && (externalWrite || texture != zcull.root))
            [self finishZcullWithStore:NO];
    }
    const void *rawPtr = (__bridge const void *)resource;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(rawPtr);
    const uint32_t slot = static_cast<uint32_t>(((bits >> 4) ^ (bits >> 11)) & (kNVMTLTrackedResCacheSize - 1u));
    const bool sameSlotPtr = (_generation->segment.active() && _generation->segment.cache[slot].ptr == rawPtr);
    if (sameSlotPtr && (_generation->segment.cache[slot].access & reqAcc) == reqAcc) {
        return;
    }
    const uint8_t mergedAcc =
        sameSlotPtr ? static_cast<uint8_t>(_generation->segment.cache[slot].access | reqAcc) : reqAcc;

    if (_retainedRefs && _generation->retainedObjects && !sameSlotPtr) {
        [_generation->retainedObjects addObject:resource];
    }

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
                    _generation->needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _generation->needSysmemWrite = YES;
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
                    _generation->needSysmemRead = YES;
                }
                if (reqAcc & kNVMTLResAccessWrite)
                    _generation->needSysmemWrite = YES;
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
            _generation->needSysmemRead = YES;
        if (reqAcc & kNVMTLResAccessWrite)
            _generation->needSysmemWrite = YES;
    }

    if (_generation->segment.active() && !_generation->pbOverflowError) {
        _generation->segment.cache[slot].ptr = rawPtr;
        _generation->segment.cache[slot].access = mergedAcc;
    }
}

- (void)trackRawResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    if (_retainedRefs && _generation->retainedObjects) {
        [_generation->retainedObjects addObject:resource];
    }
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _generation->pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];
    [self addResourceToActiveSegment:resource access:access];
}

- (void)trackResource:(nullable id)resource {
    [self trackResource:resource access:kNVMTLResAccessReadWrite];
}

- (BOOL)ownsOpenSegment:(MTLIOAccelCommandBufferStorage *)storage {
    if (!_generation->segment.active() ||
        !storage ||
        storage != _generation->storage ||
        !_generation->segment.resourceList ||
        ([self respondsToSelector:@selector(getSegmentListHeader)] && ![self getSegmentListHeader])) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    return YES;
}

- (BOOL)ensureSegmentBegunWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (_generation->pbOverflowError ||
        !canEncode(_generation->phase) ||
        !storage ||
        (_generation->storage && storage != _generation->storage)) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    if (_generation->segment.active())
        return [self ownsOpenSegment:storage];

    const auto &abi = *nvmtl_get_abi();
    const auto provider = nvmtl_segment_provider([self respondsToSelector:@selector(beginSegment:)],
                                                 [self respondsToSelector:@selector(endCurrentSegment)],
                                                 abi);
    NVMTLKernelCursor cursor {};
    if (provider == NVMTLSegmentProvider::None ||
        ![self respondsToSelector:@selector(ioAccelResourceList)] ||
        !readCursor(self, cursor)) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    _generation->storage = storage;
    void *current = reinterpret_cast<void *>(cursor.current);
    if (provider == NVMTLSegmentProvider::ObjectiveC)
        [self beginSegment:current];
    else
        abi.beginSegment(storage, current);
    if (resolveCmdBufStorage(self) != storage ||
        ([self respondsToSelector:@selector(getSegmentListHeader)] && ![self getSegmentListHeader])) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    _generation->segment.provider = provider;
    _generation->segment.firstPacket = _generation->packets.size();
    _generation->segment.resourceList = [self ioAccelResourceList];
    if (![self ownsOpenSegment:resolveCmdBufStorage(self)])
        return NO;
    for (NVMTLBuffer *slab in _generation->transientSlabs)
        [self addResourceToActiveSegment:slab access:kNVMTLResAccessRead];
    return !_generation->pbOverflowError;
}

- (void)registerResidencySets:(NSArray<NVMTLResidencySet *> *)sets {
    for (NVMTLResidencySet *set in sets) {
        NSArray *allocations = [set committedAllocationsSnapshot];
        for (id allocation in allocations)
            [self trackResource:allocation access:kNVMTLResAccessReadWrite];
    }
}

- (BOOL)sealRequirements:(NVMTLSealedSegment &)record {
    const auto &requirements = _generation->segment.pteRequirements;
    if (!requirements.empty()) {
        if (requirements.size() > (UINT32_MAX - sizeof(NVMTLPacketPrefix)) / sizeof(NVMTLPteRequirement))
            return NO;
        const size_t bytes = requirements.size() * sizeof(NVMTLPteRequirement);
        const uint32_t size = static_cast<uint32_t>(sizeof(NVMTLPacketPrefix) + bytes);
        NVMTLPacketPrefix prefix {{NVMTL_KERNEL_CMD_REQUIRE_PTE_KINDS, size},
                                  static_cast<uint32_t>(requirements.size()),
                                  NVMTL_PTE_REQUIREMENTS_VERSION};
        std::vector<uint8_t> packet(size);
        memcpy(packet.data(), &prefix, sizeof(prefix));
        memcpy(packet.data() + sizeof(prefix), requirements.data(), bytes);
        [self stagePacket:packet.data() size:size storage:_generation->storage];
        if (_generation->pbOverflowError)
            return NO;
    }
    record.firstPacket = _generation->segment.firstPacket;
    record.endPacket = _generation->packets.size();
    record.slmBytesPerLane = _generation->segment.slmBytesPerLane;
    record.crsBytesPerWarp = _generation->segment.crsBytesPerWarp;
    record.templateDemand.swap(_generation->segment.templateDemand);
    bool needsPrologue = false;
    for (size_t i = record.firstPacket; i < record.endPacket; ++i)
        needsPrologue |= _generation->packets[i].prologue.valid;
    if (!needsPrologue)
        return record.templateDemand.empty();

    NVMTLBuffer *descriptors = _nvDevice.descriptorBuffer;
    if (!descriptors)
        return NO;
    [self addResourceToActiveSegment:descriptors access:kNVMTLResAccessRead];
    if (!descriptors.isBar1Vram)
        _generation->needSysmemRead = YES;
    if (!record.templateDemand.empty()) {
        record.frontier = [_nvDevice renderTemplateSnapshot];
        record.mergeRequirements(record.frontier);
        // Later publications can use the free space in already registered persistent slabs.
        size_t capacity = 0;
        for (NVMTLBuffer *buffer in record.frontier.templates) {
            const size_t slots = buffer.length / NV_ICB_RENDER_TMPL_BYTES;
            if (slots > UINT32_MAX - capacity)
                return NO;
            capacity += slots;
        }
        if (capacity < record.frontier.generation())
            return NO;
        if (capacity) {
            record.admitted = [self allocTransientBytes:capacity * sizeof(uint64_t) align:alignof(uint64_t)];
            if (!record.admitted.valid)
                return NO;
        }
        for (NVMTLBuffer *buffer in record.frontier.templates)
            [self trackResource:buffer access:kNVMTLResAccessRead];
        for (NVMTLBuffer *buffer in record.frontier.shaders)
            [self trackResource:buffer access:kNVMTLResAccessRead];
    }
    if (_generation->pbOverflowError)
        return NO;
    if (record.slmBytesPerLane ||
        record.crsBytesPerWarp ||
        _generation->usedGraphicsEngine ||
        !record.templateDemand.empty()) {
        record.scratch = [_nvQueue ensureSlmForBytesPerLane:record.slmBytesPerLane
                                            crsBytesPerWarp:record.crsBytesPerWarp];
        if (!record.scratch.buffer)
            return NO;
        [self addResourceToActiveSegment:record.scratch.buffer access:kNVMTLResAccessWrite];
        if (!record.scratch.buffer.isVramBacked)
            _generation->needSysmemWrite = YES;
        for (size_t i = record.firstPacket; i < record.endPacket; ++i) {
            if (_generation->packets[i].prologue.valid)
                _generation->packets[i].slm = record.scratch;
        }
    }
    return !_generation->pbOverflowError;
}

- (void)finishActiveSegmentWithStorage:(MTLIOAccelCommandBufferStorage *)storage {
    if (!_generation->segment.active())
        return;
    NVMTLSealedSegment record {};
    try {
        if ([self ownsOpenSegment:storage] && !_generation->pbOverflowError) {
            if ([_nvQueue hasResidencySets])
                [self registerResidencySets:[_nvQueue residencySetsSnapshot]];
            [self registerResidencySets:_generation->cbResidencySets];
            if (!_generation->pbOverflowError && ![self sealRequirements:record])
                _generation->pbOverflowError = YES;
        }

    } catch (const std::bad_alloc &) {
        _generation->pbOverflowError = YES;
    } catch (const std::length_error &) {
        _generation->pbOverflowError = YES;
    }
    if (storage == _generation->storage && [self ownsOpenSegment:resolveCmdBufStorage(self)]) {
        const auto provider = _generation->segment.provider;
        if (!_generation->pbOverflowError && !appendCommandRecord(_generation->sealedSegments, std::move(record)))
            _generation->pbOverflowError = YES;
        _generation->segment = NVMTLSegmentState {};
        if (provider == NVMTLSegmentProvider::ObjectiveC)
            [self endCurrentSegment];
        else
            nvmtl_get_abi()->endSegment(storage);
    } else {
        _generation->segment = NVMTLSegmentState {};
    }
}

- (void)flushPushBufferWithFlags:(uint32_t)flags {
    if (!_generation->pb.base) {
        return;
    }
    if (_generation->pb.overflowed) {
        _generation->pbOverflowError = YES;
        [self allocateFreshPushSlabForDwords:0u];
        return;
    }
    size_t totalDw = nvmtl_push_dwords(&_generation->pb);
    if (totalDw <= _generation->flushedDwords || _generation->pb.gpu_va == 0u) {
        return;
    }

    size_t pendingDw = totalDw - _generation->flushedDwords;
    NVMTLGpfifoWireEntry entry {};
    entry.gpu_va = _generation->pb.gpu_va + static_cast<uint64_t>(_generation->flushedDwords) * sizeof(uint32_t);
    entry.dword_count = static_cast<uint32_t>(pendingDw);
    entry.flags = flags;
    if (!appendCommandRecord(_generation->pendingGpfifo, entry)) {
        _generation->pbOverflowError = YES;
        return;
    }

    _generation->flushedDwords = totalDw;
    if (_generation->pb.limit - _generation->pb.cur < 4096) {
        [self allocateFreshPushSlabForDwords:0u];
    }
}

- (void)appendIndirectPushGpuVa:(uint64_t)gpuVa dwordCount:(uint32_t)dwords syncWait:(BOOL)syncWait {
    if (gpuVa == 0u || dwords == 0u) {
        return;
    }
    [self flushPushBufferWithFlags:0];
    uint32_t rem = dwords;
    uint64_t curVa = gpuVa;
    BOOL first = YES;
    while (rem > 0u) {
        uint32_t chunk = std::min(rem, kMaxGpfifoChunkDwords);
        NVMTLGpfifoWireEntry entry {};
        entry.gpu_va = curVa;
        entry.dword_count = chunk;
        entry.flags = (first && syncWait) ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        if (!appendCommandRecord(_generation->pendingGpfifo, entry)) {
            _generation->pbOverflowError = YES;
            return;
        }
        curVa += static_cast<uint64_t>(chunk) * sizeof(uint32_t);
        rem -= chunk;
        first = NO;
    }
}

- (BOOL)ensureKernelRoom:(NSUInteger)size {
    NVMTLKernelCursor before {}, after {};
    if (!readCursor(self, before) || size > UINT32_MAX)
        return NO;
    if (size <= before.end - before.current)
        return YES;
    auto *storage = resolveCmdBufStorage(self);
    if (!storage || (_generation->storage && storage != _generation->storage))
        return NO;
    if ([self respondsToSelector:@selector(growKernelCommandBuffer:)])
        [self growKernelCommandBuffer:size];
    else if (auto grow = nvmtl_get_abi()->growKernelCommandBuffer)
        grow(storage, static_cast<uint32_t>(size));
    else
        return NO;
    if (!readCursor(self, after) || size > after.end - after.current || storage != resolveCmdBufStorage(self))
        return NO;
    return [self relocatePrefixFrom:before to:after.current];
}

- (BOOL)relocatePrefixFrom:(const NVMTLKernelCursor &)before to:(uintptr_t)destination {
    if (!destination)
        return NO;
    if (!before.hasStart && _generation->packetBase) {
        if (before.current < _generation->packetBase || destination <= before.current - _generation->packetBase)
            return NO;
        _generation->packetBase = destination - (before.current - _generation->packetBase);
    }
    return YES;
}

- (void *)nv__reserveKernelCommandBufferSpace:(NSUInteger)size {
    if (![self nv_isRecording] && !NVMTLNativeCall::consume(self, NVMTLNativeCall::Kind::PurgeReservation))
        return nullptr;
    return [self reservePacketSpace:size];
}

- (void *)reservePacketSpace:(NSUInteger)size {
    NVMTLKernelCursor before {};
    const bool track = _generation->packetBase != 0;
    const bool valid = !track || readCursor(self, before);
    void *result = [super _reserveKernelCommandBufferSpace:size];
    if (track && (!valid || ![self relocatePrefixFrom:before to:reinterpret_cast<uintptr_t>(result)]))
        _generation->pbOverflowError = YES;
    return result;
}

- (void)stagePacket:(uint8_t *)bytes size:(size_t)size storage:(MTLIOAccelCommandBufferStorage *)storage {
    if (_generation->pbOverflowError ||
        !bytes ||
        size < sizeof(NVMTLPacketPrefix) ||
        size > UINT32_MAX ||
        ![self ownsOpenSegment:storage]) {
        _generation->pbOverflowError = YES;
        return;
    }
    NVMTLPacketPrefix prefix {};
    memcpy(&prefix, bytes, sizeof(prefix));
    const uint32_t operand = prefix.operand;
    prefix.operand = prefix.header.type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT ? UINT32_MAX : 0u;
    memcpy(bytes, &prefix, sizeof(prefix));

    uint8_t *dst = nullptr;
    NVMTLKernelCursor cursor {};
    if ([self respondsToSelector:@selector(_reserveKernelCommandBufferSpace:)]) {
        dst = static_cast<uint8_t *>([self reservePacketSpace:size]);
    } else if ([self respondsToSelector:@selector(setCurrentKernelCommandBufferPointer:)] &&
               [self ensureKernelRoom:size] &&
               readCursor(self, cursor) &&
               size <= cursor.end - cursor.current) {
        dst = reinterpret_cast<uint8_t *>(cursor.current);
        [self setCurrentKernelCommandBufferPointer:dst + size];
    }
    uintptr_t address = reinterpret_cast<uintptr_t>(dst);
    if (!dst ||
        _generation->pbOverflowError ||
        ![self ownsOpenSegment:resolveCmdBufStorage(self)] ||
        !readCursor(self, cursor) ||
        cursor.current < address ||
        cursor.current - address != size) {
        _generation->pbOverflowError = YES;
        return;
    }
    if (!cursor.hasStart && !_generation->packetBase)
        _generation->packetBase = address;
    const uintptr_t base = cursor.hasStart ? cursor.start : _generation->packetBase;
    if (base > address) {
        _generation->pbOverflowError = YES;
        return;
    }
    memcpy(dst, bytes, size);
    if (!appendCommandRecord(_generation->packets,
                             {address - base, prefix.header.type, static_cast<uint32_t>(size), operand, {}, {}}))
        _generation->pbOverflowError = YES;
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
        _generation->pbOverflowError = YES;
        return;
    }
    if (_retainedRefs && _generation->retainedObjects) {
        [_generation->retainedObjects addObject:rawResource];
    }
    const uint32_t access = (op == NVMTL_SYNC_OP_SYS_TO_VID) ? kNVMTLResAccessWrite : kNVMTLResAccessRead;
    [self addResourceToActiveSegment:rawResource access:access];
    const uint32_t resId = extractResourceId(rawResource);
    if (resId == 0u) {
        _generation->pbOverflowError = YES;
        return;
    }
    uint8_t pkt[sizeof(NVMTLSyncPacket)] {};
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
        _generation->pbOverflowError = YES;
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
    _generation->hasEncodedWork = YES;
    _generation->computeHazardState.resetAll();
}

- (void)flushPendingGpfifoToStorage {
    // Each packet takes a new channel lock and reset generation at admission.
    if (_generation->segment.zcull.root)
        [self finishZcullWithStore:NO];
    [self flushPushBufferWithFlags:0];
    if (_generation->pendingGpfifo.empty()) {
        return;
    }

    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (!storage) {
        _generation->pbOverflowError = YES;
        return;
    }
    [self ensureSegmentBegunWithStorage:storage];

    NVMTLGpuSlabAlloc prologue {};
    if (_generation->usedNonCopyEngine && !_nvQueue.isAsyncCopyQueue) {
        prologue = [self allocTransientBytes:kPrologueBytes align:kNVMTLSlabAlignment];
        if (!prologue.valid || _generation->pbOverflowError) {
            _generation->pbOverflowError = YES;
            return;
        }
    }
    try {
        const bool reservePrologueSlot = prologue.valid;
        std::vector<NVMTLGpfifoWireEntry> batch;
        batch.reserve(_generation->pendingGpfifo.size() + (reservePrologueSlot ? 1u : 0u));
        if (reservePrologueSlot) {
            NVMTLGpfifoWireEntry placeholder {};
            batch.push_back(placeholder);
        }
        batch.insert(batch.end(), _generation->pendingGpfifo.begin(), _generation->pendingGpfifo.end());
        _generation->pendingGpfifo.clear();

        if (batch.size() > (UINT32_MAX - sizeof(NVMTLPacketPrefix)) / sizeof(NVMTLGpfifoWireEntry)) {
            _generation->pbOverflowError = YES;
            return;
        }
        const size_t pktCap = sizeof(NVMTLPacketPrefix) + batch.size() * sizeof(NVMTLGpfifoWireEntry);
        std::vector<uint8_t> packet(pktCap);
        const size_t pktSize = nvmtl_encode_gpfifo_kernel_cmd(
            packet.data(), packet.size(), batch.data(), static_cast<uint32_t>(batch.size()));
        [self stagePacket:packet.data() size:pktSize storage:storage];
        if (!_generation->pbOverflowError && reservePrologueSlot) {
            _generation->packets.back().prologue = prologue;
        }
    } catch (const std::bad_alloc &) {
        _generation->pbOverflowError = YES;
    } catch (const std::length_error &) {
        _generation->pbOverflowError = YES;
    }
}

- (BOOL)reconcileSegment:(NVMTLSealedSegment &)record withFrontier:(const NVMTLRenderTemplateSnapshot &)frontier {
    if (frontier.generation() == record.frontier.generation())
        return YES;
    if (frontier.generation() < record.frontier.generation() ||
        !coversBacking(record.frontier.templates, frontier.templates) ||
        !coversBacking(record.frontier.shaders, frontier.shaders))
        return NO;
    record.mergeRequirements(frontier);
    uint64_t perWarp = 0, perTpc = 0, total = 0;
    auto &scratch = record.scratch;
    if (!scratch.buffer ||
        !nvmtl_compute_slm_layout(
            _nvDevice.hwInfo, record.slmBytesPerLane, record.crsBytesPerWarp, &perWarp, &perTpc, &total) ||
        !total ||
        total > scratch.sizeBytes ||
        perWarp > UINT32_MAX)
        return NO;
    scratch.bytesPerTpc = std::max(scratch.bytesPerTpc, perTpc);
    scratch.bytesPerWarp = std::max(scratch.bytesPerWarp, static_cast<uint32_t>(perWarp));
    for (size_t i = record.firstPacket; i < record.endPacket; ++i) {
        if (_generation->packets[i].prologue.valid)
            _generation->packets[i].slm = scratch;
    }
    return YES;
}

- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue
                                        candidate:(NVMTLSubmissionState &)candidate {
    if (!queue ||
        queue != _nvQueue ||
        _generation->phase != NVMTLGenerationPhase::Submitted ||
        _generation->pbOverflowError ||
        _generation->computePipelineError)
        return NO;
    _generation->submission.sequence = candidate.sequence;
    // Synchronous reset already prepared its own cold prologue.
    return std::atomic_load(&_generation->resetCompletion) || [self prepareSubmission:candidate];
}

- (BOOL)prepareSubmission:(NVMTLSubmissionState &)candidate {
    NVMTLCommandQueue *queue = _nvQueue;
    if (_generation->pbOverflowError ||
        _generation->computePipelineError ||
        _generation->segment.active() ||
        !_generation->pendingGpfifo.empty())
        return NO;
    auto *storage = resolveCmdBufStorage(self);
    if (!storage || storage != _generation->storage)
        return NO;
    try {
        size_t end = 0;
        NVMTLRenderTemplateSnapshot frontier {};
        std::vector<uint64_t> admitted;
        bool captured = false;
        for (auto &record : _generation->sealedSegments) {
            if (record.firstPacket != end || record.endPacket < end || record.endPacket > _generation->packets.size())
                return NO;
            end = record.endPacket;
            if (record.templateDemand.empty())
                continue;
            if (!captured) {
                frontier = [_nvDevice renderTemplateSnapshot];
                admitted.reserve(frontier.generation());
                for (const auto &published : frontier.records)
                    admitted.push_back(published.gpuVa);
                std::sort(admitted.begin(), admitted.end());
                captured = true;
            }
            if (![self reconcileSegment:record withFrontier:frontier] ||
                admitted.size() > record.admitted.size / sizeof(uint64_t))
                return NO;
        }
        if (end != _generation->packets.size())
            return NO;
        if (_generation->packets.empty())
            return _generation->fenceOps.empty();
        NVMTLKernelCursor cursor {};
        if (!readCursor(self, cursor))
            return NO;
        uintptr_t base = cursor.hasStart ? cursor.start : _generation->packetBase;
        uint8_t *start = reinterpret_cast<uint8_t *>(base);
        if (!base ||
            cursor.current <= base ||
            !validatePendingPackets(start, cursor.current - base, _generation->packets))
            return NO;
        struct PreparedEntry {
            uint8_t *destination;
            NVMTLGpfifoWireEntry value;
        };
        // Copy-only releases have no channel prologue to capture the reset generation.
        if (!_generation->fenceOps.empty())
            _generation->fenceResetGen = _nvDevice.liveChannelResetGeneration;
        std::vector<PreparedEntry> entries;
        for (const auto &packet : _generation->packets) {
            if (packet.type != NVMTL_KERNEL_CMD_GPFIFO_SUBMIT) {
                continue;
            }
            uint8_t *firstEntry = start + packet.offset + sizeof(NVMTLPacketPrefix);
            NVMTLGpfifoWireEntry entry {};
            if (packet.prologue.valid) {
                if (![queue emitQueuePrologueIntoSlice:packet.prologue
                                             candidate:candidate
                                               scratch:packet.slm
                                    usedGraphicsEngine:_generation->usedGraphicsEngine
                                        needSysmemRead:_generation->needSysmemRead
                                              outEntry:&entry]) {
                    return NO;
                }
                _generation->submission = candidate;
            } else if (_generation->needSysmemRead) {
                memcpy(&entry, firstEntry, sizeof(entry));
                entry.flags |= NVMTL_GPFIFO_FLAG_SYNC;
            } else {
                continue;
            }
            entries.push_back({firstEntry, entry});
        }

        // Allocate before publishing packets so patching an accepted run cannot fail.
        for (const auto &op : _generation->fenceOps)
            _generation->signals.try_emplace(op.fence);

        uint32_t submitFlags = NVMTL_SUBMIT_FLAG_EXPLICIT_COH;
        if (_generation->needSysmemRead) {
            submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
        }
        if (_generation->needSysmemWrite) {
            submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
        }
        static constexpr uint64_t kInlineSmallBlitMaxBytes = 1ULL << 20;
        const auto &channel = candidate.usedGraphics ? candidate.graphics : candidate.compute;
        const BOOL inlineSmallBlit = !queue.isAsyncCopyQueue &&
                                     !_generation->usedNonCopyEngine &&
                                     _generation->hasEncodedWork &&
                                     channel.initialized &&
                                     channel.resetGen == _nvDevice.liveChannelResetGeneration &&
                                     _generation->blitByteVolume < kInlineSmallBlitMaxBytes;
        if (queue.isAsyncCopyQueue ||
            (!_generation->usedNonCopyEngine && _generation->hasEncodedWork && !inlineSmallBlit)) {
            submitFlags |= NVMTL_SUBMIT_FLAG_ASYNC_COPY;
        } else if ((_generation->usedNonCopyEngine || inlineSmallBlit) && !candidate.usedGraphics) {
            submitFlags |= NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
        }

        for (const auto &record : _generation->sealedSegments) {
            if (record.templateDemand.empty())
                continue;
            if (!admitted.empty())
                memcpy(record.admitted.cpuPtr, admitted.data(), admitted.size() * sizeof(uint64_t));
            for (auto *params : record.templateDemand) {
                params->admitted_templates_va = record.admitted.gpuVa;
                params->admitted_template_count = static_cast<uint32_t>(admitted.size());
            }
        }

        __builtin_ia32_sfence();
        std::atomic_thread_fence(std::memory_order_release);

        for (const auto &entry : entries)
            memcpy(entry.destination, &entry.value, sizeof(entry.value));
        publishPackets(start, _generation->packets, submitFlags);
        return YES;
    } catch (const std::bad_alloc &) {
        return NO;
    } catch (const std::length_error &) {
        return NO;
    }
}

- (nullable NVMTLPushBuf *)reserveEncoderSpace:(size_t)dwords {
    if (![self canCreateEncoder])
        return nullptr;
    const size_t transition = _generation->hasEncodedWork ? kEncoderTransitionDwords : 0;
    if (dwords > kMaxGpfifoChunkDwords - transition) {
        _generation->pbOverflowError = YES;
        return nullptr;
    }
    dwords += transition;
    if (!dwords)
        return &_generation->pb;

    // Rollover can consume the last GPFIFO slot. Reserve the new slab's entry before any barriers.
    auto *pb = [self ensurePushSpaceDwords:dwords];
    auto &entries = _generation->pendingGpfifo;
    if (_generation->pbOverflowError || !hasPushSpace(pb, dwords) || entries.size() == entries.max_size()) {
        _generation->pbOverflowError = YES;
        return nullptr;
    }
    if (entries.size() == entries.capacity()) {
        try {
            entries.reserve(std::clamp(entries.size() * 2, size_t {1}, entries.max_size()));
        } catch (const std::bad_alloc &) {
            _generation->pbOverflowError = YES;
            return nullptr;
        }
    }
    return pb;
}

- (nullable id)activateEncoder:(nullable id)encoder {
    if (!encoder)
        return nil;
    auto &pb = _generation->pb;
    if (_generation->pbOverflowError || (pb.base && !hasPushSpace(&pb, 0))) {
        _generation->pbOverflowError = YES;
        return nil;
    }
    if ([self respondsToSelector:@selector(setCurrentCommandEncoder:)])
        [self setCurrentCommandEncoder:encoder];
    _generation->liveEncoder = encoder;
    return encoder;
}

- (BOOL)beginZcullForPass:(const NVMTLRenderPass &)pass {
    auto &z = _generation->segment.zcull;
    const auto &ds = pass.hw.depth_stencil;
    if (pass.zcullCandidate &&
        ds.depth_load_action == NVMTL_LOAD_LOAD &&
        z.stored &&
        z.resetGeneration == _nvDevice.liveChannelResetGeneration &&
        z.root == pass.depth.texture &&
        z.metadata &&
        z.depthLayout == ds.layout &&
        z.depthAddress == ds.gpu_va &&
        z.backingMatches()) {
        z.stored = false;
        return YES;
    }
    z = NVMTLZcullState {};
    if (!pass.zcullCandidate || ds.depth_load_action != NVMTL_LOAD_CLEAR || !_generation->segment.active())
        return NO;
    z.root = pass.depth.texture;
    z.depthLayout = ds.layout;
    z.depthAddress = ds.gpu_va;
    z.reverse = ds.clear_depth == 0.f;
    return YES;
}

- (void)selectZcullDirection:(BOOL)reverse {
    auto &z = _generation->segment.zcull;
    if (!z.root)
        return;
    if (z.reverse != bool(reverse) || !z.backingMatches()) {
        [self finishZcullWithStore:NO];
        return;
    }
    if (z.active)
        return;

    const auto *dev = _nvDevice.hwInfo;
    const bool load = z.metadata != nil;
    const auto resetGeneration = _nvDevice.liveChannelResetGeneration;
    if (load && z.resetGeneration != resetGeneration) {
        z = NVMTLZcullState {};
        return;
    }
    if (!load) {
        z.resetGeneration = resetGeneration;
        if (!nvmtl_zcull_layout(dev, z.depthLayout->width, z.depthLayout->height, &z.layout)) {
            z = NVMTLZcullState {};
            return;
        }
        const size_t length = (size_t(z.layout.size) + sizeof(uint32_t) - 1) & ~(sizeof(uint32_t) - 1);
        z.metadata = static_cast<NVMTLBuffer *>([_nvDevice newBufferWithLength:length
                                                                       options:MTLResourceStorageModePrivate]);
        z.metadataAddress = z.metadata.gpuAddress;
        if (!z.metadata.isVramBacked ||
            z.metadata.length < length ||
            !nvmtl_zcull_address_valid(&z.layout, z.metadataAddress)) {
            z = NVMTLZcullState {};
            return;
        }
        if (!_retainedRefs) {
            if (!_generation->retainedObjects)
                _generation->retainedObjects = [[NSMutableArray alloc] init];
            [_generation->retainedObjects addObject:z.metadata];
        }
        [self trackResource:z.metadata access:kNVMTLResAccessReadWrite];
        // LOAD can fault on garbage. The CE zero needs at most four 1 GiB grids and a partial row.
        constexpr size_t fillDwords = 8 + 5 * 10 + 8;
        auto *pb = [self ensurePushSpaceDwords:fillDwords];
        if (!nvmtl_emit_fill_buffer(dev, pb, z.metadataAddress, length, 0) || !nvmtl_emit_copy_barrier(dev, pb)) {
            [self markPushBufferError];
            return;
        }
    }
    [self flushPushBufferWithFlags:0];
    const bool z32 =
        z.root.pixelFormat == MTLPixelFormatDepth32Float || z.root.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
    if (!nvmtl_emit_zcull_begin(
            [self ensurePushSpaceDwords:NVMTL_ZCULL_MAX_DWORDS], &z.layout, z.metadataAddress, z32, z.reverse, load)) {
        [self markPushBufferError];
        return;
    }
    [self flushPushBufferWithFlags:kNVGpfifoOptionalZcull];
    z.active = true;
#ifdef DEBUG
    if (_generation->captureTransitions) {
        _generation->zcullLoads += load;
        _generation->zcullClears += !load;
    }
#endif
}

- (void)finishZcullWithStore:(BOOL)store {
    auto &z = _generation->segment.zcull;
    if (z.active) {
        store = store && z.backingMatches() && z.resetGeneration == _nvDevice.liveChannelResetGeneration;
        [self flushPushBufferWithFlags:0];
        if (!nvmtl_emit_zcull_end([self ensurePushSpaceDwords:NVMTL_ZCULL_END_DWORDS], store)) {
            [self markPushBufferError];
            return;
        }
        [self flushPushBufferWithFlags:kNVGpfifoOptionalZcull];
        if (store) {
            z.active = false;
            z.stored = true;
#ifdef DEBUG
            if (_generation->captureTransitions)
                ++_generation->zcullStores;
#endif
            return;
        }
    }
    z = NVMTLZcullState {};
}

- (BOOL)beginRenderEncodingWithDwords:(size_t)dwords directClear:(BOOL)directClear {
    auto *pb = [self reserveEncoderSpace:dwords];
    if (!pb)
        return NO;
    if (_generation->hasEncodedWork) {
        const bool blit = _generation->lastEncoderKind == NVMTLEncoderKind::Blit;
        if (blit && !nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb))
            return NO;
        const bool producer = blit ? !_generation->usedNonCopyEngine
                                   : _generation->lastEncoderKind == NVMTLEncoderKind::Render && _generation->clearOnly;
        // The reserved pass header invalidates the GR texture cache before clears and any late-bound draw.
        const bool scoped = directClear &&
                            producer &&
                            _generation->fenceOps.empty() &&
                            _generation->pendingGpfifo.empty() &&
                            _generation->packets.empty();
        if (!nvmtl_emit_render_transition(pb, scoped))
            return NO;
#ifdef DEBUG
        if (_generation->captureTransitions) {
            _generation->scopedTransitions += scoped;
            _generation->fullTransitions += !scoped;
        }
#endif
    }
    _generation->clearOnly = directClear;
    _generation->computeHazardState.resetAll();
    _generation->hasEncodedWork = YES;
    _generation->usedNonCopyEngine = YES;
    _generation->usedGraphicsEngine = YES;
    _generation->lastEncoderKind = NVMTLEncoderKind::Render;
    return YES;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    if (![self canCreateEncoder])
        return nil;
    NVMTLRenderCommandEncoder *enc = [[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                                                   descriptor:renderPassDescriptor];
    return [self activateEncoder:enc];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (BOOL)beginComputeEncodingWithDispatchType:(MTLDispatchType)dispatchType dwords:(size_t)dwords {
    if (_generation->segment.zcull.root)
        [self finishZcullWithStore:NO];
    auto *pb = [self reserveEncoderSpace:dwords];
    if (!pb)
        return NO;
    if (_generation->lastEncoderKind == NVMTLEncoderKind::Compute) {
        auto &hazards = _generation->computeHazardState;
        if (hazards.hasDispatched && (dispatchType == MTLDispatchTypeConcurrent || hazards.anyUnknownWrite)) {
            const bool invTex = hazards.wroteAnyTex || hazards.anyUnknownWrite;
            const bool invConst = hazards.dirtyConstUnknown || !hazards.dirtyConstBufRanges.empty();
            if (!nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, invTex, invConst))
                return NO;
            hazards.resetAfterBarrier(invConst);
        }
    } else if (_generation->hasEncodedWork) {
        if (_generation->lastEncoderKind == NVMTLEncoderKind::Blit) {
            if (!nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb) ||
                !nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, true, true, true))
                return NO;
        } else if (!nvmtl_emit_barrier(_nvDevice.hwInfo, pb)) {
            return NO;
        }
        _generation->computeHazardState.resetAll();
    }
    _generation->hasEncodedWork = YES;
    _generation->usedNonCopyEngine = YES;
    _generation->lastEncoderKind = NVMTLEncoderKind::Compute;
    return YES;
}

- (nullable id<MTLComputeCommandEncoder>)computeEncoderWithType:(MTLDispatchType)dispatchType
                                                     descriptor:(nullable MTLComputePassDescriptor *)descriptor {
    if (![self canCreateEncoder])
        return nil;
    NVMTLComputeCommandEncoder *enc =
        [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self
                                                     dispatchType:descriptor ? descriptor.dispatchType : dispatchType
                                                       descriptor:descriptor];
    return [self activateEncoder:enc];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    return [self computeEncoderWithType:dispatchType descriptor:nil];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor {
    return [self computeEncoderWithType:MTLDispatchTypeSerial descriptor:computePassDescriptor];
}

- (BOOL)beginBlitEncodingWithDwords:(size_t)dwords {
    if (_generation->segment.zcull.root)
        [self finishZcullWithStore:NO];
    auto *pb = [self reserveEncoderSpace:dwords];
    if (!pb)
        return NO;
    if (_generation->hasEncodedWork) {
        if (_generation->lastEncoderKind == NVMTLEncoderKind::Blit) {
            if (!nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb))
                return NO;
        } else if (_generation->lastEncoderKind == NVMTLEncoderKind::Compute) {
            if (!nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false))
                return NO;
        } else if (!nvmtl_emit_barrier(_nvDevice.hwInfo, pb)) {
            return NO;
        }
    }
    _generation->computeHazardState.resetAll();
    _generation->hasEncodedWork = YES;
    _generation->lastEncoderKind = NVMTLEncoderKind::Blit;
    return YES;
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return [self blitCommandEncoderWithDescriptor:nil];
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor {
    if (![self canCreateEncoder])
        return nil;
    NVMTLBlitCommandEncoder *enc = [[NVMTLBlitCommandEncoder alloc] initWithCommandBuffer:self
                                                                               descriptor:blitPassDescriptor];
    return [self activateEncoder:enc];
}

- (nullable id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor {
    if (![self canCreateEncoder])
        return nil;
    if (!renderPassDescriptor) {
        return nil;
    }
    NVMTLParallelRenderCommandEncoder *enc =
        [[NVMTLParallelRenderCommandEncoder alloc] initWithCommandBuffer:self
                                                    renderPassDescriptor:renderPassDescriptor];
    return [self activateEncoder:enc];
}

- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder {
    return nil;
}

- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoderWithDescriptor:
    (MTLResourceStatePassDescriptor *)descriptor {
    return nil;
}

- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder {
    return nil;
}

- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:
    (MTLAccelerationStructurePassDescriptor *)descriptor {
    return nil;
}

+ (void)initialize {
    if (self != [NVMTLCommandBuffer class])
        return;
    Method commit = class_getInstanceMethod(objc_lookUpClass("_MTLCommandBuffer"), @selector(commit));
    Dl_info info {};
    if (commit && dladdr(reinterpret_cast<const void *>(method_getImplementation(commit)), &info))
        NVMTLNativeCall::metalImage = info.dli_fbase;

    const NVMTLCommandHook commandHooks[] {
        {@selector(progressTrackingBlitCommandEncoder), @selector(nv_progressTrackingBlitCommandEncoder), true},
        {@selector(progressTrackingComputeCommandEncoder), @selector(nv_progressTrackingComputeCommandEncoder), true},
        {@selector(progressTrackingRenderCommandEncoder), @selector(nv_progressTrackingRenderCommandEncoder), true},
        {@selector(commitEncoder), @selector(nv_commitEncoder)},
        {@selector(setProtectionOptions:), @selector(nv_setProtectionOptions:)},
        {@selector(_debugBytes:length:output_type:), @selector(nv__debugBytes:length:output_type:)},
        {@selector(encodeSubmitSleepMS:), @selector(nv_encodeSubmitSleepMS:)},
        {@selector(encodeSignalEvent:value:), @selector(nv_encodeSignalEvent:value:)},
        {@selector(encodeWaitForEvent:value:), @selector(nv_encodeWaitForEvent:value:)},
        {@selector(encodeWaitForEvent:value:timeout:), @selector(nv_encodeWaitForEvent:value:timeout:)},
        {@selector(encodeConditionalAbortEvent:), @selector(nv_encodeConditionalAbortEvent:)},
        {@selector(setSegmentListLockedPeerIndex:), @selector(nv_setSegmentListLockedPeerIndex:)},
        {@selector(_encodePurgedResources), @selector(nv__encodePurgedResources)},
        {@selector(kernelCommandCollectTimeStamp), @selector(nv_kernelCommandCollectTimeStamp)},
        {@selector(_reserveKernelCommandBufferSpace:), @selector(nv__reserveKernelCommandBufferSpace:)},
        {@selector(commitAndWaitUntilSubmitted), @selector(nv_commitAndWaitUntilSubmitted), true},
        {@selector(commitAndHold), @selector(nv_commitAndHold), true},
        {@selector(commitWithDeadline:), @selector(nv_commitWithDeadline:), true},
        {@selector(commitAndWaitUntilSubmittedWithDeadline:),
         @selector(nv_commitAndWaitUntilSubmittedWithDeadline:),
         true},
        {@selector(addSynchronizationNotification:), @selector(nv_addSynchronizationNotification:), true},
        {@selector(addPurgedResource:), @selector(nv_addPurgedResource:)},
        {@selector(addPurgedHeap:), @selector(nv_addPurgedHeap:)},
        {@selector(commitAndReset), @selector(nv_commitAndReset)},
        {@selector(presentDrawable:options:), @selector(nv_presentDrawable:options:), true},
    };

    Class base = class_getSuperclass(self);
    for (const auto &hook : commandHooks) {
        Method native = class_getInstanceMethod(base, hook.selector);
        Method wrapper = class_getInstanceMethod(self, hook.wrapper);
        Method inherited = class_getInstanceMethod(class_getSuperclass(base), hook.selector);
        if (!native ||
            !wrapper ||
            (!hook.allowInherited &&
             inherited &&
             method_getImplementation(native) == method_getImplementation(inherited)) ||
            strcmp(method_getTypeEncoding(native), method_getTypeEncoding(wrapper)) ||
            !class_addMethod(self, hook.selector, method_getImplementation(wrapper), method_getTypeEncoding(native)))
            unsupportedCommands.push_back(hook.selector);
    }
}

+ (BOOL)instancesRespondToSelector:(SEL)selector {
    return supportsCommand(selector) && [super instancesRespondToSelector:selector];
}

- (BOOL)respondsToSelector:(SEL)selector {
    return supportsCommand(selector) && [super respondsToSelector:selector];
}

- (nullable id<MTLBlitCommandEncoder>)nv_progressTrackingBlitCommandEncoder {
    return [self canCreateEncoder] ? [super progressTrackingBlitCommandEncoder] : nil;
}

- (nullable id<MTLComputeCommandEncoder>)nv_progressTrackingComputeCommandEncoder {
    return [self canCreateEncoder] ? [super progressTrackingComputeCommandEncoder] : nil;
}

- (nullable id<MTLRenderCommandEncoder>)nv_progressTrackingRenderCommandEncoder {
    return [self canCreateEncoder] ? [super progressTrackingRenderCommandEncoder] : nil;
}

- (void)finishVendorEncoder:(id)encoder {
    if (_generation->liveEncoder == encoder)
        _generation->liveEncoder = nil;
}

- (BOOL)closeVendorSegment {
    if (_generation->liveEncoder)
        _generation->pbOverflowError = YES;
    _generation->clearOnly = false;
    [self flushPendingGpfifoToStorage];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    _generation->computeHazardState.resetAll();
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (_generation->storage && _generation->storage != storage) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    return YES;
}

- (void)nv_commitEncoder {
    if (![self nv_isRecording] || ![self closeVendorSegment])
        return;
    [super commitEncoder];
}

- (BOOL)prepareKernelWriter {
    if (![self nv_isRecording] || ![self closeVendorSegment])
        return NO;
    // Pointer-only storage needs the native reservation result to relocate earlier packets.
    if (_generation->packetBase && ![self respondsToSelector:@selector(_reserveKernelCommandBufferSpace:)]) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    return YES;
}

- (void)nv_setProtectionOptions:(NSUInteger)options {
    if (![self prepareKernelWriter])
        return;
    [super setProtectionOptions:options];
}

- (void)nv__debugBytes:(const char *)bytes length:(NSUInteger)length output_type:(unsigned int)type {
    if (![self prepareKernelWriter])
        return;
    [super _debugBytes:bytes length:length output_type:type];
}

- (void)nv_encodeSubmitSleepMS:(unsigned int)milliseconds {
    if (![self prepareKernelWriter])
        return;
    [super encodeSubmitSleepMS:milliseconds];
}

- (void)nv_encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (![self prepareKernelWriter])
        return;
    [super encodeSignalEvent:event value:value];
}

- (void)nv_encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (![self prepareKernelWriter])
        return;
    [super encodeWaitForEvent:event value:value];
}

- (void)nv_encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout {
    if (![self prepareKernelWriter])
        return;
    [super encodeWaitForEvent:event value:value timeout:timeout];
}

- (void)nv_encodeConditionalAbortEvent:(id<MTLEvent>)event {
    if (![self prepareKernelWriter])
        return;
    [super encodeConditionalAbortEvent:event];
}

- (void)nv_setSegmentListLockedPeerIndex:(unsigned int)index {
    if (![self prepareKernelWriter])
        return;
    [super setSegmentListLockedPeerIndex:index];
}

- (void)nv_addPurgedResource:(id)resource {
    if ([self nv_isRecording]) {
        [super addPurgedResource:resource];
        _generation->pendingPurge = true;
    }
}

- (void)nv_addPurgedHeap:(id)heap {
    if ([self nv_isRecording] && [heap isKindOfClass:[MTLIOAccelHeap class]]) {
        [super addPurgedHeap:heap];
        _generation->pendingPurge = true;
    }
}

- (void)nv__encodePurgedResources {
    if (![self prepareKernelWriter])
        return;
    _generation->pendingPurge = false;
    [super _encodePurgedResources];
}

- (void)nv_kernelCommandCollectTimeStamp {
    if (![self nv_isRecording] && !NVMTLNativeCall::consume(self, NVMTLNativeCall::Kind::Timestamp))
        return;
    if (![self closeVendorSegment] || ![self ensureKernelRoom:sizeof(NVMTLTimestampCommand)]) {
        _generation->pbOverflowError = YES;
        return;
    }
    [super kernelCommandCollectTimeStamp];
}

- (void)enqueue {
    if ([self nv_isRecording])
        [super enqueue];
}

- (BOOL)nv_commitAndWaitUntilSubmitted {
    return [self nv_isRecording] && [super commitAndWaitUntilSubmitted];
}

- (void)nv_commitAndHold {
    if ([self nv_isRecording])
        [super commitAndHold];
}

- (void)nv_commitWithDeadline:(uint64_t)deadline {
    if ([self nv_isRecording])
        [super commitWithDeadline:deadline];
}

- (BOOL)nv_commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline {
    return [self nv_isRecording] && [super commitAndWaitUntilSubmittedWithDeadline:deadline];
}

- (void)pushDebugGroup:(NSString *)string {
    if ([self nv_isRecording])
        [super pushDebugGroup:string];
}

- (void)popDebugGroup {
    if ([self nv_isRecording])
        [super popDebugGroup];
}

- (void)nv_addSynchronizationNotification:(BOOL (^)(id, const void *))notification {
    if ([self nv_isRecording])
        [super addSynchronizationNotification:notification];
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if ([self nv_isRecording])
        [super addCompletedHandler:block];
}

- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (![self nv_isRecording]) {
        if (_generation &&
            _generation->phase == NVMTLGenerationPhase::Preparing &&
            NVMTLNativeCall::consume(self, NVMTLNativeCall::Kind::Presentation, block))
            [super addScheduledHandler:block];
        return;
    }
    if (_generation->pendingScheduledEvents.empty()) {
        [super addScheduledHandler:block];
        return;
    }
    NVMTLScheduledEvent event {NVMTLScheduledEvent::Kind::Handler, nil, 0, nil, block};
    if (!appendCommandRecord(_generation->pendingScheduledEvents, std::move(event)))
        _generation->pbOverflowError = YES;
}

- (void)recordPresentation:(NVMTLScheduledEvent)event {
    if (![self nv_isRecording])
        return;
    if (!NVMTLNativeCall::metalImage) {
        _generation->pbOverflowError = YES;
        return;
    }
    [self flushPendingGpfifoToStorage];
    if (!appendCommandRecord(_generation->pendingScheduledEvents, std::move(event)))
        _generation->pbOverflowError = YES;
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    [self recordPresentation:NVMTLScheduledEvent {NVMTLScheduledEvent::Kind::Immediate, drawable, 0, nil, nil}];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time {
    [self recordPresentation:NVMTLScheduledEvent {NVMTLScheduledEvent::Kind::AtTime, drawable, time, nil, nil}];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    [self recordPresentation:NVMTLScheduledEvent {
                                 NVMTLScheduledEvent::Kind::AfterMinimumDuration, drawable, duration, nil, nil}];
}

- (void)nv_presentDrawable:(id<MTLDrawable>)drawable options:(id)options {
    auto *call = NVMTLNativeCall::current;
    // On x86_64 objc_msgSend tail-jumps to the IMP, preserving the caller of the options remap.
    if (call &&
        call->buffer == self &&
        drawable &&
        call->remap == drawable &&
        NVMTLNativeCall::fromMetal(__builtin_return_address(0))) {
        call->remap = nil;
        [super presentDrawable:drawable options:options];
        return;
    }
    if ([self nv_isRecording])
        [self recordPresentation:NVMTLScheduledEvent {
                                     NVMTLScheduledEvent::Kind::Options, drawable, 0, [options copy], nil}];
}

- (void)replayScheduledEvents {
    // Native presentation handlers retain the buffer. Defer the FIFO suffix until commit.
    using Kind = NVMTLScheduledEvent::Kind;
    for (const auto &event : _generation->pendingScheduledEvents) {
        const auto operation =
            event.kind == Kind::Handler ? NVMTLNativeCall::Kind::None : NVMTLNativeCall::Kind::Presentation;
        NVMTLNativeCall call(self, operation, event.kind == Kind::Options ? nil : event.drawable);
        switch (event.kind) {
        case Kind::Immediate:
            [super presentDrawable:event.drawable];
            break;
        case Kind::AtTime:
            [super presentDrawable:event.drawable atTime:event.time];
            break;
        case Kind::AfterMinimumDuration:
            [super presentDrawable:event.drawable afterMinimumDuration:event.time];
            break;
        case Kind::Options:
            [super presentDrawable:event.drawable options:event.options];
            break;
        case Kind::Handler:
            [super addScheduledHandler:event.handler];
            break;
        }
    }
    _generation->pendingScheduledEvents.clear();
}

- (BOOL)prepareForCommitOnce {
    if (!_generation)
        return NO;
    if (_generation->phase == NVMTLGenerationPhase::Prepared)
        return YES;
    NVMTLGenerationPhase recording = NVMTLGenerationPhase::Recording;
    if (!_generation->phase.compare_exchange_strong(recording, NVMTLGenerationPhase::Preparing))
        return NO;
    if (!_generation->storage)
        _generation->storage = resolveCmdBufStorage(self);
    if (!_generation->pendingScheduledEvents.empty())
        [self replayScheduledEvents];
    [self closeVendorSegment];
    // Drain the native purge list before admission so commit callbacks cannot reserve storage.
    if (_generation->pendingPurge) {
        _generation->pendingPurge = false;
        NVMTLNativeCall call(self, NVMTLNativeCall::Kind::PurgeReservation);
        [super _encodePurgedResources];
    }
    if (_nvDevice && !_generation->countedInFlight.exchange(true, std::memory_order_acq_rel))
        [_nvDevice commandBufferDidCommit];
    __builtin_ia32_sfence();
    std::atomic_thread_fence(std::memory_order_release);
    _generation->phase = NVMTLGenerationPhase::Prepared;
    return YES;
}

- (void)failReset {
    _generation->failure =
        [NSError errorWithDomain:MTLCommandBufferErrorDomain
                            code:MTLCommandBufferErrorInternal
                        userInfo:@{NSLocalizedDescriptionKey : @"Failed to reset GPU command buffer"}];
    _generation->phase = NVMTLGenerationPhase::Failed;
}

- (void)nv_commitAndReset {
    if (![self nv_isRecording])
        return;
    // Metal's synchronous reset requires a debug semaphore and detaches presentation handlers.
    if (!_nvSynchronousDebugMode || !_generation->pendingScheduledEvents.empty()) {
        [self commit];
        [self waitUntilCompleted];
        return;
    }

    if (![self prepareForCommitOnce])
        return;
    std::shared_ptr<NVMTLResetCompletion> reset;
    try {
        reset = std::make_shared<NVMTLResetCompletion>();
    } catch (const std::bad_alloc &) {
        _generation->pbOverflowError = YES;
    }
    // Both native reset and its nested commit can append a profiling timestamp.
    const bool profiling = [self respondsToSelector:@selector(isProfilingEnabled)] && [self isProfilingEnabled];
    if (profiling && ![self ensureKernelRoom:2 * sizeof(NVMTLTimestampCommand)])
        _generation->pbOverflowError = YES;
    // Freeze admission before entering Metal's success-only reset. Later IDs stay outside the GPU table.
    NVMTLSubmissionState candidate {};
    if (!reset || ![self prepareSubmission:candidate]) {
        _generation->pbOverflowError = YES;
        [self commit];
        [self waitUntilCompleted];
        [self failReset];
        return;
    }
    // Reset has published the prefix. Native tail writers can now relocate it without further patches.
    _generation->packetBase = 0;
    reset->generation = _generation->number;
    std::atomic_store(&_generation->resetCompletion, reset);
    {
        NVMTLNativeCall call(self, profiling ? NVMTLNativeCall::Kind::Timestamp : NVMTLNativeCall::Kind::None);
        [super commitAndReset];
    }
    auto *storage = resolveCmdBufStorage(self);
    NVMTLKernelCursor cursor {};
    if (_generation->phase != NVMTLGenerationPhase::Retired ||
        dispatch_group_wait(reset->teardown, DISPATCH_TIME_NOW) ||
        !reset->completed ||
        !storage ||
        !readCursor(self, cursor) ||
        (cursor.hasStart && cursor.start != cursor.current)) {
        [self failReset];
        return;
    }
    std::atomic_store(&_generation->resetCompletion, std::shared_ptr<NVMTLResetCompletion> {});
    [self armGeneration:storage];
}

- (void)commit {
    NVMTLGenerationPhase prepared = NVMTLGenerationPhase::Prepared;
    if (![self prepareForCommitOnce] ||
        !_generation->phase.compare_exchange_strong(prepared, NVMTLGenerationPhase::Submitted))
        return;
    const bool profiling = [self respondsToSelector:@selector(isProfilingEnabled)] && [self isProfilingEnabled];
    NVMTLNativeCall call(self, profiling ? NVMTLNativeCall::Kind::Timestamp : NVMTLNativeCall::Kind::None);
    [super commit];
}

@end
