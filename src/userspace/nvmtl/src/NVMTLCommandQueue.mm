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
#include <set>
#include <utility>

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

static bool extractResourceInfo(id resource, NVIOAccelResourceInfo &info) {
    const uint32_t resId = extractResourceId(resource);
    if (!resId)
        return false;
    auto *res = static_cast<MTLIOAccelResource *>(resource);
    const uint64_t size = [res respondsToSelector:@selector(resourceSize)] ? [res resourceSize] : [res allocatedSize];
    IOSurfaceRef surface = [res respondsToSelector:@selector(iosurface)] ? [res iosurface] : nullptr;
    info.iosurface = surface;
    info.resourceSize = size & 0x00FFFFFFFFFFFFFFull;
    info.resourceID = resId;
    return true;
}

static size_t alignUpQueue(size_t val, size_t align) { return (val + align - 1u) & ~(align - 1u); }

struct NVMTLSlmAllocation {
    NVMTLBuffer *buffer;
    uint64_t gpuVa;
    uint64_t sizeBytes;
    uint64_t bytesPerTpc;
    uint32_t bytesPerWarp;
};

struct NVMTLChannelField {
    uint64_t generation;
    uint64_t pending;
    bool valid;

    bool matches(uint64_t current) const { return valid && generation == current; }
};

struct NVMTLChannelState {
    uint64_t submittedSequence;
    NVMTLChannelField init, shader, tic, tsc;

    void invalidateThrough(uint64_t sequence) {
        if (submittedSequence <= sequence || (init.pending && init.pending <= sequence)) {
            *this = NVMTLChannelState {};
            return;
        }
        for (auto *field : {&shader, &tic, &tsc}) {
            if (field->pending && field->pending <= sequence)
                *field = NVMTLChannelField {};
        }
    }
};

struct NVMTLSubmissionState {
    uint64_t sequence;
    bool usedGraphics;
    bool graphicsOnly;
    bool usesComputeScratch;
    bool updatesChannel;
    NVMTLChannelState graphics;
    NVMTLChannelState compute;
};

@interface NVMTLFence (Submission)
- (BOOL)hasPendingProducerForUse:(const NVMTLFenceUse &)use queue:(NVMTLCommandQueue *)queue;
@end

@interface NVMTLCommandBuffer ()
@property(nonatomic, strong) NVMTLCommandBuffer *nextRejected;
- (void)rejectSubmission;
- (BOOL)hasFenceOperations __attribute__((objc_direct));
- (void)waitForFenceProducers __attribute__((objc_direct));
- (void)patchFenceOperations __attribute__((objc_direct));
- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue
                                        candidate:(NVMTLSubmissionState &)candidate;
@end

struct NVMTLPacketPrefix {
    NVMTLKernelCmdHeader header;
    uint32_t operand;
    uint32_t flags;
};

static constexpr size_t kInlineSubmitEntries = 4;

template <typename T, size_t Capacity = kInlineSubmitEntries> struct NVMTLSubmitBuffer {
    T local[Capacity] {};
    std::vector<T> spill;

    explicit NVMTLSubmitBuffer(size_t count) : spill(count > Capacity ? count : 0) {}

    T *data() { return spill.empty() ? local : spill.data(); }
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
    bool selectsRenderTemplates;
};

static bool validatePendingPackets(const uint8_t *start,
                                   size_t bytes,
                                   const std::vector<NVMTLPendingPacket> &packets,
                                   size_t &prologueCount) {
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
            if (packet.prologue.valid)
                ++prologueCount;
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
            uint32_t packetFlags = flags;
            if (packet.prologue.valid)
                flags &= ~NVMTL_SUBMIT_FLAG_INIT_CHANNEL;
            else
                packetFlags &= ~NVMTL_SUBMIT_FLAG_INIT_CHANNEL;
            memcpy(dst + offsetof(NVMTLPacketPrefix, flags), &packetFlags, sizeof(packetFlags));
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
    NSUInteger _computeScratchInFlight;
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
    // The legacy initializer has no way to preserve a shader log destination.
    if (descriptor.logState)
        return nil;
    return [self initWithDevice:device maxCommandBufferCount:descriptor.maxCommandBufferCount];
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
                        generation:(uint64_t)generation
                           scratch:(const NVMTLSlmAllocation &)slm
                usedGraphicsEngine:(BOOL)usedGraphicsEngine
                          outEntry:(NVMTLGpfifoWireEntry *)outEntry {
    if (!outEntry || !slice.valid || !slice.cpuPtr || slice.gpuVa == 0u) {
        return NO;
    }

    NVMTLPushBuf prologue {};
    nvmtl_push_init(&prologue, static_cast<uint32_t *>(slice.cpuPtr), slice.size / sizeof(uint32_t), slice.gpuVa);

    candidate.usedGraphics |= usedGraphicsEngine;
    const bool isComputeOnly = !candidate.usedGraphics;
    auto &state = isComputeOnly ? candidate.compute : candidate.graphics;
    const uint64_t devShaderGen = _nvDevice.shaderSlabGeneration;
    const uint64_t devTicGen = _nvDevice.ticPoolGeneration;
    const uint64_t devTscGen = _nvDevice.tscPoolGeneration;
    const bool needInit = !state.init.matches(generation);
    const bool needIcache = needInit || !state.shader.matches(devShaderGen);
    const bool needTic = needInit || !state.tic.matches(devTicGen);
    const bool needTsc = needInit || !state.tsc.matches(devTscGen);
    const bool updatesChannel = needIcache || needTic || needTsc;
    if (needInit && ![_nvDevice emitChannelInit:&prologue computeOnly:isComputeOnly])
        return NO;
    // A fallback channel can switch queues between segments, invalidating queue-local scratch state.
    if (slm.buffer) {
        bool slmOk;
        if (isComputeOnly) {
            slmOk =
                nvmtl_emit_slm_state_compute(_nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc);
        } else if (candidate.graphicsOnly && state.submittedSequence && !updatesChannel && !_computeScratchInFlight) {
            slmOk =
                nvmtl_emit_slm_state_graphics(_nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerWarp);
        } else {
            slmOk = nvmtl_emit_slm_state(
                _nvDevice.hwInfo, &prologue, slm.gpuVa, slm.sizeBytes, slm.bytesPerTpc, slm.bytesPerWarp);
        }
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

    candidate.updatesChannel |= updatesChannel;
    if (needInit) {
        state.submittedSequence = 0;
        state.init = NVMTLChannelField {generation, candidate.sequence, true};
    }
    if (needIcache)
        state.shader = NVMTLChannelField {devShaderGen, candidate.sequence, true};
    if (needTic)
        state.tic = NVMTLChannelField {devTicGen, candidate.sequence, true};
    if (needTsc)
        state.tsc = NVMTLChannelField {devTscGen, candidate.sequence, true};
    outEntry->gpu_va = slice.gpuVa;
    outEntry->dword_count = static_cast<uint32_t>(dw);
    outEntry->flags = 0u;
    return YES;
}

- (void)promoteSubmissionLocked:(const NVMTLSubmissionState &)candidate {
    if (candidate.sequence <= _invalidatedSequence)
        return;
    const auto &channel = candidate.usedGraphics ? candidate.graphics : candidate.compute;
    auto &submitted = candidate.usedGraphics ? _channelState.graphics : _channelState.compute;
    if (!channel.init.matches(_nvDevice.channelInitGeneration) || candidate.sequence <= submitted.submittedSequence)
        return;
    // A deferred completion cannot restore inherited state that failed while it was in flight.
    if (channel.init.pending != candidate.sequence && !submitted.init.matches(channel.init.generation))
        return;
    for (auto field :
         {&NVMTLChannelState::init, &NVMTLChannelState::shader, &NVMTLChannelState::tic, &NVMTLChannelState::tsc}) {
        if ((channel.*field).pending == candidate.sequence)
            submitted.*field = channel.*field;
    }
    submitted.submittedSequence = candidate.sequence;
    _channelState.usedGraphics |= candidate.usedGraphics;
}

- (void)acceptSubmissionLocked:(const NVMTLSubmissionState &)candidate deferPromotion:(bool)defer {
    if (candidate.usesComputeScratch)
        ++_computeScratchInFlight;
    if (!defer)
        [self promoteSubmissionLocked:candidate];
}

- (void)completeSubmission:(const NVMTLSubmissionState &)candidate success:(BOOL)success retired:(BOOL)retired {
    std::lock_guard<std::mutex> lock(_queueLock);
    // Schedule errors invalidate the channel before the completion callback retires scratch.
    if (retired && candidate.usesComputeScratch)
        --_computeScratchInFlight;
    if (success) {
        if (!candidate.updatesChannel)
            return;
        [self promoteSubmissionLocked:candidate];
        auto &channel = candidate.usedGraphics ? _channelState.graphics : _channelState.compute;
        // Only the command that actually emitted a field can confirm it.
        for (auto *field : {&channel.init, &channel.shader, &channel.tic, &channel.tsc}) {
            if (field->pending == candidate.sequence)
                field->pending = 0;
        }
        return;
    }
    if (candidate.sequence <= _invalidatedSequence)
        return;
    _invalidatedSequence = candidate.sequence;
    _channelState.graphics.invalidateThrough(_invalidatedSequence);
    _channelState.compute.invalidateThrough(_invalidatedSequence);
    _channelState.usedGraphics = _channelState.graphics.init.valid;
}

- (void)forwardPreparedCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)buffers count:(NSUInteger)count {
    NSUInteger first = 0;
    for (NSUInteger i = 0; i < count; ++i) {
        if (![buffers[i] isKindOfClass:[NVMTLCommandBuffer class]])
            continue;
        auto *buffer = static_cast<NVMTLCommandBuffer *>(buffers[i]);
        if (![buffer hasFenceOperations])
            continue;
        // A later wait can depend on another queue consuming this prefix.
        if (i > first)
            [super submitCommandBuffers:buffers + first count:i - first];
        auto &order = [_nvDevice fenceOrder];
        [buffer waitForFenceProducers];
        {
            // A consumer observing publication still has to acquire this lock after native submission.
            std::lock_guard<std::mutex> lock(order.submissions);
            [buffer patchFenceOperations];
            __builtin_ia32_sfence();
            std::atomic_thread_fence(std::memory_order_release);
            [super submitCommandBuffers:buffers + i count:1];
        }
        order.forwarded.notify_all();
        first = i + 1;
    }
    if (first < count)
        [super submitCommandBuffers:buffers + first count:count - first];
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

struct alignas(16) NVMTLComputeTemplateRange {
    uint64_t base;
    uint64_t bytes;
};

struct NVMTLComputeAdmission {
    uint64_t ranges;
    uint32_t count;
    uint32_t strideMask;
    uint64_t error;
};
static_assert(offsetof(NVMTLComputeAdmission, error) == sizeof(NVMTLComputeTemplateRange));

struct NVMTLRecordedSegment {
    struct Resource {
        NVIOAccelResourceInfo info;
        uint32_t usage;
    };
    struct Packet {
        std::vector<uint8_t> bytes;
        NVMTLGpuSlabAlloc prologue;
    };
    uint32_t slmBytesPerLane;
    uint32_t crsBytesPerWarp;
    NVMTLGpuSlabAlloc computeAdmission;
    std::vector<NVMTLPteRequirement> pteRequirements;
    std::vector<NVAirIcbRenderPrepParams *> templateDemand;
    std::vector<Resource> resources;
    std::vector<Packet> packets;
};

struct NVMTLBoundary {
    enum class Kind : uint8_t { CommitEncoder, Signal, Wait, TimedWait, Abort, Timestamp };
    Kind kind;
    id<MTLEvent> event;
    uint64_t value;
    unsigned timeout;
};

struct NVMTLDeferredSegment {
    NVMTLRecordedSegment segment;
    NVMTLBoundary boundary;
};

struct NVMTLSegmentState : NVMTLRecordedSegment {
    NVMTLSegmentProvider provider;
    bool hasHeaderSelector;
    NVMTLZcullState zcull;
    void *resourceList;
    size_t firstPacket;
    NVMTLTrackedResSlot cache[kNVMTLTrackedResCacheSize];

    bool active() const { return provider != NVMTLSegmentProvider::None; }

    NVMTLRecordedSegment takeRecording() {
        std::fill_n(cache, kNVMTLTrackedResCacheSize, NVMTLTrackedResSlot {});
        return std::exchange(static_cast<NVMTLRecordedSegment &>(*this), {});
    }
};

struct NVMTLSealedSegment {
    size_t firstPacket;
    size_t endPacket;
    NVMTLSlmAllocation scratch;
    NVMTLRenderTemplateFrontier frontier;
    NVMTLGpuSlabAlloc admitted;
    std::vector<NVAirIcbRenderPrepParams *> templateDemand;
};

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

@interface NVMTLDevice (Retirement)
- (void)recycleTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs completingCommandBuffer:(BOOL)counted;
@end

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
        [device recycleTransientSlabs:slabs completingCommandBuffer:counted];
        [slabs removeAllObjects];
        for (uint32_t slot : tics)
            [device freeTicSlots:slot count:1];
        for (uint32_t slot : tscs)
            [device freeTscSlot:slot];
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

struct NVMTLCommandGeneration {
    NVMTLSubmissionState submission {};
    std::atomic<NVMTLGenerationPhase> phase;
    uint64_t number;
    std::shared_ptr<NVMTLResetCompletion> resetCompletion;
    MTLIOAccelCommandBufferStorage *storage;
    NVMTLSegmentState segment;
    std::vector<NVMTLDeferredSegment> deferredSegments;
    std::vector<NVMTLSealedSegment> sealedSegments;
    __weak id liveEncoder;
    BOOL hasEncodedWork;
    BOOL usedGraphicsEngine;
    BOOL usedFragmentInterlock;
    BOOL usedComputeEngine;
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
    NVMTLGpuSlabAlloc admittedTemplates;
    NVMTLGpuSlabAlloc admissionError;
    NSUInteger admissionSlab;
    NSUInteger curSlabIndex;
    std::vector<NVMTLPendingPacket> packets;
    std::vector<NVMTLFenceOp> fenceOps;
    bool requiresPteAdmission;
    std::set<NVMTLTexture *> compressedTextures;
    std::map<NVMTLFence *, NVMTLFenceUse> fences;
    bool enqueued;
    bool fencesPending;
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
    const NVMTLScheduledEvent *replaying;
    bool reserveNativeCommand;
    bool collectTimestamp;
    bool pendingPurge;
    NSError *failure;

    bool usedNonCopyEngine() const { return usedGraphicsEngine || usedComputeEngine; }
};

@implementation NVMTLCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLCommandQueue *_nvQueue;
    BOOL _retainedRefs;
    BOOL _nvSynchronousDebugMode;
    std::mutex _releaseLock;
    std::optional<NVMTLCommandGeneration> _generation;
}

- (BOOL)respondsToSelector:(SEL)selector {
    if (selector == @selector(encodeWaitForEvent:value:timeout:) || selector == @selector(presentDrawable:options:))
        return [MTLIOAccelCommandBuffer instancesRespondToSelector:selector];
    return [super respondsToSelector:selector];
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

- (void)cancelFenceOperations {
    if (!_generation->fencesPending)
        return;
    auto &order = [_nvDevice fenceOrder];
    {
        std::lock_guard<std::mutex> lock(order.commits);
        for (const auto &[fence, use] : _generation->fences)
            [fence rejectUse:use];
        _generation->fencesPending = false;
    }
    order.forwarded.notify_all();
}

- (void)rejectSubmission {
    _generation->pbOverflowError = YES;
    _generation->phase = NVMTLGenerationPhase::Rejected;
    [self cancelFenceOperations];
}

- (void)registerFenceOperationsFrom:(size_t)first {
    const auto &ops = _generation->fenceOps;
    if (first == ops.size() || _generation->pbOverflowError || _generation->computePipelineError)
        return;
    auto &order = [_nvDevice fenceOrder];
    try {
        std::lock_guard<std::mutex> lock(order.commits);
        _generation->fencesPending = true;
        for (size_t i = first; i < ops.size(); ++i) {
            const auto &op = ops[i];
            auto &use = _generation->fences[op.fence];
            if (use.update || (use.waitsForPrior && !op.releaseStages))
                continue;
            if (op.releaseStages)
                use.update = std::make_shared<NVMTLFenceProducer>();
            else
                use.waitsForPrior = true;
            [op.fence commitUse:use queue:_nvQueue];
        }
    } catch (const std::bad_alloc &) {
        [self cancelFenceOperations];
        _generation->fences.clear();
        _generation->pbOverflowError = YES;
    }
}

- (void)keepSampler:(id<MTLSamplerState>)sampler {
    if (_retainedRefs && sampler && _generation->retainedObjects.lastObject != sampler)
        [_generation->retainedObjects addObject:sampler];
}
- (nullable NVMTLFenceOp *)recordFenceOperation:(const NVMTLFenceOp &)op {
    if (![self canCreateEncoder])
        return nullptr;
    if (op.fence.device != _nvDevice) {
        _generation->pbOverflowError = YES;
        return nullptr;
    }
    [self trackResource:op.fence.semBackingBuffer access:op.releaseStages ? kNVMTLResAccessWrite : kNVMTLResAccessRead];
    // The operation owns the semaphore slot through retirement, including on unretained command buffers.
    if (_generation->pbOverflowError || !appendCommandRecord(_generation->fenceOps, op)) {
        _generation->pbOverflowError = YES;
        return nullptr;
    }
    if (_generation->enqueued) {
        [self registerFenceOperationsFrom:_generation->fenceOps.size() - 1];
        if (_generation->pbOverflowError)
            return nullptr;
    }
    return &_generation->fenceOps.back();
}

- (BOOL)hasFenceOperations {
    return !_generation->fences.empty();
}

- (void)waitForFenceProducers {
    auto &order = [_nvDevice fenceOrder];
    std::unique_lock<std::mutex> lock(order.commits);
    order.forwarded.wait(lock, [&] {
        for (const auto &[fence, use] : _generation->fences) {
            if (use.waitsForPrior && [fence hasPendingProducerForUse:use queue:_nvQueue])
                return false;
        }
        return true;
    });
}

- (void)patchFenceOperations {
    std::lock_guard<std::mutex> lock([_nvDevice fenceOrder].commits);
    for (const auto &op : _generation->fenceOps) {
        auto &use = _generation->fences.find(op.fence)->second;
        if (op.releaseStages)
            use.signal = NVMTLFenceState {[op.fence reserveSignal], op.releaseStages};
        *op.payload = use.signal.value ? use.signal.value : [op.fence waitValueForUse:use queue:_nvQueue];
    }
    for (const auto &[fence, use] : _generation->fences)
        [fence publishUse:use];
    _generation->fencesPending = false;
}

- (void)retireFenceSignals {
    for (const auto &[fence, use] : _generation->fences) {
        if (use.signal.value)
            [fence retireSignal:use.signal.value];
    }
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
- (void)markUsedComputeEngine {
    _generation->usedComputeEngine = YES;
}
- (void)markUsedGraphicsEngine {
    _generation->usedGraphicsEngine = YES;
}

- (void)markUsedFragmentInterlock {
    _generation->usedFragmentInterlock = YES;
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
    if (_generation->clearOnly && _generation->liveEncoder)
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
    [self cancelFenceOperations];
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
    _generation->admittedTemplates = NVMTLGpuSlabAlloc {};
    _generation->segment = NVMTLSegmentState {};
    return YES;
}

- (void)didScheduleWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error {
    if (error && _generation && _generation->phase == NVMTLGenerationPhase::Submitted) {
        {
            std::lock_guard<std::mutex> lock(_releaseLock);
            if (!_generation->resourcesReleased) {
                _generation->failure = error;
                [self retireFenceSignals];
            }
        }
        [_nvQueue completeSubmission:_generation->submission success:NO retired:NO];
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
    // The completion stamp makes the GPU result visible before the retirement slabs return to the pool.
    if (!effError &&
        _generation->admissionError.valid &&
        *static_cast<const volatile uint32_t *>(_generation->admissionError.cpuPtr)) {
        effError =
            [NSError errorWithDomain:MTLCommandBufferErrorDomain
                                code:MTLCommandBufferErrorInvalidResource
                            userInfo:@{NSLocalizedDescriptionKey : @"Indirect pipeline exceeds registered resources"}];
    }
    if (effError) {
        for (NVMTLTexture *root : _generation->compressedTextures)
            [root invalidateCompressedKind];
    }
    _generation->compressedTextures.clear();
    if (phase == NVMTLGenerationPhase::Submitted) {
        [self retireFenceSignals];
        const auto &submission = _generation->submission;
        if (effError || submission.updatesChannel || submission.usesComputeScratch)
            [_nvQueue completeSubmission:submission success:!effError retired:YES];
    }
    _generation->fences.clear();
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
        _generation->curSlabIndex = slabCount;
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
        [_nvDevice freeTicSlots:slot count:1];
    }
}

- (BOOL)ensureRecordingSegment {
    // Begin proved selector availability. Storage and the native header can still change.
    auto *storage = _generation->segment.active() ? [self commandBufferStorage] : resolveCmdBufStorage(self);
    return [self ensureSegmentBegunWithStorage:storage];
}

- (void)recordRenderTemplateDemand:(NVAirIcbRenderPrepParams *)params {
    if (!params || ![self ensureRecordingSegment]) {
        _generation->pbOverflowError = YES;
        return;
    }
    // A GPU-selected pipeline may be published into resident storage after submission.
    if (_nvDevice.hwInfo->fragment_interlock)
        _generation->usedFragmentInterlock = YES;
    if (!appendCommandRecord(_generation->segment.templateDemand, params))
        _generation->pbOverflowError = YES;
}

- (uint64_t)recordComputeTemplateDemand {
    if (![self ensureRecordingSegment])
        return 0;
    auto &admission = _generation->segment.computeAdmission;
    if (!admission.valid)
        admission = [self allocTransientBytes:sizeof(NVMTLComputeAdmission) align:alignof(NVMTLComputeTemplateRange)];
    return admission.gpuVa;
}

- (void)admitComputeTemplateSlabs:(nullable NSArray<NVMTLBuffer *> *)templates lastBytes:(size_t)lastBytes {
    static_assert(NV_ICB_TEMPLATE_SLAB_BYTES % kNVMTLComputeTemplateStride == 0);
    static_assert((kNVMTLComputeTemplateStride & (kNVMTLComputeTemplateStride - 1)) == 0);
    const auto count = templates.count;
    if (count > UINT32_MAX) {
        _generation->pbOverflowError = YES;
        return;
    }
    NVMTLGpuSlabAlloc ranges {};
    if (count) {
        ranges = [self allocTransientBytes:count * sizeof(NVMTLComputeTemplateRange)
                                     align:alignof(NVMTLComputeTemplateRange)];
        if (!ranges.valid) {
            _generation->pbOverflowError = YES;
            return;
        }
        [self addResourceToActiveSegment:_generation->transientSlabs[_generation->curSlabIndex]
                                  access:kNVMTLResAccessRead];
        auto *dst = static_cast<NVMTLComputeTemplateRange *>(ranges.cpuPtr);
        NVMTLBuffer *last = templates.lastObject;
        for (NVMTLBuffer *slab in templates) {
            [self trackResource:slab access:kNVMTLResAccessRead];
            *dst++ = NVMTLComputeTemplateRange {slab.gpuAddress, slab == last ? lastBytes : NV_ICB_TEMPLATE_SLAB_BYTES};
        }
    }
    auto *admission = static_cast<NVMTLComputeAdmission *>(_generation->segment.computeAdmission.cpuPtr);
    *admission = NVMTLComputeAdmission {
        ranges.gpuVa, static_cast<uint32_t>(count), kNVMTLComputeTemplateStride - 1, _generation->admissionError.gpuVa};
}

- (void)recordSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    if (![self ensureRecordingSegment])
        return;
    if (slmBytesPerLane > _generation->segment.slmBytesPerLane) {
        _generation->segment.slmBytesPerLane = slmBytesPerLane;
    }
    if (crsBytesPerWarp > _generation->segment.crsBytesPerWarp) {
        _generation->segment.crsBytesPerWarp = crsBytesPerWarp;
    }
}

- (void)registerResource:(const NVIOAccelResourceInfo &)info usage:(uint32_t)usage {
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    NVIOAccelResListAddFn addFn = abi->resourceListAddResourceNoThreshold ? abi->resourceListAddResourceNoThreshold
                                                                          : abi->resourceListAddResource;
    if (![self ownsOpenSegment:resolveCmdBufStorage(self)])
        return;
    if (!addFn || addFn(_generation->segment.resourceList, &info, usage) < 0)
        _generation->pbOverflowError = YES;
}

- (void)addResourceToActiveSegment:(nullable id)resource access:(uint32_t)access {
    if (!resource)
        return;
    const uint32_t usage = access ? (access & kNVMTLResAccessReadWrite) : kNVMTLResAccessRead;
    NVIOAccelResourceInfo resInfo {};
    if (!usage || !extractResourceInfo(resource, resInfo)) {
        _generation->pbOverflowError = YES;
        return;
    }
    if (!_generation->deferredSegments.empty()) {
        if (!appendCommandRecord(_generation->segment.resources, {resInfo, usage}))
            _generation->pbOverflowError = YES;
        return;
    }
    [self registerResource:resInfo usage:usage];
}

- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access {
    if (!heap) {
        return;
    }
    if (_retainedRefs && _generation->retainedObjects) {
        [_generation->retainedObjects addObject:heap];
    }
    if (![self ensureRecordingSegment])
        return;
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
    if (![root verifyCompressedKind:layout->compressed_pte_kind])
        return NO;
    try {
        _generation->compressedTextures.insert(root);
        requirements.insert(it, NVMTLPteRequirement {resourceId, layout->compressed_pte_kind});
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

- (void)trackInternalResource:(id)resource {
    [self trackResource:resource access:kNVMTLResAccessReadWrite];
    if (!_retainedRefs) {
        if (!_generation->retainedObjects)
            _generation->retainedObjects = [[NSMutableArray alloc] init];
        [_generation->retainedObjects addObject:resource];
    }
}

- (void)trackResource:(nullable __unsafe_unretained id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    if (![self ensureRecordingSegment])
        return;
    auto &segment = _generation->segment;
    const uint8_t reqAcc = static_cast<uint8_t>(access ? (access & kNVMTLResAccessReadWrite) : kNVMTLResAccessRead);
    const auto &zcull = segment.zcull;
    if (zcull.root && [resource isKindOfClass:[NVMTLTexture class]]) {
        auto *texture = static_cast<NVMTLTexture *>(resource);
        const bool externalWrite = (reqAcc & kNVMTLResAccessWrite) && !(access & kNVMTLDepthAttachment);
        if (texture.rootTexture == zcull.root && (externalWrite || texture != zcull.root))
            [self finishZcullWithStore:NO];
    }
    const void *rawPtr = (__bridge const void *)resource;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(rawPtr);
    const uint32_t slot = static_cast<uint32_t>(((bits >> 4) ^ (bits >> 11)) & (kNVMTLTrackedResCacheSize - 1u));
    auto &entry = segment.cache[slot];
    const bool sameSlotPtr = segment.active() && entry.ptr == rawPtr;
    if (sameSlotPtr && (entry.access & reqAcc) == reqAcc) {
        return;
    }
    const uint8_t mergedAcc = sameSlotPtr ? static_cast<uint8_t>(entry.access | reqAcc) : reqAcc;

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
    } else if (nvmtl_is_acceleration_structure(resource)) {
        auto *buffer = static_cast<MTLIOAccelAccelerationStructure *>(resource).buffer;
        if (!buffer)
            [self markPushBufferError];
        else
            [self trackResource:buffer access:reqAcc];
    } else {
        [self addResourceToActiveSegment:resource access:reqAcc];
        if (reqAcc & kNVMTLResAccessRead)
            _generation->needSysmemRead = YES;
        if (reqAcc & kNVMTLResAccessWrite)
            _generation->needSysmemWrite = YES;
    }

    if (segment.active() && !_generation->pbOverflowError) {
        entry.ptr = rawPtr;
        entry.access = mergedAcc;
    }
}

- (void)trackRawResource:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    if (_retainedRefs && _generation->retainedObjects) {
        [_generation->retainedObjects addObject:resource];
    }
    if (![self ensureRecordingSegment])
        return;
    [self addResourceToActiveSegment:resource access:access];
}

- (void)trackResource:(nullable id)resource {
    [self trackResource:resource access:kNVMTLResAccessReadWrite];
}

- (BOOL)ownsOpenSegment:(MTLIOAccelCommandBufferStorage *)storage {
    const auto &segment = _generation->segment;
    if (!segment.active() ||
        !storage ||
        storage != _generation->storage ||
        !segment.resourceList ||
        (segment.hasHeaderSelector && ![self getSegmentListHeader])) {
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
    _generation->segment.hasHeaderSelector = [self respondsToSelector:@selector(getSegmentListHeader)];
    if (resolveCmdBufStorage(self) != storage ||
        (_generation->segment.hasHeaderSelector && ![self getSegmentListHeader])) {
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

- (NSArray<NSArray *> *)residencySnapshot NS_RETURNS_RETAINED {
    NSArray *queueSets = [_nvQueue hasResidencySets] ? [_nvQueue residencySetsSnapshot] : nil;
    NSArray *localSets = _generation->cbResidencySets;
    if (!queueSets.count && !localSets.count)
        return nil;
    auto *snapshot = [[NSMutableArray alloc] initWithCapacity:queueSets.count + localSets.count];
    for (NSArray *sets : {queueSets, localSets}) {
        for (NVMTLResidencySet *set in sets)
            [snapshot addObject:[set committedAllocationsSnapshot]];
    }
    // Membership may change before retirement, including on unretained command buffers.
    if (!_generation->retainedObjects)
        _generation->retainedObjects = [[NSMutableArray alloc] init];
    [_generation->retainedObjects addObject:snapshot];
    return snapshot;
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
        [self stagePacket:packet.data() size:size storage:_generation->storage prologue:{}];
        if (_generation->pbOverflowError)
            return NO;
    }
    record.firstPacket = _generation->segment.firstPacket;
    record.endPacket = _generation->packets.size();
    record.templateDemand.swap(_generation->segment.templateDemand);
    bool needsPrologue = false;
    for (size_t i = record.firstPacket; i < record.endPacket; ++i)
        needsPrologue |= _generation->packets[i].prologue.valid;
    if (!needsPrologue)
        return record.templateDemand.empty() && !_generation->segment.computeAdmission.valid;

    if (!record.templateDemand.empty() || _generation->segment.computeAdmission.valid) {
        auto &error = _generation->admissionError;
        if (!error.valid) {
            error = [self allocTransientBytes:sizeof(uint32_t) align:alignof(uint32_t)];
            if (!error.valid)
                return NO;
            *static_cast<uint32_t *>(error.cpuPtr) = 0;
            _generation->admissionSlab = _generation->curSlabIndex;
        }
        NVMTLBuffer *status = _generation->transientSlabs[_generation->admissionSlab];
        [self addResourceToActiveSegment:status access:kNVMTLResAccessReadWrite];
        if (!status.isBar1Vram)
            _generation->needSysmemWrite = YES;
    }
    // A GPU-selected compute pipeline may have been published after its ICB was encoded.
    if (_generation->segment.computeAdmission.valid)
        [_nvDevice trackComputeTemplates:self];
    auto slmBytesPerLane = _generation->segment.slmBytesPerLane;
    auto crsBytesPerWarp = _generation->segment.crsBytesPerWarp;
    NVMTLBuffer *descriptors = _nvDevice.descriptorBuffer;
    if (!descriptors)
        return NO;
    [self addResourceToActiveSegment:descriptors access:kNVMTLResAccessRead];
    if (!descriptors.isBar1Vram)
        _generation->needSysmemRead = YES;
    if (!record.templateDemand.empty()) {
        record.frontier = [_nvDevice renderTemplateFrontier];
        slmBytesPerLane = std::max(slmBytesPerLane, record.frontier.slmBytesPerLane);
        crsBytesPerWarp = std::max(crsBytesPerWarp, record.frontier.crsBytesPerWarp);
        const auto count = record.frontier.templates.count;
        if (count > UINT32_MAX || record.frontier.shaders.count > UINT32_MAX)
            return NO;
        // Later segments register prior transient slabs. A longer render prefix needs a distinct table.
        auto &table = _generation->admittedTemplates;
        if (count * sizeof(uint64_t) > table.size) {
            table = [self allocTransientBytes:count * sizeof(uint64_t) align:alignof(uint64_t)];
            if (!table.valid)
                return NO;
            // A later logical segment may have acquired the slab before this list was sealed.
            [self addResourceToActiveSegment:_generation->transientSlabs[_generation->curSlabIndex]
                                      access:kNVMTLResAccessRead];
        }
        record.admitted = table;
        for (NVMTLBuffer *buffer in record.frontier.templates)
            [self trackResource:buffer access:kNVMTLResAccessRead];
        for (NVMTLBuffer *buffer in record.frontier.shaders)
            [self trackResource:buffer access:kNVMTLResAccessRead];
    }
    if (_generation->pbOverflowError)
        return NO;
    if (slmBytesPerLane || crsBytesPerWarp || _generation->usedGraphicsEngine || !record.templateDemand.empty()) {
        record.scratch = [_nvQueue ensureSlmForBytesPerLane:slmBytesPerLane crsBytesPerWarp:crsBytesPerWarp];
        if (!record.scratch.buffer)
            return NO;
        if (!record.templateDemand.empty()) {
            // The registered allocation may also fit shaders published after this segment closes.
            const auto capacity = nvmtl_slm_warp_capacity(_nvDevice.hwInfo, record.scratch.sizeBytes);
            if (capacity < record.scratch.bytesPerWarp)
                return NO;
            record.scratch.bytesPerWarp = capacity;
        }
        [self addResourceToActiveSegment:record.scratch.buffer access:kNVMTLResAccessWrite];
        if (!record.scratch.buffer.isVramBacked)
            _generation->needSysmemWrite = YES;
        for (size_t i = record.firstPacket; i < record.endPacket; ++i) {
            auto &packet = _generation->packets[i];
            if (packet.prologue.valid) {
                packet.slm = record.scratch;
                packet.selectsRenderTemplates = !record.templateDemand.empty();
            }
        }
    }
    return !_generation->pbOverflowError;
}

- (void)finishActiveSegmentWithStorage:(MTLIOAccelCommandBufferStorage *)storage
                             residency:(NSArray<NSArray *> *)residency {
    if (!_generation->segment.active())
        return;
    NVMTLSealedSegment record {};
    try {
        if ([self ownsOpenSegment:storage] && !_generation->pbOverflowError) {
            for (NSArray *allocations in residency) {
                for (id allocation in allocations) {
                    if (!NVMTLVisitPipelineBuffers(allocation, ^(NVMTLBuffer *buffer) {
                            [self trackResource:buffer access:kNVMTLResAccessRead];
                        }))
                        [self trackResource:allocation access:kNVMTLResAccessReadWrite];
                }
            }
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

- (BOOL)hasKernelReservation {
    return [MTLIOAccelCommandBuffer instancesRespondToSelector:@selector(_reserveKernelCommandBufferSpace:)];
}

- (void *)_reserveKernelCommandBufferSpace:(NSUInteger)size {
    if (![self nv_isRecording] && (!_generation || !std::exchange(_generation->reserveNativeCommand, false)))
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

- (void)stagePacket:(uint8_t *)bytes
               size:(size_t)size
            storage:(MTLIOAccelCommandBufferStorage *)storage
           prologue:(NVMTLGpuSlabAlloc)prologue {
    if (_generation->pbOverflowError ||
        !bytes ||
        size < sizeof(NVMTLPacketPrefix) ||
        size > UINT32_MAX ||
        ![self ownsOpenSegment:storage]) {
        _generation->pbOverflowError = YES;
        return;
    }
    if (!_generation->deferredSegments.empty()) {
        try {
            _generation->segment.packets.push_back({std::vector<uint8_t>(bytes, bytes + size), prologue});
        } catch (const std::bad_alloc &) {
            _generation->pbOverflowError = YES;
        } catch (const std::length_error &) {
            _generation->pbOverflowError = YES;
        }
        return;
    }
    NVMTLPacketPrefix prefix {};
    memcpy(&prefix, bytes, sizeof(prefix));
    const uint32_t operand = prefix.operand;
    prefix.operand = prefix.header.type == NVMTL_KERNEL_CMD_GPFIFO_SUBMIT ? UINT32_MAX : 0u;
    memcpy(bytes, &prefix, sizeof(prefix));

    uint8_t *dst = nullptr;
    NVMTLKernelCursor cursor {};
    if ([self hasKernelReservation]) {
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
    if (!appendCommandRecord(
            _generation->packets,
            {address - base, prefix.header.type, static_cast<uint32_t>(size), operand, prologue, {}, false}))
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
    [self stagePacket:pkt size:pktSize storage:storage prologue:{}];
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
    if (_generation->usedNonCopyEngine() && !_nvQueue.isAsyncCopyQueue) {
        prologue = [self allocTransientBytes:kPrologueBytes align:kNVMTLSlabAlignment];
        if (!prologue.valid || _generation->pbOverflowError) {
            _generation->pbOverflowError = YES;
            return;
        }
    }
    try {
        auto &pending = _generation->pendingGpfifo;
        const size_t count = pending.size() + (prologue.valid ? 1u : 0u);
        if (count > (UINT32_MAX - sizeof(NVMTLPacketPrefix)) / sizeof(NVMTLGpfifoWireEntry)) {
            _generation->pbOverflowError = YES;
            return;
        }
        NVMTLSubmitBuffer<NVMTLGpfifoWireEntry> batch(prologue.valid ? count : 0u);
        const auto *entries = pending.data();
        if (prologue.valid) {
            std::copy(pending.begin(), pending.end(), batch.data() + 1);
            entries = batch.data();
        }
        constexpr size_t inlineBytes = sizeof(NVMTLPacketPrefix) + kInlineSubmitEntries * sizeof(NVMTLGpfifoWireEntry);
        const size_t pktCap = sizeof(NVMTLPacketPrefix) + count * sizeof(NVMTLGpfifoWireEntry);
        NVMTLSubmitBuffer<uint8_t, inlineBytes> packet(pktCap);
        const size_t pktSize =
            nvmtl_encode_gpfifo_kernel_cmd(packet.data(), pktCap, entries, static_cast<uint32_t>(count));
        pending.clear();
        [self stagePacket:packet.data() size:pktSize storage:storage prologue:prologue];
    } catch (const std::bad_alloc &) {
        _generation->pbOverflowError = YES;
    } catch (const std::length_error &) {
        _generation->pbOverflowError = YES;
    }
}

- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue
                                        candidate:(NVMTLSubmissionState &)candidate {
    if (!queue ||
        queue != _nvQueue ||
        _generation->phase != NVMTLGenerationPhase::Submitted ||
        _generation->pbOverflowError ||
        _generation->computePipelineError)
        return NO;
    auto &prepared = _generation->submission;
    prepared.sequence = candidate.sequence;
    if (std::atomic_load(&_generation->resetCompletion)) {
        // Synchronous reset prepared a cold prologue before the queue assigned its sequence.
        auto &channel = prepared.usedGraphics ? prepared.graphics : prepared.compute;
        if (channel.init.valid) {
            for (auto *field : {&channel.init, &channel.shader, &channel.tic, &channel.tsc})
                field->pending = candidate.sequence;
        }
    } else if (![self prepareSubmission:candidate]) {
        return NO;
    }
    // A failed PTE prepass can discard initialization or new cache invalidations before the doorbell.
    _generation->requiresPteAdmission &= prepared.updatesChannel;
    [queue acceptSubmissionLocked:prepared deferPromotion:_generation->requiresPteAdmission];
    return YES;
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
        std::vector<uint64_t> admitted;
        for (auto &record : _generation->sealedSegments) {
            if (record.firstPacket != end || record.endPacket < end || record.endPacket > _generation->packets.size())
                return NO;
            end = record.endPacket;
            if (record.templateDemand.empty())
                continue;
            if (record.frontier.templates.count != admitted.size()) {
                admitted.clear();
                admitted.reserve(record.frontier.templates.count);
                for (NVMTLBuffer *buffer in record.frontier.templates)
                    admitted.push_back(buffer.gpuAddress);
                std::sort(admitted.begin(), admitted.end());
                memcpy(record.admitted.cpuPtr, admitted.data(), record.admitted.size);
            }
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
        size_t prologueCount = 0;
        if (!base ||
            cursor.current <= base ||
            !validatePendingPackets(start, cursor.current - base, _generation->packets, prologueCount))
            return NO;
        struct PreparedEntry {
            uint8_t *destination;
            NVMTLGpfifoWireEntry value;
        };
        // All packets share one INIT/REUSE decision.
        const uint64_t generation = _nvDevice.channelInitGeneration;
        if (generation & 1U)
            return NO;
        candidate.graphicsOnly = _generation->usedGraphicsEngine && !_generation->usedComputeEngine;
        NVMTLSubmitBuffer<PreparedEntry> entries(prologueCount);
        auto *next = entries.data();
        for (const auto &packet : _generation->packets) {
            if (packet.type == NVMTL_KERNEL_CMD_REQUIRE_PTE_KINDS)
                _generation->requiresPteAdmission = true;
            if (packet.type != NVMTL_KERNEL_CMD_GPFIFO_SUBMIT || !packet.prologue.valid)
                continue;
            uint8_t *firstEntry = start + packet.offset + sizeof(NVMTLPacketPrefix);
            NVMTLGpfifoWireEntry entry {};
            if (packet.selectsRenderTemplates) {
                // A later publication can upload new instructions and inline samplers before execution.
                candidate.graphics.shader.valid = false;
                candidate.graphics.tsc.valid = false;
            }
            if (![queue emitQueuePrologueIntoSlice:packet.prologue
                                         candidate:candidate
                                        generation:generation
                                           scratch:packet.slm
                                usedGraphicsEngine:_generation->usedGraphicsEngine
                                          outEntry:&entry]) {
                return NO;
            }
            candidate.usesComputeScratch |= _generation->usedComputeEngine && packet.slm.buffer;
            _generation->submission = candidate;
            *next++ = PreparedEntry {firstEntry, entry};
        }

        uint32_t submitFlags = NVMTL_SUBMIT_FLAG_EXPLICIT_COH;
        if (_generation->usedFragmentInterlock)
            submitFlags |= NVMTL_SUBMIT_FLAG_FRAGMENT_INTERLOCK;
        if (_generation->needSysmemRead) {
            // The kernel orders the segment invalidate. Only GPU-generated indirect pushes need an extra fetch wait.
            submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_READ;
        }
        if (_generation->needSysmemWrite) {
            submitFlags |= NVMTL_SUBMIT_FLAG_SYSMEM_WRITE;
        }
        if (generation != _nvDevice.channelInitGeneration)
            return NO;
        static constexpr uint64_t kInlineSmallBlitMaxBytes = 1ULL << 20;
        const auto &channel = candidate.usedGraphics ? candidate.graphics : candidate.compute;
        const BOOL inlineSmallBlit = !queue.isAsyncCopyQueue &&
                                     !_generation->usedNonCopyEngine() &&
                                     _generation->hasEncodedWork &&
                                     channel.init.matches(generation) &&
                                     _generation->blitByteVolume < kInlineSmallBlitMaxBytes;
        if (queue.isAsyncCopyQueue ||
            (!_generation->usedNonCopyEngine() && _generation->hasEncodedWork && !inlineSmallBlit)) {
            submitFlags |= NVMTL_SUBMIT_FLAG_ASYNC_COPY;
        } else if (_generation->usedNonCopyEngine() || inlineSmallBlit) {
            if (!candidate.usedGraphics)
                submitFlags |= NVMTL_SUBMIT_FLAG_COMPUTE_ONLY;
            else if (candidate.graphicsOnly)
                submitFlags |= NVMTL_SUBMIT_FLAG_NO_COMPUTE;
            submitFlags |= inlineSmallBlit || channel.submittedSequence ? NVMTL_SUBMIT_FLAG_REUSE_CHANNEL
                                                                        : NVMTL_SUBMIT_FLAG_INIT_CHANNEL;
        }

        for (const auto &record : _generation->sealedSegments) {
            for (auto *params : record.templateDemand) {
                params->admitted_templates_va = record.admitted.gpuVa;
                params->admission_error_va = _generation->admissionError.gpuVa;
                params->admitted_template_count = static_cast<uint32_t>(record.frontier.templates.count);
                params->shader_slab_count = static_cast<uint32_t>(record.frontier.shaders.count);
                params->scratch_bytes_per_warp = record.scratch.bytesPerWarp;
            }
        }

        __builtin_ia32_sfence();
        std::atomic_thread_fence(std::memory_order_release);

        for (auto *entry = entries.data(); entry != next; ++entry)
            memcpy(entry->destination, &entry->value, sizeof(entry->value));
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
        z.metadata = [z.root zcullMetadataForLayout:z.layout];
        z.metadataAddress = z.metadata.gpuAddress;
        if (!z.metadata) {
            z = NVMTLZcullState {};
            return;
        }
        [self trackInternalResource:z.metadata];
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
        const bool producer = blit ? !_generation->usedNonCopyEngine()
                                   : _generation->lastEncoderKind == NVMTLEncoderKind::Render && _generation->clearOnly;
        // The reserved pass header invalidates the GR texture cache before clears and any late-bound draw.
        const bool scoped = directClear &&
                            producer &&
                            _generation->fenceOps.empty() &&
                            _generation->pendingGpfifo.empty() &&
                            _generation->deferredSegments.empty() &&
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
            hazards.resetAfterBarrier(invConst, invTex);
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
    [self markUsedComputeEngine];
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
    return [self canCreateEncoder] ? [super accelerationStructureCommandEncoder] : nil;
}

- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:
    (MTLAccelerationStructurePassDescriptor *)descriptor {
    return [self canCreateEncoder] ? [super accelerationStructureCommandEncoderWithDescriptor:descriptor] : nil;
}

- (nullable id<MTLBlitCommandEncoder>)progressTrackingBlitCommandEncoder {
    return [self canCreateEncoder] && [MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]
               ? [super progressTrackingBlitCommandEncoder]
               : nil;
}

- (nullable id<MTLComputeCommandEncoder>)progressTrackingComputeCommandEncoder {
    return [self canCreateEncoder] && [MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]
               ? [super progressTrackingComputeCommandEncoder]
               : nil;
}

- (nullable id<MTLRenderCommandEncoder>)progressTrackingRenderCommandEncoder {
    return [self canCreateEncoder] && [MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]
               ? [super progressTrackingRenderCommandEncoder]
               : nil;
}

- (void)finishVendorEncoder:(id)encoder {
    if (_generation->liveEncoder == encoder)
        _generation->liveEncoder = nil;
}

- (void)flushVendorWork {
    if (_generation->liveEncoder)
        _generation->pbOverflowError = YES;
    _generation->clearOnly = false;
    [self flushPendingGpfifoToStorage];
    _generation->computeHazardState.resetAll();
}

- (void)writeBoundary:(const NVMTLBoundary &)boundary {
    using Kind = NVMTLBoundary::Kind;
    const bool reserves = boundary.kind != Kind::CommitEncoder && boundary.kind != Kind::Timestamp;
    if (reserves && _generation->packetBase && ![self hasKernelReservation]) {
        _generation->pbOverflowError = YES;
        return;
    }
    _generation->reserveNativeCommand = reserves;
    switch (boundary.kind) {
    case Kind::CommitEncoder:
        [super commitEncoder];
        break;
    case Kind::Signal:
        [super encodeSignalEvent:boundary.event value:boundary.value];
        break;
    case Kind::Wait:
        [super encodeWaitForEvent:boundary.event value:boundary.value];
        break;
    case Kind::TimedWait:
        [super encodeWaitForEvent:boundary.event value:boundary.value timeout:boundary.timeout];
        break;
    case Kind::Timestamp:
        if ([self ensureKernelRoom:sizeof(NVMTLTimestampCommand)])
            [super kernelCommandCollectTimeStamp];
        else
            _generation->pbOverflowError = YES;
        break;
    case Kind::Abort:
        [super encodeConditionalAbortEvent:boundary.event];
        break;
    }
    _generation->reserveNativeCommand = false;
}

- (void)finishRecordedSegment:(NVMTLRecordedSegment &)record residency:(NSArray<NSArray *> *)residency {
    auto *storage = resolveCmdBufStorage(self);
    if (!_generation->segment.active() &&
        record.resources.empty() &&
        record.packets.empty() &&
        !record.computeAdmission.valid &&
        record.templateDemand.empty() &&
        record.pteRequirements.empty())
        return;
    if (!_generation->pbOverflowError && [self ensureSegmentBegunWithStorage:storage]) {
        for (const auto &resource : record.resources)
            [self registerResource:resource.info usage:resource.usage];
        for (auto &packet : record.packets)
            [self stagePacket:packet.bytes.data() size:packet.bytes.size() storage:storage prologue:packet.prologue];
        static_cast<NVMTLRecordedSegment &>(_generation->segment) = std::move(record);
    }
    [self finishActiveSegmentWithStorage:storage residency:residency];
}

- (BOOL)closeVendorSegment {
    auto *residency = _generation->segment.active() ? [self residencySnapshot] : nil;
    if (_generation->deferredSegments.empty()) {
        [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self) residency:residency];
    } else {
        std::vector<NVMTLDeferredSegment> pending;
        pending.swap(_generation->deferredSegments);
        auto tail = _generation->segment.takeRecording();
        for (auto &item : pending) {
            [self finishRecordedSegment:item.segment residency:residency];
            if (_generation->pbOverflowError)
                return NO;
            [self writeBoundary:item.boundary];
            if (_generation->pbOverflowError)
                return NO;
        }
        [self finishRecordedSegment:tail residency:residency];
    }
    if (_generation->storage && _generation->storage != resolveCmdBufStorage(self))
        _generation->pbOverflowError = YES;
    return !_generation->pbOverflowError;
}

- (void)recordBoundary:(NVMTLBoundary)boundary {
    if (![self nv_isRecording])
        return;
    [self flushVendorWork];
    if (_generation->pbOverflowError)
        return;
    auto &segment = _generation->segment;
    auto &pending = _generation->deferredSegments;
    // Metal attaches the queue's current residency sets at command-buffer commit.
    bool defer = segment.computeAdmission.valid || !segment.templateDemand.empty() || !pending.empty();
    if (@available(macOS 15.0, *))
        defer |= segment.active();
    if (defer) {
        if (!appendCommandRecord(pending, {segment.takeRecording(), boundary}))
            _generation->pbOverflowError = YES;
    } else if ([self closeVendorSegment]) {
        [self writeBoundary:boundary];
    }
}

- (void)commitEncoder {
    [self recordBoundary:{NVMTLBoundary::Kind::CommitEncoder, nil, 0, 0}];
}

- (BOOL)prepareKernelWriter {
    if (![self nv_isRecording])
        return NO;
    [self flushVendorWork];
    if (![self closeVendorSegment])
        return NO;
    // Pointer-only storage needs the native reservation result to relocate earlier packets.
    if (_generation->packetBase && ![self hasKernelReservation]) {
        _generation->pbOverflowError = YES;
        return NO;
    }
    return YES;
}

- (void)setProtectionOptions:(NSUInteger)options {
    if (![self prepareKernelWriter])
        return;
    [super setProtectionOptions:options];
}

- (void)_debugBytes:(const char *)bytes length:(NSUInteger)length output_type:(unsigned int)type {
    if (![self prepareKernelWriter])
        return;
    [super _debugBytes:bytes length:length output_type:type];
}

- (void)encodeSubmitSleepMS:(unsigned int)milliseconds {
    if (![self prepareKernelWriter])
        return;
    [super encodeSubmitSleepMS:milliseconds];
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self recordBoundary:{NVMTLBoundary::Kind::Signal, event, value, 0}];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self recordBoundary:{NVMTLBoundary::Kind::Wait, event, value, 0}];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout {
    if (![self nv_isRecording])
        return;
    if (![MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]) {
        _generation->pbOverflowError = YES;
        return;
    }
    [self recordBoundary:{NVMTLBoundary::Kind::TimedWait, event, value, timeout}];
}

- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event {
    [self recordBoundary:{NVMTLBoundary::Kind::Abort, event, 0, 0}];
}

- (void)setSegmentListLockedPeerIndex:(unsigned int)index {
    if (![self prepareKernelWriter])
        return;
    [super setSegmentListLockedPeerIndex:index];
}

- (void)addPurgedResource:(id)resource {
    if ([self nv_isRecording]) {
        [super addPurgedResource:resource];
        _generation->pendingPurge = true;
    }
}

- (void)addPurgedHeap:(id)heap {
    if ([self nv_isRecording] && [heap isKindOfClass:[MTLIOAccelHeap class]]) {
        [super addPurgedHeap:heap];
        _generation->pendingPurge = true;
    }
}

- (void)_encodePurgedResources {
    if (![self prepareKernelWriter])
        return;
    _generation->pendingPurge = false;
    [super _encodePurgedResources];
}

- (void)kernelCommandCollectTimeStamp {
    const NVMTLBoundary timestamp {NVMTLBoundary::Kind::Timestamp, nil, 0, 0};
    if ([self nv_isRecording])
        [self recordBoundary:timestamp];
    else if (_generation && std::exchange(_generation->collectTimestamp, false))
        [self writeBoundary:timestamp];
}

- (void)enqueue {
    if (![self nv_isRecording] || _generation->enqueued)
        return;
    _generation->enqueued = true;
    [self registerFenceOperationsFrom:0];
    [super enqueue];
}

- (BOOL)commitAndWaitUntilSubmitted {
    return [self nv_isRecording] && [super commitAndWaitUntilSubmitted];
}

- (void)commitAndHold {
    if ([self nv_isRecording])
        [super commitAndHold];
}

- (void)commitWithDeadline:(uint64_t)deadline {
    if (![self nv_isRecording])
        return;
    if ([MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd])
        [super commitWithDeadline:deadline];
    else
        [self commit];
}

- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline {
    if (![self nv_isRecording])
        return NO;
    return [MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]
               ? [super commitAndWaitUntilSubmittedWithDeadline:deadline]
               : [super commitAndWaitUntilSubmitted];
}

- (void)pushDebugGroup:(NSString *)string {
    if ([self nv_isRecording])
        [super pushDebugGroup:string];
}

- (void)popDebugGroup {
    if ([self nv_isRecording])
        [super popDebugGroup];
}

- (void)addSynchronizationNotification:(BOOL (^)(id, const void *))notification {
    if ([self nv_isRecording])
        [super addSynchronizationNotification:notification];
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if ([self nv_isRecording])
        [super addCompletedHandler:block];
}

- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (![self nv_isRecording]) {
        if (block && _generation && std::exchange(_generation->replaying, nullptr))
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

- (void)presentDrawable:(id<MTLDrawable>)drawable options:(id)options {
    // Metal may remap an immediate or timed presentation to the options selector.
    if (_generation && _generation->replaying && drawable && _generation->replaying->drawable == drawable) {
        [super presentDrawable:drawable options:options];
        return;
    }
    if (![self nv_isRecording])
        return;
    if (![MTLIOAccelCommandBuffer instancesRespondToSelector:_cmd]) {
        _generation->pbOverflowError = YES;
        return;
    }
    [self
        recordPresentation:NVMTLScheduledEvent {NVMTLScheduledEvent::Kind::Options, drawable, 0, [options copy], nil}];
}

- (void)replayScheduledEvents {
    // Native presentation handlers retain the buffer. Defer the FIFO suffix until commit.
    using Kind = NVMTLScheduledEvent::Kind;
    for (const auto &event : _generation->pendingScheduledEvents) {
        _generation->replaying = event.kind == Kind::Handler ? nullptr : &event;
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
        _generation->replaying = nullptr;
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
    [self flushVendorWork];
    [self closeVendorSegment];
    // Drain the native purge list before admission so commit callbacks cannot reserve storage.
    if (_generation->pendingPurge) {
        _generation->pendingPurge = false;
        _generation->reserveNativeCommand = true;
        [super _encodePurgedResources];
        _generation->reserveNativeCommand = false;
    }
    if (!_generation->enqueued)
        [self registerFenceOperationsFrom:0];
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

- (void)commitAndReset {
    if (![self nv_isRecording])
        return;
    // Preparation replays presentation handlers and seals the final segment's pipeline demand.
    const bool canReset = _nvSynchronousDebugMode && _generation->pendingScheduledEvents.empty();
    if (![self prepareForCommitOnce])
        return;
    // Reset requires success, which GPU pipeline admission can only report at completion.
    if (!canReset || _generation->admissionError.valid) {
        [self commit];
        [self waitUntilCompleted];
        return;
    }

    std::shared_ptr<NVMTLResetCompletion> reset;
    try {
        reset = std::make_shared<NVMTLResetCompletion>();
    } catch (const std::bad_alloc &) {
        _generation->pbOverflowError = YES;
    }
    // Both native reset and its nested commit can append a profiling timestamp.
    const bool profiling = [self isProfilingEnabled];
    if (profiling && ![self ensureKernelRoom:2 * sizeof(NVMTLTimestampCommand)])
        _generation->pbOverflowError = YES;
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
    _generation->collectTimestamp = profiling;
    [super commitAndReset];
    _generation->collectTimestamp = false;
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
    const bool profiling = [self isProfilingEnabled];
    _generation->collectTimestamp = profiling;
    [super commit];
    _generation->collectTimestamp = false;
}

@end
