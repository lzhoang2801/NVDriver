//
// NVAccelerator.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvaccelerator_hpp
#define nvgeforce_nvaccelerator_hpp

#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOInterruptEventSource.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <kern/thread_call.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"

class NVEventMachine;
class NVVideoSession;
class NVDisplayMachine;
class NVChannel;
class NVBlockFence;
class NVSysMemory;
class NVMappingSnapshot;
class NVVidMemory;
class NVAccelerator;
struct NVPagingZeroRange;
struct NVPagingLinearCopyRange;
struct NVPagingTexBlitDesc;

static constexpr uint32_t kNVStatusPageMagic = 0x4E565350U;
static constexpr uint32_t kNVStatusPageVersion = 1U;
static constexpr uint32_t kNVStatusPageFlagHasFallbackInfo = (1U << 0);
static constexpr uint32_t kNVStatusPageFlagFallbackChannelActive = (1U << 1);

class NVScopedLock {
public:
    explicit NVScopedLock(IOLock *lock) : _lock(lock), _locked(false) {
        if (_lock) {
            IOLockLock(_lock);
            _locked = true;
        }
    }

    ~NVScopedLock() { unlock(); }

    void lock() {
        if (_lock && !_locked) {
            IOLockLock(_lock);
            _locked = true;
        }
    }

    void unlock() {
        if (_lock && _locked) {
            _locked = false;
            IOLockUnlock(_lock);
        }
    }

    NVScopedLock(const NVScopedLock &) = delete;
    NVScopedLock &operator=(const NVScopedLock &) = delete;

private:
    IOLock *_lock;
    bool _locked;
};

struct NVSharedStatusPage {
    uint32_t magic;
    uint32_t version;
    uint32_t channelResetGen;
    uint32_t reservedDisplayMask;
    uint32_t ptimerSeq;
    uint32_t vramPressureTier;
    uint64_t ptimerCalibHostNs;
    uint64_t ptimerCalibGpuNs;
    uint32_t flags;
    uint32_t reserved0;
};
static_assert(sizeof(NVSharedStatusPage) == 48U, "NVSharedStatusPage must be 48 bytes");

class NVStatistics : public IOAccelStatistics2 {
    OSDeclareDefaultStructors(NVStatistics);
    typedef IOAccelStatistics2 super;

private:
    NVAccelerator *_accel = nullptr;

public:
    virtual bool init(IOGraphicsAccelerator2 *accel) APPLE_KEXT_OVERRIDE;
    virtual void writePerformanceStats(OSDictionary *dict, bool reset) APPLE_KEXT_OVERRIDE;
};

class NVAccelerator : public IOGraphicsAccelerator2 {
    OSDeclareDefaultStructors(NVAccelerator);
    typedef IOGraphicsAccelerator2 super;

public:
    static constexpr uint32_t kNVNumStamps = 128U;
    static constexpr uint32_t kNVStampResetGenOffset = 0x3000U;
    static constexpr uint32_t kNVGlobalResetGenOff = 0x3200U;
    static constexpr uint32_t kNVTsSlotsPerChannel = 64U;
    static constexpr uint32_t kNVTsSlotBytes = 32U;
    static constexpr uint32_t kNVTsChannelBytes = kNVTsSlotsPerChannel * kNVTsSlotBytes;
    static constexpr uint32_t kNVTsPoolSize = kNVNumStamps * kNVTsChannelBytes;

private:
    IOPCIDevice *_pciDevice = nullptr;
    NVRMOpenAdapter *_rmAdapter = nullptr;
    NVRMGpuInfo _gpuInfo {};
    IOBufferMemoryDescriptor *_stampMem = nullptr;
    IODMACommand *_stampDmaCmd = nullptr;
    uint32_t _stampMemSize = 0;
    NVRMMemoryHandle *_stampRmMem = nullptr;
    uint64_t _stampGpuVa = 0;
    IOBufferMemoryDescriptor *_tsPoolMem = nullptr;
    IODMACommand *_tsPoolDmaCmd = nullptr;
    NVRMMemoryHandle *_tsPoolRmMem = nullptr;
    uint64_t _tsPoolGpuVa = 0;
    IOBufferMemoryDescriptor *_statusPageMem = nullptr;
    NVSharedStatusPage *_statusPage = nullptr;
    IOLock *_statusLock = nullptr;
    friend class NVVideoSession;
    NVVideoSession *_deferredVideo = nullptr;
    void deferVideoSession(NVVideoSession *session);
    bool drainVideoSessions();
    IOLock *_propertyLock = nullptr;
    IOLock *_mappingLock = nullptr;
    thread_t _acceleratorLockOwner = THREAD_NULL;
    unsigned _externalMapOperations = 0;
    NVEventMachine *_eventMachine = nullptr;
    IOLock *_stampAllocLock = nullptr;
    uint64_t _stampBitmap[2] {};
    NVChannel *_stampChannels[kNVNumStamps] {};
    IOWorkLoop *_rcWorkLoop = nullptr;
    IOInterruptEventSource *_rcEventSource = nullptr;
    NVChannel *_pagingChannel = nullptr;
    IOLock *_pagingLock = nullptr;
    IOLock *_pagingUploadLock = nullptr;
    IOBufferMemoryDescriptor *_pagingStageMem = nullptr;
    IODMACommand *_pagingStageDma = nullptr;
    NVRMMemoryHandle *_pagingStageRm = nullptr;
    uint8_t *_pagingStageCpu = nullptr;
    uint8_t *_pagingStageBounce = nullptr;
    uint64_t _pagingStageGpuVa = 0;
    uint64_t _pagingStagePutTotal = 0;
    uint64_t _pagingStageRetiredTotal = 0;
    NVPagingLinearCopyRange *_pagingStageRanges = nullptr;
    NVPagingTexBlitDesc *_pagingStageBlits = nullptr;
    static constexpr uint32_t kPagingRetireRingSize = 64U;
    static constexpr uint32_t kPagingRetireBatch = 4U;
    static constexpr uint32_t kPagingMaxStagedOps = 32U;
    static constexpr uint32_t kPagingStageRingBytes = 32U << 20;
    static constexpr uint32_t kPagingStageMaxOpBytes = 10U << 20;
    static constexpr uint32_t kPagingStageAlign = 256U;
    static constexpr uint64_t kSysPagingMaxEntryBytes = 256ULL << 20;
    static constexpr uint32_t kSysPagingMaxEntries = 128U;
    static constexpr uint64_t kSysPagingMaxTotalBytes = 512ULL << 20;
    static constexpr uint32_t kSysPagingEvictBatch = 4U;
    static constexpr uint32_t kMaxVramSlabs = 128U;
    static constexpr uint64_t kVramSlabBytes = 4ULL << 20;
    static constexpr uint64_t kVramSubAllocPageBytes = 4096ULL;
    static constexpr uint32_t kWarmEmptyVramSlabs = 4U;
    static constexpr uint32_t kMaxParkedVram = 64U;
    static constexpr uint32_t kMaxDeferredVramFrees = 96U;
    static constexpr uint64_t kMaxDeferredVramBytes = 384ULL << 20;
public:
    static constexpr uint32_t kVramSlabPages = 1024U;
    static constexpr uint32_t kVramSlabBitmapWords = 16U;
    static constexpr uint32_t kParkedVramKindMask = NVRM_MEM_FLAG_COMPRESSED | NVRM_MEM_FLAG_DEPTH_MASK;
    static constexpr uint64_t kParkedVramMaxEntryBytes = 72ULL << 20;
    uint64_t parkedVramMaxEntryBytes() const {
        if (_gpuInfo.vramSizeBytes >= (8ULL << 30)) {
            return 72ULL << 20;
        }
        return (_gpuInfo.vramSizeBytes >= (4ULL << 30)) ? (36ULL << 20) : (16ULL << 20);
    }
    uint64_t parkedVramMaxTotalBytes() const {
        const uint64_t scaled = _gpuInfo.vramSizeBytes >> 4;
        if (scaled < (64ULL << 20)) {
            return 64ULL << 20;
        }
        return (scaled > (512ULL << 20)) ? (512ULL << 20) : scaled;
    }
    static uint64_t bucketParkedVramSize(uint64_t bytes, uint64_t maxEntryBytes) {
        if (bytes == 0 || bytes >= maxEntryBytes) {
            return bytes;
        }
        uint64_t bucket = bytes;
        if (bytes <= (256ULL << 10)) {
            bucket = 256ULL << 10;
        } else if (bytes <= (512ULL << 10)) {
            bucket = 512ULL << 10;
        } else if (bytes <= (1ULL << 20)) {
            bucket = 1ULL << 20;
        } else if (bytes <= (2ULL << 20)) {
            bucket = 2ULL << 20;
        } else {
            static constexpr uint64_t kStep = 2ULL << 20;
            bucket = (bytes + kStep - 1ULL) & ~(kStep - 1ULL);
        }
        return (bucket > maxEntryBytes) ? maxEntryBytes : bucket;
    }
private:
    struct NVParkedVramEntry {
        NVRMMemoryHandle *rmMem;
        NVRMMemoryDesc rmDesc;
        uint64_t pagingGpuVa;
        uint32_t scrubStamp;
        uint32_t ageSeq;
        uint32_t kindFlags;
        bool active;
        bool blockLinear;
        bool scanout;
        bool scrubInFlight;
        bool scrubFailed;
        IOAccelEvent scrubEvent;
    };
    struct NVDeferredVramFree {
        NVRMMemoryHandle *rmMem;
        uint64_t pagingGpuVa;
        uint64_t sizeBytes;
        bool isSlab;
        NVRMDisplaySurfaceHandle *displaySurf;
    };
    struct NVVramSlab {
        NVRMMemoryHandle *rmMem;
        NVRMMemoryDesc rmDesc;
        uint64_t pagingGpuVa;
        uint64_t usedBitmap[kVramSlabBitmapWords];
        uint64_t dirtyBitmap[kVramSlabBitmapWords];
        uint64_t scrubbingBitmap[kVramSlabBitmapWords];
        uint32_t usedPages;
        uint32_t dirtyPages;
        uint32_t scrubbingPages;
        uint32_t initStamp;
        uint32_t scrubStamp;
        bool active;
        bool initFailed;
        bool initInFlight;
        bool scrubInFlight;
        bool scrubSubmitted;
        IOAccelEvent initEvent;
    };
    struct NVPagingSlot {
        NVRMMemoryHandle *rmMem;
        uint64_t gpuVa;
        uint64_t baseByteOff;
        IOAccelMemory *accelMem;
        uint64_t pagingTag;
        bool cachedPagingVa;
        bool cachedSysPin;
        bool trimCache;
    };
    struct NVPagingRetireOp {
        bool active;
        uint32_t stampValue;
        uint64_t stageEndTotal;
        NVPagingSlot slots[2];
    };
    NVPagingRetireOp _pagingRetireRing[kPagingRetireRingSize] {};
    uint64_t _pagingRetireHead = 0;
    uint64_t _pagingRetireTail = 0;
    uint64_t _lastPagingTag = 0;
    IOLock *_sysPagingCacheLock = nullptr;
    NVSysMemory *_sysPagingCacheHead = nullptr;
    NVSysMemory *_sysPagingCacheTail = nullptr;
    uint32_t _sysPagingCacheCount = 0;
    uint32_t _sysPagingPressureMisses = 0;
    uint64_t _sysPagingCacheBytes = 0;
#ifdef DEBUG
    uint64_t _sysPagingCacheHits = 0;
    uint64_t _sysPagingPromotionsRetained = 0;
#endif
    bool _sysPagingCacheEnabled = false;
    volatile uint64_t _vramAllocatedBytes = 0;
    volatile uint64_t _reclaimableVramBytes = 0;
    volatile uint64_t _inFlightFreeVramBytes = 0;
    uint64_t _channelWaitEpoch = 0;
    uint32_t _totalChannelWaiters = 0;
    uint32_t _fallbackChannelCount = 0;
    IOLock *_pmLock = nullptr;
    bool _pmQuiesced = false;

    uint64_t _ptimerCalibHostNs = 0;
    uint64_t _ptimerCalibGpuNs = 0;
    bool _ptimerSuspended = false;

    IOLock *_vramSlabLock = nullptr;
    NVVramSlab *_vramSlabs = nullptr;
    NVParkedVramEntry _parkedVram[kMaxParkedVram] {};
    uint64_t _parkedVramBytes = 0;
    uint32_t _parkedVramSeq = 0;
    thread_call_t _vramReaperCall = nullptr;
    NVDeferredVramFree _deferredVramFrees[kMaxDeferredVramFrees] {};
    uint32_t _deferredVramHead = 0;
    uint32_t _deferredVramCount = 0;
    uint64_t _deferredVramBytes = 0;
    bool _vramReaperScheduled = false;
    bool _vramReaperRunning = false;
    bool _vramReaperStopping = false;
    uint32_t _vramReaperWaiters = 0;

    void applyAcceleratorProperties();
    void updateDisplayProperties();
    bool publishResetGenerationLocked();
    void publishPropertyMirror();
    void setPtimerActive(bool active);
    void calibratePtimerLocked();
    void publishPtimerLocked(uint64_t hostNs, uint64_t gpuNs);
    bool mapStampMemoryToGpu();
    void unmapStampMemoryFromGpu();
    bool initTsPoolMemory();
    void destroyTsPoolMemory();
    void publishReclaimableVramLocked();
    uint32_t collectReclaimableVramSlabsLocked(uint32_t keepWarm,
                                               int32_t skipIdx,
                                               NVDeferredVramFree *syncOut,
                                               uint32_t syncCap);
    uint64_t reapVramSlabs(uint32_t keepWarm, uint64_t targetBytes);
    void sweepVramSlabScrubsLocked();
    void sweepParkedVramLocked();
    void releaseDeferredVramFree(const NVDeferredVramFree &entry, bool trackedInFlight = false);
    bool enqueueDeferredVramFreeLocked(const NVDeferredVramFree &entry, bool publish = true);
    void drainDeferredVramFrees(bool stopReaper, bool waitInFlight = false);
    void runVramReaper();
    static void vramReaperTrampoline(thread_call_param_t p0, thread_call_param_t p1);
    __attribute__((noinline)) void scrubVramSlabPages(int32_t slabIdx,
                                                      NVRMMemoryHandle *scrubRm,
                                                      uint64_t scrubPagingVa,
                                                      const uint64_t scrubBitmap[kVramSlabBitmapWords]);
    void destroyVramSlabPool();
    bool initPagingStageRing();
    void destroyPagingStageRing();
    uint32_t collectRetiredPagingOpsLocked(NVPagingRetireOp *outOps, uint32_t maxOps);
    void releasePagingRetireEntries(NVPagingRetireOp *ops, uint32_t count);
    void flushCompletedPagingOpsLocked();
    __attribute__((noinline)) bool waitForPagingRetireProgressLocked(const char *opLabel);
    enum class StagedUpload : uint8_t { Fallback, Submitted, Failed };
    bool waitForPendingPagingMemLocked(IOAccelMemory *mem);
    bool reservePagingStageLocked(uint32_t bytes, uint32_t *outRingOff, uint64_t *outEndTotal);
    __attribute__((noinline)) StagedUpload trySubmitStagedLinearUpload(IOAccelMemory *srcMem,
                                                                       IOAccelMemory *dstMem,
                                                                       NVRMMemoryHandle *dstVidRm,
                                                                       uint64_t dstTotalBytes,
                                                                       uint64_t minSrcOff,
                                                                       uint64_t maxSrcEnd,
                                                                       const NVPagingLinearCopyRange *ranges,
                                                                       uint32_t rangeCount,
                                                                       const IOAccelEvent *waitEv,
                                                                       IOAccelEvent *outStampEv);
    __attribute__((noinline)) bool emitPagingLinearCopy(const NVPagingSlot &srcSlot,
                                                        const NVPagingSlot &dstSlot,
                                                        const NVPagingLinearCopyRange *ranges,
                                                        uint32_t rangeCount,
                                                        bool srcIsSysmem,
                                                        bool dstIsSysmem,
                                                        const IOAccelEvent *waitEv,
                                                        IOAccelEvent *outStampEv);
    __attribute__((noinline)) StagedUpload trySubmitStagedTextureUpload(IOAccelMemory *linearMem,
                                                                        IOAccelMemory *tiledMem,
                                                                        NVRMMemoryHandle *tiledVidRm,
                                                                        uint64_t tiledBytes,
                                                                        uint64_t minLinOff,
                                                                        uint64_t maxLinEnd,
                                                                        const NVPagingTexBlitDesc *blits,
                                                                        uint32_t blitCount,
                                                                        const IOAccelEvent *waitEv,
                                                                        IOAccelEvent *outStampEv);
    __attribute__((noinline)) bool emitPagingTextureCopy(const NVPagingSlot &linearSlot,
                                                         const NVPagingSlot &tiledSlot,
                                                         const NVPagingTexBlitDesc *blits,
                                                         uint32_t blitCount,
                                                         bool linearToTiled,
                                                         bool linearIsSysmem,
                                                         bool tiledIsSysmem,
                                                         const IOAccelEvent *waitEv,
                                                         IOAccelEvent *outStampEv);
    void linkSysPagingLocked(NVSysMemory *sysMem, bool reused);
    void unlinkSysPagingLocked(NVSysMemory *sysMem);
    bool isSysPagingCached(NVSysMemory *sysMem);
    bool getOrCacheSysPagingSlot(NVSysMemory *sysMem, uint64_t fullBytes, NVPagingSlot *outSlot);
    void releaseSysPagingPin(NVSysMemory *sysMem);
    void evictSysPagingOverBudget();
    void flushSysPagingCache(bool disableFuture);
    bool preparePagingSlot(IOAccelMemory *accelMem,
                           NVRMMemoryHandle *vidRm,
                           bool isSysmem,
                           uint64_t mapStartOff,
                           uint64_t mapBytes,
                           NVPagingSlot *outSlot);
    bool finishPagingCopy(NVPagingSlot &first, NVPagingSlot &second, bool submitted);
    void releasePagingSlot(NVPagingSlot &slot);
    __attribute__((noinline)) void forEachActiveChannel(void (*fn)(NVChannel *));
    __attribute__((noinline)) void drainStampChannelRegistry();
    void handleRcError();
    void handlePreSuspend();
    void handlePostResume();
    static void pmPreSuspendCallback(void *context);
    static void pmPostResumeCallback(void *context);
    static void rcRecoveryAction(OSObject *owner, IOInterruptEventSource *sender, int count);
    static void rmCompletionCallback(void *context, uint32_t engineMask);

public:
    NVRMOpenAdapter *getRmAdapter() const { return _rmAdapter; }
    const NVRMGpuInfo &getGpuInfo() const { return _gpuInfo; }
    NVEventMachine *getEventMachine() const { return _eventMachine; }
    NVChannel *getPagingChannel() const { return _pagingChannel; }
    NVRMMemoryHandle *getStampRmMemory() const { return _stampRmMem; }
    uint32_t getStampMemSize() const { return _stampMemSize; }
    uint64_t getStampBaseGpuVa() const { return _stampGpuVa; }
    NVRMMemoryHandle *getTsPoolRmMemory() const { return _tsPoolRmMem; }
    uint32_t getTsPoolSize() const { return (_tsPoolMem != nullptr) ? kNVTsPoolSize : 0U; }
    uint64_t getTsPoolBaseGpuVa() const { return _tsPoolGpuVa; }
    uint8_t *getTsPoolCpuPtr() const;
    IOMemoryDescriptor *getStatusPageMem() const { return _statusPageMem; }
    bool isPmQuiesced() const { return __atomic_load_n(&_pmQuiesced, __ATOMIC_ACQUIRE); }
    void markFallbackChannelActive();
    void releaseFallbackChannelActive();
    uint32_t getStampOffset(int stampIndex) const;
    void *getStampCpuPtr() const;
    uint64_t getStampGpuVa(int stampIndex) const;
    int allocStampIndex(bool allowReserve = false);
    void freeStampIndex(int stampIndex);
    bool registerChannelForStamp(int stampIndex, NVChannel *channel);
    void unregisterChannelForStamp(int stampIndex, NVChannel *channel);
    NVChannel *lookupChannelForStamp(int stampIndex);
    uint64_t channelWaitEpoch() const;
    void waitForChannelProgress(IOLock *ringLock, uint64_t epoch, uint64_t deadline);
    void wakeAllChannels();
    void recordChannelReset(int stampIndex);
    void notifyChannelReset();
    void writeTelemetryStats(OSDictionary *dict);
    void recordDisplayStat(uint32_t kind);
    void scheduleRcRecovery();
    bool gpuPtimerRangeToHostTicks(uint64_t startNs, uint64_t endNs, uint64_t &startTicks, uint64_t &endTicks);
    IOAccelFenceMachine *getFenceMachine() const;
    bool canAdmitVramAllocation(uint64_t bytes) const;
    void accountVramAlloc(uint64_t bytes);
    void accountVramFree(uint64_t bytes);
    void updateVramPressure(uint64_t usedBytes);
    static constexpr uint64_t kVramSubAllocMaxBytes = 2048ULL << 10;

    bool allocVramSubAlloc(uint64_t sizeBytes,
                           NVRMMemoryHandle **outRmMem,
                           NVRMMemoryDesc *outDesc,
                           uint64_t *outOffset,
                           uint64_t *outBlockSize,
                           int32_t *outSlabIdx,
                           uint64_t *outSlabPagingVa,
                           bool *outHasZeroEv,
                           IOAccelEvent *outZeroEv);
    void freeVramSubAlloc(int32_t slabIdx, uint64_t offset, uint64_t size);
    bool acquireParkedVramHandle(uint64_t sizeBytes,
                                 bool wantBlockLinear,
                                 bool wantScanout,
                                 uint32_t wantKindFlags,
                                 NVRMMemoryHandle **outRmMem,
                                 NVRMMemoryDesc *outDesc,
                                 uint64_t *outPagingVa,
                                 bool *outHasZeroEv,
                                 IOAccelEvent *outZeroEv);
    bool parkVramHandle(NVRMMemoryHandle *rmMem,
                        const NVRMMemoryDesc &rmDesc,
                        uint64_t pagingGpuVa,
                        bool blockLinear,
                        bool scanout);
    bool deferFreeVramHandle(NVRMMemoryHandle *rmMem,
                             uint64_t pagingGpuVa,
                             uint64_t sizeBytes,
                             NVRMDisplaySurfaceHandle *displaySurf = nullptr);
    bool deferDestroyDisplaySurface(NVRMDisplaySurfaceHandle *displaySurf);
    void evictParkedVram(uint64_t targetBytes);
    bool submitPagingZero(NVVidMemory *vidMem,
                          NVRMMemoryHandle *vidRm,
                          uint64_t sizeBytes,
                          const IOAccelEvent *waitEv,
                          IOAccelEvent *outStampEv);
    bool submitPagingZeroRanges(NVRMMemoryHandle *slabRm,
                                uint64_t baseGpuVa,
                                const NVPagingZeroRange *ranges,
                                uint32_t rangeCount,
                                uint32_t *outStampVal,
                                IOAccelEvent *outStampEv);
    bool submitPagingCopyLinear(IOAccelMemory *srcMem,
                                NVRMMemoryHandle *srcVidRm,
                                uint64_t srcOff,
                                IOAccelMemory *dstMem,
                                NVRMMemoryHandle *dstVidRm,
                                uint64_t dstOff,
                                uint64_t length,
                                const IOAccelEvent *waitEv,
                                IOAccelEvent *outStampEv);
    bool submitPagingCopyLinearMulti(IOAccelMemory *srcMem,
                                     NVRMMemoryHandle *srcVidRm,
                                     IOAccelMemory *dstMem,
                                     NVRMMemoryHandle *dstVidRm,
                                     const NVPagingLinearCopyRange *ranges,
                                     uint32_t rangeCount,
                                     const IOAccelEvent *waitEv,
                                     IOAccelEvent *outStampEv);
    bool submitPagingCopyTexture(IOAccelMemory *linearMem,
                                 IOAccelMemory *tiledMem,
                                 NVRMMemoryHandle *tiledVidRm,
                                 const NVPagingTexBlitDesc *blits,
                                 uint32_t blitCount,
                                 bool linearToTiled,
                                 const IOAccelEvent *waitEv,
                                 IOAccelEvent *outStampEv,
                                 NVRMMemoryHandle *linearVidRm = nullptr);
    uint64_t allocatePagingTag() { return __atomic_add_fetch(&_lastPagingTag, 1ULL, __ATOMIC_RELAXED); }
    bool drainPagingForTag(uint64_t tag, NVRMMemoryHandle *rmMem);
    bool drainPagingForRmMemory(NVRMMemoryHandle *rmMem) { return rmMem && drainPagingForTag(0, rmMem); }
    bool drainPagingForAccelMem(IOAccelMemory *mem);
    bool drainAllPagingOps();
    void evictSysPagingCacheEntry(NVSysMemory *sysMem, bool closeCache);
    void finishSysPagingPromotion(NVSysMemory *sysMem, IOAccelSysMemory *shadow);
    void reopenSysPagingCacheEntry(NVSysMemory *sysMem);

    virtual void acceleratorDidLock(const char *caller, int line) APPLE_KEXT_OVERRIDE;
    virtual void acceleratorWillUnlock(const char *caller, int line) APPLE_KEXT_OVERRIDE;
    bool beginExternalMapOperation();
    void endExternalMapOperation();
    bool redirectIdleMappings(IOAccelMemory *source,
                              IOAccelMemory *destination,
                              bool publish,
                              NVMappingSnapshot &snapshot);
    virtual bool compareName(OSString *name, OSString **matched = nullptr) const APPLE_KEXT_OVERRIDE;
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;

    virtual uint32_t tmpTotalVRAM() APPLE_KEXT_OVERRIDE;
    virtual uint64_t totalTextureMemory() APPLE_KEXT_OVERRIDE;
    virtual IOMemoryDescriptor *getStampMemory(unsigned int *outOffset) APPLE_KEXT_OVERRIDE;
    virtual IOAccelEventMachine2 *newEventMachine() APPLE_KEXT_OVERRIDE;
    virtual IOAccelTask *createUserGPUTask() APPLE_KEXT_OVERRIDE;
    virtual bool configIsHeadless() APPLE_KEXT_OVERRIDE;
    virtual void populateAccelConfig(IOAccelConfig *config) APPLE_KEXT_OVERRIDE;
    virtual uint64_t calcMaxGPUPhysicalMemoryBytes(unsigned long long totalSysMem) APPLE_KEXT_OVERRIDE;
    virtual bool configureDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE;
    virtual void teardownDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE;
    virtual IOAccelTask *createKernelGPUTask() APPLE_KEXT_OVERRIDE;
    virtual void systemWillSleep() APPLE_KEXT_OVERRIDE;
    virtual void systemDidWake() APPLE_KEXT_OVERRIDE;
    virtual void systemWillShutdown(IOOptionBits specifier) APPLE_KEXT_OVERRIDE;
    virtual IOAccelDisplayMachine *newDisplayMachine() APPLE_KEXT_OVERRIDE;
    virtual IOAccelGLContext2 *newGLContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelCLContext2 *newCLContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelSurface *newSurface() APPLE_KEXT_OVERRIDE;
    virtual IOAccel2DContext2 *new2DContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelVideoContext2 *newVideoContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelSysMemory *newSysMemory() APPLE_KEXT_OVERRIDE;
    virtual IOAccelVidMemory *newVidMemory() APPLE_KEXT_OVERRIDE;
    virtual IOAccelResource2 *newResource() APPLE_KEXT_OVERRIDE;
    virtual IOAccelStatistics2 *newStatistics() APPLE_KEXT_OVERRIDE;
    virtual IOAccelMemoryMap *newMemoryMap() APPLE_KEXT_OVERRIDE;
    virtual unsigned int resourceTypeForIOSurface(IOSurface *surface) APPLE_KEXT_OVERRIDE;
    virtual bool submitSwapCopy(IOAccelEvent *ev, IOAccelResource2 *src, IOAccelResource2 *dst) APPLE_KEXT_OVERRIDE;

    virtual IOAccelShared2 *newShared() APPLE_KEXT_OVERRIDE;
    virtual IOAccelCommandQueue *newCommandQueue() APPLE_KEXT_OVERRIDE;
    virtual IOAccelBlockFence *newBlockFence() APPLE_KEXT_OVERRIDE;
    virtual IOAccelDisplayPipe *newDisplayPipe() APPLE_KEXT_OVERRIDE;
    virtual IODMACommand *createIODMACommand() APPLE_KEXT_OVERRIDE;
};

#define NVGFX_LOG(fmt, ...) IOLog("NVGeForce: " fmt "\n", ##__VA_ARGS__)

#endif
