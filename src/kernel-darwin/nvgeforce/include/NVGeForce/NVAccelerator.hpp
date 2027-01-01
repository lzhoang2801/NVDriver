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
class NVResource;
class NVAccelerator;
struct NVVramRetirement;
struct NVPagingZeroRange;
struct NVPagingLinearCopyRange;
struct NVPagingTexBlitDesc;

static constexpr uint32_t kNVStatusPageMagic = 0x4E565350U;
static constexpr uint32_t kNVStatusPageVersion = 1U;
static constexpr uint32_t kNVMaxImportPages = 16U * 1024U * 1024U;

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
    uint32_t pmResumeGen;
    uint64_t ptimerCalibHostNs;
    uint64_t ptimerCalibGpuNs;
};
static_assert(sizeof(NVSharedStatusPage) == 40U, "NVSharedStatusPage must be 40 bytes");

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
    uint32_t _stampMemSize = 0;
    NVRMMemoryHandle *_stampRmMem = nullptr;
    uint64_t _stampGpuVa = 0;
    IOBufferMemoryDescriptor *_tsPoolMem = nullptr;
    NVRMMemoryHandle *_tsPoolRmMem = nullptr;
    uint64_t _tsPoolGpuVa = 0;
    IOBufferMemoryDescriptor *_statusPageMem = nullptr;
    NVSharedStatusPage *_statusPage = nullptr;
    IOLock *_statusLock = nullptr;
    friend class NVVideoSession;
    friend class NVResource;
    NVResource *_bar1Resources = nullptr;
    void redirectBar1Mappings(bool redirect);
    friend class NVVidMemory;
    friend struct NVVramRetirement;
    IOService *_appleAVD = nullptr;
    NVVideoSession *_deferredVideo = nullptr;
    void deferVideoSession(NVVideoSession *session);
    bool drainVideoSessions();
    IOLock *_propertyLock = nullptr;
    IOLock *_mappingLock = nullptr;
    thread_t _acceleratorLockOwner = THREAD_NULL;
    void lockAccelerator();
    void unlockAccelerator();
    unsigned _externalMapOperations = 0;
    NVEventMachine *_eventMachine = nullptr;
    IOLock *_stampAllocLock = nullptr;
    uint64_t _stampBitmap[2] {};
    uint32_t _stampSlotGen[kNVNumStamps] {};
    NVChannel *_stampChannels[kNVNumStamps] {};
    NVChannel *_idleChannel = nullptr;
    friend class NVChannel;
    uint32_t _drainingChannels = 0;
    bool _stopChannelShutdowns = false;
    bool beginChannelShutdownDrain();
    void endChannelShutdownDrain();
    void joinChannelShutdownDrains();
    IOWorkLoop *_rcWorkLoop = nullptr;
    IOInterruptEventSource *_rcEventSource = nullptr;
    NVChannel *_pagingChannel = nullptr;
    IOLock *_pagingLock = nullptr;
    IOLock *_pagingUploadLock = nullptr;
    NVRMMemoryHandle *_pagingStageRm = nullptr;
    uint8_t *_pagingStageCpu = nullptr;
    uint64_t _pagingStageGpuVa = 0;
    uint64_t _pagingStagePutTotal = 0;
    uint64_t _pagingStageRetiredTotal = 0;
    NVPagingLinearCopyRange *_pagingStageRanges = nullptr;
    NVPagingTexBlitDesc *_pagingStageBlits = nullptr;
    static constexpr uint32_t kPagingRetireRingSize = 64U;
    static constexpr uint32_t kPagingRetireBatch = 4U;
    static constexpr uint32_t kPagingMaxStagedOps = 32U;
    static constexpr uint32_t kPagingStageRingBytes = 4U << 20;
    static constexpr uint32_t kPagingStageMaxOpBytes = 512U << 10;
    static constexpr uint32_t kPagingStageAlign = 256U;
    static constexpr uint64_t kSysPagingMaxEntryBytes = 256ULL << 20;
    static constexpr uint32_t kSysPagingMaxEntries = 128U;
    static constexpr uint64_t kSysPagingMaxTotalBytes = 512ULL << 20;
    static constexpr uint32_t kSysPagingEvictBatch = 4U;
    static constexpr uint32_t kMaxVramSlabs = 128;
    static constexpr uint64_t kVramSlabBytes = 2ULL << 20;
    static constexpr uint64_t kVramPageBytes = 4ULL << 10;
    static constexpr uint64_t kVramBigPageBytes = 64ULL << 10;
    static constexpr uint32_t kVramSlabPages = kVramSlabBytes / kVramPageBytes;
    static constexpr uint64_t kMaxCachedVramBytes = 64ULL << 20;
    static constexpr uint32_t kWarmEmptyVramSlabs = 8;
    static constexpr uint64_t kWarmEmptyVramBytes = 64ULL << 20;
    static constexpr uint32_t kScrubRanges = 16;
    struct VramAllocation {
        NVRMMemoryHandle *rm;
        NVRMMemoryDesc desc;
        uint64_t pagingVa;
        uint64_t offset;
        int32_t index;
    };
    struct NVVramSlab {
        enum class Page : uint8_t { Clean, Live, Dirty, Scrubbing };
        VramAllocation backing;
        uint32_t pages;
        uint32_t live;
        uint32_t pagingPins;
        uint32_t dirty;
        bool loading;
        bool busy;
        bool discard;
        Page state[kVramSlabPages];

        bool take(uint32_t count, VramAllocation &out);
        uint32_t beginScrub(NVPagingZeroRange *ranges);
        void finishScrub(bool completed);
    };

public:
    class AccelLock {
    public:
        explicit AccelLock(NVAccelerator *accel);
        ~AccelLock();
        AccelLock(const AccelLock &) = delete;
        AccelLock &operator=(const AccelLock &) = delete;

    private:
        NVAccelerator *_accel = nullptr;
    };

    class GpuUse {
    public:
        explicit GpuUse(NVAccelerator *accel, bool wake = true);
        ~GpuUse();
        explicit operator bool() const { return _accel != nullptr; }
        GpuUse(const GpuUse &) = delete;
        GpuUse &operator=(const GpuUse &) = delete;

    private:
        NVAccelerator *_accel = nullptr;
        bool _wake;
        bool _runtimeHeld = false;
    };

private:
    // stop owns one use until the last callback has been detached.
    uint32_t _gpuUsers = 1;
    uint32_t _runtimeUsers = 0;
    bool _stopping = false;
    bool _recoveryPending = false;
    void endGpuUse();
    void endRuntimeUse();
    void closeAdmissionAndJoin(bool stopping);
    static bool runtimeIdle(void *context, bool allowDrain);
    thread_call_t _idleDrainCall = nullptr;
    uint32_t _idleDrainCalls = 0;
    bool _resumeCleanupPending = false;
    void scheduleIdleDrain();
    static void idleDrainAction(thread_call_param_t context, thread_call_param_t);
    void idleDrainWorker();
    struct NVPagingSlot {
        NVRMMemoryHandle *rmMem;
        uint64_t gpuVa;
        uint64_t baseByteOff;
        IOAccelMemory *accelMem;
        uint64_t pagingTag;
        uint32_t slabSlot;
        bool cachedSysPin;
        bool trimCache;
    };
    struct NVPagingRetireOp {
        uint32_t stampValue;
        uint64_t stageEndTotal;
        NVVramSlab *scrub;
        NVPagingSlot slots[2];
    };
    NVPagingRetireOp _pagingRetireRing[kPagingRetireRingSize] {};
    uint64_t _pagingRetireHead = 0;
    uint64_t _pagingRetireTail = 0;
    uint32_t _pagingRetireBatches = 0;
    uint64_t _lastPagingTag = 0;
    struct PendingImport {
        PendingImport *next;
        IOAccelMemory *backing;
        NVRMMemoryHandle *memory;
        NVRMVASpaceHandle *vaspace;
        uint64_t retryVa;
    };
    PendingImport *_pendingImports = nullptr;
    bool drainImports();
    IOLock *_sysPagingCacheLock = nullptr;
    NVSysMemory *_sysPagingCacheHead = nullptr;
    NVSysMemory *_sysPagingCacheTail = nullptr;
    uint32_t _sysPagingCacheCount = 0;
    uint32_t _sysPagingPins = 0;
    uint32_t _sysPagingPressureMisses = 0;
    uint64_t _sysPagingCacheBytes = 0;
#ifdef DEBUG
    uint64_t _pagingStagedBytes = 0;
    uint64_t _pagingRangeImportPages = 0;
    uint64_t _sysPagingCacheHits = 0;
    uint64_t _sysPagingPromotionsRetained = 0;
#endif
    bool _sysPagingCacheEnabled = false;
    volatile uint64_t _vramAllocatedBytes = 0;
    uint64_t _channelWaitEpoch = 0;
    uint32_t _totalChannelWaiters = 0;
    IOLock *_pmLock = nullptr;
    bool _pmQuiesced = false;
    uint32_t _pmResumeGen = 0;
    void advancePowerGeneration();
    uint32_t _vramLossGeneration = 0;

    uint64_t _ptimerCalibHostNs = 0;
    uint64_t _ptimerCalibGpuNs = 0;
    bool _ptimerSuspended = false;

    // Accelerator and paging locks precede this leaf lock. Never enter RM or IOAccel while holding it.
    IOLock *_vramSlabLock = nullptr;
    NVVramSlab *_vramSlabs = nullptr;

    void applyAcceleratorProperties();
    void updateDisplayProperties();
    bool publishResetGenerationLocked();
    void publishPropertyMirror();
    void setPtimerActive(bool active);
    void calibratePtimerLocked();
    void publishPtimerLocked(uint64_t hostNs, uint64_t gpuNs);
    IOBufferMemoryDescriptor *allocateDmaBuffer(uint32_t bytes,
                                                uint32_t cache,
                                                NVRMMemoryHandle *&handle,
                                                uint64_t &gpuVa);
    void destroyStampMemory(NVRMOpenAdapter *adapter);
    void destroyTsPoolMemory(NVRMOpenAdapter *adapter);
    bool submitVramScrub(NVVramSlab &slab, const NVPagingZeroRange *ranges, uint32_t count, bool waitForSpace);
    enum class VramResult : uint8_t { Bypass, Ready, Failed };
    VramResult allocVram(uint64_t bytes, VramAllocation &out);
    void returnVram(const VramAllocation &allocation, bool evicted);
    NVVramRetirement *_pendingVram = nullptr;
    uint32_t _retiringBatches = 0;
    void deferVram(NVVramRetirement *record);
    bool retireVram(NVVramRetirement *record, bool evicted);
    bool retryVramRetirements();
    bool trimVram(bool all);
    bool destroyVramSlabPool();
    void releaseStoppedResources();
    bool hasVramCapacity(uint64_t bytes) const;
    IOReturn allocateVramBacking(uint64_t bytes, uint32_t flags, NVRMMemoryHandle **rm, NVRMMemoryDesc *desc);
    void initPagingStageRing();
    void destroyPagingStageRing();
    uint32_t collectRetiredPagingOpsLocked(NVPagingRetireOp *outOps, uint32_t maxOps);
    void releasePagingRetireEntries(NVPagingRetireOp *ops, uint32_t count);
    void flushCompletedPagingOpsLocked();
    bool pagingIdleLocked() const;
    __attribute__((noinline)) bool waitForPagingRetireProgressLocked(const char *opLabel);
    enum class StagedUpload : uint8_t { Fallback, Submitted, Failed };
    bool waitForPendingPagingMemLocked(IOAccelMemory *mem);
    bool reservePagingStageLocked(uint32_t bytes, uint32_t *outRingOff, uint64_t *outEndTotal);
    uint32_t packStagedLinearUpload(IOMemoryDescriptor *srcMd,
                                    uint8_t *stage,
                                    uint32_t packedBytes,
                                    uint64_t minSrcOff,
                                    uint64_t maxSrcEnd,
                                    const NVPagingLinearCopyRange *ranges,
                                    uint32_t rangeCount);
    uint32_t packStagedTextureUpload(IOMemoryDescriptor *srcMd,
                                     uint8_t *stage,
                                     uint32_t packedBytes,
                                     uint64_t minLinOff,
                                     uint64_t maxLinEnd,
                                     const NVPagingTexBlitDesc *blits,
                                     uint32_t blitCount);
    __attribute__((noinline)) StagedUpload trySubmitStagedUpload(IOAccelMemory *srcMem,
                                                                 IOAccelMemory *dstMem,
                                                                 NVRMMemoryHandle *dstVidRm,
                                                                 uint64_t dstTotalBytes,
                                                                 uint64_t minSrcOff,
                                                                 uint64_t maxSrcEnd,
                                                                 const NVPagingLinearCopyRange *ranges,
                                                                 const NVPagingTexBlitDesc *blits,
                                                                 uint32_t count,
                                                                 uint32_t packedBytes,
                                                                 const IOAccelEvent *waitEv,
                                                                 IOAccelEvent *outStampEv,
                                                                 NVBlockFence *fence);
    __attribute__((noinline)) bool emitPagingLinearCopy(const NVPagingSlot &srcSlot,
                                                        const NVPagingSlot &dstSlot,
                                                        const NVPagingLinearCopyRange *ranges,
                                                        uint32_t rangeCount,
                                                        bool srcIsSysmem,
                                                        bool dstIsSysmem,
                                                        const IOAccelEvent *waitEv,
                                                        IOAccelEvent *outStampEv,
                                                        NVBlockFence *fence);
    __attribute__((noinline)) bool emitPagingTextureCopy(const NVPagingSlot &linearSlot,
                                                         const NVPagingSlot &tiledSlot,
                                                         const NVPagingTexBlitDesc *blits,
                                                         uint32_t blitCount,
                                                         bool linearToTiled,
                                                         bool linearIsSysmem,
                                                         bool tiledIsSysmem,
                                                         const IOAccelEvent *waitEv,
                                                         IOAccelEvent *outStampEv,
                                                         NVBlockFence *fence);
    void linkSysPagingLocked(NVSysMemory *sysMem, bool reused);
    void unlinkSysPagingLocked(NVSysMemory *sysMem);
    bool isSysPagingCached(NVSysMemory *sysMem);
    bool getOrCacheSysPagingSlot(
        NVSysMemory *sysMem, uint64_t fullBytes, uint64_t mapBytes, bool readback, NVPagingSlot *outSlot);
    bool sysPagingOverBudgetLocked() const {
        return _sysPagingCacheCount > kSysPagingMaxEntries || _sysPagingCacheBytes > kSysPagingMaxTotalBytes;
    }
    void releaseSysPagingPin(NVSysMemory *sysMem);
    void evictSysPagingOverBudget();
    void flushSysPagingCache(bool disableFuture);
    bool preparePagingSlot(IOAccelMemory *accelMem,
                           NVRMMemoryHandle *vidRm,
                           bool readback,
                           uint64_t mapStartOff,
                           uint64_t mapBytes,
                           NVPagingSlot *outSlot);
    bool finishPagingCopy(NVPagingSlot &first, NVPagingSlot &second, bool submitted);
    void releasePagingSlot(NVPagingSlot &slot);
    template <typename Visit> __attribute__((noinline)) void forEachActiveChannel(Visit visit);
    __attribute__((noinline)) void drainStampChannelRegistry();
    void handleRcError();
    void handlePreSuspend();
    void handlePostResume(bool vramPreserved);
    static void pmPreSuspendCallback(void *context);
    static void pmPostResumeCallback(void *context, bool vramPreserved);
    static void rcRecoveryAction(OSObject *owner, IOInterruptEventSource *sender, int count);
    static void rmCompletionCallback(void *context, uint32_t engineMask);

public:
    NVRMOpenAdapter *getRmAdapter() const { return _rmAdapter; }
    const NVRMGpuInfo &getGpuInfo() const { return _gpuInfo; }
    NVEventMachine *getEventMachine() const { return _eventMachine; }
    NVChannel *getPagingChannel() const { return _pagingChannel; }
    NVRMMemoryHandle *getStampRmMemory() const { return _stampGpuVa ? _stampRmMem : nullptr; }
    uint32_t getStampMemSize() const { return _stampMemSize; }
    uint64_t getStampBaseGpuVa() const { return _stampGpuVa; }
    NVRMMemoryHandle *getTsPoolRmMemory() const { return _tsPoolRmMem; }
    uint32_t getTsPoolSize() const { return (_tsPoolMem != nullptr) ? kNVTsPoolSize : 0U; }
    uint64_t getTsPoolBaseGpuVa() const { return _tsPoolGpuVa; }
    uint8_t *getTsPoolCpuPtr() const;
    IOMemoryDescriptor *getStatusPageMem() const { return _statusPageMem; }
    uint32_t getStampOffset(int stampIndex) const;
    void *getStampCpuPtr() const;
    int allocStampIndex(bool allowReserve = false);
    void freeStampIndex(int stampIndex);
    uint32_t getStampSlotGen(int stampIndex) const {
        if (stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kNVNumStamps) {
            return 0U;
        }
        return __atomic_load_n(&_stampSlotGen[stampIndex], __ATOMIC_ACQUIRE);
    }
    bool registerChannelForStamp(int stampIndex, NVChannel *channel);
    void unregisterChannelForStamp(int stampIndex, NVChannel *channel);
    NVChannel *lookupChannelForStamp(int stampIndex);
    uint64_t channelWaitEpoch() const;
    void waitForChannelProgress(IOLock *ringLock, uint64_t epoch, uint64_t deadline);
    void wakeAllChannels();
    void recordChannelReset(int stampIndex);
    void notifyChannelReset();
    void writeTelemetryStats(OSDictionary *dict);
    void scheduleRcRecovery();
    bool gpuPtimerRangeToHostTicks(uint64_t startNs, uint64_t endNs, uint64_t &startTicks, uint64_t &endTicks);
    IOAccelFenceMachine *getFenceMachine() const;
    bool canAdmitVramAllocation(uint64_t bytes);
    void accountVramAlloc(uint64_t bytes);
    void accountVramFree(uint64_t bytes);

    bool submitPagingZero(NVVidMemory *vidMem,
                          NVRMMemoryHandle *vidRm,
                          uint64_t sizeBytes,
                          const IOAccelEvent *waitEv,
                          IOAccelEvent *outStampEv);
    bool submitPagingCopyLinear(IOAccelMemory *srcMem,
                                NVRMMemoryHandle *srcVidRm,
                                uint64_t srcOff,
                                IOAccelMemory *dstMem,
                                NVRMMemoryHandle *dstVidRm,
                                uint64_t dstOff,
                                uint64_t length,
                                const IOAccelEvent *waitEv,
                                IOAccelEvent *outStampEv,
                                NVBlockFence *fence = nullptr);
    bool submitPagingCopyLinearMulti(IOAccelMemory *srcMem,
                                     NVRMMemoryHandle *srcVidRm,
                                     IOAccelMemory *dstMem,
                                     NVRMMemoryHandle *dstVidRm,
                                     const NVPagingLinearCopyRange *ranges,
                                     uint32_t rangeCount,
                                     const IOAccelEvent *waitEv,
                                     IOAccelEvent *outStampEv,
                                     NVBlockFence *fence = nullptr);
    bool submitPagingCopyTexture(IOAccelMemory *linearMem,
                                 IOAccelMemory *tiledMem,
                                 NVRMMemoryHandle *tiledVidRm,
                                 const NVPagingTexBlitDesc *blits,
                                 uint32_t blitCount,
                                 bool linearToTiled,
                                 const IOAccelEvent *waitEv,
                                 IOAccelEvent *outStampEv,
                                 NVRMMemoryHandle *linearVidRm = nullptr,
                                 NVBlockFence *fence = nullptr);
    uint64_t allocatePagingTag() { return __atomic_add_fetch(&_lastPagingTag, 1ULL, __ATOMIC_RELAXED); }
    bool drainPagingForTag(uint64_t tag, NVRMMemoryHandle *rmMem);
    bool drainPagingForRmMemory(NVRMMemoryHandle *rmMem) { return rmMem && drainPagingForTag(0, rmMem); }
    bool drainPagingForAccelMem(IOAccelMemory *mem);
    bool drainAllPagingOps();
    bool evictSysPagingCacheEntry(NVSysMemory *sysMem, bool closeCache);
    void finishSysPagingPromotion(NVSysMemory *sysMem, IOAccelSysMemory *shadow);
    void reopenSysPagingCacheEntry(NVSysMemory *sysMem);

    virtual void unwireAllVidMemory() APPLE_KEXT_OVERRIDE;
    bool isAcceleratorLockedByCurrentThread() const;
    virtual void acceleratorDidLock(const char *caller, int line) APPLE_KEXT_OVERRIDE;
    virtual void acceleratorWillUnlock(const char *caller, int line) APPLE_KEXT_OVERRIDE;
    NVRMMemoryHandle *importDmaMemory(IOMemoryDescriptor *mem, uint64_t bytes, uint32_t flags);
    // True transfers the caller's prepared wire and reference to the pending unmap.
    bool unmapImport(IOAccelMemory *backing, NVRMMemoryHandle *memory, NVRMVASpaceHandle *vaspace, uint64_t va);
    bool beginExternalMapOperation();
    void endExternalMapOperation();
    void pokeRuntimeIdle();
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
