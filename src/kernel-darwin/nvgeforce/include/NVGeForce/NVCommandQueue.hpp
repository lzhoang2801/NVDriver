//
// NVCommandQueue.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvcommandqueue_hpp
#define nvgeforce_nvcommandqueue_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"

class NVAccelerator;
class NVChannel;
class NVCommandQueue;
class NVScopedLock;

IOAccelResource2 *nvMergeResourceEventsIntoBarrier(
    NVChannel *channel, IOAccelResource2 *res, IOAccelEvent *merged, bool isWrite, bool *foreign = nullptr);

// Vendor-private IOAccelKernelCommand types start at 0x10000.
static constexpr uint32_t kNVKernelCmdGpfifoSubmit = 0x00010000U;
static constexpr uint32_t kNVKernelCmdStampRelease = 0x00010001U;
static constexpr uint32_t kNVKernelCmdSyncResource = 0x00010002U;
static constexpr uint32_t kNVKernelCmdRequirePteKinds = 0x00010003U;
static constexpr uint32_t kNVPteRequirementsVersion = 1U;

struct NVPteRequirement {
    uint32_t resourceId;
    uint32_t kind;
};

struct NVKernelCmdRequirePteKinds {
    IOAccelKernelCommand header;
    uint32_t count;
    uint32_t version;
};
static_assert(sizeof(NVKernelCmdRequirePteKinds) == 16 && sizeof(NVPteRequirement) == 8);

static constexpr uint32_t kNVSyncOpVidToSys = 0U;
static constexpr uint32_t kNVSyncOpSysToVid = 1U;
static constexpr uint32_t kNVSyncFlagSliceLevel = (1U << 0);

// Flags carried in NVKernelCmdGpfifoSubmit::reserved.
static constexpr uint32_t kNVSubmitFlagExplicitCoherency = (1U << 0);
static constexpr uint32_t kNVSubmitFlagNeedSysmemRead = (1U << 1);
static constexpr uint32_t kNVSubmitFlagNeedSysmemWrite = (1U << 2);
static constexpr uint32_t kNVSubmitFlagAsyncCopy = (1U << 3);
static constexpr uint32_t kNVSubmitFlagComputeOnly = (1U << 4);
static constexpr uint32_t kNVSubmitFlagReuseChannel = (1U << 5);
static constexpr uint32_t kNVSubmitFlagInitChannel = (1U << 6);
static constexpr uint32_t kNVSubmitFlagNoCompute = (1U << 7);
static constexpr uint32_t kNVSubmitFlagFragmentInterlock = (1U << 8);

class NVBlockFence : public IOAccelBlockFence {
    OSDeclareDefaultStructors(NVBlockFence);
    typedef IOAccelBlockFence super;

private:
    NVAccelerator *_accel = nullptr;
    friend class NVChannel;
    friend class NVCommandQueue;

    // Paging has its own stamp even when it uses the same engine class as the queue.
    struct Submission {
        enum Slot { Graphics, Compute, Copy, Paging, Count };
        NVBlockFence *fence;
        NVChannel *channel;
        Submission **previous;
        Submission *next;
        uint32_t stamp;
        bool stamped;
        void unlink();
    };
    Submission _submissions[Submission::Count] {};
    NVCommandQueue *_submitter = nullptr;
    uint32_t _resetError = 0;
    uint32_t resetError() const { return __atomic_load_n(&_resetError, __ATOMIC_ACQUIRE); }
    void retireSubmissions();

    NVChannel *_startChannel = nullptr;
    NVChannel *_endChannel = nullptr;
    int32_t _startSlot = -1;
    int32_t _endSlot = -1;
    uint32_t _startTag = 0;
    uint32_t _endTag = 0;
    bool _hasTimestamps = false;

public:
    static NVBlockFence *withAccelerator(NVAccelerator *accel);

    void recordStartSlot(NVChannel *channel, int32_t slot, uint32_t tag);
    void recordEndSlot(NVChannel *channel, int32_t slot, uint32_t tag);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void notifyClient() APPLE_KEXT_OVERRIDE;
    virtual void getHostTime(unsigned long long *outStart, unsigned long long *outEnd) APPLE_KEXT_OVERRIDE;
};

class NVSegmentResourceList : public IOAccelSegmentResourceList {
    OSDeclareDefaultStructors(NVSegmentResourceList);
    typedef IOAccelSegmentResourceList super;

private:
    static constexpr uint32_t kInlineGroups = 64U;
    static constexpr uint32_t kSlotsPerGroup = 6U;
    uint8_t _inlineWriteBits[kInlineGroups] {};
    uint8_t *_dynWriteBits = nullptr;
    uint32_t _inlineResIds[kInlineGroups * kSlotsPerGroup] {};
    uint32_t *_dynResIds = nullptr;
    uint32_t _numGroups = 0;

public:
    bool isResourceWrite(uint32_t index) const;
    IOAccelResource2 *findResourceById(uint32_t resourceId) const;
    bool matchesPteKinds(const IOAccelKernelCommand *command, uint32_t size, NVRMVASpaceHandle *vas) const;

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool initWithSharedResourceList(IOAccelShared2 *shared,
                                            const IOAccelSegmentResourceListHeader *header,
                                            IOAccelDeviceShmem *shmem) APPLE_KEXT_OVERRIDE;
};

static constexpr uint32_t kNVGpfifoSync = 1U << 0;
static constexpr uint32_t kNVGpfifoOptionalZcull = 1U << 1;

struct NVGpfifoWireEntry {
    uint64_t gpuVa; // 4-byte aligned GPU VA (up to 49-bit with Blackwell extended base)
    uint32_t dwordCount;
    uint32_t flags;
};

struct NVKernelCmdGpfifoSubmit {
    IOAccelKernelCommand header;
    uint32_t entryCount;
    uint32_t reserved;
    NVGpfifoWireEntry entries[1];
};

struct NVKernelCmdStampRelease {
    IOAccelKernelCommand header;
    int32_t stampIndex;
    uint32_t stampValue;
};

struct NVKernelCmdSyncResource {
    IOAccelKernelCommand header;
    uint32_t resourceId;
    uint32_t op;
    uint32_t flags;
    uint32_t slice;
    uint32_t level;
    uint32_t reserved;
    uint64_t offset;
    uint64_t length;
};

struct NVPagingZeroRange {
    uint64_t offset;
    uint64_t length;
};

struct NVPagingLinearCopyRange {
    uint64_t srcOff;
    uint64_t dstOff;
    uint64_t length;
};

static constexpr uint32_t kClsCopyBlackwellB = 0xCAB5U;

struct NVPagingTexBlitDesc {
    uint64_t linearOffsetBytes;
    uint64_t tiledOffsetBytes;
    uint32_t linearRowPitch;
    uint32_t tiledRowPitch;
    uint32_t lineBytes;
    uint32_t heightEl;
    uint32_t tiledFullWidthBytes;
    uint32_t tiledFullHeightEl;
    uint32_t tiledDepthEl;
    uint32_t tiledOriginXBytes;
    uint32_t tiledOriginYEl;
    uint32_t tiledLayer;
    uint8_t yLog2;
    uint8_t zLog2;
    uint8_t blackwellGobKind;
    uint8_t linearToTiled : 1;
    uint8_t pitchLinear : 1;
};

class NVChannel : public IOAccelChannel2 {
    OSDeclareDefaultStructors(NVChannel);
    typedef IOAccelChannel2 super;

private:
    struct NVPbFence {
        uint32_t stampValue;
        uint32_t gpPut;
        uint64_t pbEndTotal;
    };
    static constexpr uint32_t kPbFenceRingSize = 64U;
    static constexpr uint32_t kTsSlotCount = 64U;
    static constexpr uint32_t kTsSlotBytes = 32U;

    NVAccelerator *_accel = nullptr;
    NVRMChannelHandle *_rmChannel = nullptr;
    NVRMChannelInfo _chanInfo {};
    IOLock *_submitLock = nullptr;
    IOLock *_ringLock = nullptr;
    IOLock *_sharedSubmitLock = nullptr;
    NVCommandQueue *_ownerQueue = nullptr;
    friend class NVBlockFence;
    NVBlockFence::Submission *_submissions = nullptr;
    bool _recovering = false;
    bool _computeCachesStale = false;
    struct ForeignInval {
        uint32_t stamp;
        uint32_t gen;
    };
    struct PendingForeign {
        uint16_t index;
        uint32_t stamp;
        uint32_t gen;
    };
    static constexpr uint32_t kMaxPendingForeign = 8U;
    ForeignInval _invalForeign[128] {};
    PendingForeign _pendingForeign[kMaxPendingForeign] {};
    uint32_t _pendingForeignCount = 0;
    void commitForeignInvalidationsLocked();
    void resetForeignInvalidationsLocked();
    struct SubmitContext {
        const NVBlockFence *fence;
        const vendevtCommandRec *stamp;
    };
    bool canSubmitLocked(const SubmitContext &submit, bool allowWhileSleeping = false) const;
    void trackSubmissionLocked(NVBlockFence *fence, const vendevtCommandRec *stamp = nullptr);
    void failSubmissionsLocked(uint32_t error);
    uint64_t _stampBaseVa = 0;
    uint32_t _engineType = 0;
    uint32_t _usablePushbufDwords = 0;
    volatile uint8_t *_tsRingCpu = nullptr;
    uint64_t _tsRingGpuVa = 0;
    volatile uint32_t _tsSlotCursor = 0;
    volatile uint32_t _tsSlotTags[kTsSlotCount] {};
    int _stampIndex = -1;
    uint32_t _gpPut = 0;
    uint32_t _retiredGpGet = 0;
    uint32_t _lastStampGpPut = 0;
    uint32_t _progressTarget = 0;
    uint64_t _pbPutTotal = 0;
    uint64_t _pbRetiredTotal = 0;
    NVPbFence _pbFences[kPbFenceRingSize] {};
    uint32_t _pbFenceHead = 0;
    uint32_t _pbFenceTail = 0;
    uint32_t _extendedBase = 0;
    bool _extBaseValid = false;
    bool _needSubchBind = true;
    uint64_t _interlockVa = 0;
    bool _interlockInitialized = false;
    bool _interlockBound = false;
    bool _metalReady[2] {};
    bool _hasSubmittedStamp = false;
    uint32_t _lastSubmittedStamp = 0;
    uint32_t _resetGeneration = 0;
    bool _sleeping = false;
    bool _unfenced = false;
    bool _stopUnconfirmed = false;
    bool _offline = false;
    bool resetLocked(uint32_t error);
    void restartLocked(NVScopedLock &guard, uint32_t error);
    void finishShutdown();
    enum Shutdown : uint32_t { Active, Draining, Deferred, Stopped };
    uint32_t _shutdownState = Shutdown::Active;
    IOAccelEvent _pendingEvent {};

    void sweepRetiredPushbufLocked();
    bool hasHardwareGpGet() const;
    IOReturn waitForGpfifoSpaceLocked(uint32_t neededSlots, const SubmitContext &submit);
    IOReturn waitForSemaphoreLocked(volatile uint32_t *word,
                                    uint32_t target,
                                    bool allowWhileSleeping,
                                    const SubmitContext &submit);
    IOReturn drainGpfifoLocked(const SubmitContext &submit);
    IOReturn writeGpfifoLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync, const SubmitContext &submit);
    IOReturn waitForStampValueLocked(uint32_t targetStamp, bool allowWhileSleeping, const SubmitContext &submit);
    IOReturn waitForLastStampLocked(bool allowWhileSleeping = false);
    IOReturn reservePushbufSpaceLocked(uint32_t dwords,
                                       uint32_t *outStartDword,
                                       uint64_t *outBaseTotal,
                                       const SubmitContext &submit);
    IOReturn appendEntriesLocked(const NVGpfifoWireEntry *entries,
                                 uint32_t count,
                                 uint32_t generation,
                                 uint32_t &submitted,
                                 const SubmitContext &submit);
    IOReturn appendGpfifoLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync, const SubmitContext &submit);
    IOReturn emitPrologueAndBarrierLocked(const vendevtBarrierRec *barrier,
                                          bool needSysmemRead,
                                          bool needInterSegmentWfi,
                                          bool forceCacheInval,
                                          uint32_t submitFlags,
                                          int32_t startTsSlot,
                                          uint32_t startTsTag,
                                          const SubmitContext &submit);
    void recordOwnStampFenceLocked(uint32_t stampValue);
    bool validBarrier(const vendevtBarrierRec *barrier) const;
    uint64_t resolveStampGpuVa(int stampIndex) const;
    uint64_t getTimestampStartGpuVa(int32_t slot) const;
    uint64_t getTimestampEndGpuVa(int32_t slot) const;

public:
    static NVChannel *withAccelerator(NVAccelerator *accel,
                                      uint32_t engineType,
                                      uint32_t entries,
                                      NVRMVASpaceHandle *vaspace = nullptr,
                                      uint64_t stampBaseGpuVa = 0,
                                      bool allowReserveStamp = false,
                                      uint64_t tsPoolBaseGpuVa = 0);

    bool shutdown();
    void lockSharedSubmit();
    void unlockSharedSubmit();

    void clearPendingForeign() { _pendingForeignCount = 0; }
    void mergeDependency(IOAccelEvent *source, IOAccelEvent *merged, bool *foreign);
    int getStampIndex() const { return _stampIndex; }
    uint32_t getEngineType() const { return _engineType; }
    uint32_t getCompletedStamp() const;
    int32_t allocTimestampSlot(uint32_t *outTag);
    uint64_t readTimestampStartNs(int32_t slot, uint32_t expectedTag) const;
    uint64_t readTimestampEndNs(int32_t slot, uint32_t expectedTag) const;
    void attachOwnerQueue(NVCommandQueue *queue);
    void detachOwnerQueue(NVCommandQueue *queue);
    IOReturn waitForStampValue(uint32_t targetStamp);
    bool stampCompletedByHardware(uint32_t stamp) const;
    IOReturn submitGpfifoEntries(const NVGpfifoWireEntry *entries, uint32_t count, bool kickDoorbell = true);
    IOReturn submitGpfifoWithPrologue(const NVGpfifoWireEntry *entries,
                                      uint32_t count,
                                      bool emitPrologue,
                                      const vendevtBarrierRec *barrier,
                                      bool needSysmemRead,
                                      bool needInterSegmentWfi,
                                      bool forceCacheInval,
                                      int32_t startTsSlot,
                                      uint32_t startTsTag,
                                      bool kickDoorbell = false,
                                      bool *outEmitted = nullptr,
                                      uint32_t submitFlags = 0,
                                      NVBlockFence *fence = nullptr);
    void flushDoorbell();
    IOReturn emitBarrierAndStamp(const vendevtBarrierRec *barrier,
                                 const vendevtCommandRec *stamp,
                                 bool needSysmemWrite = true,
                                 int32_t endTsSlot = -1,
                                 uint32_t endTsTag = 0,
                                 NVBlockFence *fence = nullptr);
    IOReturn emitPagingZero(uint64_t dstGpuVa,
                            uint64_t sizeBytes,
                            const vendevtBarrierRec *barrier,
                            const vendevtCommandRec *stamp);
    IOReturn emitPagingZeroRanges(uint64_t dstBaseVa,
                                  const NVPagingZeroRange *ranges,
                                  uint32_t rangeCount,
                                  const vendevtBarrierRec *barrier,
                                  const vendevtCommandRec *stamp);
    IOReturn emitPagingCopyLinear(uint64_t srcGpuVa,
                                  uint64_t dstGpuVa,
                                  uint64_t sizeBytes,
                                  bool srcIsSysmem,
                                  bool dstIsSysmem,
                                  const vendevtBarrierRec *barrier,
                                  const vendevtCommandRec *stamp);
    IOReturn emitPagingCopyLinearMulti(uint64_t srcBaseVa,
                                       uint64_t dstBaseVa,
                                       const NVPagingLinearCopyRange *ranges,
                                       uint32_t rangeCount,
                                       bool srcIsSysmem,
                                       bool dstIsSysmem,
                                       const vendevtBarrierRec *barrier,
                                       const vendevtCommandRec *stamp,
                                       NVBlockFence *fence = nullptr);
    IOReturn emitPagingCopyTexture(uint64_t linearBaseVa,
                                   uint64_t tiledBaseVa,
                                   const NVPagingTexBlitDesc *blits,
                                   uint32_t blitCount,
                                   bool srcIsSysmem,
                                   bool dstIsSysmem,
                                   const vendevtBarrierRec *barrier,
                                   const vendevtCommandRec *stamp,
                                   NVBlockFence *fence = nullptr);
    void abortUnsentStamp(uint32_t stampValue);
    void recoverIfFaulted(bool timedOut = false);
    void quiesceForSleep();
    void resumeFromSleep();
    void setPriority(uint32_t priorityLevel);
    bool hasPendingStamp() const;
    bool metalReady(bool computeOnly) const { return __atomic_load_n(&_metalReady[computeOnly], __ATOMIC_ACQUIRE); }
    bool needsComputeInvalidate() const { return __atomic_load_n(&_computeCachesStale, __ATOMIC_ACQUIRE); }
    bool needsSubchBind() const { return __atomic_load_n(&_needSubchBind, __ATOMIC_ACQUIRE); }

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual IOAccelEvent *getFirstPendingEvent() APPLE_KEXT_OVERRIDE;
    virtual IOReturn submitCommands(IOAccelCommandDescriptor *desc) APPLE_KEXT_OVERRIDE;
    virtual void restart() APPLE_KEXT_OVERRIDE;
};

class NVCommandQueue : public IOAccelCommandQueue {
    OSDeclareDefaultStructors(NVCommandQueue);
    typedef IOAccelCommandQueue super;

private:
    static constexpr uint32_t kMaxCoalescedResLists = 32U;

    NVAccelerator *_accel = nullptr;
    NVChannel *_channel = nullptr;
    NVChannel *_computeChannel = nullptr;
    NVChannel *_copyChannel = nullptr;
    NVChannel *_activeChannel = nullptr;
    bool _channelIsShared = false;
    bool _computeChannelTried = false;
    bool _copyChannelTried = false;
    uint32_t _priorityLevel = NVRM_CHANNEL_PRIORITY_MEDIUM;
    IOAccelEvent _pendingBarrierEvent {};
    vendevtBarrierRec _pendingBarrier {};
    bool _needSegmentPrologue = false;
    bool _segmentSubmitted = false;
    bool _segNeedSysmemRead = true;
    bool _segNeedSysmemWrite = true;
    bool _segNeedInterSegWfi = false;
    bool _segForeign = false;
    bool _segNoCompute = false;
    bool _inCoalescedBatch = false;
    NVChannel *_coalescedChannel = nullptr;
    bool _coalescedSubmitted = false;
    bool _coalescedNeedSysmemWrite = false;
    IOAccelSegmentResourceList *_coalescedResLists[kMaxCoalescedResLists] {};
    uint32_t _coalescedResListCount = 0;

    NVBlockFence *_currentCbFence = nullptr;
    NVChannel *_cbTsChannel = nullptr;
    int32_t _cbTsSlot = -1;
    uint32_t _cbTsTag = 0;
    bool _cbNeedStartTimestamp = false;
    bool _needPostWaitCacheInval = false;
    int32_t _lastQueueStampIdx = -1;
    uint32_t _lastQueueStampVal = 0;

    NVChannel *ensureGrChannel();
    NVChannel *ensureComputeChannel();
    NVChannel *ensureCopyChannel();
    void teardownChannel(NVChannel *&ch, bool isShared);
    void flushCoalescedBatch();
    uint32_t &submissionStatus();
    void failSubmission(IOReturn status);
    IOReturn syncResource(IOAccelSegmentResourceList *resourceList,
                          NVChannel *channel,
                          const NVKernelCmdSyncResource &pkt);

public:
    static NVCommandQueue *withAccelerator(NVAccelerator *accel);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void affectedByHardwareReset(bool causedReset, unsigned int reason) APPLE_KEXT_OVERRIDE;
    virtual bool commandQueueStart() APPLE_KEXT_OVERRIDE;
    virtual void commandQueueStop() APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPriority(eIOAccelCommandQueuePriority priority) APPLE_KEXT_OVERRIDE;
    virtual IOAccelSegmentResourceList *parseSegmentList(IOAccelShared2 *shared,
                                                         const IOAccelSegmentResourceListHeader *header,
                                                         IOAccelDeviceShmem *shmem) APPLE_KEXT_OVERRIDE;
    virtual void beginCoalescedSegment() APPLE_KEXT_OVERRIDE;
    virtual void endCoalescedSegment() APPLE_KEXT_OVERRIDE;
    virtual void processCommandBuffer(unsigned int segShmemId, unsigned int cmdShmemId) APPLE_KEXT_OVERRIDE;
    virtual void processKernelCommand(const IOAccelKernelCommand *cmdStart,
                                      const IOAccelKernelCommand *cmdEnd) APPLE_KEXT_OVERRIDE;
    virtual void processSegmentKernelCommands(IOAccelSegmentResourceList *resourceList,
                                              const IOAccelKernelCommand *cmdStart,
                                              const IOAccelKernelCommand *cmdEnd) APPLE_KEXT_OVERRIDE;
    virtual void processSegmentKernelCommand(IOAccelSegmentResourceList *resourceList,
                                             const IOAccelKernelCommand *cmdStart,
                                             const IOAccelKernelCommand *cmdEnd) APPLE_KEXT_OVERRIDE;
};

#endif
