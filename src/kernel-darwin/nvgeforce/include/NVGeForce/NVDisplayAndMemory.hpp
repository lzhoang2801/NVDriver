//
// NVDisplayAndMemory.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvdisplay_and_memory_hpp
#define nvgeforce_nvdisplay_and_memory_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOLib.h>
#include <string.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"

class NVAccelerator;
struct NVVramRetirement;
class NVChannel;
class NVBlockFence;

class NVDisplayMachine : public IOAccelDisplayMachine {
    OSDeclareDefaultStructors(NVDisplayMachine);
    typedef IOAccelDisplayMachine super;

public:
    virtual bool displayModeWillChange() APPLE_KEXT_OVERRIDE;
    virtual bool displayModeDidChange() APPLE_KEXT_OVERRIDE;
};

class NVResource;
class NVVidMemory;

class NVDisplayPipe : public IOAccelDisplayPipe {
    OSDeclareDefaultStructors(NVDisplayPipe);
    typedef IOAccelDisplayPipe super;

private:
    struct NVDisplayScanoutPin {
        NVResource *res;
        NVRMDisplaySurfaceHandle *surf;
        NVVidMemory *prepared;
    };

    NVAccelerator *_accel = nullptr;
    IOLock *_flipLock = nullptr;
    uint32_t _headIndex = 0;
    int32_t _displayStampIndex = -1;
    bool _callbackRegistered = false;
    bool _txnIntrEnabled = false;
    bool _poweredOff = false;
    uint64_t _activeTxnSeq = 0;
    uint64_t _quiescedThrough = 0;
    bool _modeChanging = false;
    NVRMOpenAdapter *_callbackAdapter = nullptr;
    NVDisplayScanoutPin _activePins[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    NVDisplayScanoutPin _retirePins[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};

    void publishDisplayStamp(uint32_t value);
    bool retireCompletedPins();

    void releaseScanoutPin(NVDisplayScanoutPin &pin);
    void unregisterHeadCallback();
    bool transactionsEnabled() const;
    static IOReturn prepareLayer(NVRMOpenAdapter *adapter,
                                 IOAccelDisplayPipeTransaction2 *txn,
                                 uint32_t planeIdx,
                                 IOAccelResource2 *planeRes,
                                 const NVRMDisplayHeadInfo &headInfo,
                                 NVRMDisplayFlipRequestEx &req,
                                 NVDisplayScanoutPin &pin);
    IOReturn executeTransaction(IOAccelDisplayPipeTransaction2 *txn, bool commit, uint64_t *outFlipSeq);
    static void headEventCallback(void *context, uint32_t headIndex, uint32_t eventType, uint64_t data);

public:
    virtual bool init(IOGraphicsAccelerator2 *accel,
                      IOAccelDisplayMachine *dm,
                      IOFramebuffer *fb,
                      unsigned int pipeIndex) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual OSObject *copyCapabilities() APPLE_KEXT_OVERRIDE;
    virtual IOAccelMemory *initFramebufferResource(unsigned int bufferIndex, IOAccelResource2 *res) APPLE_KEXT_OVERRIDE;
    virtual void displayModeWillChange() APPLE_KEXT_OVERRIDE;
    virtual void displayModeDidChange() APPLE_KEXT_OVERRIDE;
    virtual void enableTransactionInterrupt() APPLE_KEXT_OVERRIDE;
    virtual void disableTransactionInterrupt() APPLE_KEXT_OVERRIDE;
    virtual void beginTransaction(IOAccelEvent *ev) APPLE_KEXT_OVERRIDE;
    virtual void signalTransactionComplete(IOAccelEvent *ev) APPLE_KEXT_OVERRIDE;
    virtual int32_t getStampIndex() const APPLE_KEXT_OVERRIDE;
    virtual void framebufferTerminated() APPLE_KEXT_OVERRIDE;
    virtual void willPowerOff() APPLE_KEXT_OVERRIDE;
    virtual void didPowerOn() APPLE_KEXT_OVERRIDE;
    virtual IOReturn validateTransaction(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
    virtual IOReturn performTransaction(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
    virtual bool isTransactionComplete(IOAccelDisplayPipeTransaction2 *txn) APPLE_KEXT_OVERRIDE;
};

class NVShared : public IOAccelShared2 {
    OSDeclareDefaultStructors(NVShared);
    typedef IOAccelShared2 super;

private:
    NVAccelerator *_accel = nullptr;

public:
    static NVShared *withAccelerator(NVAccelerator *accel);
    virtual void free() APPLE_KEXT_OVERRIDE;
};

class NVTask : public IOAccelTask {
    OSDeclareDefaultStructors(NVTask);
    typedef IOAccelTask super;

private:
    // Keep dynamic resource VAs above RM's low auto-allocated region and within 40-bit VA space.
    static constexpr uint64_t kGpuVaStart = 0x0000001000000000ULL;
    static constexpr uint64_t kGpuVaLimit = 0x000000FF00000000ULL;

    NVAccelerator *_accel = nullptr;
    NVRMVASpaceHandle *_rmVaspace = nullptr;
    uint64_t _stampGpuVa = 0;
    uint64_t _tsPoolGpuVa = 0;
    bool _taskInitialized = false;
    IOLock *_fallbackChLock = nullptr;
    NVChannel *_fallbackChannel = nullptr;

public:
    static NVTask *withAccelerator(NVAccelerator *accel, bool isKernel);

    NVRMVASpaceHandle *getRmVASpace() const { return _rmVaspace; }
    uint64_t getStampBaseGpuVa() const { return _stampGpuVa; }
    uint64_t getTsPoolBaseGpuVa() const { return _tsPoolGpuVa; }
    NVChannel *acquireFallbackChannel();

    virtual void release() const APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual uint64_t allocate(IOAccelMemoryMap const *map) APPLE_KEXT_OVERRIDE;
};

static constexpr uint32_t kNVResArgsMagic = 0x4E565231U;
static constexpr uint32_t kNVResFlagBar1CpuVisible = (1U << 0);
static constexpr uint32_t kNVResFlagCompressed = (1U << 1);
static constexpr uint32_t kNVResFlagLinearShadow = (1U << 2);
static constexpr uint32_t kNVResFlagDepthZ16 = (1U << 3);
static constexpr uint32_t kNVResFlagDepthZ24S8 = (1U << 4);
static constexpr uint32_t kNVResFlagDepthZ32F = (1U << 5);
static constexpr uint32_t kNVResFlagDepthZ32FS8 = (1U << 6);
static constexpr uint32_t kNVResFlagStencilS8 = (1U << 7);
static constexpr uint32_t kNVResFlagStatusPage = (1U << 8);
static constexpr uint32_t kNVResFlagBlockLinear = (1U << 10);
static constexpr uint32_t kNVResFlagScanout = (1U << 11);
static constexpr uint32_t kNVResFlagAppBar1 = (1U << 12);
static constexpr uint32_t kNVResFlagManagedConstants = (1U << 13);

static constexpr uint32_t kNVTexMaxMipLevels = 16U;

struct NVTexLinearLevelInfo {
    uint64_t tiledOffsetBytes;
    uint64_t linearOffsetBytes;
    uint32_t tiledRowStrideBytes;
    uint32_t linearRowPitch;
    uint32_t linearSliceStrideBytes;
    uint16_t widthEl;
    uint16_t heightEl;
    uint16_t depthEl;
    uint8_t yLog2;
    uint8_t zLog2;
    uint8_t blackwellGobKind;
    uint8_t reserved[3];
};
static_assert(sizeof(NVTexLinearLevelInfo) == 40U, "NVTexLinearLevelInfo must be 40 bytes");

struct NVTexLinearShadowInfo {
    uint64_t tiledArrayStrideBytes;
    uint64_t linearSliceStrideBytes;
    uint32_t bpp;
    uint16_t mipLevels;
    uint16_t arrayLen;
    uint8_t blockWidth;
    uint8_t blockHeight;
    uint8_t is3D;
    uint8_t reserved;
    uint32_t reserved2;
    NVTexLinearLevelInfo levels[kNVTexMaxMipLevels];
};
static_assert(sizeof(NVTexLinearShadowInfo) == 672U, "NVTexLinearShadowInfo must be 672 bytes");

bool nvExtractPagesFromAccelMemory(const IOAccelMemory *memObj,
                                   uint64_t totalBytes,
                                   uint64_t **outPages,
                                   uint32_t *outPageCount);
bool nvExtractPageRangeFromAccelMemory(const IOAccelMemory *memObj,
                                       uint64_t startByteOff,
                                       uint64_t byteLen,
                                       uint64_t **outPages,
                                       uint32_t *outPageCount,
                                       uint64_t *outBaseByteOff);
IOMemoryDescriptor *nvGetSysMemoryDescriptor(const IOAccelMemory *memObj);
uint32_t nvSysMemoryImportFlags(const IOAccelMemory *memObj);

static constexpr uint32_t kNVResInfoMagic = 0x4E564931U;
static constexpr uint32_t kNVResInfoFlagBar1Mapped = (1U << 0);
static constexpr uint32_t kNVResInfoFlagCompressed = (1U << 1);
static constexpr uint32_t kNVResInfoFlagVram = (1U << 2);
static constexpr uint32_t kNVResInfoFlagBlockLinear = (1U << 3);
static constexpr uint32_t kNVResInfoFlagStatusMapped = (1U << 4);
static constexpr uint32_t kNVResInfoFlagPteVerified = (1U << 5);
static constexpr uint32_t kNVResInfoFlagPitchLinear = (1U << 6);

static constexpr uint32_t kNVDirtyVendorTexRectBase = 0x10000000U;

struct NVResourceInfoReturn {
    uint32_t magic;
    uint32_t flags;
    uint64_t bar1UserVa;
    uint64_t sizeBytes;
    uint32_t pteKind;
    uint32_t reserved[5];
};
static_assert(sizeof(NVResourceInfoReturn) == 0x30U, "NVResourceInfoReturn must be 0x30 bytes");

struct NVDirtyRange {
    uint64_t start;
    uint64_t end;
};

struct NVDirtyTexRect {
    uint16_t slice;
    uint16_t level;
    uint16_t x;
    uint16_t y;
    uint16_t w;
    uint16_t h;
};

template <typename T, uint32_t InlineCount = 16U> class NVDirtyStorage {
public:
    NVDirtyStorage() = default;
    NVDirtyStorage(const NVDirtyStorage &) = delete;
    NVDirtyStorage &operator=(const NVDirtyStorage &) = delete;
    ~NVDirtyStorage() {
        if (_heap) {
            IOFree(_heap, sizeof(T) * _capacity);
        }
    }

    T *data() { return _heap ? _heap : _local; }
    T &operator[](uint32_t i) { return data()[i]; }

    bool reserve(uint32_t required, uint32_t used = 0) {
        if (required <= _capacity) {
            return true;
        }
        if (required > 4096U) {
            return false;
        }
        uint32_t capacity = 2U * _capacity;
        if (capacity < required || capacity > 4096U) {
            capacity = required;
        }
        auto *items = static_cast<T *>(IOMalloc(sizeof(T) * capacity));
        if (!items) {
            return false;
        }
        memcpy(items, data(), sizeof(T) * used);
        if (_heap) {
            IOFree(_heap, sizeof(T) * _capacity);
        }
        _heap = items;
        _capacity = capacity;
        return true;
    }

private:
    T _local[InlineCount];
    T *_heap = nullptr;
    uint32_t _capacity = InlineCount;
};

struct NVMultiPlaneIOSurfaceInfo {
    static constexpr uint32_t planeCount = 2;
    static constexpr uint32_t allPlanes = (1U << planeCount) - 1U;
    struct Plane {
        uint32_t width, height, pitch, bpp;
        uint64_t offset, visibleBytes;
        IOAccelEventEntry readback {-1, 0};
    } planes[planeCount];
    uint32_t base;
    uint32_t pageoffMask = allPlanes;
    uint32_t vramGeneration = 0;
    uint32_t lostPlanes = 0;
};

bool nvClassifyMultiPlaneIOSurfaceForVram(const IOSurface *surface, NVMultiPlaneIOSurfaceInfo &info);
bool nvClassifyIOSurfaceForVram(const IOSurface *surface,
                                uint32_t *outBpp,
                                uint32_t *outWidth,
                                uint32_t *outHeight,
                                uint32_t *outLinearPitch,
                                uint64_t *outLinearOffset);

class NVResource : public IOAccelResource2 {
    OSDeclareDefaultStructors(NVResource);
    typedef IOAccelResource2 super;

private:
    NVAccelerator *_accel = nullptr;
    IOLock *_dirtyLock = nullptr;
    friend class NVAccelerator;
    NVResource *_bar1Next = nullptr;
    NVResource **_bar1Prev = nullptr;
    void setBar1Range(IOMemoryDescriptor *&range, IOMemoryDescriptor *desc);
    IOMemoryDescriptor *_apertureDesc = nullptr;
    NVVidMemory *_apertureVidMem = nullptr;
    IOMemoryDescriptor *_bar1UserDesc = nullptr;
    IOMemoryMap *_bar1UserMap = nullptr;
    NVVidMemory *_bar1PinnedVidMem = nullptr;
    IOMemoryMap *_statusUserMap = nullptr;
    NVTexLinearShadowInfo *_linearShadowInfo = nullptr;
    NVMultiPlaneIOSurfaceInfo *_multiPlaneInfo = nullptr;
    NVVidMemory *_savedVidMem = nullptr;
    uint64_t _bar1UserVa = 0;
    uint64_t _statusUserVa = 0;
    uint32_t _nvResFlags = 0;
    uint32_t _width = 0;
    uint32_t _height = 0;
    uint32_t _pitch = 0;
    bool _migrationActive = false;
    uint32_t _externalPins = 0;
    uint64_t _videoGeneration = 0;
    uint32_t _videoSeed = 0;
    bool _videoFailed = false;
    uint32_t _framebufferFormat = NVRM_DISPLAY_FMT_A8R8G8B8;
    bool _framebuffer = false;
    bool _fallenBackToSysMem = false;
    NVDirtyStorage<NVDirtyRange> _dirtyRanges;
    uint32_t _dirtyRangeCount = 0;
    NVDirtyStorage<NVDirtyTexRect> _dirtyTexRects;
    uint32_t _dirtyTexRectCount = 0;
    bool _dirtyFull = false;
    bool _dirtyCoverageLost = false;
    bool _fullPageonRequired = false;
    bool _pageonFailed = false;
    bool _pageoffFailed = false;
    bool _zeroFailed = false;
    uint64_t _dirtyGeneration = 0;

    void releaseBar1UserMapping();
    void releaseStatusUserMapping();
    void gatherPriorEvents(IOAccelEvent *outEv) const;
    bool buildLinearShadowBlits(bool linearToTiled,
                                bool singleSliceLevel,
                                uint32_t slice,
                                uint32_t level,
                                uint32_t subX,
                                uint32_t subY,
                                uint32_t subW,
                                uint32_t subH,
                                uint32_t zDepth,
                                struct NVPagingTexBlitDesc **outBlits,
                                uint32_t *outCount) const;
    bool buildDirtyTexRectBlitsFrom(bool linearToTiled,
                                    const NVDirtyTexRect *rects,
                                    uint32_t rectCount,
                                    struct NVPagingTexBlitDesc **outBlits,
                                    uint32_t *outCount) const;
    __attribute__((noinline)) bool snapshotAndBuildPageonTexBlits(struct NVPagingTexBlitDesc **outBlits,
                                                                  uint32_t *outCount);
    __attribute__((noinline)) bool pageonSparseLinear(IOAccelSysMemory *sysMem,
                                                      IOAccelMemory *gpuMem,
                                                      NVRMMemoryHandle *vidRm,
                                                      uint64_t maxLen,
                                                      const IOAccelEvent *waitEv,
                                                      IOAccelEvent *ev);
    __attribute__((noinline)) bool fallbackCopyLinearFromVram(NVVidMemory *vidMem,
                                                              NVRMMemoryHandle *vidRm,
                                                              IOAccelSysMemory *fbSys,
                                                              uint64_t copyLen,
                                                              const IOAccelEvent *waitEv,
                                                              IOAccelEvent *copyEv);
    bool hasPendingLinearShadowDirtyLocked() const {
        return (_linearShadowInfo != nullptr) &&
               (_dirtyFull || _dirtyCoverageLost || _dirtyTexRectCount > 0 || _fullPageonRequired);
    }
    void clearDirtyStateLocked() {
        ++_dirtyGeneration;
        _dirtyRangeCount = 0;
        _dirtyTexRectCount = 0;
        _dirtyFull = false;
        _dirtyCoverageLost = false;
        _fullPageonRequired = false;
    }
    friend class NVVidMemory;
    bool getResourceInfoForPlane(uint32_t planeIndex, IOAccelGetResourceInfoReturnData *out, unsigned int *outSize);
    friend class NVVideoResource;
    friend struct NVVideoPlanes;
    bool prepareForAccess(bool decodeOutput);
    bool videoOutputFailed();
    bool canReadVideoOutput();
    bool reconcilePlanes(uint32_t mask = NVMultiPlaneIOSurfaceInfo::allPlanes);
    uint32_t pendingPlanes(bool toVid) const;
    bool copyPlanes(uint32_t mask,
                    bool toVid,
                    IOAccelMemory *gpu,
                    NVRMMemoryHandle *rm,
                    const IOAccelEvent *wait,
                    IOAccelEvent *event,
                    NVBlockFence *fence = nullptr);
    bool prepareForEviction();
    void markClientSharedSysDirty();
    void clearDirtyTracking();
    void releaseSysPagingMappings();
    bool tryPromoteFallbackToVram();

public:
    static NVResource *withAccelerator(NVAccelerator *accel);
    static IOAccelResource2 *resolveStorageResource(IOAccelResource2 *res);

    uint32_t getWidth() const { return _width; }
    uint32_t getHeight() const { return _height; }
    uint32_t getPitch() const { return _pitch; }
    uint32_t getLinearPitch() const;
    bool hasPitchLinearCache() const;
    bool resolveDisplayPixelFormat(uint32_t *outFmt) const;
    bool isLinearSwapBuffer() const;
    IOAccelMemory *preparedMemory() const;
    bool matchesPreparedKind(NVRMVASpaceHandle *vas, uint32_t expectedKind) const;
    NVVidMemory *retainDisplayMemory();
    bool pinForDisplay(NVVidMemory *memory);
    void unpinBacking(NVVidMemory *memory);
    bool mapVideoBacking(NVVidMemory *memory, NVRMVASpaceHandle *vas, uint32_t flags, uint64_t &va);
    void unmapVideoBacking(NVVidMemory *memory, NVRMVASpaceHandle *vas, uint64_t va);
    IOAccelSysMemory *videoReadback();
    uint64_t publishVideoOutput(bool fullFrame);
    void retireVideoOutput(uint64_t generation, bool valid);
    bool isFramebuffer() const { return _framebuffer; }
    uint32_t framebufferFormat() const { return _framebufferFormat; }
    void setFramebufferGeometry(uint32_t width, uint32_t height, uint32_t pitch, uint32_t format) {
        _framebufferFormat = format;
        _framebuffer = true;
        _width = width;
        _height = height;
        _pitch = pitch;
    }
    const NVTexLinearShadowInfo *getLinearShadowInfo() const { return _linearShadowInfo; }
    bool hasLinearShadow() const { return _linearShadowInfo != nullptr; }
    void markGpuVidWrite();
    void markFullPageonRequired();
    void recordPagingEventOnResource(const IOAccelEvent *ev);
    bool isFallenBackToSysMem() const { return _fallenBackToSysMem; }
    bool isGpuBackedBySysmem() const;
    enum class SyncResult : uint8_t { Failed, Shared, Submitted };
    SyncResult syncResourceAsync(uint32_t planeIndex,
                                 uint32_t op,
                                 uint32_t flags,
                                 uint32_t slice,
                                 uint32_t level,
                                 uint32_t zDepth,
                                 uint64_t offset,
                                 uint64_t length,
                                 const IOAccelEvent *waitEv,
                                 IOAccelEvent *outEv,
                                 NVBlockFence *fence);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool initSurfaceBuffer(IOAccelSurface *surface,
                                   unsigned int width,
                                   unsigned int height,
                                   unsigned int pitch,
                                   unsigned int format,
                                   unsigned int flags) APPLE_KEXT_OVERRIDE;
    virtual bool initialize(IOAccelNewResourceArgs *args, unsigned long long argsSize) APPLE_KEXT_OVERRIDE;
    virtual bool allocMemory(IOAccelShared2 *shared) APPLE_KEXT_OVERRIDE;
    virtual void sharedRelease(IOAccelShared2 *shared) APPLE_KEXT_OVERRIDE;
    virtual bool prepare() APPLE_KEXT_OVERRIDE;
    virtual void unload() APPLE_KEXT_OVERRIDE;
    virtual void pageonIfNeeded() APPLE_KEXT_OVERRIDE;
    virtual void pageoffIfNeeded(unsigned int faces, unsigned int levels) APPLE_KEXT_OVERRIDE;
    virtual bool fallback() APPLE_KEXT_OVERRIDE;
    virtual bool getResourceInfo(IOAccelGetResourceInfoReturnData *out, unsigned int *outSize) APPLE_KEXT_OVERRIDE;
    virtual void pageon(IOAccelEvent *ev, bool fromLinear) APPLE_KEXT_OVERRIDE;
    virtual void pageon(IOAccelEvent *ev, bool fromLinear, unsigned long long ktraceId) APPLE_KEXT_OVERRIDE;
    virtual void pageoff(IOAccelEvent *ev, bool inLinear, bool *outLinear) APPLE_KEXT_OVERRIDE;
    virtual void pageoff(IOAccelEvent *ev, bool inLinear, bool *outLinear, unsigned long long ktraceId)
        APPLE_KEXT_OVERRIDE;
    virtual void zeroVidMemory(IOAccelEvent *ev, unsigned long long ktraceId) APPLE_KEXT_OVERRIDE;
    virtual void dirtyFaceLevels(unsigned int face, unsigned int levelMask) APPLE_KEXT_OVERRIDE;
    virtual void dirtyBufferRange(unsigned int offset, unsigned int length) APPLE_KEXT_OVERRIDE;
    virtual void dirtyBufferRange(unsigned long long offset, unsigned long long length) APPLE_KEXT_OVERRIDE;
    virtual void dirtyVendorCommand(unsigned int opcode, unsigned long long payload) APPLE_KEXT_OVERRIDE;
    virtual void *getMemoryAllocParameter() APPLE_KEXT_OVERRIDE;
    virtual void rebuildPagingBuffer() APPLE_KEXT_OVERRIDE;
    virtual uint64_t getLevelOffset(unsigned char face, unsigned char level, int *outPitch) APPLE_KEXT_OVERRIDE;
    virtual uint64_t getBackingLevelOffset(unsigned char face, unsigned char level, int *outPitch) APPLE_KEXT_OVERRIDE;
    virtual void calculateIOSurfaceDeviceCacheVRAMBytes(unsigned long long *outVram,
                                                        unsigned long long *outCache) APPLE_KEXT_OVERRIDE;
    virtual bool addToAperture() APPLE_KEXT_OVERRIDE;
    virtual void removeFromAperture() APPLE_KEXT_OVERRIDE;
    virtual IOMemoryDescriptor *getApertureMemoryDescriptor(unsigned long long *outOffset) APPLE_KEXT_OVERRIDE;
};

class NVSysMemory : public IOAccelSysMemory {
    OSDeclareDefaultStructors(NVSysMemory);
    typedef IOAccelSysMemory super;

    friend class NVAccelerator;

private:
    NVAccelerator *_accel = nullptr;
    IOLock *_dmaLock = nullptr;
    NVRMMemoryHandle *_pagingRmMem = nullptr;
    uint64_t _pagingGpuVa = 0;
    uint64_t _pagingMappedBytes = 0;
    uint32_t _pagingTouchCount = 0;
    uint32_t _pagingCacheGen = 0;
    uint32_t _pagingActivePins = 0;
    uint32_t _pendingUnmaps = 0;
    NVSysMemory *_pagingCachePrev = nullptr;
    NVSysMemory *_pagingCacheNext = nullptr;
    thread_t _pagingTeardownOwner = nullptr;
    bool _pagingCached = false;
    bool _pagingHasCacheRef = false;
    bool _pagingCacheClosed = false;
    bool _freeing {false};

public:
    static NVSysMemory *withAccelerator(NVAccelerator *accel);
    bool collectPages(uint64_t offset, uint64_t *pages, uint32_t count);
    bool releasePagingMapping(bool closeCache = false);
    uint32_t bumpPagingTouchCount();

    virtual IOReturn setPurgeable(unsigned int state, unsigned int *outPrev) APPLE_KEXT_OVERRIDE;
    virtual void orphanIt() APPLE_KEXT_OVERRIDE;
    virtual void unorphanIt(IOAccelShared2 *shared) APPLE_KEXT_OVERRIDE;
    virtual void unwire() APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
};

class NVMemoryMap;

class NVVidMemory : public IOAccelVidMemory {
    OSDeclareDefaultStructors(NVVidMemory);
    typedef IOAccelVidMemory super;

    friend class NVResource;
    friend class NVMemoryMap;

private:
    NVAccelerator *_accel = nullptr;
    IOLock *_mapLock = nullptr;
    struct Binding {
        NVMemoryMap *map;
        NVRMVASpaceHandle *vas;
        uint64_t gpuVa;
        uint32_t kind;
        uint32_t resetGeneration;
    };
    friend struct NVVramRetirement;
    NVVramRetirement *_retirement = nullptr;
    Binding *_bindings = nullptr;
    uint32_t _bindingCount = 0;
    IOLock *_bindingLock = nullptr;
    bool _bindingActive = false;
    bool _retiring = false;
    bool _bindingFault = false;
    uint32_t _purgeGeneration = 0;
    bool _purgeable = false;

    bool isPrivateAllocation();
    bool readResetGeneration(uint32_t &generation) const;
    uint32_t verifiedKindLocked(NVRMVASpaceHandle *vas, bool sharedPlanes = false) const;
    bool growBindingsLocked();
    bool bindTask(NVMemoryMap *map, NVRMVASpaceHandle *vas, uint64_t gpuVa, uint64_t length);
    bool unbind(NVMemoryMap *map, NVRMVASpaceHandle *vas = nullptr, uint64_t va = 0);
    NVRMMemoryHandle *_rmMem = nullptr;
    NVRMMemoryDesc _rmMemDesc {};
    NVRMMemoryHandle *_pagingMappedRm = nullptr;
    uint64_t _pagingTag = 0;
    uint64_t _pagingGpuVa = 0;
    uint64_t _rmSubOffset = 0;
    int32_t _vramSlabIdx = -1;
    uint32_t _nvResFlags = 0;
    bool _subAllocZeroed = false;
    bool _freeing {false};
    uint32_t _externalPinCount = 0;
    bool _unwiring = false;
    NVRMDisplaySurfaceHandle *_displaySurf = nullptr;
    NVRMDisplaySurfaceDesc _displayDesc {};

public:
    static NVVidMemory *withAccelerator(NVAccelerator *accel);

    NVRMMemoryHandle *getRmMemory() const { return _rmMem; }
    NVRMMemoryHandle *retainRmMemory();
    bool isScanout() const { return (_nvResFlags & kNVResFlagScanout) != 0; }
    NVRMDisplaySurfaceHandle *acquireDisplaySurface(NVRMOpenAdapter *adapter, const NVRMDisplaySurfaceDesc &desc);
    bool isBar1CpuVisible() const { return (_nvResFlags & kNVResFlagBar1CpuVisible) != 0; }
    uint64_t getRmSubOffset() const { return _rmSubOffset; }
    uint64_t getLogicalSizeBytes() const { return _rmMemDesc.sizeBytes; }
    bool isSubAllocated() const { return (_vramSlabIdx >= 0); }
    uint64_t getPagingTag() const { return _pagingTag; }
    bool acquirePagingGpuVa(NVRMMemoryHandle *expectedRm, uint64_t *outVa, uint32_t &slabSlot);

    void lockMaps();
    void unlockMaps();

    virtual IOAccelMemoryMap *createMappingInTaskAtAddressLength(IOAccelTask *task,
                                                                 unsigned int options,
                                                                 unsigned long long address,
                                                                 unsigned long long length) APPLE_KEXT_OVERRIDE;
    virtual void unwire() APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *accel,
                      IOAccelShared2 *shared,
                      IOAccelResource2 *res,
                      unsigned long long size,
                      void *priv) APPLE_KEXT_OVERRIDE;
    virtual uint64_t getPhysicalSegment(unsigned long long offset, unsigned long long *outLen) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setPurgeable(unsigned int state, unsigned int *outPrev) APPLE_KEXT_OVERRIDE;
    virtual bool matchForReuse(void *priv, unsigned long long size) APPLE_KEXT_OVERRIDE;
    virtual bool allocPhysical() APPLE_KEXT_OVERRIDE;
    virtual void deallocPhysical() APPLE_KEXT_OVERRIDE;
};

class NVMemoryMap : public IOAccelMemoryMap {
    OSDeclareDefaultStructors(NVMemoryMap);
    typedef IOAccelMemoryMap super;

    friend class NVAccelerator;
    friend class NVVidMemory;

private:
    NVAccelerator *_accel = nullptr;
    NVRMMemoryHandle *_rmMem = nullptr;
    NVVidMemory *_boundVidObj = nullptr;
    NVRMVASpaceHandle *_boundVaspace = nullptr;
    uint64_t _mappedGpuVa = 0;
    bool _updateFailed = false;
    bool _detachFailed = false;

public:
    static NVMemoryMap *withAccelerator(NVAccelerator *accel);

    virtual bool init(IOGraphicsAccelerator2 *, IOAccelTask *, IOAccelMemory *, unsigned int) APPLE_KEXT_OVERRIDE;
    virtual void release() const APPLE_KEXT_OVERRIDE;
    virtual bool prepare() APPLE_KEXT_OVERRIDE;
    virtual void complete() APPLE_KEXT_OVERRIDE;
    virtual bool allocGPUVirtualAddress() APPLE_KEXT_OVERRIDE;
    virtual bool reserveGPUVirtualAddress(unsigned long long address, unsigned long long length) APPLE_KEXT_OVERRIDE;
    virtual void freeGPUVirtualAddress() APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool commitIntoGPUPageTable() APPLE_KEXT_OVERRIDE;
    virtual void releaseFromGPUPageTable() APPLE_KEXT_OVERRIDE;
    virtual void updateGPUPageTable() APPLE_KEXT_OVERRIDE;
    virtual bool redirect(IOAccelMemory *newMem) APPLE_KEXT_OVERRIDE;
};

#endif
