//
// NVRMOpenInternal.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_internal_hpp
#define nvrmopen_internal_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <kern/thread_call.h>
#include <pexpert/pexpert.h>

#include "NVRMOpenKPI.h"

// C++ requires an explicit underlying type for forward-declared enums referenced by nv.h.
#ifdef __cplusplus
enum UvmPmaGpuMemoryType_tag : int;
#endif

extern "C" {
#include <nv.h>
#include <nv_common_utils.h>
#include <class/cl2080_notification.h>
#include <nvkms.h>
#include <nvkms-kapi.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#include <nvkms-api.h>
#pragma clang diagnostic pop
}

struct os_work_queue;
struct nvkms_per_open;
class NVDADisplayFramebuffer;
class NVDC;

static constexpr uint32_t kNVRMMaxAdapters = 8;
static constexpr uint32_t kNVRMMaxEventCallbacks = 8;
static constexpr uint32_t kNVRMMaxMsixVectors = NV_RM_MAX_MSIX_LINES;
static constexpr uint32_t kNVRMMaxCopyEngines = 20;
static constexpr uint32_t kNVRMMaxGrEngines = 8;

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

struct NVRMOpenAdapter;

struct nv_dma_device {
    NVRMOpenAdapter *adapter;
    uint32_t addressBits;
};

struct NVRMDmaAllocation {
    IOBufferMemoryDescriptor *memDesc;
    IODMACommand *dmaCmd;
    void *kernelAddr;
    uint64_t *dmaAddrs;
    uint32_t pageCount;
    uint32_t cacheMode;
    bool contiguous;
    bool mappedToDevice;
    int32_t refCount;
};

struct NVRMSgtImport {
    uint64_t *physPages;
    uint32_t pageCount;
    bool ownsPages;
    volatile SInt32 refCount;
};

struct NVRMKernelMapping {
    IOMemoryDescriptor *memDesc;
    IOMemoryMap *memMap;
    void *virtualAddr;
    uint64_t physAddr;
    uint64_t length;
    NVRMKernelMapping *next;
};

class IOACPIPlatformDevice;
class OSArray;

enum NVRMBacklightBackend : uint8_t {
    kNVRMBacklightNone = 0,
    kNVRMBacklightNvkms = 1,
    kNVRMBacklightEdpAux = 2,
    kNVRMBacklightAcpiLcd = 3,
};

struct NVRMBacklightState {
    NVRMBacklightBackend backend;
    NvKmsKapiDisplay display;
    uint32_t head;
    bool edpAuxEnCap;
    uint8_t edpAuxBytes;
    uint8_t edpAuxShift;
    uint8_t edpAuxMode;
    uint32_t edpAuxMaxVal;
    uint32_t lastPercent;
    IOACPIPlatformDevice *acpiLcdDev;
    OSArray *acpiLevels;
    uint32_t acpiMin;
    uint32_t acpiMax;
};

struct NVRMEventSlot {
    NVRMEventCallbackFn callback;
    void *context;
};

struct NVRMDisplayFlipScratch {
    struct NvKmsKapiRequestedModeSetConfig cfg;
    struct NvKmsKapiModeSetReplyConfig reply;
};

struct NVRMConnectorEntry {
    NvKmsKapiConnector handle;
    uint32_t physicalIndex;
    uint32_t portId; // 1-based physical port ID
    NvKmsConnectorType type;
    NvKmsConnectorSignalFormat signalFormat;
    uint32_t numIncompatible;
    NvKmsKapiConnector incompatibleHandles[NVKMS_KAPI_MAX_CONNECTORS];
};

struct NVRMPhysicalPortEntry {
    uint32_t portId; // 1-based AGDC port ID
    uint32_t physicalIndex;
    NvKmsKapiConnector dpConnector;
    NvKmsKapiConnector nonDpConnector;
    NvKmsConnectorType connectorType;
    bool hasDp;
    bool hasNonDp;
    bool internal;
    bool connected;
    NvKmsConnectorSignalFormat activeSignalFormat;
    NvKmsKapiDisplay connectedDisplay;
    int32_t boundHead; // -1 if unbound
};

// The event worker and submitter serialize on displayFlipLock. Only the completion query is lock-free.
struct NVRMFlipState {
    uint64_t attempt;
    uint64_t submitted;
    uint64_t completed;
    uint32_t pending;

    bool busy() const { return pending != 0U; }

    uint64_t accept(uint32_t mask) {
        ++submitted;
        pending = mask;
        if (!mask) {
            __atomic_store_n(&completed, submitted, __ATOMIC_RELEASE);
        }
        return submitted;
    }

    bool occurred(uint32_t layer, uint64_t observedAttempt) {
        if (layer >= NVRM_DISPLAY_MAX_FLIP_LAYERS) {
            return false;
        }
        const uint32_t bit = 1U << layer;
        if (observedAttempt != __atomic_load_n(&attempt, __ATOMIC_RELAXED) || !(pending & bit)) {
            return false;
        }
        pending &= ~bit;
        if (pending != 0U) {
            return false;
        }
        __atomic_store_n(&completed, submitted, __ATOMIC_RELEASE);
        return true;
    }

    void quiesce() {
        __atomic_add_fetch(&attempt, 1ULL, __ATOMIC_RELEASE);
        pending = 0U;
        __atomic_store_n(&completed, submitted, __ATOMIC_RELEASE);
    }
};

struct NVRMHeadDisplayState {
    NVDADisplayFramebuffer *framebuffer;
    NvKmsKapiDisplay activeDisplay;
    NvKmsKapiConnector activeConnector;
    uint32_t activePortId;
    uint32_t activePhysicalIndex;
    NvKmsConnectorSignalFormat activeSignalFormat;
    NvKmsConnectorType activeConnectorType;
    struct NvKmsKapiDisplayMode activeMode;
    IODeviceMemory *scanoutRange;
    OSObject *readerOwner;
    struct NvKmsKapiSurface *scanoutSurf;
    NVRMDisplaySurfaceHandle *activeCachedSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    NVRMDisplaySurfaceHandle *retireCachedSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    // The old and submitted slots can both be hardware readers. Coalesce new requests in the third.
    static constexpr uint32_t kAuxSlots = 3U;
    struct Cursor {
        uint32_t slot;
        NvS16 x, y;
        bool visible;
        bool valid;
    };
    Cursor cursor;
    Cursor requestedCursor;
    struct NvKmsKapiMemory *cursorMem[kAuxSlots];
    struct NvKmsKapiSurface *cursorSurf[kAuxSlots];
    void *cursorCpu[kAuxSlots];
    struct NvKmsKapiMemory *olutMem[kAuxSlots];
    struct NvKmsKapiSurface *olutSurf[kAuxSlots];
    void *olutCpu[kAuxSlots];
    decltype(NvKmsKapiHeadModeSetConfig::olut) pendingOlut;
    uint32_t olutSlot;
    uint32_t olutEntries;
    uint32_t olutVssSegments;
    bool olutEnabled;
    bool olutOwnedByPipe;
    struct NvKmsKapiMemory *ilutMem[2];
    struct NvKmsKapiSurface *ilutSurf[2];
    void *ilutCpu[2];
    uint32_t ilutSlot;
    uint32_t ilutEntries;
    uint32_t ilutVssSegments;
    bool ilutEnabled;
    bool vrrSupported;
    bool vrrEnabled;
    enum NvKmsDpyVRRType vrrType;
    uint32_t vrrMinHz;
    uint32_t vrrMaxHz;
    uint32_t verticalBlankingExtension;
    bool hdrSupported;
    bool hdrEnabled;
    enum NvKmsInfoFrameEOTF hdrEotf;
    struct NvKmsHDRStaticMetadata hdrMeta;
    enum NvKmsOutputColorimetry colorimetry;
    uint32_t colorFormat;
    uint32_t colorBpc;
    enum NvKmsRotation layerRotation;
    bool layerCscActive[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    bool layerFmtSwapActive[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    bool layerWasFp16[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    struct NvKmsCscMatrix layerCscMatrix[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    uint32_t activeScanoutWidth;
    uint32_t activeScanoutHeight;
    bool activeScanoutSwapRB;
    NVRMFlipState flip;

    struct {
        NvU16 srcX, srcY, srcWidth, srcHeight;
        NvS16 dstX, dstY;
        NvU16 dstWidth, dstHeight;
    } primaryViewport;

    uint32_t nextOlutSlot() const { return (olutSlot + 1U) % kAuxSlots; }
    uint32_t nextCursorSlot() const { return (cursor.slot + 1U) % kAuxSlots; }

    NvKmsKapiSurface *cursorSurface(const Cursor &state) const {
        return state.valid && state.visible ? cursorSurf[state.slot] : nullptr;
    }

    bool hasPendingUpdates() const {
        const auto &c = requestedCursor;
        return pendingOlut.enabled ||
               c.slot != cursor.slot ||
               c.x != cursor.x ||
               c.y != cursor.y ||
               c.visible != cursor.visible ||
               c.valid != cursor.valid;
    }

    void configureAux(NvKmsKapiHeadRequestedConfig &hc, bool modeset) const {
        auto &cc = hc.cursorRequestedConfig;
        const auto &c = requestedCursor;
        cc.surface = cursorSurface(c);
        cc.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_NON_PREMULT_ALPHA;
        cc.dstX = c.x;
        cc.dstY = c.y;
        cc.flags.surfaceChanged = cc.surface != cursorSurface(cursor);
        cc.flags.dstXYChanged = cc.flags.surfaceChanged || c.x != cursor.x || c.y != cursor.y;
        if (pendingOlut.enabled) {
            hc.modeSetConfig.olut = pendingOlut;
            hc.flags.olutChanged = NV_TRUE;
        } else if (modeset && olutEnabled) {
            auto &lut = hc.modeSetConfig.olut;
            lut.enabled = NV_TRUE;
            lut.lutSurface = olutSurf[olutSlot];
            lut.vssSegments = olutVssSegments;
            lut.lutEntries = olutEntries;
        }
    }

    void acceptPresentation(const NvKmsKapiHeadRequestedConfig &hc) {
        if (hc.flags.olutChanged) {
            const auto &lut = hc.modeSetConfig.olut;
            olutEnabled = lut.enabled;
            if (olutEnabled && lut.lutSurface != olutSurf[olutSlot]) {
                olutSlot = nextOlutSlot();
            }
            pendingOlut = decltype(pendingOlut) {};
            olutEntries = lut.lutEntries;
            olutVssSegments = lut.vssSegments;
        }
        const auto &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
        if (primary.flags.surfaceChanged && primary.config.surface) {
            const auto &c = primary.config;
            primaryViewport.srcX = c.srcX;
            primaryViewport.srcY = c.srcY;
            primaryViewport.srcWidth = c.srcWidth;
            primaryViewport.srcHeight = c.srcHeight;
            primaryViewport.dstX = c.dstX;
            primaryViewport.dstY = c.dstY;
            primaryViewport.dstWidth = c.dstWidth;
            primaryViewport.dstHeight = c.dstHeight;
        }
        if (hc.flags.modeChanged || primary.flags.ilutChanged) {
            const auto &lut = primary.config.ilut;
            ilutEnabled = lut.enabled;
            if (ilutEnabled) {
                ilutSlot = lut.lutSurface == ilutSurf[1] ? 1U : 0U;
            }
            ilutEntries = lut.lutEntries;
            ilutVssSegments = lut.vssSegments;
        }
    }

    uint32_t activeLayers() const {
        if (!modeActive || dpmsOff) {
            return 0U;
        }
        uint32_t mask = (scanoutSurf || activeCachedSurf[0]) ? 1U << NVKMS_KAPI_LAYER_PRIMARY_IDX : 0U;
        for (uint32_t i = 1; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            if (activeCachedSurf[i] != nullptr) {
                mask |= 1U << i;
            }
        }
        return mask;
    }

    NVRMDisplayHeadEventFn headEventCb;
    void *headEventCtx;
    uint32_t headEventRefs;
    bool modeActive;
    bool dpmsOff;
};

struct NVRMOpenAdapter {
    nv_state_t nv;
    nv_dma_device dmaDev;
    NVRMGpuInfo info;
    IOPCIDevice *pciDevice;
    IOWorkLoop *workLoop;
    IOFilterInterruptEventSource *intrSources[kNVRMMaxMsixVectors];
    uint32_t intrCount;
    IOTimerEventSource *rcTimer;
    os_work_queue *workQueue;
    IOLock *adapterLock;
    IOLock *pmTransitionLock;
    IOLock *pmHookLock;
    IOLock *mmapLock;
    IOLock *displayFlipLock;
    IOLock *displayTopologyLock;
    NVRMPmHookFn preSuspendHook;
    NVRMPmHookFn postResumeHook;
    void *pmHookContext;
    bool allMappingsRevoked;
    bool safeToMmap;
    IOSimpleLock *eventLock;
    IOSimpleLock *nvkmsDeviceLock;
    uint32_t nvkmsKapiRefCount;
    bool nvkmsKapiDraining;
    NVRMDisplaySurfaceHandle *deferredSurfaces;
    NVRMEventSlot eventSlots[kNVRMMaxEventCallbacks];
    struct NvKmsKapiFunctionsTable nvkmsKapiTable;
    struct NvKmsKapiDevice *nvkmsKapiDevice;
    struct NVScanoutBacking *scanoutBackings;
    struct NvKmsKapiDeviceResourcesInfo *nvkmsResInfo;
    NVRMDisplayFlipScratch *displayFlipScratch;
    bool displayIsGpuL2Coherent;
    bool flipEventsEnabled;
    struct nvkms_per_open *nvkmsQueryOpen;
    NvKmsDeviceHandle nvkmsQueryDevHandle;
    NvKmsDispHandle nvkmsQueryDispHandle;
    NVDC *agdcService;
    NVRMConnectorEntry connectors[NVKMS_KAPI_MAX_CONNECTORS];
    uint32_t connectorCount;
    NVRMPhysicalPortEntry physicalPorts[NVKMS_KAPI_MAX_CONNECTORS];
    uint32_t physicalPortCount;
    NvKmsKapiDisplay headAssignedDisplay[NVKMS_KAPI_MAX_HEADS];
    NVRMHeadDisplayState heads[NVKMS_KAPI_MAX_HEADS];
    uint32_t numHeads;
    uint32_t numHwHeads;
    uint8_t pciSubClass;
    bool nvkmsKapiReady;
    bool nvkmsOwnerHeld;
    bool firstModesetCommitted;
    bool consoleDisabled;
    bool rmEventLocksInit;
    bool rmPrivateInit;
    bool rmAdapterInit;
    uint32_t openRefCount;

    // Kernel RMAPI client hierarchy owned by NVRMOpen.
    NvHandle rmClient;
    NvHandle rmDevice;
    NvHandle rmSubDevice;
    NvHandle rmDisplayCommon;
    NvHandle rmI2c;
    NvHandle rmDefaultVirtMem;
    NvHandle rmUsermode;
    NvHandle rmNonStallEvent;
    void *rmNonStallCb;
    NvHandle rmRcErrorEvent;
    void *rmRcErrorCb;
    NvHandle rmRusd;
    void *rmRusdMap;
    IOLock *rmTelemetryLock;
    NVRMGpuTelemetry rmLiveTelemetryCache;
    IOLock *backlightLock;
    bool backlightBusy;
    NVRMBacklightState backlight;
    uint64_t rmLiveTelemetryNs;
    void *rmUsermodeMap;
    uint32_t rmNextHandle;
    uint32_t rmDeviceInstance;
    uint32_t rmSubDeviceInstance;
    bool rmClientReady;
    bool pmumonClkUnsupported;
    bool gpumonUtilUnsupported;
    bool rusdPollUnsupported;
    bool suspended;
    uint32_t copyEngines[kNVRMMaxCopyEngines];
    uint32_t asyncCopyEngines[kNVRMMaxCopyEngines];
    uint32_t asyncCopyEngineCount;
    uint32_t copyEngineCount;
    volatile uint32_t asyncCopyEngineCursor;
    uint32_t grEngines[kNVRMMaxGrEngines];
    uint32_t grEngineCount;
    volatile uint32_t asyncComputeGrCursor;
    uint32_t nvdecEngines[NV2080_ENGINE_TYPE_NVDEC_SIZE];
    uint32_t nvencEngines[NV2080_ENGINE_TYPE_NVENC_SIZE];
    uint32_t nvdecEngineCursor;
    uint32_t nvencEngineCursor;
    uint32_t tpcCount;
    volatile uint32_t fifoNotifySeq;
    volatile uint64_t bar1WcAllocatedBytes;
    NVRMMemoryHandle *bar1Readback;
    uint64_t bar1StaticOffset;
    uint64_t bar1StaticBytes;
    uint64_t bar1DynamicBytes;
#ifdef DEBUG
    uint64_t bar1LastTransitionBytes;
#endif
    char vbiosVersion[32];
};

namespace NVRMOpenRegistry {

bool initialize();
void shutdown();

bool retainGlobalRm();
void releaseGlobalRm();
bool retainGlobalNvkms();
void releaseGlobalNvkms();

IOLock *getKernelMapLock();
IOLock *getNvkmsLock();
uint32_t getNvkmsPrimaryHwHead(struct NvKmsKapiDevice *device, uint32_t apiHead);
bool armNvkmsFlip(struct NvKmsKapiDevice *device, uint32_t head);
bool currentNvkmsFlip(struct NvKmsKapiDevice *device, uint32_t head);
void stopNvkmsEvents(struct NvKmsKapiDevice *device);
struct NvKmsKapiDevice *retainNvkmsDeviceLocked(NVRMOpenAdapter *adapter);
struct NvKmsKapiDevice *retainNvkmsDevice(NVRMOpenAdapter *adapter);
void drainDeferredSurfaces(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev);
void releaseNvkmsDevice(NVRMOpenAdapter *adapter);
void drainNvkmsDevice(NVRMOpenAdapter *adapter);
bool displayWriteCombineAllowed();
bool lookupKernelMappingPhys(const void *virtualAddr,
                             uint64_t *outPhysAddr,
                             uint64_t *outLength,
                             bool requireWC = false);
void drainScanoutBackings(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev, bool stopped);
os_work_queue *allocWorkQueue();
void freeWorkQueue(os_work_queue *queue);

bool registerAdapter(NVRMOpenAdapter *adapter);
void unregisterAdapter(NVRMOpenAdapter *adapter);

NVRMOpenAdapter *findByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
IOPCIDevice *findPciDeviceByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
NVRMOpenAdapter *findByIndex(uint32_t index);
NVRMOpenAdapter *findByGpuId(uint32_t gpuId);
uint32_t enumerateAdapters(nv_gpu_info_t *outInfo, uint32_t maxEntries);
nv_state_t *getControlState();
bool adapterOwnsBootConsole(const NVRMOpenAdapter *adapter, PE_Video *outConsoleInfo);
bool isBootConsoleHandedOff();

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask);

void queryPowerSource(bool *outAcPlugged, bool *outBatteryPresent, bool forceRefresh = false);
bool updatePowerSourceCache(bool acPlugged, bool batteryPresent);

bool rmClientInit(NVRMOpenAdapter *adapter);
void rmClientShutdown(NVRMOpenAdapter *adapter);
NvHandle rmAllocHandle(NVRMOpenAdapter *adapter);

IOReturn rmVaspaceAlloc(NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace);
void rmSetUploadBudget(NVRMOpenAdapter *adapter);
void rmVaspaceRetain(NVRMVASpaceHandle *vaspace);
void rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace);

void releaseSgtImport(NVRMSgtImport *imp);
NvS32 allocKernelExportFd(nv_file_private_t **outNvfp);
void releaseKernelExportFd(NvS32 fd);
void initKernelKapiCopyin();
void shutdownKernelKapiCopyin();
void setKernelKapiCopyinRange(const void *ptr, size_t len);
void clearKernelKapiCopyinRange();

bool nvkmsAllocQueryClient(NVRMOpenAdapter *adapter);
void nvkmsFreeQueryClient(NVRMOpenAdapter *adapter);
bool nvkmsOwnsPanel(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display);
void nvkmsResetBacklight(NVRMOpenAdapter *adapter, uint32_t head = NVKMS_KAPI_MAX_HEADS);
bool nvkmsProbeBacklight(
    NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t head, bool isDp, uint32_t *percent);
bool nvkmsSetBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t percent, bool restore);
IOACPIPlatformDevice *findPciAcpiDevice(IOPCIDevice *pci);
bool nvkmsQueryDpyAttribute(NVRMOpenAdapter *adapter,
                            NvKmsKapiDisplay displayHandle,
                            enum NvKmsDpyAttribute attribute,
                            int64_t *outValue);
bool nvkmsQueryDpyDynamicData(NVRMOpenAdapter *adapter,
                              NvKmsKapiDisplay displayHandle,
                              enum NvKmsDpyVRRType *outVrrType,
                              bool *outSupportsHdr,
                              uint32_t *outMaxPixelClockKHz = nullptr,
                              NvKmsDpyOutputColorFormatInfo *outColorFormats = nullptr);
void nvkmsNotifyHeadEvent(NVRMOpenAdapter *adapter, uint32_t headIndex, uint32_t eventType, uint64_t data);

IOReturn rmDisplayI2cTransfer(NVRMOpenAdapter *adapter,
                              uint32_t displayId,
                              uint8_t addr8Bit,
                              bool useSubAddr,
                              uint8_t subAddr,
                              bool isWrite,
                              uint8_t *buffer,
                              uint32_t length);
IOReturn rmDisplayDpAuxNative(NVRMOpenAdapter *adapter,
                              uint32_t displayId,
                              uint32_t dpcdAddr,
                              bool isWrite,
                              uint8_t *buffer,
                              uint32_t *inOutLength);
IOReturn rmDisplayDpAuxI2c(NVRMOpenAdapter *adapter,
                           uint32_t displayId,
                           uint32_t i2cAddr7Bit,
                           bool isWrite,
                           bool middleOfTransaction,
                           uint8_t *buffer,
                           uint32_t *inOutLength);

IOReturn rmMemoryAlloc(NVRMOpenAdapter *adapter,
                       uint64_t sizeBytes,
                       uint32_t flags,
                       NVRMMemoryHandle **outHandle,
                       NVRMMemoryDesc *outDesc);
IOReturn rmMemoryImportPhys(NVRMOpenAdapter *adapter,
                            const uint64_t *pagePhysAddrs,
                            uint32_t pageCount,
                            uint32_t flags,
                            NVRMMemoryHandle **outHandle);
IOReturn rmMemoryImportPhysOwned(NVRMOpenAdapter *adapter,
                                 uint64_t *pagePhysAddrs,
                                 uint32_t pageCount,
                                 uint32_t flags,
                                 NVRMMemoryHandle **outHandle);
void rmMemoryRetain(NVRMMemoryHandle *handle);
void rmMemoryRelease(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);
void rmMemoryFree(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

IOReturn rmMemoryMapGpuVa(NVRMOpenAdapter *adapter,
                          NVRMVASpaceHandle *vaspace,
                          NVRMMemoryHandle *memory,
                          uint64_t fixedGpuVa,
                          uint64_t offsetBytes,
                          uint64_t sizeBytes,
                          uint32_t flags,
                          uint64_t *outGpuVa);
IOReturn rmMemoryUnmapGpuVa(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            NVRMMemoryHandle *memory,
                            uint64_t gpuVa);

IOReturn rmChannelAlloc(NVRMOpenAdapter *adapter,
                        const NVRMChannelCreateParams *params,
                        NVRMChannelHandle **outChannel,
                        NVRMChannelInfo *outInfo);
void rmChannelFree(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel);
void rmChannelKickDoorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut);
IOReturn rmChannelReset(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t resetReason, uint32_t *outGpGet);
IOReturn rmChannelSetPriority(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t priorityLevel);
bool rmChannelGetError(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t *outErrorCode);
IOReturn rmReadPtimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs);
#ifdef DEBUG
bool rmGetBar1Usage(
    NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available, uint64_t *largest);
#endif
IOReturn rmRegisterVblankCallback(NVRMOpenAdapter *adapter,
                                  uint32_t headIndex,
                                  void (*proc)(void *, void *),
                                  void *parm1,
                                  void *parm2,
                                  NvHandle *outHandle);
IOReturn rmSetVblankNotification(NVRMOpenAdapter *adapter, NvHandle handle, bool enable);
void rmUnregisterVblankCallback(NVRMOpenAdapter *adapter, NvHandle handle);
IOReturn rmQueryTelemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry, bool queryLive);
IOReturn suspendAdapter(NVRMOpenAdapter *adapter);
IOReturn resumeAdapter(NVRMOpenAdapter *adapter);
void shutdownAdapter(NVRMOpenAdapter *adapter);

IOReturn nvkmsDisplayFlip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req);
bool nvkmsDisplayIsFlipPending(NVRMOpenAdapter *adapter, uint32_t headIndex);
IOReturn nvkmsDisplayGetHeadForFramebuffer(NVRMOpenAdapter *adapter, const void *ioFramebuffer, uint32_t *outHeadIndex);
IOReturn nvkmsDisplayGetHeadInfo(NVRMOpenAdapter *adapter, uint32_t headIndex, NVRMDisplayHeadInfo *outInfo);
IOReturn nvkmsDisplaySurfaceCreate(NVRMOpenAdapter *adapter,
                                   const NVRMDisplaySurfaceDesc *desc,
                                   NVRMDisplaySurfaceHandle **outSurface);
void nvkmsDisplaySurfaceRetain(NVRMDisplaySurfaceHandle *surface);
void nvkmsDisplaySurfaceDestroy(NVRMOpenAdapter *adapter, NVRMDisplaySurfaceHandle *surface);
IOReturn nvkmsCommitAuxLocked(NVRMOpenAdapter *adapter, uint32_t headIndex, struct NvKmsKapiDevice *dev);
IOReturn nvkmsCommitVrrStateLocked(NVRMOpenAdapter *adapter, uint32_t headIndex, struct NvKmsKapiDevice *dev);
bool nvkmsPopulatePrimaryLayerForModesetLocked(const NVRMHeadDisplayState &head,
                                               struct NvKmsKapiHeadRequestedConfig &hc);
IOReturn nvkmsDisplayFlipEx(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequestEx *req);
uint64_t nvkmsDisplayGetCompletedFlipSeq(NVRMOpenAdapter *adapter, uint32_t headIndex);
bool nvkmsDisplaySemaphoreTryInit(NVRMOpenAdapter *adapter, uint32_t semIndex);
void nvkmsDisplaySemaphoreSignal(NVRMOpenAdapter *adapter, uint32_t semIndex);
void nvkmsDisplaySemaphoreCancel(NVRMOpenAdapter *adapter, uint32_t semIndex);
IOReturn nvkmsDisplayRegisterHeadCb(NVRMOpenAdapter *adapter,
                                    uint32_t headIndex,
                                    NVRMDisplayHeadEventFn callback,
                                    void *context);
void nvkmsDisplayUnregisterHeadCb(NVRMOpenAdapter *adapter,
                                  uint32_t headIndex,
                                  NVRMDisplayHeadEventFn callback,
                                  void *context);
enum NvKmsLutTransferMode : uint8_t {
    NV_LUT_TF_NONE = 0,
    NV_LUT_TF_SRGB_TO_PQ = 1,
    NV_LUT_TF_LINEAR_TO_PQ = 2,
};

bool nvkmsUploadLutSurface(NVRMOpenAdapter *adapter,
                           uint32_t headIndex,
                           bool isOlut,
                           const uint16_t *r,
                           const uint16_t *g,
                           const uint16_t *b,
                           uint32_t entryCount,
                           uint32_t bitWidth,
                           bool enabled,
                           struct NvKmsKapiSurface **outSurf,
                           uint32_t *outVssSegments,
                           uint32_t *outLutEntries,
                           bool isFp16 = false,
                           NvKmsLutTransferMode tfMode = NV_LUT_TF_NONE);
void nvkmsFreeHeadAuxSurfaces(NVRMOpenAdapter *adapter,
                              uint32_t headIndex,
                              struct NvKmsKapiDevice *devOverride = nullptr);

#ifdef DEBUG
extern bool gDebugLogging;
#else
static constexpr bool gDebugLogging = false;
#endif

}

#define NVRM_LOG(fmt, ...) IOLog("NVRMOpen: " fmt "\n", ##__VA_ARGS__)

#ifdef DEBUG
#define NVRM_DBG(fmt, ...)                                                                                             \
    do {                                                                                                               \
        if (NVRMOpenRegistry::gDebugLogging) {                                                                         \
            IOLog("NVRMOpen [DBG]: " fmt "\n", ##__VA_ARGS__);                                                         \
        }                                                                                                              \
    } while (0)
#else
#define NVRM_DBG(fmt, ...)                                                                                             \
    do {                                                                                                               \
    } while (0)
#endif

#endif
