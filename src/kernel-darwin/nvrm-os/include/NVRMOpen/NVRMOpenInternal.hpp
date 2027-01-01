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
#include <class/clc570.h>
#include <class/clc670.h>
#include <class/clc770.h>
#include <class/clc970.h>
#include <class/clca70.h>
#include <class/clcb70.h>
#include <nvkms.h>
#include <nvkms-kapi.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#include <nvkms-api.h>
#pragma clang diagnostic pop

NvU64 NV_API_CALL os_get_monotonic_time_ns(void);
}

struct os_work_queue;
class NVDADisplayFramebuffer;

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
struct NVRMPlatformPower;

struct nv_dma_device {
    NVRMOpenAdapter *adapter;
    uint32_t addressBits;
};

struct NVRMSgtImport {
    uint64_t *physPages;
    uint32_t pageCount;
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
    uint32_t dispatches;
    uint32_t draining;
    void *context;
};

struct NVRMDisplayFlipScratch {
    struct NvKmsKapiRequestedModeSetConfig cfg;
    struct NvKmsKapiModeSetReplyConfig reply;
};

struct NVDisplayClassLimits {
    uint32_t maxRasterTotal;
    uint32_t maxSyncBlankEnd;
    uint32_t maxViewport;
    bool supportsHdmi10;
    bool supportsFrl;
    bool supportsFrl422;

    static constexpr NVDisplayClassLimits forClass(uint32_t displayClass) {
        switch (displayClass) {
        case NVC570_DISPLAY:
        case NVC670_DISPLAY:
        case NVC770_DISPLAY:
            return {INT16_MAX, INT16_MAX, 8192, displayClass != NVC570_DISPLAY, displayClass != NVC570_DISPLAY, false};
        case NVC970_DISPLAY:
        case NVCA70_DISPLAY:
        case NVCB70_DISPLAY:
            // Only raster totals widen on EVO4. Sync end and both blank boundaries remain 15-bit.
            return {UINT16_MAX, INT16_MAX, 16384, true, true, true};
        default:
            return {};
        }
    }
};

struct NVRMReadbackLinkState {
    NvKmsDpyAttributeCurrentColorFormatValue format;
    NvKmsDpyAttributeColorBpcValue bpc;
    NvKmsDpyAttributeColorRangeValue range;
    NvKmsDpyAttributeDigitalSignalValue digitalSignal;
    bool valid;
};

struct NVRMVrrRange {
    struct Rate {
        uint16_t nominal;
        uint16_t minimum;
    };
    Rate rates[4];
    uint16_t minimum;
    uint16_t maximum;
    bool hdmi;

    bool operator==(const NVRMVrrRange &other) const {
        static_assert(__has_unique_object_representations(Rate));
        return minimum == other.minimum &&
               maximum == other.maximum &&
               hdmi == other.hdmi &&
               !memcmp(rates, other.rates, sizeof(rates));
    }
};

struct NVRMOutputCaps {
    // IOGraphics packs RGB, YCbCr444 and YCbCr422 depths into consecutive bytes.
    static constexpr uint32_t kLaneMask = UINT8_MAX;
    static constexpr unsigned k444 = 8U;
    static constexpr unsigned k422 = 16U;
    static constexpr uint32_t allDepths(uint32_t bits) { return bits | (bits << k444) | (bits << k422); }
    static constexpr uint32_t lane(uint32_t depths, unsigned shift) { return (depths >> shift) & kLaneMask; }

    uint32_t depths;
    uint32_t tmdsKHz;
    uint32_t tmds422KHz;
    bool yuv420;
    bool hdmi;
    bool audio;
    bool selectableRange;
    uint32_t hdrDepths;
    NvKmsHDRStaticMetadata hdrMetadata;
    NVRMVrrRange vrr;

    bool sameVisualCaps(const NVRMOutputCaps &other) const {
        static_assert(__has_unique_object_representations(NvKmsHDRStaticMetadata));
        return depths == other.depths &&
               hdrDepths == other.hdrDepths &&
               tmdsKHz == other.tmdsKHz &&
               tmds422KHz == other.tmds422KHz &&
               hdmi == other.hdmi &&
               yuv420 == other.yuv420 &&
               selectableRange == other.selectableRange &&
               vrr == other.vrr &&
               !memcmp(&hdrMetadata, &other.hdrMetadata, sizeof(hdrMetadata));
    }

    bool operator==(const NVRMOutputCaps &other) const { return sameVisualCaps(other) && audio == other.audio; }
};

static inline uint32_t alignPitch256(uint32_t width, uint32_t bytesPerPixel) {
    return ((width * bytesPerPixel) + 255U) & ~255U;
}

static inline uint64_t scanoutCapacity(uint32_t width, uint32_t height, uint32_t bytesPerPixel, uint64_t logical) {
    const auto normal = static_cast<uint64_t>(alignPitch256(width, bytesPerPixel)) * height;
    const auto rotated = static_cast<uint64_t>(alignPitch256(height, bytesPerPixel)) * width;
    const auto physical = normal > rotated ? normal : rotated;
    return physical > logical ? physical : logical;
}

struct NVRMDisplayViewport {
    NvKmsSize input;
    NvKmsRect output;
};

struct NVRMConnectorEntry {
    NvKmsKapiConnector handle;
    NvKmsConnectorType type;
    uint32_t physicalIndex;
    uint32_t portId; // 1-based physical port ID
    NvKmsConnectorSignalFormat signalFormat;
    uint32_t numIncompatible;
    NvKmsKapiConnector incompatibleHandles[NVKMS_KAPI_MAX_CONNECTORS];
};

struct NVRMPhysicalPortEntry {
    uint32_t portId; // 1-based AGDC port ID
    uint32_t physicalIndex;
    bool hasDp;
    bool hasNonDp;
    bool hdmi6G;
    bool internal;
};

struct NVRMDisplayBinding {
    NvKmsKapiDisplay display;
    NvKmsKapiConnector connector;
    uint32_t portId;
    uint32_t stream;
    bool yuv420;
};

enum class NVRMDisplayAudioPower : uint8_t { On, Off, Restoring };

struct NVRMDisplayAudioHold {
    NvKmsKapiDisplay display;
    NVRMDisplayAudioPower state;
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

struct NVHeadTeardownHandles {
    struct Aperture {
        IODeviceMemory *range;
        void *cpu;
    };
    struct Scanout {
        NvKmsKapiMemory *memory;
        uint64_t capacityBytes;
        static constexpr uint32_t kViewCount = 2;
        NvKmsKapiSurface *views[kViewCount];
        Aperture aperture;
        bool knownBlack;

        // Packed 8- and 10-bit views share storage. FP16 has a separate allocation.
        NvKmsKapiSurface *view(int32_t depth) const { return views[depth == 1]; }
        void release(struct NVRMOpenAdapter *adapter, NvKmsKapiDevice *device) const;
    };
    bool notify = false;
    bool apertureFailed = false;
    uint64_t sequence = 0;
    struct NvKmsKapiDevice *dev = nullptr;
    Scanout scanout {};
    NVRMDisplaySurfaceHandle *activeCachedSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    NVRMDisplaySurfaceHandle *retireCachedSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};

    bool syncRouting = false;
    bool restorePanel = false;
};

struct NVRMHeadDisplayState {
    NVDADisplayFramebuffer *framebuffer;
    OSObject *readerOwner;
    struct Layer {
        NVRMDisplaySurfaceHandle *surface;
        NVRMDisplaySurfaceHandle *retiring;
        NvKmsCscMatrix csc;
        bool cscActive;
        bool swapRB;
        bool fp16;
    };

    static constexpr uint32_t kCursorSlots = 8U;
    struct Cursor {
        uint32_t slot;
        NvS16 x, y;
        uint16_t hotX, hotY;
        bool visible;
        bool valid;
    };

    Cursor requestedCursor;
    decltype(NvKmsKapiHeadModeSetConfig::olut) pendingOlut;

private:
    Cursor cursor;
    uint64_t cursorFreeNs[kCursorSlots];
    bool cursorInterlocked;

public:
    struct NvKmsKapiMemory *cursorMem[kCursorSlots];
    struct NvKmsKapiSurface *cursorSurf[kCursorSlots];
    void *cursorCpu[kCursorSlots];
    // The active and submitted OLUTs may both have hardware readers. Coalesce requests in the third slot.
    static constexpr uint32_t kOlutSlots = 3U;
    struct NvKmsKapiMemory *olutMem[kOlutSlots];
    struct NvKmsKapiSurface *olutSurf[kOlutSlots];
    void *olutCpu[kOlutSlots];

    struct NvKmsKapiMemory *ilutMem[2];
    struct NvKmsKapiSurface *ilutSurf[2];
    void *ilutCpu[2];
    uint32_t ilutSlot;
    uint32_t ilutEntries;
    uint32_t ilutVssSegments;
    bool ilutEnabled;
    uint32_t vrrMinHz;
    NVRMFlipState flip;

    struct PrimaryPlane {
        NvU16 srcX, srcY, srcWidth, srcHeight;
        NvS16 dstX, dstY;
        NvU16 dstWidth, dstHeight;
        decltype(NvKmsKapiLayerConfig::compParams) compParams;
        NvKmsInputTf inputTf;
        NvKmsInputColorSpace inputColorSpace;
        NvKmsInputColorRange inputColorRange;
    };

    enum class Storage : uint8_t { Invalid, Suspended, Ready };

    struct Committed {
        NvKmsKapiDisplay activeDisplay;
        struct NvKmsKapiDisplayMode activeMode;
        NVHeadTeardownHandles::Scanout scanout;
        uint32_t scanoutPitch;
        int32_t scanoutDepth;
        int32_t backingDepth; // A retained pipe primary can defer reinterpreting the backing.
        uint32_t activeScanoutWidth;
        uint32_t activeScanoutHeight;
        bool hdrEnabled;
        struct NvKmsHDRStaticMetadata hdrMeta;
        uint32_t colorBpc;
        uint32_t colorFormat;
        bool limitedRgb;
        bool vrrEnabled;
        Storage storage;
        bool modeActive;
        bool dpmsOff;
    };

    struct ValidatedPrimary {
        uint32_t width;
        uint32_t height;
        uint32_t pitch;
        uint32_t pixelFormat;
        uint8_t blockLinear;
        uint8_t log2GobsPerBlockY;
        uint8_t tearing;
        bool fp16;
        bool valid;
    };

private:
    Layer _layers[NVRM_DISPLAY_MAX_FLIP_LAYERS];
    PrimaryPlane _primaryPlane;
    Committed _state;
    ValidatedPrimary _validatedPrimary;
    bool _sinkDetached;
    bool _vrrSupported;
    bool _vrrRequested;
    uint16_t _vrrMaxStretch;
    bool _pipeOlut;
    decltype(pendingOlut) olut;
    NvKmsKapiSurface *retiringOlut;

    void retireLayers(NVHeadTeardownHandles &td) {
        _validatedPrimary.valid = false;
        _pipeOlut = false;
        flip.quiesce();
        td.sequence = flip.submitted;
        td.notify = true;
        takeRetiredLayers(td.retireCachedSurf);
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            td.activeCachedSurf[i] = _layers[i].surface;
            _layers[i] = Layer {};
        }
    }

public:
    const Committed &committed() const { return _state; }
    const Layer &layer(unsigned index) const { return _layers[index]; }
    const PrimaryPlane &primaryPlane() const { return _primaryPlane; }

    bool matchesValidatedPrimary(uint32_t width,
                                 uint32_t height,
                                 uint32_t pitch,
                                 uint32_t pixelFormat,
                                 uint8_t blockLinear,
                                 uint8_t log2GobsPerBlockY,
                                 bool tearing,
                                 bool fp16) const {
        return _validatedPrimary.valid &&
               _validatedPrimary.width == width &&
               _validatedPrimary.height == height &&
               _validatedPrimary.pitch == pitch &&
               _validatedPrimary.pixelFormat == pixelFormat &&
               _validatedPrimary.blockLinear == blockLinear &&
               _validatedPrimary.log2GobsPerBlockY == log2GobsPerBlockY &&
               _validatedPrimary.tearing == (tearing ? 1U : 0U) &&
               _validatedPrimary.fp16 == fp16;
    }
    void recordValidatedPrimary(uint32_t width,
                                uint32_t height,
                                uint32_t pitch,
                                uint32_t pixelFormat,
                                uint8_t blockLinear,
                                uint8_t log2GobsPerBlockY,
                                bool tearing,
                                bool fp16) {
        _validatedPrimary = ValidatedPrimary {width,
                                              height,
                                              pitch,
                                              pixelFormat,
                                              blockLinear,
                                              log2GobsPerBlockY,
                                              static_cast<uint8_t>(tearing ? 1U : 0U),
                                              fp16,
                                              true};
    }

    void acceptLayerColor(unsigned index, bool active, const NvKmsCscMatrix &csc, bool swapRB) {
        auto &layer = _layers[index];
        if (layer.cscActive != active ||
            layer.swapRB != swapRB ||
            (active && memcmp(&layer.csc, &csc, sizeof(csc)) != 0)) {
            _validatedPrimary.valid = false;
        }
        layer.cscActive = active;
        layer.csc = csc;
        layer.swapRB = swapRB;
    }

    NVRMDisplaySurfaceHandle *replaceLayer(unsigned index, NVRMDisplaySurfaceHandle *surface, bool fp16) {
        auto &layer = _layers[index];
        if (index != NVKMS_KAPI_LAYER_PRIMARY_IDX || layer.fp16 != fp16) {
            _validatedPrimary.valid = false;
        }
        auto *drop = layer.retiring;
        layer.retiring = layer.surface;
        layer.surface = surface;
        layer.fp16 = fp16;
        return drop;
    }

    bool vrrSupported() const { return _vrrSupported; }
    bool vrrRequested() const { return _vrrSupported && (_vrrRequested || _vrrMaxStretch); }
    bool vrrPending() const { return vrrRequested() != _state.vrrEnabled; }
    bool vrrAttribute() const { return _vrrRequested; }
    uint16_t vrrMaxStretch() const { return _vrrMaxStretch; }
    void setModeVrr(uint16_t stretch) {
        _vrrMaxStretch = _vrrSupported ? stretch : 0U;
        if (vrrPending()) {
            _validatedPrimary.valid = false;
        }
    }
    void requestVrr(bool enabled) {
        _vrrRequested = _vrrSupported && enabled;
        if (vrrPending()) {
            _validatedPrimary.valid = false;
        }
    }
    void setVrrSupported(bool supported, bool newSink) {
        _vrrSupported = supported;
        if (newSink || !supported) {
            _vrrRequested = false;
            _vrrMaxStretch = 0;
            vrrMinHz = 0;
            _validatedPrimary.valid = false;
        }
    }

    void takeRetiredLayers(NVRMDisplaySurfaceHandle *(&retired)[NVRM_DISPLAY_MAX_FLIP_LAYERS]) {
        for (unsigned i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            retired[i] = _layers[i].retiring;
            _layers[i].retiring = nullptr;
        }
    }

    void cacheScanoutView(int32_t depth, NvKmsKapiSurface *view) { _state.scanout.views[depth == 1] = view; }
    void selectScanoutDepth(int32_t depth) { _state.scanoutDepth = depth; }

    void commitBlank(NVHeadTeardownHandles &td) {
        retireLayers(td);
        _state.dpmsOff = true;
        resetCursorLatches();
    }
    void commitDisable(NVHeadTeardownHandles &td) {
        retireLayers(td);
        td.scanout = _state.scanout;
        _state = Committed {};
        retirePending = false;
        replayFailed = false;
        vrrMinHz = 0;
        resetCursor();
    }

    uint64_t pendingApertureBytes;
    bool preparingScanout;
    bool cpuApertureOptional;
    bool clearing;
    bool replayFailed;
    bool retirePending;

    void setAperture(NVHeadTeardownHandles::Aperture aperture) {
        _state.scanout.aperture = aperture;
        _state.scanout.knownBlack = false;
    }
    void restoreViews(NVRMOpenAdapter *adapter);
    void restoreStorage(bool preserved) {
        if (_state.storage == Storage::Suspended || (!preserved && !_state.modeActive))
            _state.storage = preserved ? Storage::Ready : Storage::Invalid;
    }

    void invalidateHardware() {
        if (_state.storage == Storage::Ready)
            _state.storage = Storage::Suspended;
        _validatedPrimary.valid = false;
        flip.quiesce();
        _state.modeActive = false;
        _state.dpmsOff = true;
    }

    void detachSink() {
        // Retain the last scanout and its slot until hardware quiesces, but never replay its display profile.
        _validatedPrimary.valid = false;
        _sinkDetached = true;
        replayFailed = false;
        _pipeOlut = false;
        pendingOlut = decltype(pendingOlut) {};
        olut.enabled = false;
    }
    bool cursorImageChanged() const { return requestedCursor.slot != cursor.slot; }
    void resetCursorLatches() {
        memset(cursorFreeNs, 0, sizeof(cursorFreeNs));
        cursorInterlocked = false;
    }
    void resetCursor() {
        resetCursorLatches();
        cursor = requestedCursor = Cursor {};
    }
    void retireCursorFlip() {
        if (cursorInterlocked) {
            resetCursorLatches();
        }
    }
    bool canUpdateCoreCursor(uint64_t now) const {
        static constexpr uint32_t kLookahead = 2U;
        for (uint32_t i = 1; i <= kLookahead; ++i) {
            const auto slot = (requestedCursor.slot + i) % kCursorSlots;
            if (slot != cursor.slot && cursorFreeNs[slot] <= now) {
                return true;
            }
        }
        return false;
    }
    void acceptCursor(const NvKmsKapiHeadRequestedConfig &hc, uint64_t freeNs = UINT64_MAX, bool interlocked = true) {
        if (hc.flags.modeChanged) {
            resetCursorLatches();
        } else if (hc.cursorRequestedConfig.flags.surfaceChanged) {
            if (cursorSurface(cursor)) {
                cursorFreeNs[cursor.slot] = freeNs;
            }
            cursorInterlocked = interlocked;
        }
        cursor = requestedCursor;
    }
    void resetAux() {
        _pipeOlut = false;
        resetCursor();
        pendingOlut = decltype(pendingOlut) {};
        olut = decltype(olut) {};
        retiringOlut = nullptr;
        ilutEnabled = false;
    }

    uint32_t nextOlutSlot() const {
        // Only a busy head can coalesce a queued gamma without a fallible hardware submission.
        const auto *reserved = flip.busy() ? retiringOlut : pendingOlut.lutSurface;
        for (uint32_t i = 0; i < kOlutSlots - 1U; ++i) {
            const auto *surface = olutSurf[i];
            if (!surface || (surface != olut.lutSurface && surface != reserved)) {
                return i;
            }
        }
        return kOlutSlots - 1U;
    }
    uint32_t nextCursorSlot(uint64_t now) const {
        if (flip.busy() && cursorImageChanged() && cursorFreeNs[requestedCursor.slot] <= now) {
            return requestedCursor.slot;
        }
        for (uint32_t i = 1; i < kCursorSlots; ++i) {
            const auto slot = (cursor.slot + i) % kCursorSlots;
            if (slot != requestedCursor.slot && cursorFreeNs[slot] <= now) {
                return slot;
            }
        }
        return kCursorSlots;
    }

    NvKmsKapiSurface *cursorSurface(const Cursor &state) const {
        return state.valid && state.visible ? cursorSurf[state.slot] : nullptr;
    }

    bool hasPendingUpdates() const { return vrrPending() || hasPendingAux(); }

    bool hasPendingAux() const {
        const auto &c = requestedCursor;
        return pendingOlut.enabled ||
               c.slot != cursor.slot ||
               c.x != cursor.x ||
               c.y != cursor.y ||
               c.visible != cursor.visible ||
               c.valid != cursor.valid;
    }

    void configureActiveHead(NvKmsKapiHeadRequestedConfig &hc) const {
        hc.modeSetConfig.bActive = NV_TRUE;
        hc.modeSetConfig.numDisplays = 1;
        hc.modeSetConfig.displays[0] = _state.activeDisplay;
        hc.modeSetConfig.mode = _state.activeMode;
        hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
        hc.modeSetConfig.vrrEnabled = vrrRequested();
        hc.flags.vrrEnabledChanged = vrrPending();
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
        if (pendingOlut.enabled && !hc.flags.olutChanged) {
            hc.modeSetConfig.olut = pendingOlut;
            hc.flags.olutChanged = NV_TRUE;
            hc.flags.olutFpNormScaleChanged = NV_TRUE;
        } else if (modeset && olut.enabled) {
            hc.modeSetConfig.olut = olut;
        }
    }

    bool pipeOwnsOlut() const { return _pipeOlut && readerOwner && layer(NVKMS_KAPI_LAYER_PRIMARY_IDX).surface; }

    void acceptPresentation(const NvKmsKapiHeadRequestedConfig &hc, bool pipeLut = false) {
        // Only a dirty primary on a flip commits allowVrr. A modeset only enables the capability.
        if (hc.flags.modeChanged) {
            _state.vrrEnabled = false;
        } else if (hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX].flags.surfaceChanged) {
            _state.vrrEnabled = hc.modeSetConfig.vrrEnabled;
        }
        if (hc.flags.olutChanged) {
            retiringOlut = olut.lutSurface;
            olut = hc.modeSetConfig.olut;
            _pipeOlut = olut.enabled && pipeLut;
            pendingOlut = decltype(pendingOlut) {};
        }
        const auto &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
        const auto &c = primary.config;
        if (hc.flags.modeChanged || primary.flags.inputTfChanged) {
            _primaryPlane.inputTf = c.inputTf;
        }
        if (hc.flags.modeChanged || primary.flags.inputColorSpaceChanged) {
            _primaryPlane.inputColorSpace = c.inputColorSpace;
        }
        if (hc.flags.modeChanged || primary.flags.inputColorRangeChanged) {
            _primaryPlane.inputColorRange = c.inputColorRange;
        }
        if (primary.flags.surfaceChanged && c.surface) {
            _primaryPlane.compParams = c.compParams;
            _primaryPlane.srcX = c.srcX;
            _primaryPlane.srcY = c.srcY;
            _primaryPlane.srcWidth = c.srcWidth;
            _primaryPlane.srcHeight = c.srcHeight;
            _primaryPlane.dstX = c.dstX;
            _primaryPlane.dstY = c.dstY;
            _primaryPlane.dstWidth = c.dstWidth;
            _primaryPlane.dstHeight = c.dstHeight;
        }
        if (hc.flags.modeChanged ||
            hc.flags.olutChanged ||
            hc.flags.vrrEnabledChanged ||
            primary.flags.ilutChanged ||
            primary.flags.inputTfChanged ||
            primary.flags.inputColorSpaceChanged) {
            _validatedPrimary.valid = false;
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

    void acceptMode(const NvKmsKapiHeadRequestedConfig &hc,
                    uint32_t width,
                    uint32_t height,
                    int32_t depth,
                    NVHeadTeardownHandles &td,
                    uint32_t newPitch,
                    bool keepPrimary,
                    bool limitedRgb = false) {
        if (newPitch) {
            const auto old = _state.scanout;
            _state.scanout = td.scanout;
            td.scanout = old;
            _state.scanoutPitch = newPitch;
        }
        selectScanoutDepth(depth);
        if (!keepPrimary) {
            _state.backingDepth = depth;
            if (hc.flags.modeChanged) {
                retireLayers(td);
            }
            _layers[NVKMS_KAPI_LAYER_PRIMARY_IDX].swapRB = depth == 1;
            _layers[NVKMS_KAPI_LAYER_PRIMARY_IDX].fp16 = depth == 2;
        }
        acceptPresentation(hc);
        const auto &cfg = hc.modeSetConfig;
        _state.activeDisplay = cfg.displays[0];
        _sinkDetached = false;
        _state.activeMode = cfg.mode;
        _state.activeScanoutWidth = width;
        _state.activeScanoutHeight = height;
        acceptCursor(hc);
        _state.hdrEnabled = cfg.hdrInfoFrame.enabled;
        _state.hdrMeta = cfg.hdrInfoFrame.staticMetadata;
        _state.colorBpc = cfg.colorBpc;
        _state.colorFormat = cfg.colorFormat;
        _state.limitedRgb = limitedRgb;
        _state.storage = Storage::Ready;
        _state.modeActive = true;
        retirePending = false;
        replayFailed = false;
        _state.dpmsOff = false;
        _validatedPrimary.valid = false;
    }

    bool hasScanout(NvKmsKapiDisplay display, uint32_t width, uint32_t height, int32_t depth) const {
        return _state.modeActive && _state.scanoutDepth == depth && canReuseScanout(display, width, height, depth);
    }

    bool canReuseScanout(NvKmsKapiDisplay display, uint32_t width, uint32_t height, int32_t depth) const {
        return _state.storage == Storage::Ready &&
               !_sinkDetached &&
               _state.activeDisplay == display &&
               _state.scanout.memory &&
               _state.scanout.view(_state.scanoutDepth) &&
               _state.scanoutPitch >= alignPitch256(width, depth == 2 ? 8U : 4U) &&
               _state.scanout.capacityBytes >= static_cast<uint64_t>(_state.scanoutPitch) * height &&
               _state.activeScanoutWidth == width &&
               _state.activeScanoutHeight == height &&
               (_state.scanoutDepth == 2) == (depth == 2);
    }

    bool hasActiveSink() const {
        return !_sinkDetached && _state.activeDisplay && _state.modeActive && !_state.dpmsOff;
    }
    bool drives(NvKmsKapiDisplay display) const { return hasActiveSink() && _state.activeDisplay == display; }

    uint32_t activeLayers() const {
        if (!_state.modeActive || _state.dpmsOff) {
            return 0U;
        }
        uint32_t mask =
            (_state.scanout.view(_state.scanoutDepth) || _layers[0].surface) ? 1U << NVKMS_KAPI_LAYER_PRIMARY_IDX : 0U;
        for (uint32_t i = 1; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            if (_layers[i].surface != nullptr) {
                mask |= 1U << i;
            }
        }
        return mask;
    }

    NVRMDisplayHeadEventFn headEventCb;
    void *headEventCtx;
    uint32_t headEventRefs;
};

struct NVRMPendingUnmap;

struct NVRMClientReleases {
    template <typename T> struct List {
        T *head;

        void push(T *entry) {
            entry->nextDeferred = head;
            head = entry;
        }

        template <typename Release> void drain(NVRMOpenAdapter *adapter, Release release) {
            while (auto *entry = head) {
                head = entry->nextDeferred;
                release(adapter, entry);
            }
        }
    };

    struct Batch {
        List<NVRMChannelHandle> channels;
        List<NVRMMemoryHandle> memory;
        List<NVRMVASpaceHandle> vaspaces;
    };

    IORecursiveLock *lock;
    NVRMPendingUnmap *unmaps;
    Batch sleeping;
    Batch quarantined;
};

struct BootConsole {
    enum class Kind { None, EfiBar1Base, LegacyVbiosBar2, InteriorBar1, Foreign };
    Kind kind;
    PE_Video video;
    uint64_t bytes;

    bool owned() const { return kind != Kind::None && kind != Kind::Foreign; }
};

struct NVRMRuntimePower {
    enum State : uint8_t { Active, Idle, Entering, Asleep, Waking, Quarantined };
    State state;
    IOLock *lock;
    thread_call_t timer;
    thread_t transitionOwner;
    uint64_t deadline;
    uint64_t generation;
    uint32_t calls;
    uint32_t joiners;
    uint32_t demandRefs;
    uint32_t passiveRefs;
    uint32_t rmVotes;
    bool allowed;
    bool enabled;
    bool disabled;
    bool expired;
    bool idleRetryPending;
    bool idleRetryLatched = false;
    bool rmRetryUsed;
    bool idlePokeFromInterrupt;
    bool systemTakeover;
    bool stopping;
    bool rmEntered;
    bool pciDozeAttempted;
    bool nvopPowerDownArmed;
    bool gcoff;
#ifdef DEBUG
    const char *idleVeto;
#endif
};

struct NVRMPowerPolicyLimits {
    uint32_t minmW;
    uint32_t defaultmW;
    uint32_t maxmW;
    uint32_t acCeilingmW;
    uint8_t mainPolicyIndex;
    bool valid;
};

struct NV0000_CTRL_SYSTEM_NVPCF_GET_POWER_MODE_INFO_PARAMS;
using NVRMNvpcfState = NV0000_CTRL_SYSTEM_NVPCF_GET_POWER_MODE_INFO_PARAMS;

struct NVRMOpenAdapter {
    nv_state_t nv;
    NVRMRuntimePower runtime;
    thread_t optimusOwner;
    bool runtimeCandidate;
    bool nanoTimerFailed;
    bool nvopCfgOwnerRequested;
    bool nvopDriverCfgOwner;
    bool nvopDynamicPowerCap;
    bool flrFailed;
    enum class Sleep : uint8_t { Awake, StopFailed, StandbyFailed, Standby, Restart };
    Sleep sleep;
    nv_dma_device dmaDev;
    NVRMGpuInfo info;
    IOPCIDevice *pciDevice;
    uint16_t bar1RebarControl;
    IOWorkLoop *workLoop;
    IOFilterInterruptEventSource *intrSources[kNVRMMaxMsixVectors];
    uint32_t intrCount;
    bool rmBottomHalfPending;
    IOTimerEventSource *rcTimer;
    os_work_queue *workQueue;
    IOLock *pmHookLock;
    IOLock *mmapLock;
    IOLock *displayFlipLock;
    IOLock *bar1MapLock;
    NvHandle bar1ProbeVaSpace;
    NvHandle bar1ProbeHandles[NVKMS_KAPI_MAX_HEADS];
    NVRMClientReleases::List<NVRMMemoryHandle> pendingBar1Releases;
    IOLock *displayTopologyLock;
    IOLock *displayI2cLock;
    NVRMPmHookFn preSuspendHook;
    NVRMResumeHookFn postResumeHook;
    NVRMRuntimeIdleHookFn runtimeIdleHook;
    void *pmHookContext;
    bool allMappingsRevoked;
    bool safeToMmap;
    IOSimpleLock *eventLock;
    IOSimpleLock *nvkmsDeviceLock;
    uint32_t nvkmsKapiRefCount;
    bool nvkmsKapiDraining;
    uint64_t surfaceGeneration;
    NVRMDisplaySurfaceHandle *deferredSurfaces;
    NVRMEventSlot eventSlots[kNVRMMaxEventCallbacks];
    struct NvKmsKapiFunctionsTable nvkmsKapiTable;
    struct NvKmsKapiDevice *nvkmsKapiDevice;
    struct NVFramebufferMapping *scanoutBackings;
    IOMemoryMap *platformConsoleMap;
    struct NvKmsKapiDeviceResourcesInfo *nvkmsResInfo;
    NVRMDisplayFlipScratch *displayFlipScratch;
    bool displayIsGpuL2Coherent;
    bool flipEventsEnabled;
    void *nvkmsQueryData;
    NvKmsDeviceHandle nvkmsQueryDevHandle;
    NvKmsDispHandle nvkmsQueryDispHandle;
#ifdef DEBUG
    uint8_t displayConnectedMask;
#endif
    NVRMConnectorEntry connectors[NVKMS_KAPI_MAX_CONNECTORS];
    uint32_t connectorCount;
    NVRMPhysicalPortEntry physicalPorts[NVKMS_KAPI_MAX_CONNECTORS];
    uint32_t physicalPortCount;
    NVRMDisplayBinding bindings[NVKMS_KAPI_MAX_HEADS];
    NVRMDisplayAudioHold audioHolds[NVKMS_KAPI_MAX_HEADS];
    NVRMHeadDisplayState heads[NVKMS_KAPI_MAX_HEADS];
    uint32_t numHeads;
    uint32_t numHwHeads;
    uint8_t pciSubClass;
    bool displayOnly;
    bool nvkmsKapiReady;
    bool nvkmsOwnerHeld;
    bool firstModesetCommitted;
    BootConsole bootConsole;
    bool consoleDisabled;
    enum class ConsoleWindow : uint8_t { Preserved, Borrowed, Released };
    ConsoleWindow consoleWindow;
    bool smallBarNotified;
    bool rmEventLocksInit;
    bool rmPrivateInit;
    bool rmAdapterInit;
    uint32_t openRefCount;

    // Kernel RMAPI client hierarchy owned by NVRMOpen.
    NvHandle rmClient;
    NVRMClientReleases clientReleases;
    NvHandle rmDevice;
    NvHandle rmSubDevice;
    NvHandle rmDisplayCommon;
    NvHandle rmI2c;
    NvHandle rmDefaultVirtMem;
    NvHandle rmUsermode;
    NvHandle rmPtimer;
    NvHandle rmNonStallEvent;
    void *rmNonStallCb;
    NvHandle rmRcErrorEvent;
    void *rmRcErrorCb;
    NvHandle rmRusd;
    void *rmRusdMap;
    IOLock *rmTelemetryLock;
    uint32_t rmTelemetryReaders;
    uint32_t runtimeApiActive = 0;
    NVRMGpuTelemetry rmLiveTelemetryCache;
    IOLock *backlightLock;
    bool backlightBusy;
    NVRMBacklightState backlight;
    uint64_t rmLiveTelemetryNs;
    void *rmUsermodeMap;
    void *rmPtimerMap;
    uint32_t rmNextHandle;
    uint32_t rmDeviceInstance;
    uint32_t rmSubDeviceInstance;
    NVRMPlatformPower *platformPower;
    NVRMPowerPolicyLimits powerLimits;
    bool dynamicBoostTeardownArmed;
    bool mobileConfig;
    bool rmClientReady;
    bool pmumonClkUnsupported;
    bool gpumonUtilUnsupported;
    bool rusdPollUnsupported;
    bool rusdDisablePending;
    bool suspended;
    bool hibernating;
    bool vramPreserved;
    bool stopping;
    uint32_t copyEngines[kNVRMMaxCopyEngines];
    uint32_t asyncCopyEngines[kNVRMMaxCopyEngines];
    uint32_t asyncCopyEngineCount;
    uint32_t copyEngineCount;
    volatile uint32_t asyncCopyEngineCursor;
    uint32_t secondaryGrEngines[kNVRMMaxGrEngines];
    uint32_t secondaryGrEngineCount;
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
    uint32_t bar1Failures;
#endif
    char vbiosVersion[32];
};

namespace NVRMOpenRegistry {

bool initialize();

IOLock *getKernelMapLock();
IOLock *getConsoleAccessLock();
bool bootConsoleHeldLocked();
IOLock *getNvkmsLock();
void finishNvkmsPreflight(NvKmsKapiDevice *device);
#ifdef DEBUG
void flushNvkmsPreflightStats(NvKmsKapiDevice *device);
#endif
uint32_t getNvkmsBootDisplays(struct NvKmsKapiDevice *device);
bool nvkmsSupportsFlipSynchronizedInfoframes(struct NvKmsKapiDevice *device);
uint32_t getNvkmsPrimaryHwHead(struct NvKmsKapiDevice *device, uint32_t apiHead);
bool armNvkmsFlip(struct NvKmsKapiDevice *device, uint32_t head);
bool currentNvkmsFlip(struct NvKmsKapiDevice *device, uint32_t head);
void stopNvkmsEvents(struct NvKmsKapiDevice *device, bool closing = true);
void resumeNvkmsEvents(NvKmsKapiDevice *device);
bool waitForNvkmsResume(const bool *canceled);
struct NvKmsKapiDevice *retainNvkmsDeviceLocked(NVRMOpenAdapter *adapter);
struct NvKmsKapiDevice *retainNvkmsDevice(NVRMOpenAdapter *adapter);
void drainDeferredSurfaces(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev);
void releaseNvkmsDevice(NVRMOpenAdapter *adapter);
bool displayWriteCombineAllowed();
bool lookupKernelMappingPhys(const void *virtualAddr, uint64_t &outPhysAddr, uint64_t &outLength);
#ifdef DEBUG
enum class Bar1Owner { Scanout, Handback, Cursor, Lut, Readback, Offline, Metal };
void logBar1Locked(NVRMOpenAdapter *adapter, Bar1Owner owner, uint64_t bytes, bool failed);
uint32_t retiredScanoutsLocked(NVRMOpenAdapter *adapter);
#endif
void reclaimScanoutApertures(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev);
bool drainScanoutBackings(NVRMOpenAdapter *adapter, struct NvKmsKapiDevice *dev);
os_work_queue *allocWorkQueue();
void closeWorkQueue(os_work_queue *queue);
void freeWorkQueue(os_work_queue *queue);

class TelemetryReader {
public:
    explicit TelemetryReader(NVRMOpenAdapter *adapter);
    ~TelemetryReader();
    explicit operator bool() const { return _adapter != nullptr; }
    TelemetryReader(const TelemetryReader &) = delete;
    TelemetryReader &operator=(const TelemetryReader &) = delete;
    bool rearmIdle = false;

private:
    NVRMOpenAdapter *_adapter = nullptr;
};

class RuntimeAdapterPin {
public:
    RuntimeAdapterPin(NVRMOpenAdapter *adapter, bool allowStopping);
    ~RuntimeAdapterPin();
    explicit operator bool() const { return _adapter != nullptr; }
    RuntimeAdapterPin(const RuntimeAdapterPin &) = delete;
    RuntimeAdapterPin &operator=(const RuntimeAdapterPin &) = delete;

private:
    NVRMOpenAdapter *_adapter = nullptr;
};

NVRMOpenAdapter *findByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
IOPCIDevice *findPciDeviceByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
IOPCIDevice *copyDisplayAudioFunction(IOPCIDevice *gpu);
NVRMDisplayAudioPower queryDisplayAudioPower(IOPCIDevice *audio, NvKmsKapiDisplay display);
void notifyDisplayAudio(NVRMOpenAdapter *adapter, NvKmsKapiDisplay pauseDisplay = 0);
NVRMOpenAdapter *findByIndex(uint32_t index);
NVRMOpenAdapter *findByGpuId(uint32_t gpuId);
uint32_t enumerateAdapters(nv_gpu_info_t *outInfo, uint32_t maxEntries);
nv_state_t *getControlState();
NV_STATUS restorePower(NVRMOpenAdapter *adapter);
#ifdef DEBUG
void publishDisplayMask(NVRMOpenAdapter *adapter, uint32_t index, bool connected);
#endif
bool disableBootConsoleForRm();
void enableBootConsoleForRm();

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask);

bool queryPowerSource(bool *outAcPlugged, bool *outBatteryPresent);
bool isNotebookChassis();
NV_STATUS rmSyncPowerSource(NVRMOpenAdapter *adapter, bool ac);
NV_STATUS rmQueryPowerPolicyLimits(NVRMOpenAdapter *adapter, NVRMPowerPolicyLimits &out);
NV_STATUS rmQueryNvpcfState(NVRMOpenAdapter *adapter, NVRMNvpcfState &out);
NV_STATUS rmSetPowerPolicyLimit(NVRMOpenAdapter *adapter, uint32_t limitmW);

bool rmClientInit(NVRMOpenAdapter *adapter);
bool rmClientShutdown(NVRMOpenAdapter *adapter);
NV_STATUS rmReadCurrentPstate(NVRMOpenAdapter *adapter, uint32_t *pstate = nullptr);
bool rmRuntimeIdle(NVRMOpenAdapter *adapter);
bool setReadbackMapped(NVRMOpenAdapter *adapter, bool mapped);
enum class NVRMRuntimePowerPolicy : uint8_t { Disabled, Default, Fine };
NVRMRuntimePowerPolicy runtimePowerPolicy();
void runtimeIdle(NVRMOpenAdapter *adapter);
NV_STATUS runtimeBusy(NVRMOpenAdapter *adapter, bool holdoff);
void allowRuntimeSuspend(NVRMOpenAdapter *adapter, bool allow);
bool setNvopPowerDown(NVRMOpenAdapter *adapter, bool arm);
void pauseWorkQueue(os_work_queue *queue, bool pause);
bool pciInD0(IOPCIDevice *pci);
bool waitPciIdentity(IOPCIDevice *pci, uint32_t expected);

// Channel destruction can recursively drop ZCULL, mappings and the last VAS reference.
class RmReleaseGuard {
public:
    explicit RmReleaseGuard(NVRMOpenAdapter *adapter) : lock(adapter->clientReleases.lock) {
        IORecursiveLockLock(lock);
    }
    ~RmReleaseGuard() { IORecursiveLockUnlock(lock); }
    RmReleaseGuard(const RmReleaseGuard &) = delete;
    RmReleaseGuard &operator=(const RmReleaseGuard &) = delete;

private:
    IORecursiveLock *lock;
};

bool drainClientUnmaps(NVRMOpenAdapter *adapter);
void drainClientReleases(NVRMOpenAdapter *adapter);

IOReturn rmVaspaceAlloc(NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace);
void rmSetUploadBudget(NVRMOpenAdapter *adapter);
void rmVaspaceRetain(NVRMVASpaceHandle *vaspace);
void rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace);

void releaseSgtImport(NVRMSgtImport *imp);
NvS32 allocKernelExportFd(nv_file_private_t **outNvfp);
void releaseKernelExportFd(NvS32 fd);
bool startNvkmsDispatch();
void stopNvkmsDispatch();
void setKernelKapiCopyinRange(const void *ptr, size_t len);
void clearKernelKapiCopyinRange();

bool nvkmsAllocQueryClient(NVRMOpenAdapter *adapter);
void nvkmsFreeQueryClient(NVRMOpenAdapter *adapter);
void detachSuspendedNvkmsDevice(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev);
NvMuxState nvkmsPanelRoute(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display);
void nvkmsResetBacklight(NVRMOpenAdapter *adapter, uint32_t head = NVKMS_KAPI_MAX_HEADS);
bool nvkmsProbeBacklight(
    NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t head, bool isDp, uint32_t *percent);
bool nvkmsSetBacklight(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display, uint32_t percent, bool restore);
IOACPIPlatformDevice *findPlatformBus();
IOACPIPlatformDevice *findNpcfDevice();
IOACPIPlatformDevice *copyNpcfDevice(NVRMOpenAdapter *adapter);
IOACPIPlatformDevice *findPciAcpiDevice(IOPCIDevice *pci);
bool nvkmsReadOutput(NVRMOpenAdapter *adapter,
                     NvKmsKapiDevice *device,
                     NvKmsKapiDynamicDisplayParams &display,
                     const NVRMConnectorEntry *connector,
                     NVRMOutputCaps &caps);
void nvkmsFinalizeOutput(NvKmsKapiDevice *device, NvKmsKapiDisplay display, bool commit);
bool nvkmsApplyHead(NVRMOpenAdapter *adapter,
                    NvKmsKapiDevice *device,
                    uint32_t head,
                    bool limited,
                    const NVRMDisplayViewport &viewport,
                    bool validate);
// During enumeration only. Zero means no unambiguous EDID CTA match for this wire timing.
uint8_t nvkmsLookupCtaVic(NvKmsKapiDevice *device, NvKmsKapiDisplay display, const NvKmsKapiDisplayModeTimings &timing);
bool nvkmsNeedsLimitedRgb(NvKmsKapiDevice *device, NvKmsKapiDisplay display, const NvKmsKapiDisplayModeTimings &timing);
NVRMReadbackLinkState nvkmsReadLinkState(NVRMOpenAdapter *adapter, NvKmsKapiDisplay display);
bool nvkmsValidateWire(NvKmsKapiDevice *device,
                       NvKmsKapiDisplay display,
                       const NvKmsKapiDisplayModeTimings &timing,
                       uint32_t format,
                       uint32_t bpc,
                       bool yuv420);
bool nvkmsNeeds420(NvKmsKapiDevice *device,
                   NvKmsKapiDisplay display,
                   const NvKmsKapiDisplayModeTimings &timing,
                   bool staged = false);
bool nvkmsHasValidated420(NvKmsKapiDevice *device, NvKmsKapiDisplay display);
bool nvkmsQueryDpyAttribute(NVRMOpenAdapter *adapter,
                            NvKmsKapiDisplay displayHandle,
                            enum NvKmsDpyAttribute attribute,
                            int64_t *outValue);
void nvkmsNotifyHeadEvent(NVRMOpenAdapter *adapter, uint32_t headIndex, uint32_t eventType, uint64_t data);

bool rmDisplayHdmi20(NVRMOpenAdapter *adapter);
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

static constexpr uint64_t kOfflineRangeBytes = 64U * 1024U;
IOReturn rmMemoryAlloc(NVRMOpenAdapter *adapter,
                       uint64_t sizeBytes,
                       uint32_t flags,
                       NVRMMemoryHandle **outHandle,
                       NVRMMemoryDesc *outDesc);
void rmMemoryRetain(NVRMMemoryHandle *handle);
void rmMemoryRelease(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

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
IOReturn rmChannelInterlock(NVRMChannelHandle *channel, uint64_t *outGpuVa);
IOReturn rmChannelReset(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t resetReason, uint32_t *outGpGet);
IOReturn rmChannelSetPriority(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t priorityLevel);
bool rmChannelGetError(NVRMChannelHandle *channel, uint32_t *outErrorCode);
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
IOReturn resumeAdapter(NVRMOpenAdapter *adapter, bool providerOn = false);

IOReturn nvkmsDisplayGetHeadForFramebuffer(NVRMOpenAdapter *adapter, const void *ioFramebuffer, uint32_t *outHeadIndex);
IOReturn nvkmsDisplayGetHeadInfo(NVRMOpenAdapter *adapter, uint32_t headIndex, NVRMDisplayHeadInfo *outInfo);
NvKmsKapiMemory *nvkmsAllocateBlackScanout(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint64_t size);
NvKmsKapiMemory *nvkmsImportConsole(NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint64_t size);
IOReturn nvkmsDisplaySurfaceCreate(NVRMOpenAdapter *adapter,
                                   const NVRMDisplaySurfaceDesc *desc,
                                   NVRMDisplaySurfaceHandle **outSurface);
void nvkmsDisplaySurfaceRetain(NVRMDisplaySurfaceHandle *surface);
void nvkmsDisplaySurfaceDestroy(NVRMOpenAdapter *adapter, NVRMDisplaySurfaceHandle *surface);
bool nvkmsConfigurePrimary(const NVRMHeadDisplayState &head, NvKmsKapiHeadRequestedConfig &hc, bool modeset);
bool nvkmsArmPrimaryFlip(NVRMOpenAdapter *adapter,
                         uint32_t headIndex,
                         struct NvKmsKapiDevice *dev,
                         NvKmsKapiHeadRequestedConfig &hc);
IOReturn nvkmsCommitAuxLocked(NVRMOpenAdapter *adapter,
                              uint32_t headIndex,
                              struct NvKmsKapiDevice *dev,
                              bool allowFlip = true);
IOReturn nvkmsDisplayFlipEx(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequestEx *req);
uint64_t nvkmsDisplayGetCompletedFlipSeq(NVRMOpenAdapter *adapter, uint32_t headIndex);
IOReturn nvkmsDisplayRegisterHeadCb(NVRMOpenAdapter *adapter,
                                    uint32_t headIndex,
                                    NVRMDisplayHeadEventFn callback,
                                    void *context);
void nvkmsDisplayUnregisterHeadCb(NVRMOpenAdapter *adapter,
                                  uint32_t headIndex,
                                  NVRMDisplayHeadEventFn callback,
                                  void *context);
// A VSS header occupies four R16G16B16A16 pixels.
static constexpr uint32_t kVssHeaderPixels = 4U;
static constexpr uint32_t kLutPixelBytes = 4U * sizeof(uint16_t);
bool nvkmsPrepareLutsLocked(
    NVRMOpenAdapter *adapter, NvKmsKapiDevice *dev, uint32_t headIndex, bool output, bool input, IOLock *fbLock);
bool nvkmsUploadLutSurface(NVRMOpenAdapter *adapter,
                           uint32_t headIndex,
                           bool isOlut,
                           const NVRMDisplayLutUpdate &lut,
                           struct NvKmsKapiSurface **outSurf,
                           uint32_t *outVssSegments,
                           uint32_t *outLutEntries);
void nvkmsFreeHeadAuxSurfaces(NVRMOpenAdapter *adapter,
                              uint32_t headIndex,
                              struct NvKmsKapiDevice *dev,
                              const NVHeadTeardownHandles &td);

#ifdef DEBUG
extern bool gDebugLogging;
#else
static constexpr bool gDebugLogging = false;
#endif

}

class NVNvkmsDeviceRef {
public:
    explicit NVNvkmsDeviceRef(NVRMOpenAdapter *adapter)
        : _adapter(adapter), _dev(NVRMOpenRegistry::retainNvkmsDevice(adapter)) {}

    ~NVNvkmsDeviceRef() { release(); }

    void release() {
        if (_dev != nullptr) {
            _dev = nullptr;
            NVRMOpenRegistry::releaseNvkmsDevice(_adapter);
        }
    }

    struct NvKmsKapiDevice *get() const { return _dev; }
    struct NvKmsKapiDevice *detach() {
        auto *dev = _dev;
        _dev = nullptr;
        return dev;
    }

    NVNvkmsDeviceRef(const NVNvkmsDeviceRef &) = delete;
    NVNvkmsDeviceRef &operator=(const NVNvkmsDeviceRef &) = delete;

private:
    NVRMOpenAdapter *_adapter;
    struct NvKmsKapiDevice *_dev;
};

static constexpr int32_t kCscOne = 1 << 16;

static inline struct NvKmsCscMatrix makeIdentityCscMatrix() {
    struct NvKmsCscMatrix mat {};
    mat.m[0][0] = kCscOne;
    mat.m[1][1] = kCscOne;
    mat.m[2][2] = kCscOne;
    return mat;
}

static inline struct NvKmsCscMatrix makeSwapRbCscMatrix(bool extendedRange) {
    // The format matrix receives UNORM10. Round each XR coefficient to nearest S3.16 before the ILUT.
    static constexpr int32_t kMaxCode = (1 << 10) - 1;
    static constexpr int32_t kXrBlack = 384;
    static constexpr int32_t kXrSpan = 510;
    const int32_t scale = extendedRange ? (kMaxCode * kCscOne + kXrSpan / 2) / kXrSpan : kCscOne;
    const int32_t bias = extendedRange ? -(kXrBlack * kCscOne + kXrSpan / 2) / kXrSpan : 0;
    struct NvKmsCscMatrix mat {};
    for (uint32_t i = 0; i < 3U; ++i) {
        mat.m[i][2U - i] = scale;
        mat.m[i][3] = bias;
    }
    return mat;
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
