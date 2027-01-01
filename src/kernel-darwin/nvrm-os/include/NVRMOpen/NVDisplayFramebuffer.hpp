//
// NVDisplayFramebuffer.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_display_framebuffer_hpp
#define nvrmopen_display_framebuffer_hpp

#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/i2c/IOI2CInterface.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOLocks.h>
#include "NVRMOpenInternal.hpp"

static inline uint16_t colorBpcToMask(uint32_t bpc) {
    if (bpc == 0U) {
        return 0U;
    }
    if (bpc == 6U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent6);
    }
    if (bpc >= 12U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent12);
    }
    if (bpc >= 10U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent10);
    }
    return static_cast<uint16_t>(kIOBitsPerColorComponent8);
}

static constexpr uint32_t kPanelMax = 1024U;

static inline uint16_t linkColorimetry(uint16_t encoding, uint32_t height, bool hdr) {
    if (hdr) {
        return kIOColorimetryBT2100;
    }
    if (encoding == kIOPixelEncodingNotSupported) {
        return kIOColorimetryNotSupported;
    }
    return encoding == kIOPixelEncodingRGB444 ? kIOColorimetryNativeRGB
                                              : (height > 576U ? kIOColorimetryBT709 : kIOColorimetryBT601);
}

struct NVDisplayModeEntry {
    IODisplayModeID modeId;
    uint32_t width;
    uint32_t height;
    uint32_t refreshHz16_16; // 16.16 fixed-point Hz
    uint32_t strideBytes;
    bool hasKapiMode;
    bool preferred;
    uint16_t vrrMaxStretch;
    bool hdr10;
    bool needs420;
    uint8_t rotation;
    uint8_t ctaVic; // Zero unless the sink advertised this wire timing as a CTA mode.
    NVRMDisplayViewport viewport;
    struct NvKmsKapiDisplayMode kapiMode;

    // Composited modes still scan out in panel coordinates.
    bool compositorBacked() const {
        return rotation || (hasKapiMode &&
                            !viewport.input.width &&
                            (width != kapiMode.timings.hVisible || height != kapiMode.timings.vVisible));
    }
    uint32_t scanoutWidth() const { return compositorBacked() ? kapiMode.timings.hVisible : width; }
    uint32_t scanoutHeight() const { return compositorBacked() ? kapiMode.timings.vVisible : height; }
};

struct NVDisplayInterruptSlot {
    IOFBInterruptProc proc;
    OSObject *target;
    void *ref;
    bool enabled;
    uint32_t inFlight;
};

struct NVDetailedModeEntry {
    NVDisplayModeEntry mode;
    IODetailedTimingInformationV2 timing;
};

struct NVDisplayModeRef {
    const NVDisplayModeEntry *mode;
    const IODetailedTimingInformationV2 *timing;
};

class NVDisplayOutput;

class NVDisplayModeCatalog {
public:
    static constexpr IODisplayModeID kOfflineModeId = 0x3000;
    static constexpr uint32_t kMaxDisplayModes = 256;
    using StandardModes = NVDisplayModeEntry[kMaxDisplayModes];
    static bool collectStandard(const NvKmsKapiFunctionsTable &kapi,
                                NvKmsKapiDevice *dev,
                                NvKmsKapiDisplay display,
                                StandardModes &modes,
                                uint32_t &outCount);
    bool init(const NVRMOpenAdapter &adapter);
    bool disableAcceleration();
    void destroy();
    // Preserve IDs by signal. Report changes to the signal set or preferred status.
    bool replaceStandard(const NVDisplayModeEntry *modes, uint32_t count);
    struct DetailedStage {
        DetailedStage() = default;
        DetailedStage(const DetailedStage &) = delete;
        DetailedStage &operator=(const DetailedStage &) = delete;
        ~DetailedStage();
        NVDetailedModeEntry *entries = nullptr;
        uint32_t count = 0;
        uint32_t capacity = 0;
        OSArray *accepted = nullptr;
    };
    // Serialize refresh across both phases. Drop the framebuffer gate for preparation and hold it for commit.
    IOReturn prepareDetailed(NVRMOpenAdapter *adapter,
                             NvKmsKapiDevice *dev,
                             NvKmsKapiDisplay display,
                             OSArray *array,
                             const NVDisplayOutput &output,
                             uint32_t displayClass,
                             bool hdrOverride,
                             DetailedStage &stage) const;
    void commitDetailed(DetailedStage &stage);
    void clearDetailed() { _detailedCount = 0; }
    uint32_t count() const { return _count; }
    uint32_t modeIdCount(bool internal) const { return _count + (!_count || internal); }
    uint32_t snapshotModeIds(bool internal);
    IOReturn copyAdvertisedModeIds(IODisplayModeID *ids);
    IOReturn copyModeIds(IODisplayModeID *ids, uint32_t capacity, bool internal) const;
    const NVDisplayModeEntry *preferredMode() const;
    const NVDisplayModeEntry *smallestMode(IODisplayModeID failedMode) const;
    const NVDisplayModeEntry *findStandardBySignal(const NvKmsKapiDisplayModeTimings &timings) const;
    const NVDisplayModeEntry *startupMode(const IOTimingInformation &timing, const NVDisplayModeEntry *initial) const;
    static bool sameSignalTimings(const NvKmsKapiDisplayModeTimings &a, const NvKmsKapiDisplayModeTimings &b);
    NVDisplayModeRef find(IODisplayModeID id) const;
    bool decodeTiming(const IODetailedTimingInformationV2 &dt,
                      NVDisplayModeEntry &mode,
                      const NvKmsKapiDeviceResourcesInfo *resources,
                      const NVRMOutputCaps &caps = NVRMOutputCaps()) const;
    bool resolveTiming(const IODetailedTimingInformationV2 &dt,
                       NVDisplayModeEntry &mode,
                       const NvKmsKapiDeviceResourcesInfo *resources,
                       const NVRMOutputCaps &caps,
                       uint32_t displayClass) const;
    IOReturn validateTiming(NVRMOpenAdapter *adapter,
                            NvKmsKapiDevice *dev,
                            NvKmsKapiDisplay display,
                            void *description,
                            IOByteCount size,
                            const NVDisplayOutput &output,
                            uint32_t displayClass,
                            bool hdrOverride) const;
    IOIndex maxDepthIndex() const { return _accelerated ? kFloat16Depth : 0; }
    IOReturn describeMode(IODisplayModeID id, const NVDisplayModeEntry *mode, IODisplayModeInformation *info) const;
    IOReturn pixelInfo(IODisplayModeID id,
                       const NVDisplayModeEntry *mode,
                       IOIndex depth,
                       IOPixelAperture aperture,
                       IOPixelInformation *info) const;
    static IOReturn buildTimingInfo(
        IODisplayModeID id, NVDisplayModeRef mode, uint16_t encoding, uint32_t bpc, IOTimingInformation *info);
    void publishLimits(IOService *provider,
                       const NvKmsKapiDeviceResourcesInfo *resources,
                       const NVRMOutputCaps &caps,
                       uint32_t displayClass,
                       bool vrr) const;

private:
    static constexpr uint32_t kMaxDetailedModes = 1024;
    static constexpr uint32_t kMaxAdvertisedSnapshots = 4;
    static constexpr IOIndex kFloat16Depth = 2;
    struct AdvertisedSnapshot {
        const void *owner;
        uint32_t count;
        uint32_t generation;
        IODisplayModeID ids[kMaxDisplayModes + 1];
    };
    void describeDisplayMode(const NVDisplayModeEntry &mode, IODisplayModeInformation *info) const;
    void filterCpuModes();
    bool _accelerated = false;
    uint64_t _cpuFrameLimit = 0;
    NVDisplayModeEntry *_standard = nullptr;
    AdvertisedSnapshot *_advertised = nullptr;
    uint32_t _advertisedSeq = 0;
    IODisplayModeID _nextStandardModeId = 1;
    uint32_t _count = 0;
    NVDetailedModeEntry *_detailed = nullptr;
    uint32_t _detailedCount = 0;
    uint32_t _detailedCapacity = 0;
};

class NVDisplayVblankController {
public:
    bool init(NVRMOpenAdapter *adapter, uint32_t headIndex);
    void destroy();
    IOReturn registerSubscriber(IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef, bool dpmsOff);
    IOReturn unregisterSubscriber(void *interruptRef, bool dpmsOff);
    IOReturn setSubscriberEnabled(void *interruptRef, bool enabled, bool dpmsOff);
    IOReturn syncRouting(bool dpmsOff);
    void stopAndDrain();

private:
    void dispatch();
    static void rmVblankCallback(void *parm1, void *parm2);
    void drainSlot(NVDisplayInterruptSlot &slot);
    void unbind();
    NVRMOpenAdapter *_adapter = nullptr;
    uint32_t _headIndex = 0;
    IOSimpleLock *_vblLock = nullptr;
    NVDisplayInterruptSlot _slots[2] {};
    NvHandle _rmVblankHandle = 0;
    uint32_t _rmVblankHwHead = NV_INVALID_HEAD;
    uint32_t _dispatchInFlight = 0;
    bool _draining = false;
};

class NVDisplayPanelController {
public:
    void init(NVRMOpenAdapter *adapter, uint32_t index, IOLock *gate);
    void destroy();
    bool internal() const { return _internalPanel; }
    bool probe(bool internal, NvKmsKapiDisplay display, NvKmsConnectorSignalFormat signal, uint32_t &percent);
    bool applyPanel(bool internal, bool hasBacklight, uint32_t percent, bool newSink, IOService *&retired);
    bool setOutput(NvKmsKapiDisplay display, bool restore);
    void restore();
    void publishHandler(IOService *provider, IOService *retired = nullptr);
    void disable();
    bool readParameters(IOService *caller, uint32_t &level, uint32_t &power);
    bool installParameters(IOService *caller, OSDictionary *parameters);
    bool setParameter(IOService *caller, OSDictionary *params, const OSSymbol *key, UInt32 value);

private:
    void waitForIo();
    void finishIo();
    bool setLevel(NVScopedLock &guard, uint32_t brightness, uint32_t power);
    NVRMOpenAdapter *_adapter = nullptr;
    uint32_t _headIndex = 0;
    IOLock *_gate = nullptr;
    NvKmsKapiDisplay _output = 0;
    bool _internalPanel = false;
    bool _hasBacklight = false;
    bool _brightnessValid = false;
    bool _busy = false;
    uint32_t _nextWriter = 0;
    uint32_t _servingWriter = 0;
    uint64_t _outputEpoch = 0;
    bool _restorePending = false;
    uint32_t _brightness = 0;
    uint32_t _panelPower = kIODisplayPowerStateOn;
    IOService *_panelHandler = nullptr;
    OSDictionary *_parameters = nullptr;
};

struct NVDisplayTopologySnapshot {
    enum class State { Skipped, QueryFailed, Disconnected, Connected };
    State state;
    bool internal;
    bool vrrSupported;
    NVRMOutputCaps output;
    NvKmsKapiDisplay displayHandle;
    NvKmsKapiConnector connectorHandle;
    uint32_t avSignalType;
    uint32_t portId;
    uint32_t stream;
    NvKmsConnectorSignalFormat signalFormat;
    uint32_t edidLength;
    uint8_t edidData[NVKMS_KAPI_EDID_BUFFER_SIZE];
    uint32_t modeCount;
    NVDisplayModeCatalog::StandardModes modes;

    bool resolved() const { return state == State::Connected || state == State::Disconnected; }
    NVRMDisplayBinding binding() const {
        if (state != State::Connected)
            return NVRMDisplayBinding {};
        return NVRMDisplayBinding {displayHandle, connectorHandle, portId, stream, output.yuv420};
    }
};

class NVDisplayTopologyController {
public:
    bool init();
    void destroy();
    NVScopedLock serializeRefresh() const { return NVScopedLock(_refreshLock); }
    bool connected() const { return _connected; }
    NvKmsKapiDisplay displayHandle() const { return _connected ? _displayHandle : 0; }
    uint32_t portId() const { return _portId; }
    uint32_t stream() const { return _stream; }
    bool matches(const NVRMDisplayBinding &binding) const {
        return _connected &&
               _displayHandle == binding.display &&
               _connectorHandle == binding.connector &&
               _portId == binding.portId &&
               _stream == binding.stream;
    }
    NvKmsConnectorSignalFormat signalFormat() const { return _signalFormat; }
    uint32_t edidLength() const { return _edidLength; }
    struct Delta {
        bool newSink;
        bool changed;
        bool capsChanged;
    };
    static void probe(NVRMOpenAdapter *adapter,
                      NvKmsKapiDisplay filterDisplay,
                      bool ownsBootConsole,
                      NVDisplayTopologySnapshot *(&snapshots)[NVKMS_KAPI_MAX_HEADS]);
    bool sameSink(const NVDisplayTopologySnapshot &snap) const;
    Delta applySnapshot(const NVDisplayTopologySnapshot &snapshot, bool hotplug = false);
    const OSSymbol *copyPreferenceKey(IOPCIDevice *pci) const;
    bool copyEdid(uint32_t offset, uint32_t length, uint8_t *data) const;
    IOReturn registerConnectInterrupt(IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef);
    bool unregisterConnectInterrupt(void *interruptRef, IOLock *gate);
    bool setConnectInterruptEnabled(void *interruptRef, bool enabled);
    void stopInterrupts(IOLock *gate);
    void notifyConnectInterrupt(IOLock *gate);
    static void publishBus(IOService *provider, NvKmsConnectorSignalFormat signal);

private:
    friend class NVDADisplayFramebuffer;
    IOLock *_refreshLock = nullptr;
    bool _connected = false;
    NvKmsKapiDisplay _displayHandle = 0;
    NvKmsKapiConnector _connectorHandle = 0;
    uint32_t _portId = 0;
    uint32_t _stream = 0;
    NvKmsConnectorSignalFormat _signalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    uint8_t _edidData[NVKMS_KAPI_EDID_BUFFER_SIZE] {};
    uint32_t _edidLength = 0;
    NVDisplayInterruptSlot _connectIntr {};
};

struct NVDisplaySink {
    NvKmsKapiDisplay display;
    NvKmsConnectorSignalFormat signal;
    bool internal;
};

struct NVDisplayLinkState {
    NvKmsKapiDisplayModeTimings timings;
    NvKmsKapiDisplay display;
    IODisplayModeID modeId;
    uint32_t portId;
    uint32_t stream;
    uint32_t depths;
    uint32_t colorBpc;
    uint16_t encoding;
    bool linkReadbackValid;
    NvKmsDpyAttributeDigitalSignalValue digitalSignal;
    bool isDp;
    bool online;
    bool active;
    bool hdrEnabled;
    uint32_t verticalBlankingExtension;
    uint16_t vrrMaxStretch;
    uint16_t vrrMaxShrink;
};

class NVDisplayOutput {
public:
    struct Choice {
        uint32_t format;
        uint32_t bpc;
        bool limited;
        uint16_t colorimetry;
        bool yuv420;
        bool valid;
    };
    enum : uint32_t { RGB = 1, YCbCr422 = 0x10, YCbCr444 = 0x100, RGBLimited = 0x1000, Auto = 0x10000000 };
    void update(const NVRMOutputCaps &caps, bool sameSink = false);
    bool samePolicy(const NVDisplayOutput &other) const {
        return _mode == other._mode &&
               _depths == other._depths &&
               _controllerLimits == other._controllerLimits &&
               _caps == other._caps;
    }
    uint32_t depths() const { return _caps.depths; }
    uint32_t modes() const;
    bool audio() const { return _caps.audio; }
    const NVRMOutputCaps &caps() const { return _caps; }
    IOReturn request(IOSelect attribute, uintptr_t value);
    Choice choose(NvKmsKapiDevice *dev,
                  NvKmsKapiDisplay display,
                  const NvKmsKapiDisplayModeTimings &wire,
                  bool hdr) const;

private:
    NVRMOutputCaps _caps {};
    uint32_t _mode = Auto;
    uint32_t _depths = 0;
    uint32_t _controllerLimits = 0;
};

class NVDisplayHeadController {
public:
    static constexpr uint32_t kMaxGammaEntries = 1025U;
    bool init(NVRMOpenAdapter *adapter, uint32_t headIndex, IOLock *fbLock);
    void destroy();
    void probeBootConsole();
    bool ownsBootConsole() const { return _headIndex == 0 && _adapter && _adapter->bootConsole.owned(); }
    bool hasBootRange() const { return _boot != nullptr; }
    bool usesFirmware() const { return current() && !current()->hasKapiMode; }
    bool online(bool connected) const {
        return usesFirmware() ? _boot && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE) : connected;
    }
    void prepareOfflineRange();
    void detachRanges(IODeviceMemory *&boot, IODeviceMemory *&offline);
    void onSinkReset();
    void syncFallbackAndDefaultSelection(NVDisplayModeCatalog &catalog);
    const NVDisplayModeEntry *current() const {
        return modeId() == NVDisplayModeCatalog::kOfflineModeId ? nullptr : &_selected.mode;
    }
    IODisplayModeID modeId() const { return _selected.mode.modeId; }
    IOIndex depth() const { return _depth; }
    bool dpmsOff() const { return _dpmsOff; }
    bool hdrEnabled(const NVDisplayModeEntry &mode) const { return _hdr.enabled || mode.hdr10; }
    bool disableAcceleration();
    const NvKmsHDRStaticMetadata &hdrMetadata() const {
        return _hdr.enabled ? _hdr.metadata : _output.caps().hdrMetadata;
    }
    void updateOutput(const NVRMOutputCaps &caps, bool sameSink = false) { _output.update(caps, sameSink); }
    void onCapsChanged();
    void copyOutputPolicy(NVDisplayOutput &out, bool &hdrOverride) const {
        out = _output;
        hdrOverride = _hdr.enabled;
    }
    const NVDisplayOutput &output() const { return _output; }
    IOReturn requestColor(IOSelect attribute, uintptr_t value) { return _output.request(attribute, value); }
    bool limitedRange() const { return _limitedRange; }
    void describeOutput(NvKmsKapiDisplay display,
                        const NVDisplayModeEntry &mode,
                        uint16_t &encoding,
                        uint32_t &bpc) const;
    uint32_t colorBpc() const { return _colorBpc; }
    uint16_t pixelEncoding() const { return _pixelEncoding; }
    NVDisplayModeRef resolve(const NVDisplayModeCatalog &catalog, IODisplayModeID id) const;
    IOReturn selectMode(NVDisplaySink sink,
                        const NVDisplayModeCatalog &catalog,
                        IODisplayModeID id,
                        IOIndex depth,
                        NVHeadTeardownHandles &td);
    IOReturn applyDpms(NVDisplaySink sink, bool off, NVHeadTeardownHandles &td);
    bool deferReplay(bool connected);
    IOReturn applyHdr(NVDisplaySink sink, const IOFBHDRMetaData *hdr, NVHeadTeardownHandles &td);
    IOReturn setGamma(UInt32 channels, UInt32 count, UInt32 width, const void *data);
    uint32_t cursorDimension() const;
    uint8_t *cursorStaging();
    IOReturn setCursorImage(uint32_t cursorDim, uint32_t width, uint32_t height, uint16_t hotX, uint16_t hotY);
    IOReturn setCursorState(SInt32 x, SInt32 y, bool visible);
    IOReturn replay(NVDisplaySink sink, NVHeadTeardownHandles &td);
    bool disable(NVHeadTeardownHandles &td, bool blank = false);
    void releaseTeardown(const NVHeadTeardownHandles &td);
    uint32_t wsaaState() const { return _wsaaState; }
    bool wsaaAccelerated() const { return (_wsaaState & kIOWSAA_StateMask) == kIOWSAA_Accelerated; }
    IOReturn setWsaaState(NvKmsKapiDisplay display, uint32_t state);
    bool hasActiveScanout(NvKmsKapiDisplay display, bool requireAperture) const;
    IODeviceMemory *copyActiveAperture(NvKmsKapiDisplay display) const;
    IODeviceMemory *copyVRAMRange(NvKmsKapiDisplay display);
    bool hasAcceleratorBacking(NvKmsKapiDisplay display) const;
    void applyScanoutPitch(NvKmsKapiDisplay display,
                           const NVDisplayModeEntry &mode,
                           IOIndex depth,
                           IOPixelInformation &info) const;
    NVDisplayLinkState copyLinkState(NvKmsKapiDisplay display) const;
    bool isVrrSupported() const;
    void setVrrSupported(bool supported, bool newSink);
    IOReturn setVrrRequested(bool requested);

private:
    struct HdrState {
        bool enabled = false;
        NvKmsHDRStaticMetadata metadata {};
    };
    enum class HeadChange { Mode, Power, Color };
    enum class Transition { NoOp, ScanoutUpdate, ColorUpdate, RetimeKeepPrimary, FullModeset };
    Transition planTransition(const NVRMHeadDisplayState &head,
                              NvKmsKapiDisplay display,
                              const NVDisplayModeEntry &entry,
                              IOIndex depth,
                              HeadChange change,
                              bool reuseStorage,
                              bool linkChanged) const;
    IOReturn applyHeadUpdate(NvKmsKapiDevice *dev,
                             const NVDisplayModeEntry &entry,
                             Transition transition,
                             bool limited,
                             bool replayingPreservedScanout);
    IOReturn reconcile(NVDisplaySink sink,
                       const NVDisplayModeEntry &entry,
                       IOIndex depth,
                       NVHeadTeardownHandles &td,
                       HeadChange change = HeadChange::Mode,
                       const IODetailedTimingInformationV2 *detailedTiming = nullptr);
    IOReturn commitCursor(NvKmsKapiDevice *dev, const NVRMHeadDisplayState::Cursor &next);
    IOReturn commitOlutUpdate();
    void refreshLinkColor(NvKmsKapiDisplay display);
    bool uploadCachedOlut(decltype(NvKmsKapiHeadModeSetConfig::olut) &lut);
    IOReturn attachAperture(NvKmsKapiDevice *dev, NVScopedLock &guard);
    IOReturn ensureAperture(NvKmsKapiDisplay display, NvKmsKapiDevice *dev, NVScopedLock &guard);
    bool activeScanoutLocked(NvKmsKapiDisplay display, IODeviceMemory *&range) const;
    uint32_t bootConsolePitch(uint32_t width, uint32_t height) const;
    NVRMOpenAdapter *_adapter = nullptr;
    uint32_t _headIndex = 0;
    // Replay the selected timing by value even if a later catalog reuses its ID.
    NVDetailedModeEntry _selected {{NVDisplayModeCatalog::kOfflineModeId}, {}};
    bool _detailed = false;
    uint32_t _wsaaState = kIOWSAA_Unaccelerated;
    IOIndex _depth = 0;
    bool _dpmsOff = false;
    HdrState _hdr {};
    bool _gammaDirty = false;
    static constexpr size_t kCursorBytes = kIOFBMaxCursorWidth * kIOFBMaxCursorWidth * sizeof(uint32_t);
    uint8_t *_cursorStaging = nullptr;
    struct GammaTable {
        uint16_t samples[3][kMaxGammaEntries];
        uint32_t count;
    };
    GammaTable *_gammaCache = nullptr;
    uint32_t _gammaSlot = 0;
    IOLock *_fbLock = nullptr;
    NVFramebufferMapping *_boot = nullptr;
    IODeviceMemory *_offlineRange = nullptr;
    NVDisplayOutput _output {};
    bool _linkReadbackValid = false;
    NvKmsDpyAttributeDigitalSignalValue _digitalSignal {};
    bool _limitedRange = false;
    uint32_t _colorBpc = 8U;
    uint16_t _pixelEncoding = kIOPixelEncodingRGB444;
};

// CoreDisplay identifies the GPU vendor from the IOFramebuffer class name.
class NVDADisplayFramebuffer : public IOFramebuffer {
    OSDeclareDefaultStructors(NVDADisplayFramebuffer);
    typedef IOFramebuffer super;

private:
    // Refresh serialization precedes the framebuffer gate. Flip and VBL locks are separate leaves.
    NVRMOpenAdapter *_adapter = nullptr;
    uint32_t _headIndex = 0;
    IOLock *_fbLock = nullptr;
    bool _stopping = false;
    bool _pmRegistered = false;
    bool _bootConsolePublished = false;
    enum : unsigned long { Sleep, Doze, On };
    unsigned long _powerState = On;

    NVDisplayTopologyController _topology;
    NVDisplayModeCatalog _catalog;
    NVDisplayHeadController _head;
    NVDisplayPanelController _panel;
    NVDisplayVblankController _vblank;

    NVDisplaySink sink() const { return {_topology.displayHandle(), _topology.signalFormat(), _panel.internal()}; }
    struct Refresh;
    enum class Request { Detect, Wake };
    static IOReturn reconcileDisplays(NVRMOpenAdapter *adapter,
                                      Request request,
                                      NVDADisplayFramebuffer *target,
                                      NvKmsKapiDisplay changedDisplay,
                                      NVDADisplayFramebuffer *const *initial = nullptr);
    IOReturn prepareDisplay(Refresh &update, Request request);
    void applyDisplay(Refresh &update);
    IOReturn replayDisplay(Refresh &update, Request request);
    IOReturn publishDisplay(Refresh &update, Request request);
    bool connectionEnabled();
    static bool hasExternalDisplay(NVRMOpenAdapter *adapter);
    void stopControllers();
    IOReturn disableAccelerationGated();
    IOReturn retryAperture(IODisplayModeID failedMode, IOReturn rc);
    IOReturn replayHead();
    bool syncAudioHoldLocked(NvKmsKapiDisplay *heldDisplay = nullptr);
    bool finishTransition(const NVHeadTeardownHandles &td);
    template <typename Apply> IOReturn transition(NVScopedLock &refresh, Apply apply, bool blanking = false) {
        NVHeadTeardownHandles td {};
        NVScopedLock guard(_fbLock);
        if (_stopping) {
            bool audioChanged = false;
            if (blanking) {
                --_blankingAudio;
                audioChanged = syncAudioHoldLocked();
            }
            guard.unlock();
            refresh.unlock();
            if (audioChanged) {
                NVRMOpenRegistry::notifyDisplayAudio(_adapter);
            }
            return kIOReturnNotReady;
        }
        const auto rc = apply(td);
        if (blanking) {
            --_blankingAudio;
        }
        const bool audioChanged = syncAudioHoldLocked();
        const bool restore = rc == kIOReturnSuccess && finishTransition(td);
        guard.unlock();
        refresh.unlock();
        _head.releaseTeardown(td);
        if (audioChanged) {
            NVRMOpenRegistry::notifyDisplayAudio(_adapter);
        }
        if (restore) {
            _panel.restore();
        }
        return rc;
    }

    uint32_t _blankingAudio = 0;
    uint32_t _pendingHandback = kIOWSAA_DriverOpen;
    IODeviceMemory *_bindingHandback = nullptr;
    void retireFirmwareConsole();
    void protectConsoleAtStop();
    void retireApertureMap(IOMemoryMap *map);
    bool boundToAperture(IODeviceMemory *range) const;
    IOReturn bindHandback(bool willChangeSent);
    IOReturn changePower(bool off);
    IOReturn setSystemPowerState(unsigned long state);

public:
    static NVDADisplayFramebuffer *withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex);

    bool hasAcceleratorBacking();
    void disableAcceleration();
    static void prepareDisplays(NVRMOpenAdapter *adapter, NVDADisplayFramebuffer *(&heads)[NVKMS_KAPI_MAX_HEADS]);
    static void retainFramebuffers(NVRMOpenAdapter *adapter, NVDADisplayFramebuffer *(&heads)[NVKMS_KAPI_MAX_HEADS]);
    static void refreshDisplays(NVRMOpenAdapter *adapter,
                                NvKmsKapiDisplay changedDisplay,
                                NVDADisplayFramebuffer *probe = nullptr);
    static void syncPeerVblanks(NVRMOpenAdapter *adapter, uint32_t changedHead);
    void suspendDisplay();
    IOReturn handleSystemWake();

    bool isDisplayConnected() const;
    uint32_t cursorDimension() const { return _head.cursorDimension(); }
    bool isVrrSupported() const;
    NVDisplayLinkState copyAgdcLinkInfo() const;
    bool copyEdidBlock(uint32_t blockIndex, uint8_t outBlock[128], const NVRMDisplayBinding *expected = nullptr);
    IOReturn transferI2C(IOI2CRequest *request, const NVRMDisplayBinding *expected = nullptr);

    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual unsigned long initialPowerStateForDomainState(IOPMPowerFlags domainState) APPLE_KEXT_OVERRIDE;
    virtual unsigned long powerStateForDomainState(IOPMPowerFlags capabilities) APPLE_KEXT_OVERRIDE;

    virtual IOReturn enableController() APPLE_KEXT_OVERRIDE;
    virtual void close() APPLE_KEXT_OVERRIDE;
    virtual bool isConsoleDevice() APPLE_KEXT_OVERRIDE;
    virtual IODeviceMemory *getApertureRange(IOPixelAperture aperture) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setupForCurrentConfig() APPLE_KEXT_OVERRIDE;
    virtual IODeviceMemory *getVRAMRange() APPLE_KEXT_OVERRIDE;
    virtual const char *getPixelFormats() APPLE_KEXT_OVERRIDE;
    virtual IOItemCount getDisplayModeCount() APPLE_KEXT_OVERRIDE;
    virtual IOReturn getDisplayModes(IODisplayModeID *allDisplayModes) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getInformationForDisplayMode(IODisplayModeID displayMode,
                                                  IODisplayModeInformation *info) APPLE_KEXT_OVERRIDE;
    virtual UInt64 getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getPixelInformation(IODisplayModeID displayMode,
                                         IOIndex depth,
                                         IOPixelAperture aperture,
                                         IOPixelInformation *pixelInfo) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setDisplayMode(IODisplayModeID displayMode, IOIndex depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getTimingInfoForDisplayMode(IODisplayModeID displayMode,
                                                 IOTimingInformation *info) APPLE_KEXT_OVERRIDE;
    virtual IOReturn validateDetailedTiming(void *description, IOByteCount descripSize) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setDetailedTimings(OSArray *array) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getAttribute(IOSelect attribute, uintptr_t *value) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setAttribute(IOSelect attribute, uintptr_t value) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getAttributeForConnection(IOIndex connectIndex,
                                               IOSelect attribute,
                                               uintptr_t *value) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setAttributeForConnection(IOIndex connectIndex,
                                               IOSelect attribute,
                                               uintptr_t value) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getAppleSense(IOIndex connectIndex,
                                   UInt32 *senseType,
                                   UInt32 *primary,
                                   UInt32 *extended,
                                   UInt32 *displayType) APPLE_KEXT_OVERRIDE;
    virtual IOReturn connectFlags(IOIndex connectIndex,
                                  IODisplayModeID displayMode,
                                  IOOptionBits *flags) APPLE_KEXT_OVERRIDE;
    virtual bool hasDDCConnect(IOIndex connectIndex) APPLE_KEXT_OVERRIDE;
    virtual IOReturn getDDCBlock(IOIndex connectIndex,
                                 UInt32 blockNumber,
                                 IOSelect blockType,
                                 IOOptionBits options,
                                 UInt8 *data,
                                 IOByteCount *length) APPLE_KEXT_OVERRIDE;
    virtual IOReturn doI2CRequest(UInt32 bus,
                                  struct IOI2CBusTiming *timing,
                                  struct IOI2CRequest *request) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data)
        APPLE_KEXT_OVERRIDE;
    virtual IOReturn setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data, bool syncToVBL)
        APPLE_KEXT_OVERRIDE;
    virtual IOReturn setCursorImage(void *cursorImage) APPLE_KEXT_OVERRIDE;
    virtual IOReturn setCursorState(SInt32 x, SInt32 y, bool visible) APPLE_KEXT_OVERRIDE;
    virtual IOReturn registerForInterruptType(IOSelect interruptType,
                                              IOFBInterruptProc proc,
                                              OSObject *target,
                                              void *ref,
                                              void **interruptRef) APPLE_KEXT_OVERRIDE;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverloaded-virtual"
    virtual IOReturn unregisterInterrupt(void *interruptRef) APPLE_KEXT_OVERRIDE;
#pragma clang diagnostic pop
    virtual IOReturn setInterruptState(void *interruptRef, UInt32 state) APPLE_KEXT_OVERRIDE;
};

#endif
