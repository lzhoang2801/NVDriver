//
// NVDisplayFramebuffer.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_display_framebuffer_hpp
#define nvrmopen_display_framebuffer_hpp

#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/i2c/IOI2CInterface.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOLocks.h>
#include "NVRMOpenInternal.hpp"

class NVDisplayParameterHandler;

struct NVDisplayModeEntry {
    IODisplayModeID modeId;
    uint32_t width;
    uint32_t height;
    uint32_t refreshHz16_16; // 16.16 fixed-point Hz
    uint32_t strideBytes;
    bool hasKapiMode;
    bool preferred;
    bool isDetailedMode;
    bool interlaced;
    uint16_t pixelEncoding;
    uint16_t bitsPerColorComponent;
    uint16_t colorimetry;
    uint16_t dynamicRange;
    uint32_t verticalBlankingExtension;
    uint16_t vrrMaxStretch;
    uint16_t vrrMaxShrink;
    uint32_t scalerFlags;
    struct NvKmsKapiDisplayMode kapiMode;
};

struct NVDisplayInterruptSlot {
    IOSelect type;
    IOFBInterruptProc proc;
    OSObject *target;
    void *ref;
    bool enabled;
    uint32_t inFlight;
};

class NVPanelParameters;

struct NVDisplayTopologySnapshot {
    bool internal;
    bool hasBacklight;
    uint32_t brightnessPercent;
    bool connected;
    bool vrrSupported;
    bool hdrSupported;
    bool hasEdidHdrMeta;
    enum NvKmsDpyVRRType vrrType;
    uint32_t vrrMinHz;
    uint32_t vrrMaxHz;
    uint32_t maxPixelClockKHz;
    struct NvKmsHDRStaticMetadata defaultHdrMeta;
    NvKmsKapiDisplay displayHandle;
    NvKmsKapiConnector connectorHandle;
    uint32_t portId;
    uint32_t physicalIndex;
    NvKmsConnectorSignalFormat signalFormat;
    NvKmsConnectorType connectorType;
    uint32_t edidLength;
    uint8_t edidData[NVKMS_KAPI_EDID_BUFFER_SIZE];
    uint32_t modeCount;
    NVDisplayModeEntry modes[64];
};

class NVDADisplayFramebuffer : public IOFramebuffer {
    OSDeclareDefaultStructors(NVDADisplayFramebuffer);
    typedef IOFramebuffer super;

private:
    static constexpr uint32_t kMaxDisplayModes = 64;
    static constexpr uint32_t kMaxDetailedModes = 1024;
    static constexpr uint32_t kMaxGammaEntries = 1025U;

    struct NVDetailedModeEntry {
        NVDisplayModeEntry mode;
        IODetailedTimingInformationV2 timing;
    };

    NVRMOpenAdapter *_adapter = nullptr;
    IOLock *_refreshLock = nullptr;
    IOLock *_fbLock = nullptr;
    bool _stopping = false;
    IOLock *_ddcLock = nullptr;
    uint64_t _lastDdcOpNs = 0ULL;
    NVDisplayParameterHandler *_paramHandler = nullptr;
    IODeviceMemory *_bootRange = nullptr;
    IODeviceMemory *_offlineRange = nullptr;
    IOSimpleLock *_vblLock = nullptr;
    uint32_t _headIndex = 0;
    NVDisplayModeEntry *_modes = nullptr;
    uint32_t _modeCount = 0;
    NVDetailedModeEntry *_detailedModes = nullptr;
    uint32_t _detailedModeCount = 0;
    uint32_t _detailedModeCapacity = 0;
    IODisplayModeID _currentModeId = kOfflineModeId;
    IOIndex _currentDepth = 0;
    NvKmsKapiDisplay _displayHandle = 0;
    NvKmsKapiConnector _connectorHandle = 0;
    uint32_t _portId = 0;
    uint32_t _physicalIndex = 0;
    NvKmsConnectorSignalFormat _signalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    NvKmsConnectorType _connectorType = NVKMS_CONNECTOR_TYPE_UNKNOWN;
    uint8_t _edidData[NVKMS_KAPI_EDID_BUFFER_SIZE] {};
    uint32_t _edidLength = 0;
    bool _connected = false;
    bool _internalPanel = false;
    bool _hasBacklight = false;
    bool _brightnessValid = false;
    bool _restorePending = false;
    uint32_t _brightness = 0;
    uint32_t _panelPower = kIODisplayPowerStateOn;
    NVPanelParameters *_panelHandler = nullptr;
    friend class NVPanelParameters;
    bool _vrrSupported = false;
    bool _vrrAttrEnabled = false;
    bool _modeVrrActive = false;
    enum NvKmsDpyVRRType _vrrType = NVKMS_DPY_VRR_TYPE_NONE;
    uint32_t _vrrMinHz = 0U;
    uint32_t _vrrMaxHz = 0U;
    uint32_t _activeVbe = 0U;
    uint16_t _activeVrrMaxStretch = 0U;
    uint16_t _activeVrrMaxShrink = 0U;
    uint32_t _maxPixelClockKHz = 0U;
    bool _hdrSupported = false;
    bool _hasEdidHdrMeta = false;
    bool _modeHdrActive = false;
    uint16_t _activeColorimetry = kIOColorimetryNativeRGB;
    uint16_t _activeDynamicRange = kIODynamicRangeSDR;
    bool _ownsBootConsole = false;
    bool _usingBootConsoleFallback = false;
    bool _dpmsOff = false;
    bool _pmRegistered = false;
    unsigned long _powerState = 2UL;
    uint32_t _wsaaState = 0U;
    uint32_t _colorBpc = 8U;
    uint16_t _pixelEncoding = kIOPixelEncodingRGB444;
    uint16_t *_gammaCache = nullptr; // 3 * kMaxGammaEntries (R, G, B)
    uint32_t _gammaCount = 0;
    bool _gammaDirty = false;
    bool _hdrEnabled = false;
    enum NvKmsInfoFrameEOTF _hdrEotf = NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
    struct NvKmsHDRStaticMetadata _hdrMeta {};
    struct NvKmsHDRStaticMetadata _defaultHdrMeta {};
    NVDisplayInterruptSlot _vblIntr[2] {};
    struct NvKmsKapiVblankIntrCallback *_vblankHandle = nullptr;
    NvHandle _rmVblankHandle = 0;
    uint32_t _rmVblankHwHead = NV_INVALID_HEAD;
    uint32_t _vblDispatchInFlight = 0;
    bool _vblDraining = false;
    NVDisplayInterruptSlot _connectIntr {};

    struct NVHeadTeardownHandles {
        bool notify = false;
        uint64_t sequence = 0;
        struct NvKmsKapiDevice *dev = nullptr;
        struct NvKmsKapiSurface *scanoutSurf = nullptr;
        IODeviceMemory *scanoutRange = nullptr;
        NVRMDisplaySurfaceHandle *activeCachedSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
        NVRMDisplaySurfaceHandle *retireCachedSurf[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};

        void detachLayers(NVRMHeadDisplayState &head);
    };

    __attribute__((noinline)) bool probeTopologyFromNvkms(NvKmsKapiDisplay filterDisplay,
                                                          NVDisplayTopologySnapshot *outSnap);
    void updatePanelHandler(NVPanelParameters *retired = nullptr);
    IOReturn setPanelLevelLocked(uint32_t brightness, uint32_t power);
    void restorePanelLevelLocked();
    void applyTopologySnapshot(const NVDisplayTopologySnapshot &snap, bool *outChanged);
    void refreshDisplayState(NvKmsKapiDisplay filterDisplay, bool notifyListeners, bool forceNotify = false);
    const NVDisplayModeEntry *findModeLocked(IODisplayModeID displayMode) const;
    const NVDetailedModeEntry *findDetailedModeLocked(IODisplayModeID displayMode) const;
    IOReturn applyNvkmsMode(const NVDisplayModeEntry &entry, IOIndex depth, NVHeadTeardownHandles &td);
    IOReturn applyNvkmsDpms(bool dpmsOff, NVHeadTeardownHandles &td);
    IOReturn commitOlutUpdate();
    void refreshLinkColor();
    IOReturn commitHdrUpdate(bool enabled,
                             NvKmsInfoFrameEOTF eotf,
                             const NvKmsHDRStaticMetadata &metadata,
                             NVHeadTeardownHandles &td);
    bool disableNvkmsHeadLocked(NVHeadTeardownHandles &td);
    void releaseHeadTeardownHandles(const NVHeadTeardownHandles &td);
    IODeviceMemory *copyScanoutRangeLocked();
    void clearVblankSlotLocked(NVDisplayInterruptSlot &slot);
    IOReturn syncRmVblankRoutingLocked();
    void unregisterVblankLocked();
    void publishControllerProperties();
    uint32_t computeModeVbeLocked(const struct NvKmsKapiDisplayModeTimings &t) const;

    void dispatchVblankInterrupt();
    static void nvkmsVblankCallback(NvU64 clientData, NvU64 timestamp);
    static void rmVblankCallback(void *parm1, void *parm2);

public:
    static constexpr IODisplayModeID kOfflineModeId = 0x3000;

    static NVDADisplayFramebuffer *withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex);

    void prepareDisplay();
    void handleHotplugEvent(NvKmsKapiDisplay changedDisplay = 0);
    void clearTopologyAssignment();
    void handleSystemWake();

    uint32_t getHeadIndex() const { return _headIndex; }
    bool isInternalDisplay() const;
    bool isDisplayConnected() const;
    bool isVrrSupported() const;
    bool copyAgdcLinkInfo(IODisplayModeID *outModeId,
                          uint32_t *outPortId,
                          bool *outActive,
                          bool *outIsDp,
                          struct NvKmsKapiDisplayModeTimings *outTimings,
                          NvKmsKapiDisplay *outDisplayHandle = nullptr,
                          uint32_t *outColorBpc = nullptr,
                          bool *outHdrEnabled = nullptr,
                          uint16_t *outEncoding = nullptr,
                          uint32_t *outVbe = nullptr,
                          uint16_t *outVrrMaxStretch = nullptr,
                          uint16_t *outVrrMaxShrink = nullptr,
                          uint16_t *outColorimetry = nullptr,
                          uint16_t *outDynamicRange = nullptr);
    bool copyEdidBlock(uint32_t blockIndex, uint8_t outBlock[128]);
    NvKmsKapiDisplay getAssignedDisplayHandle() const;
    bool ddcGetVcpFeature(uint8_t vcpCode, uint16_t *outCurrent, uint16_t *outMax);
    bool ddcSetVcpFeature(uint8_t vcpCode, uint16_t value);

    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual unsigned long initialPowerStateForDomainState(IOPMPowerFlags domainState) APPLE_KEXT_OVERRIDE;
    virtual unsigned long powerStateForDomainState(IOPMPowerFlags capabilities) APPLE_KEXT_OVERRIDE;

    virtual IOReturn enableController() APPLE_KEXT_OVERRIDE;
    virtual bool isConsoleDevice() APPLE_KEXT_OVERRIDE;
    virtual IODeviceMemory *getApertureRange(IOPixelAperture aperture) APPLE_KEXT_OVERRIDE;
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

// CoreDisplay::GetGPUVendorForFramebufferService() classifies IOFramebuffer drivers by matching
// "Intel" (2), "AMD" (4), "AppleParavirt" (16), or "NVDA" (8) in IOObjectCopyClass(fb).
// For vendor == 8 ("NVDA"), macOS hardcodes legacy Kepler/Maxwell limitations:
//   - get_display_device_info() forces force8BPC = true (locks framebuffer to 8-bit ARGB8888)
//   - complete_connect_change() selects DisplayOutputMode = 2 instead of 4 (breaks IsHDR10)
//   - CGXIsHDRSupported() skips WSMachineIsAMD() and falls back to isSkylakeOrLater(), which
//     checks "SGX" in machdep.cpu.leaf7_features and fails on AMD CPUs and Intel 11th+ / Xeon,
//     forcing CoreDisplay::EnableEDR(false) and clamping PotentialHeadroom / CurrentHeadroom to 1.0.
// Instantiating this thin leaf subclass enables macOS's full 10-bit/FP16/BT.2020/HDR10/EDR pipe
// without affecting PCI, NVGeForce, or Metal device identity.
class NVDisplayFramebufferAMD : public NVDADisplayFramebuffer {
    OSDeclareDefaultStructors(NVDisplayFramebufferAMD);
};

class NVDisplayParameterHandler : public IODisplayParameterHandler {
    OSDeclareDefaultStructors(NVDisplayParameterHandler);
    typedef IODisplayParameterHandler super;

private:
    IOLock *_lock = nullptr;
    NVDADisplayFramebuffer *_fb = nullptr;
    IODisplay *_display = nullptr;
    const OSSymbol *_paramsKey = nullptr;
    const OSSymbol *_brightnessKey = nullptr;
    const OSSymbol *_linearBrightnessKey = nullptr;
    const OSSymbol *_commitKey = nullptr;
    const OSSymbol *_capStringKey = nullptr;
    bool _brightnessSupported = false;
    uint32_t _generation = 0U;
    uint32_t _probeAttempts = 0U;
    uint16_t _maxBrightness = 100U;
    uint16_t _currentBrightness = 0U;

public:
    static NVDisplayParameterHandler *withFramebuffer(NVDADisplayFramebuffer *fb);
    void detachFramebuffer();
    void resetForDisplayChange();
    void refreshBrightness();

    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool setDisplay(IODisplay *display) APPLE_KEXT_OVERRIDE;
    virtual bool doIntegerSet(OSDictionary *params, const OSSymbol *paramName, UInt32 value) APPLE_KEXT_OVERRIDE;
    virtual bool doDataSet(const OSSymbol *paramName, OSData *value) APPLE_KEXT_OVERRIDE;
    virtual bool doUpdate(void) APPLE_KEXT_OVERRIDE;
};

#endif
