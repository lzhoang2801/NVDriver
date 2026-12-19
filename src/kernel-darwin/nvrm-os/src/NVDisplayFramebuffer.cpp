//
// NVDisplayFramebuffer.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>
#include <IOKit/pwr_mgt/IOPM.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

OSDefineMetaClassAndStructors(NVDADisplayFramebuffer, super);

// CoreDisplay counts even offline NVDA classes when choosing display policy for the entire system.
class NVDiscoveryFramebuffer final : public NVDADisplayFramebuffer {
    OSDeclareFinalStructors(NVDiscoveryFramebuffer);
};

OSDefineMetaClassAndFinalStructors(NVDiscoveryFramebuffer, NVDADisplayFramebuffer);

static IOPMPowerState kNVFBPowerStates[3] {
    {kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, 0, 0, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
};

static constexpr const char kNVPixelFormats[] = IO32BitDirectPixels "\0" kIO30BitDirectPixels "\0"
                                                                    "-16FR16FG16FB16\0";

NVDADisplayFramebuffer *NVDADisplayFramebuffer::withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return nullptr;
    }
    auto *fb = adapter->info.displayCapability == NVRM_DISPLAYLESS ? OSTypeAlloc(NVDiscoveryFramebuffer)
                                                                   : OSTypeAlloc(NVDADisplayFramebuffer);
    if (fb == nullptr) {
        return nullptr;
    }
    if (!fb->init()) {
        fb->release();
        return nullptr;
    }

    fb->_adapter = adapter;
    fb->_headIndex = headIndex;
    fb->_fbLock = IOLockAlloc();
    if (!fb->_fbLock ||
        !fb->_topology.init() ||
        !fb->_catalog.init() ||
        !fb->_head.init(adapter, headIndex, fb) ||
        !fb->_vblank.init(adapter, headIndex)) {
        fb->release();
        return nullptr;
    }
    fb->_panel.init(adapter, headIndex, fb->_fbLock);
    return fb;
}

void NVDADisplayFramebuffer::free() {
    _panel.destroy();
    _vblank.destroy();
    _head.destroy();
    _catalog.destroy();
    _topology.destroy();
    if (_fbLock != nullptr) {
        IOLockFree(_fbLock);
        _fbLock = nullptr;
    }
    _adapter = nullptr;
    super::free();
}

unsigned long NVDADisplayFramebuffer::initialPowerStateForDomainState(IOPMPowerFlags domainState) {
    return (domainState & kIOPMPowerOn) ? 2UL : 0UL;
}

unsigned long NVDADisplayFramebuffer::powerStateForDomainState(IOPMPowerFlags capabilities) {
    return (capabilities & kIOPMPowerOn) ? getPowerState() : 0UL;
}

bool NVDADisplayFramebuffer::start(IOService *provider) {
    if (provider) {
        // Publish dependent ID/index before IOFramebuffer::start() links the shared IOFBController.
        setProperty(kIOFBDependentIDKey, provider->getRegistryEntryID(), 64);
        setProperty(kIOFBDependentIndexKey, static_cast<uint64_t>(_headIndex), 32);
    }

    _head.prepareOfflineRange();
    _panel.publishHandler(this);
    if (super::start(provider)) {
        return true;
    }
    stopControllers();
    return false;
}

void NVDADisplayFramebuffer::stopControllers() {
    _head.drainCursorWorker();
    NVHeadTeardownHandles td {};
    {
        auto refreshGuard = _topology.serializeRefresh();
        NVScopedLock fbGuard(_fbLock);
        _stopping = true;
        _panel.disable();
        _vblank.stopAndDrain();
        _topology.stopInterrupts();
        _head.disable(td);
    }
    _head.releaseTeardown(td);
    NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
    _panel.publishHandler(this);
}

void NVDADisplayFramebuffer::stop(IOService *provider) {
    stopControllers();
    super::stop(provider);
    fFrameBuffer = nullptr;
    OSSafeReleaseNULL(fVramMap);
    OSSafeReleaseNULL(userAccessRanges);
    IODeviceMemory *boot, *offline;
    {
        NVScopedLock guard(_fbLock);
        _head.detachRanges(boot, offline);
    }
    OSSafeReleaseNULL(boot);
    OSSafeReleaseNULL(offline);
    NVNvkmsDeviceRef dev(_adapter);
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev.get(), false);
}

void NVDADisplayFramebuffer::prepareDisplay() {
    _head.probeBootConsole();
    refreshDisplayState(0, false);
}

void NVDADisplayFramebuffer::finishTransition(const NVHeadTeardownHandles &td) {
    if (td.syncRouting) {
        (void)_vblank.syncRouting(_head.dpmsOff());
    }
    const bool ready = _powerState >= 2 && !_head.dpmsOff() && _head.current();
    _panel.setOutput(ready ? _topology.displayHandle() : 0, td.restorePanel);
}

void NVDADisplayFramebuffer::refreshDisplayState(NvKmsKapiDisplay filterDisplay,
                                                 bool notifyListeners,
                                                 bool forceNotify,
                                                 Scan scan,
                                                 bool systemWake) {
    // Serialize each head through registry publication without blocking framebuffer readers during discovery.
    auto refreshGuard = _topology.serializeRefresh();
    if (_stopping) {
        return;
    }
    auto *snap = static_cast<NVDisplayTopologySnapshot *>(IOMallocZero(sizeof(NVDisplayTopologySnapshot)));
    if (snap == nullptr) {
        return;
    }

    const bool probed = _topology.probe(_adapter, _headIndex, _head.ownsBootConsole(), filterDisplay, snap, scan);
    if (!probed && (notifyListeners || !_head.hasBootRange())) {
        IOFree(snap, sizeof(*snap));
        return;
    }
    bool wasConnected = false;
    bool wasInternal = false;
    bool hasPriorBacklight = false;
    bool displayOff = false;
    NvKmsKapiDisplay prevDisplay = 0;
    uint32_t prevPortId = 0;
    NvKmsConnectorSignalFormat prevSignal = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    {
        NVScopedLock fbGuard(_fbLock);
        wasConnected = _topology.connected();
        wasInternal = _panel.internal();
        hasPriorBacklight = _panel.hasBacklight();
        displayOff = (_powerState < 2UL || _head.dpmsOff());
        prevDisplay = _topology.displayHandle();
        prevPortId = _topology.portId();
        prevSignal = _topology.signalFormat();
    }
    if (systemWake && !snap->connected && wasConnected && wasInternal && prevDisplay != 0) {
        NVDisplayTopologyController::restoreAssignment(_adapter, _headIndex, prevDisplay, prevPortId, prevSignal, true);
        NVRM_LOG("head[%u]: wake probe missed internal panel 0x%x; preserving sink",
                 _headIndex,
                 static_cast<unsigned>(prevDisplay));
        refreshGuard.unlock();
        IOFree(snap, sizeof(NVDisplayTopologySnapshot));
        if (notifyListeners && forceNotify) {
            NVScopedLock fbGuard(_fbLock);
            const auto callback = _topology.snapshotConnectInterrupt();
            fbGuard.unlock();
            if (callback.proc) {
                callback.proc(callback.target, callback.ref);
            }
        }
        return;
    }
    const bool preservePanel = snap->connected && snap->internal && wasInternal && hasPriorBacklight &&
                               prevDisplay == snap->displayHandle && displayOff;
    uint32_t brightness = 0;
    const bool probedBacklight =
        _panel.probe(snap->internal, snap->displayHandle, snap->signalFormat, brightness, preservePanel);
    NVHeadTeardownHandles td {};
    IOService *retired = nullptr;
    NVScopedLock fbGuard(_fbLock);
    const bool identityChanged = _panel.internal() != snap->internal;
    const bool busChanged = _pmRegistered && _topology.signalFormat() != snap->signalFormat;
    const auto delta = _topology.applySnapshot(*snap, filterDisplay && filterDisplay == snap->displayHandle);
    const bool preservedBacklight =
        preservePanel && !probedBacklight && snap->internal && _panel.internal() && _panel.hasBacklight() &&
        !delta.newSink;
    const bool hasBacklight = probedBacklight || preservedBacklight;
    const bool panelChanged = _panel.applyPanel(snap->internal, hasBacklight, brightness, delta.newSink, retired);
    if (preservedBacklight) {
        _panel.markRestorePending();
        NVRM_LOG("head[%u]: backlight probe deferred while display off", _headIndex);
    }
    if (systemWake && snap->connected) {
        NVRM_LOG("head[%u]: wake probe dpy=0x%x internal=%u edid=%u bl=%u preserved=%u newSink=%u",
                 _headIndex,
                 static_cast<unsigned>(snap->displayHandle),
                 snap->internal ? 1U : 0U,
                 snap->edidLength,
                 hasBacklight ? 1U : 0U,
                 preservedBacklight ? 1U : 0U,
                 delta.newSink ? 1U : 0U);
    }
    const bool changed = delta.changed || panelChanged;
    if (delta.newSink || !snap->connected) {
        _catalog.clearDetailed();
        _head.onSinkReset();
    }
    _head.updateOutput(snap->output);
    _catalog.replaceStandard(snap->modes, snap->modeCount);
    _head.syncFallbackAndDefaultSelection(_catalog);
    _head.setVrrSupported(snap->connected && snap->vrrSupported, delta.newSink);
    const bool connected = snap->connected || _head.usesFirmware();
    if (notifyListeners && !connected) {
        _head.disable(td);
    }
    finishTransition(td);
    fbGuard.unlock();
    if (preservePanel && !probedBacklight && !preservedBacklight) {
        NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
    }

    if (busChanged) {
        NVDisplayTopologyController::publishBus(this, snap->signalFormat);
    }
    if (identityChanged) {
        if (snap->internal) {
            uint32_t type = 2;
            setProperty("connector-type", &type, sizeof(type));
            setProperty("built-in", this, 0);
        } else {
            removeProperty("built-in");
            removeProperty("connector-type");
        }
    }
#ifdef DEBUG
    if (notifyListeners && changed) {
        NVRMOpenRegistry::publishDisplayMask(_adapter, _headIndex, connected);
    }
#endif

    refreshGuard.unlock();
    IOFree(snap, sizeof(NVDisplayTopologySnapshot));
    _head.releaseTeardown(td);
    if (retired || (notifyListeners && changed)) {
        _panel.publishHandler(this, retired);
    }

    if (notifyListeners && (changed || forceNotify)) {
        fbGuard.lock();
        const auto callback = _topology.snapshotConnectInterrupt();
        fbGuard.unlock();
        if (callback.proc) {
            callback.proc(callback.target, callback.ref);
        }
    }
}

void NVDADisplayFramebuffer::refreshDisplays(NVRMOpenAdapter *adapter,
                                             NvKmsKapiDisplay changedDisplay,
                                             NVDADisplayFramebuffer *probe) {
    NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
    {
        NVScopedLock guard(adapter->displayTopologyLock);
        const uint32_t count = __atomic_load_n(&adapter->numHeads, __ATOMIC_ACQUIRE);
        for (uint32_t h = 0; h < count && h < NVKMS_KAPI_MAX_HEADS; ++h) {
            heads[h] = __atomic_load_n(&adapter->heads[h].framebuffer, __ATOMIC_ACQUIRE);
            if (heads[h]) {
                heads[h]->retain();
            }
        }
    }
    // Release stale assignments before any head can claim a sibling on the same socket.
    for (auto *fb : heads) {
        if (fb) {
            fb->refreshDisplayState(changedDisplay, true, fb == probe, Scan::Retain);
        }
    }
    for (auto *fb : heads) {
        if (fb) {
            fb->refreshDisplayState(changedDisplay, true, fb == probe, Scan::Assign);
            fb->release();
        }
    }
}

void NVDADisplayFramebuffer::clearTopologyAssignment() { _topology.clearAssignment(_adapter, _headIndex); }
void NVDADisplayFramebuffer::handleSystemWake() {
    {
        NVScopedLock guard(_fbLock);
        _head.onSystemWake();
    }
    refreshDisplayState(0, true, true, Scan::All, true);
    replayHead();
}

IOReturn NVDADisplayFramebuffer::replayHead() {
    return transition([&](NVHeadTeardownHandles &td) { return _head.replay(sink(), td); });
}

bool NVDADisplayFramebuffer::isDisplayConnected() const {
    NVScopedLock guard(_fbLock);
    return _topology.connected() || _head.usesFirmware();
}

bool NVDADisplayFramebuffer::isVrrSupported() const { return _head.isVrrSupported(); }
NVDisplayLinkState NVDADisplayFramebuffer::copyAgdcLinkInfo() const {
    NVScopedLock guard(_fbLock);
    auto link = _head.copyLinkState(_topology.displayHandle());
    link.portId = _topology.portId();
    link.isDp = _topology.signalFormat() == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP;
    return link;
}

bool NVDADisplayFramebuffer::copyEdidBlock(uint32_t blockIndex, uint8_t outBlock[128]) {
    NVScopedLock guard(_fbLock);
    return _topology.copyEdidBlock(blockIndex, outBlock);
}

// IOGraphics attaches the framebuffer property only after enableController returns.
extern "C" OSDictionary *copyPreferenceDict(IOFramebuffer *, const OSSymbol *) asm(
    "__ZN13IOFramebuffer18copyPreferenceDictEPK8OSSymbol");

static bool readStartupTiming(IOFramebuffer *fb,
                              const NVDisplayTopologyController &topology,
                              IOPCIDevice *pci,
                              IOTimingInformation &timing) {
    if (auto *alias = fb->copyProperty("AAPL,display-alias", gIOServicePlane)) {
        alias->release();
        return false;
    }
    const OSSymbol *key = topology.copyPreferenceKey(pci);
    if (!key) {
        return false;
    }
    auto *prefs = copyPreferenceDict(fb, key);
    key->release();
    if (!prefs) {
        return false;
    }
    auto *data = OSDynamicCast(OSData, prefs->getObject("startup-timing"));
    const bool valid = data && data->getLength() == sizeof(timing) && !prefs->getObject("edid-not-unique");
    if (valid) {
        memcpy(&timing, data->getBytesNoCopy(), sizeof(timing));
    }
    prefs->release();
    return valid;
}

IOReturn NVDADisplayFramebuffer::enableController() {
    setProperty("IOFBGammaHeaderSize", 0ULL, 32);
    setProperty(kIOFBGammaWidthKey, 12ULL, 32);
    setProperty(kIOFBGammaCountKey, 256ULL, 32);
    setProperty(kIOFBProbeOptionsKey, 0ULL, 32);

    NVDisplayModeCatalog::publishLimits(this, _adapter->nvkmsResInfo);
    {
        auto refresh = _topology.serializeRefresh();
        if (_pmRegistered) {
            refresh.unlock();
            return replayHead();
        }
        NVDisplayTopologyController::publishBus(this, _topology.signalFormat());
        _pmRegistered = true;
    }
    registerPowerDriver(this, kNVFBPowerStates, 3);
    temporaryPowerClampOn();
    changePowerStateTo(1);
    if (IOService *prov = getProvider()) {
        prov->setProperty("IOPMIsPowerManaged", kOSBooleanTrue);
    }

    auto refresh = _topology.serializeRefresh();
    IOTimingInformation timing;
    const bool saved = _topology.connected() && readStartupTiming(this, _topology, _adapter->pciDevice, timing);
    bool restoring = false;
    const auto rc = transition([&](NVHeadTeardownHandles &td) {
        refresh.unlock();
        const auto *mode = saved ? _catalog.startupMode(timing, _head.current()) : nullptr;
        if (!mode) {
            return _head.replay(sink(), td);
        }
        restoring = true;
        return _head.selectMode(sink(), _catalog, mode->modeId, _head.depth(), td);
    });
    // A valid per-sink timing can still exceed the shared link budget. Retire the rejected attempt first.
    return restoring && rc == kIOReturnIOError ? replayHead() : rc;
}

bool NVDADisplayFramebuffer::isConsoleDevice() {
    NVScopedLock fbGuard(_fbLock);
    return _head.ownsBootConsole();
}

IODeviceMemory *NVDADisplayFramebuffer::getApertureRange(IOPixelAperture aperture) {
    NVScopedLock fbGuard(_fbLock);
    if (aperture != kIOFBSystemAperture || (_wsaaState & kIOWSAA_StateMask) == kIOWSAA_Accelerated) {
        return nullptr;
    }
    return _head.copyActiveScanout(_topology.displayHandle());
}

bool NVDADisplayFramebuffer::hasAcceleratorBacking() {
    NVScopedLock guard(_fbLock);
    return _head.hasAcceleratorBacking(_topology.displayHandle());
}

IODeviceMemory *NVDADisplayFramebuffer::getVRAMRange() {
    NVScopedLock guard(_fbLock);
    return _head.copyVRAMRange(_topology.displayHandle());
}

const char *NVDADisplayFramebuffer::getPixelFormats() { return kNVPixelFormats; }
IOItemCount NVDADisplayFramebuffer::getDisplayModeCount() {
    NVScopedLock guard(_fbLock);
    return _catalog.count() ? _catalog.count() : 1;
}

IOReturn NVDADisplayFramebuffer::getDisplayModes(IODisplayModeID *ids) {
    NVScopedLock guard(_fbLock);
    return _catalog.copyModeIds(ids);
}

IOReturn NVDADisplayFramebuffer::getInformationForDisplayMode(IODisplayModeID id, IODisplayModeInformation *info) {
    NVScopedLock guard(_fbLock);
    return _catalog.describeMode(id, _head.resolve(_catalog, id).mode, info);
}

UInt64 NVDADisplayFramebuffer::getPixelFormatsForDisplayMode(IODisplayModeID, IOIndex) { return 0; }
IOReturn NVDADisplayFramebuffer::getPixelInformation(IODisplayModeID id,
                                                     IOIndex depth,
                                                     IOPixelAperture aperture,
                                                     IOPixelInformation *info) {
    NVScopedLock guard(_fbLock);
    const auto *mode = _head.resolve(_catalog, id).mode;
    const auto rc = _catalog.pixelInfo(id, mode, depth, aperture, info);
    if (rc == kIOReturnSuccess && mode && mode->hasKapiMode) {
        _head.applyScanoutPitch(_topology.displayHandle(), *mode, depth, *info);
    }
    return rc;
}

IOReturn NVDADisplayFramebuffer::getCurrentDisplayMode(IODisplayModeID *id, IOIndex *depth) {
    NVScopedLock guard(_fbLock);
    if (id) {
        *id = _head.modeId();
    }
    if (depth) {
        *depth = _head.depth();
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getStartupDisplayMode(IODisplayModeID *id, IOIndex *depth) {
    return getCurrentDisplayMode(id, depth);
}

IOReturn NVDADisplayFramebuffer::setStartupDisplayMode(IODisplayModeID, IOIndex) { return kIOReturnSuccess; }
IOReturn NVDADisplayFramebuffer::setDisplayMode(IODisplayModeID id, IOIndex depth) {
    return transition([&](NVHeadTeardownHandles &td) { return _head.selectMode(sink(), _catalog, id, depth, td); });
}

IOReturn NVDADisplayFramebuffer::getTimingInfoForDisplayMode(IODisplayModeID id, IOTimingInformation *info) {
    NVScopedLock guard(_fbLock);
    const auto ref = _head.resolve(_catalog, id);
    uint16_t encoding = 0;
    uint32_t bpc = 0;
    if (ref.mode) {
        _head.describeOutput(_topology.displayHandle(), *ref.mode, encoding, bpc);
    }
    return _catalog.buildTimingInfo(id, ref, encoding, bpc, _head.hdrEnabled(), info);
}

IOReturn NVDADisplayFramebuffer::validateDetailedTiming(void *description, IOByteCount size) {
    NVScopedLock guard(_fbLock);
    const auto display = _stopping ? 0 : _topology.displayHandle();
    NVNvkmsDeviceRef dev(_adapter);
    guard.unlock();
    return _catalog.validateTiming(_adapter, dev.get(), display, description, size);
}

IOReturn NVDADisplayFramebuffer::setDetailedTimings(OSArray *array) {
    if (array) {
        setProperty(kIOFBDetailedTimingsKey, array);
    } else {
        removeProperty(kIOFBDetailedTimingsKey);
    }
    NVScopedLock guard(_fbLock);
    return _stopping ? kIOReturnNotReady : _catalog.replaceDetailed(array, _adapter->nvkmsResInfo);
}

bool NVDADisplayFramebuffer::hasDDCConnect(IOIndex connectIndex) {
    if (connectIndex != 0) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _topology.connected() && _topology.edidLength() >= 128U;
}

IOReturn NVDADisplayFramebuffer::getDDCBlock(IOIndex connectIndex,
                                             UInt32 blockNumber,
                                             IOSelect blockType,
                                             IOOptionBits options,
                                             UInt8 *data,
                                             IOByteCount *length) {
    (void)options;
    if (connectIndex != 0 || blockType != kIODDCBlockTypeEDID || blockNumber == 0 || !data || !length) {
        return kIOReturnBadArgument;
    }

    if (*length < 128U || !copyEdidBlock(blockNumber - 1U, data)) {
        return kIOReturnUnsupported;
    }
    *length = 128U;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::doI2CRequest(UInt32 bus, IOI2CBusTiming *, IOI2CRequest *request) {
    if (bus || !request) {
        return kIOReturnBadArgument;
    }
    NVScopedLock guard(_fbLock);
    const auto display = _topology.displayHandle();
    const auto signal = _topology.signalFormat();
    guard.unlock();
    return _topology.transfer(_adapter, display, signal, request);
}

IOReturn NVDADisplayFramebuffer::setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data) {
    return setGammaTable(channelCount, dataCount, dataWidth, data, false);
}

IOReturn NVDADisplayFramebuffer::setGammaTable(UInt32 channels, UInt32 count, UInt32 width, void *data, bool) {
    NVScopedLock guard(_fbLock);
    return _stopping ? kIOReturnNotReady : _head.setGamma(channels, count, width, data);
}

IOReturn NVDADisplayFramebuffer::setCursorImage(void *cursorImage) {
    const uint32_t cursorDim = _head.cursorDimension();
    if (!cursorDim) {
        return kIOReturnUnsupported;
    }

    IOHardwareCursorDescriptor desc {};
    desc.majorVersion = kHardwareCursorDescriptorMajorVersion;
    desc.minorVersion = kHardwareCursorDescriptorMinorVersion;
    desc.width = cursorDim;
    desc.height = cursorDim;
    desc.bitDepth = kIO32ARGBPixelFormat;
    desc.supportedSpecialEncodings = kTransparentEncodedPixel;
    desc.specialEncodings[kTransparentEncoding] = 0U;

    IOHardwareCursorInfo info {};
    info.majorVersion = kHardwareCursorInfoMajorVersion;
    info.minorVersion = kHardwareCursorInfoMinorVersion;

    // IOFramebuffer also passes a null image for frame zero. The converter distinguishes the probe.
    const size_t stagingBytes = static_cast<size_t>(cursorDim) * static_cast<size_t>(cursorDim) * 4U;
    auto *staging = static_cast<uint8_t *>(IOMallocZero(stagingBytes));
    if (staging == nullptr) {
        return kIOReturnNoMemory;
    }

    info.hardwareCursorData = staging;
    if (!convertCursorImage(cursorImage, &desc, &info)) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }

    NVScopedLock guard(_fbLock);
    const auto rc =
        _stopping ? kIOReturnNotReady : _head.setCursorImage(cursorDim, staging, info.cursorWidth, info.cursorHeight);
    guard.unlock();
    IOFree(staging, stagingBytes);
    return rc;
}

IOReturn NVDADisplayFramebuffer::setCursorState(SInt32 x, SInt32 y, bool visible) {
    return _head.setCursorState(x, y, visible);
}

IOReturn NVDADisplayFramebuffer::registerForInterruptType(
    IOSelect interruptType, IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef) {
    if (!proc || !interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);

    if (_stopping) {
        return kIOReturnNotReady;
    }
    if (interruptType == kIOFBVBLInterruptType) {
        return _vblank.registerSubscriber(proc, target, ref, interruptRef, _head.dpmsOff());
    }
    if (interruptType == kIOFBConnectInterruptType) {
        _topology.registerConnectInterrupt(proc, target, ref, interruptRef);
        return kIOReturnSuccess;
    }
    return kIOReturnUnsupported;
}

IOReturn NVDADisplayFramebuffer::unregisterInterrupt(void *interruptRef) {
    NVScopedLock guard(_fbLock);
    if (_topology.unregisterConnectInterrupt(interruptRef)) {
        return kIOReturnSuccess;
    }
    return _vblank.unregisterSubscriber(interruptRef, _head.dpmsOff());
}

IOReturn NVDADisplayFramebuffer::setInterruptState(void *interruptRef, UInt32 state) {
    NVScopedLock guard(_fbLock);
    const bool enabled = state != kDisabledInterruptState;
    if (_topology.setConnectInterruptEnabled(interruptRef, enabled)) {
        return kIOReturnSuccess;
    }
    return _vblank.setSubscriberEnabled(interruptRef, enabled, _head.dpmsOff());
}
