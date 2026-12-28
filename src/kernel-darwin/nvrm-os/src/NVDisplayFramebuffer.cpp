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

// Display policy is selected from the registered leaf class, including offline framebuffers.
class NVAppleParavirtFramebuffer final : public NVDADisplayFramebuffer {
    OSDeclareFinalStructors(NVAppleParavirtFramebuffer);
};

OSDefineMetaClassAndFinalStructors(NVAppleParavirtFramebuffer, NVDADisplayFramebuffer);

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
    NVDADisplayFramebuffer *fb;
    if (adapter->info.displayCapability == NVRM_DISPLAYLESS) {
        fb = OSTypeAlloc(NVDiscoveryFramebuffer);
    } else {
        fb = OSTypeAlloc(NVAppleParavirtFramebuffer);
    }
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
        !fb->_catalog.init(*adapter) ||
        !fb->_head.init(adapter, headIndex, fb->_fbLock) ||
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
    return (domainState & kIOPMPowerOn) ? On : Sleep;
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
    NVHeadTeardownHandles td {};
    {
        auto refreshGuard = _topology.serializeRefresh();
        NVScopedLock fbGuard(_fbLock);
        _stopping = true;
        refreshGuard.unlock();
        _topology.stopInterrupts(_fbLock);
        _panel.disable();
        _vblank.stopAndDrain();
        _head.disable(td);
    }
    _head.releaseTeardown(td);
    NVRMOpenRegistry::nvkmsResetBacklight(_adapter, _headIndex);
    _panel.publishHandler(this);
}

void NVDADisplayFramebuffer::stop(IOService *provider) {
    stopControllers();
    super::stop(provider);
    protectConsoleAtStop();
    fFrameBuffer = nullptr;
    auto *map = fVramMap;
    fVramMap = nullptr;
    retireApertureMap(map);
    OSSafeReleaseNULL(userAccessRanges);
    IODeviceMemory *boot, *offline;
    {
        NVScopedLock guard(_fbLock);
        _head.detachRanges(boot, offline);
    }
    OSSafeReleaseNULL(boot);
    OSSafeReleaseNULL(offline);
    NVNvkmsDeviceRef dev(_adapter);
    NVRMOpenRegistry::drainScanoutBackings(_adapter, dev.get());
}

void NVDADisplayFramebuffer::prepareDisplay() {
    constexpr uint64_t kBaselineBar1 = 256ULL << 20;
    if (!_adapter->smallBarNotified && _adapter->info.bar1Length < kBaselineBar1) {
        _adapter->smallBarNotified = true;
        NVRM_LOG("BAR1 is only %llu MiB. For at least 256 MiB, set OpenCore ResizeGpuBars = -1 and "
                 "ResizeAppleGpuBars = 8 or 10",
                 _adapter->info.bar1Length >> 20);
    }
    refreshDisplayState(0, false);
}

bool NVDADisplayFramebuffer::finishTransition(const NVHeadTeardownHandles &td) {
    if (td.syncRouting) {
        (void)_vblank.syncRouting(_head.dpmsOff());
    }
    const bool ready = _powerState == On && !_head.dpmsOff() && _head.current();
    return _panel.setOutput(ready ? _topology.displayHandle() : 0, td.restorePanel);
}

bool NVDADisplayFramebuffer::refreshDisplayState(NvKmsKapiDisplay filterDisplay,
                                                 bool notifyListeners,
                                                 bool forceNotify,
                                                 Scan scan) {
    // Serialize each head through registry publication without blocking framebuffer readers during discovery.
    auto refreshGuard = _topology.serializeRefresh();
    {
        NVScopedLock guard(_fbLock);
        if (_stopping || _powerState != On || _head.dpmsOff()) {
            return false;
        }
    }
    auto *snap = static_cast<NVDisplayTopologySnapshot *>(IOMallocZero(sizeof(NVDisplayTopologySnapshot)));
    if (snap == nullptr) {
        return false;
    }

    const bool probed = _topology.probe(_adapter, _headIndex, _head.ownsBootConsole(), filterDisplay, snap, scan);
    if (!notifyListeners && !snap->modeCount)
        _head.probeBootConsole();
    if (!probed && (notifyListeners || !_head.hasBootRange())) {
        IOFree(snap, sizeof(*snap));
        return false;
    }
    // A queued hotplug can run before the panel has a powered link again.
    if (_pmRegistered && _panel.internal() && snap->internal && snap->displayHandle == _topology.displayHandle()) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (!_adapter->heads[_headIndex].drives(snap->displayHandle)) {
            flipGuard.unlock();
            IOFree(snap, sizeof(*snap));
            return false;
        }
    }
    uint32_t brightness = 0;
    const bool hasBacklight = _panel.probe(snap->internal, snap->displayHandle, snap->signalFormat, brightness);
    NVHeadTeardownHandles td {};
    IOService *retired = nullptr;
    NVScopedLock fbGuard(_fbLock);
    const bool identityChanged = _panel.internal() != snap->internal;
    const bool busChanged = _pmRegistered && _topology.signalFormat() != snap->signalFormat;
    const auto delta = _topology.applySnapshot(*snap, filterDisplay && filterDisplay == snap->displayHandle);
    const bool panelChanged = _panel.applyPanel(snap->internal, hasBacklight, brightness, delta.newSink, retired);
    const bool changed = delta.changed || panelChanged;
    if (delta.newSink || !snap->connected) {
        _catalog.clearDetailed();
        _head.onSinkReset();
    }
    if (_adapter->displayOnly) {
        snap->vrrSupported = false;
        snap->output.vrr = NVRMVrrRange {};
        snap->output.hdrDepths = 0;
    }
    _head.updateOutput(snap->output);
    _catalog.replaceStandard(snap->modes, snap->modeCount);
    _head.syncFallbackAndDefaultSelection(_catalog);
    _head.setVrrSupported(snap->connected && snap->vrrSupported, delta.newSink);
    const bool connected = _head.online(snap->connected);
    if (notifyListeners && !connected) {
        _head.disable(td);
    }
    const bool restore = finishTransition(td);
    fbGuard.unlock();

    if (delta.changed) {
        if (_pmRegistered) {
            _catalog.publishLimits(this, _adapter->nvkmsResInfo, snap->vrrSupported, snap->output.hdrDepths);
        }
        setProperty(kIOFBAVSignalTypeKey, static_cast<uint64_t>(snap->avSignalType), 32);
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
    if (restore) {
        _panel.restore();
    }
    if (retired || (notifyListeners && changed)) {
        _panel.publishHandler(this, retired);
    }

    return notifyListeners && (changed || forceNotify);
}

void NVDADisplayFramebuffer::retainFramebuffers(NVRMOpenAdapter *adapter,
                                                NVDADisplayFramebuffer *(&heads)[NVKMS_KAPI_MAX_HEADS]) {
    NVScopedLock guard(adapter->displayTopologyLock);
    // A sibling may already be scanning out while the remaining framebuffers are starting.
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        heads[h] = __atomic_load_n(&adapter->heads[h].framebuffer, __ATOMIC_ACQUIRE);
        if (heads[h]) {
            heads[h]->retain();
        }
    }
}

void NVDADisplayFramebuffer::refreshDisplays(NVRMOpenAdapter *adapter,
                                             NvKmsKapiDisplay changedDisplay,
                                             NVDADisplayFramebuffer *probe) {
    if (!__atomic_load_n(&adapter->numHeads, __ATOMIC_ACQUIRE)) {
        return;
    }
    NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
    retainFramebuffers(adapter, heads);
    const bool external = hasExternalDisplay(adapter);
    // Release stale bindings first. Notify each head once, after all clamshell inputs are current.
    constexpr Scan passes[] {Scan::Retain, Scan::Assign};
    bool notify[NVKMS_KAPI_MAX_HEADS] {};
    for (auto pass : passes) {
        for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
            if (auto *fb = heads[h])
                notify[h] |= fb->refreshDisplayState(changedDisplay, true, fb == probe, pass);
        }
    }
    const bool externalChanged = external != hasExternalDisplay(adapter);
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = heads[h];
        if (!fb)
            continue;
        // A disabled panel can be reprobed from cached topology without touching its AUX channel.
        if (!notify[h] && (externalChanged || fb == probe)) {
            NVScopedLock guard(fb->_fbLock);
            notify[h] = !fb->_stopping && fb->_powerState == On && fb->_panel.internal();
        }
        if (notify[h])
            fb->_topology.notifyConnectInterrupt(fb->_fbLock);
        fb->release();
    }
}

void NVDADisplayFramebuffer::clearTopologyAssignment() { _topology.clearAssignment(_adapter, _headIndex); }

void NVDADisplayFramebuffer::syncPeerVblanks(NVRMOpenAdapter *adapter, uint32_t changedHead) {
    NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
    retainFramebuffers(adapter, heads);
    for (auto *fb : heads) {
        if (!fb) {
            continue;
        }
        if (fb->_headIndex != changedHead) {
            fb->retireFirmwareConsole();
            NVScopedLock guard(fb->_fbLock);
            if (!fb->_stopping && !fb->_head.dpmsOff() && fb->_head.current()) {
                (void)fb->_vblank.syncRouting(false);
            }
        }
        fb->release();
    }
}

void NVDADisplayFramebuffer::suspendDisplay() {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping) {
        return;
    }
    _vblank.syncRouting(true);
    _panel.setOutput(0, true);
}

IOReturn NVDADisplayFramebuffer::handleSystemWake() {
    NVScopedLock guard(_fbLock);
    if (_powerState == On && !_head.dpmsOff()) {
        guard.unlock();
        return changePower(false);
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::replayHead() {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping) {
        return kIOReturnNotReady;
    }
    if (_powerState != On) {
        return kIOReturnSuccess;
    }
    NVHeadTeardownHandles td {};
    const bool sinkInternal = _panel.internal();
    const auto rc = _head.applyDpms(sink(), false, td);
    if (rc == kIOReturnSuccess && td.syncRouting) {
        _vblank.syncRouting(false);
    }
    // The panel backend must be probed on a powered link before restoring the cached brightness.
    if (td.restorePanel) {
        _panel.setOutput(0, true);
    }
    guard.unlock();
    refresh.unlock();
    _head.releaseTeardown(td);
    if ((rc == kIOReturnSuccess || !sinkInternal) && refreshDisplayState(0, true)) {
        _topology.notifyConnectInterrupt(_fbLock);
    }
    return rc;
}

bool NVDADisplayFramebuffer::isDisplayConnected() const {
    NVScopedLock guard(_fbLock);
    return _head.online(_topology.connected());
}

bool NVDADisplayFramebuffer::isVrrSupported() const { return _head.isVrrSupported(); }
NVDisplayLinkState NVDADisplayFramebuffer::copyAgdcLinkInfo() const {
    NVScopedLock guard(_fbLock);
    auto link = _head.copyLinkState(_topology.displayHandle());
    link.portId = _topology.portId();
    link.stream = _topology.stream();
    link.isDp = _topology.signalFormat() == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP;
    return link;
}

bool NVDADisplayFramebuffer::copyEdidBlock(uint32_t blockIndex,
                                           uint8_t outBlock[128],
                                           const NVRMDisplayBinding *expected) {
    NVScopedLock guard(_fbLock);
    constexpr uint32_t kBlockBytes = 128U;
    return (!expected || _topology.matches(*expected)) &&
           blockIndex < _topology.edidLength() / kBlockBytes &&
           _topology.copyEdid(blockIndex * kBlockBytes, kBlockBytes, outBlock);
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
    constexpr uint32_t kSetTransform = 0x400U;
    const bool rotate = !_adapter->displayOnly && _adapter->info.displayCapability == NVRM_DISPLAY_CAPABLE;
    setProperty(kIOFBProbeOptionsKey, rotate ? kSetTransform : 0U, 32);

    const auto replay = [&](NVHeadTeardownHandles &td) { return _head.replay(sink(), td); };
    {
        auto refresh = _topology.serializeRefresh();
        if (_pmRegistered)
            return transition(refresh, replay);
        _catalog.publishLimits(this, _adapter->nvkmsResInfo, isVrrSupported(), _head.output().caps().hdrDepths);
        NVDisplayTopologyController::publishBus(this, _topology.signalFormat());
        _pmRegistered = true;
    }
    registerPowerDriver(this, kNVFBPowerStates, 3);
    temporaryPowerClampOn();
    changePowerStateTo(Doze);
    if (IOService *prov = getProvider()) {
        prov->setProperty("IOPMIsPowerManaged", kOSBooleanTrue);
    }

    auto refresh = _topology.serializeRefresh();
    IOTimingInformation timing;
    const bool saved = _topology.connected() && readStartupTiming(this, _topology, _adapter->pciDevice, timing);
    bool restoring = false;
    IODisplayModeID failedMode = 0;
    const auto start = [&](NVHeadTeardownHandles &td) {
        const auto *mode = saved && !restoring ? _catalog.startupMode(timing, _head.current()) : nullptr;
        restoring = mode != nullptr;
        const auto rc = mode ? _head.selectMode(sink(), _catalog, mode->modeId, _head.depth(), td) : replay(td);
        if (td.apertureFailed)
            failedMode = mode ? mode->modeId : _head.modeId();
        return rc;
    };
    auto rc = transition(refresh, start);
    if (restoring && rc == kIOReturnIOError) {
        auto retry = _topology.serializeRefresh();
        rc = transition(retry, start);
    }
    if (!failedMode)
        return rc;
    // Fragmentation can still reject a full frame. Retire that attempt before requesting the smallest mode.
    auto retry = _topology.serializeRefresh();
    return transition(retry, [&](NVHeadTeardownHandles &td) {
        const auto *mode = _catalog.smallestMode();
        return mode && mode->hasKapiMode && mode->modeId != failedMode
                   ? _head.selectMode(sink(), _catalog, mode->modeId, 0, td)
                   : rc;
    });
}

bool NVDADisplayFramebuffer::isConsoleDevice() {
    NVScopedLock fbGuard(_fbLock);
    if (_stopping || !_head.ownsBootConsole() || __atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE))
        return false;
    _bootConsolePublished = true;
    return true;
}

// IOFramebuffer owns the console selection. Only its suspend path clears it when no peer is eligible.
extern "C" bool suspendFramebuffer(IOFramebuffer *, bool) asm("__ZN13IOFramebuffer7suspendEb");

void NVDADisplayFramebuffer::retireFirmwareConsole() {
    if (_headIndex || !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE))
        return;
    auto *system = getGraphicsSystemWorkLoop();
    auto *controller = getWorkLoop();
    if (!system || !system->inGate() || !controller || !controller->inGate())
        return;
    NVScopedLock guard(_fbLock);
    if (_stopping || !_bootConsolePublished)
        return;
    if (!_head.hasActiveScanout(_topology.displayHandle(), false)) {
        guard.unlock();
        // A repeated suspend leaves any console reselected during suspension in place.
        if (suspendFramebuffer(this, true))
            return;
        suspendFramebuffer(this, false);
        guard.lock();
    }
    _bootConsolePublished = false;
}

void NVDADisplayFramebuffer::close() {
    // A peer can take over outside the graphics gates. Close acquires the selected screen even without WSAA.
    retireFirmwareConsole();
    super::close();
}

IODeviceMemory *NVDADisplayFramebuffer::getApertureRange(IOPixelAperture aperture) {
    NVScopedLock fbGuard(_fbLock);
    if (_stopping || aperture != kIOFBSystemAperture || (_head.wsaaAccelerated() && !_bindingHandback)) {
        return nullptr;
    }
    auto *range = _head.copyActiveAperture(_topology.displayHandle());
    if (_bindingHandback && range != _bindingHandback)
        OSSafeReleaseNULL(range);
    return range;
}

bool NVDADisplayFramebuffer::hasAcceleratorBacking() {
    NVScopedLock guard(_fbLock);
    return _head.hasAcceleratorBacking(_topology.displayHandle());
}

IODeviceMemory *NVDADisplayFramebuffer::getVRAMRange() {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    return _stopping ? nullptr : _head.copyVRAMRange(_topology.displayHandle());
}

const char *NVDADisplayFramebuffer::getPixelFormats() {
    return _adapter->displayOnly ? IO32BitDirectPixels "\0" : kNVPixelFormats;
}

IOItemCount NVDADisplayFramebuffer::getDisplayModeCount() {
    NVScopedLock guard(_fbLock);
    return _catalog.count() + (!_catalog.count() || _panel.internal());
}

IOReturn NVDADisplayFramebuffer::getDisplayModes(IODisplayModeID *ids) {
    NVScopedLock guard(_fbLock);
    auto result = _catalog.copyModeIds(ids);
    if (result == kIOReturnSuccess && _catalog.count() && _panel.internal())
        ids[_catalog.count()] = NVDisplayModeCatalog::kOfflineModeId;
    return result;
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
    auto refresh = _topology.serializeRefresh();
    return transition(refresh,
                      [&](NVHeadTeardownHandles &td) { return _head.selectMode(sink(), _catalog, id, depth, td); });
}

IOReturn NVDADisplayFramebuffer::getTimingInfoForDisplayMode(IODisplayModeID id, IOTimingInformation *info) {
    NVScopedLock guard(_fbLock);
    const auto ref = _head.resolve(_catalog, id);
    uint16_t encoding = 0;
    uint32_t bpc = 0;
    if (ref.mode && !ref.timing) {
        _head.describeOutput(_topology.displayHandle(), *ref.mode, encoding, bpc);
    }
    return _catalog.buildTimingInfo(id, ref, encoding, bpc, info);
}

IOReturn NVDADisplayFramebuffer::validateDetailedTiming(void *description, IOByteCount size) {
    NVScopedLock guard(_fbLock);
    const auto display = _stopping ? 0 : _topology.displayHandle();
    NVNvkmsDeviceRef dev(_adapter);
    const auto caps = _head.output().caps();
    guard.unlock();
    return _catalog.validateTiming(_adapter, dev.get(), display, description, size, caps);
}

IOReturn NVDADisplayFramebuffer::setDetailedTimings(OSArray *array) {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping) {
        return kIOReturnNotReady;
    }
    const auto result = _catalog.replaceDetailed(array, _adapter->nvkmsResInfo, _head.output().caps());
    if (result != kIOReturnSuccess) {
        return result;
    }
    guard.unlock();
    refresh.unlock();
#ifdef DEBUG
    NVNvkmsDeviceRef dev(_adapter);
    if (dev.get()) {
        NVRMOpenRegistry::flushNvkmsPreflightStats(dev.get());
    }
#endif
    if (array) {
        setProperty(kIOFBDetailedTimingsKey, array);
    } else {
        removeProperty(kIOFBDetailedTimingsKey);
    }
    return kIOReturnSuccess;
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
    return transferI2C(request);
}

IOReturn NVDADisplayFramebuffer::setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data) {
    return setGammaTable(channelCount, dataCount, dataWidth, data, false);
}

IOReturn NVDADisplayFramebuffer::setGammaTable(UInt32 channels, UInt32 count, UInt32 width, void *data, bool) {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    return _stopping ? kIOReturnNotReady : _head.setGamma(channels, count, width, data);
}

IOReturn NVDADisplayFramebuffer::setCursorImage(void *cursorImage) {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping) {
        return kIOReturnNotReady;
    }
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
    info.hardwareCursorData = _head.cursorStaging();
    if (!info.hardwareCursorData) {
        return kIOReturnNoMemory;
    }
    if (!convertCursorImage(cursorImage, &desc, &info)) {
        return kIOReturnUnsupported;
    }
    return _head.setCursorImage(
        cursorDim, info.cursorWidth, info.cursorHeight, info.cursorHotSpotX, info.cursorHotSpotY);
}

IOReturn NVDADisplayFramebuffer::setCursorState(SInt32 x, SInt32 y, bool visible) {
    NVScopedLock guard(_fbLock);
    return _stopping ? kIOReturnNotReady : _head.setCursorState(x, y, visible);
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
        return _topology.registerConnectInterrupt(proc, target, ref, interruptRef);
    }
    return kIOReturnUnsupported;
}

IOReturn NVDADisplayFramebuffer::unregisterInterrupt(void *interruptRef) {
    NVScopedLock guard(_fbLock);
    if (_topology.unregisterConnectInterrupt(interruptRef, _fbLock)) {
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
