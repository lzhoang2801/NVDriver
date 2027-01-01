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
    bool notifyAudio = false;
    {
        auto refreshGuard = _topology.serializeRefresh();
        NVScopedLock fbGuard(_fbLock);
        _stopping = true;
        notifyAudio = syncAudioHoldLocked();
        refreshGuard.unlock();
        _topology.stopInterrupts(_fbLock);
        _panel.disable();
        _vblank.stopAndDrain();
        _head.disable(td);
    }
    _head.releaseTeardown(td);
    if (notifyAudio)
        NVRMOpenRegistry::notifyDisplayAudio(_adapter);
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

void NVDADisplayFramebuffer::prepareDisplays(NVRMOpenAdapter *adapter,
                                             NVDADisplayFramebuffer *(&heads)[NVKMS_KAPI_MAX_HEADS]) {
    constexpr uint64_t kBaselineBar1 = 256ULL << 20;
    if (!adapter->smallBarNotified && adapter->info.bar1Length < kBaselineBar1) {
        adapter->smallBarNotified = true;
        NVRM_LOG("BAR1 is only %llu MiB. For at least 256 MiB, set OpenCore ResizeGpuBars = -1 and "
                 "ResizeAppleGpuBars = 8 or 10",
                 adapter->info.bar1Length >> 20);
    }
    reconcileDisplays(adapter, Request::Detect, nullptr, 0, heads);
}

bool NVDADisplayFramebuffer::syncAudioHoldLocked(NvKmsKapiDisplay *heldDisplay) {
    bool replayFailed = false;
    {
        NVScopedLock flip(_adapter->displayFlipLock);
        replayFailed = _adapter->heads[_headIndex].replayFailed;
    }
    const bool off = _blankingAudio > 0 || _powerState != On || _head.dpmsOff();
    const auto nextState = _stopping      ? NVRMDisplayAudioPower::On
                           : off          ? NVRMDisplayAudioPower::Off
                           : replayFailed ? NVRMDisplayAudioPower::Restoring
                                          : NVRMDisplayAudioPower::On;
    NVScopedLock guard(_adapter->displayTopologyLock);
    auto &hold = _adapter->audioHolds[_headIndex];
    const auto &binding = _adapter->bindings[_headIndex];
    const NvKmsKapiDisplay sst = binding.display && !binding.stream ? binding.display : 0;
    NVRMDisplayAudioHold next {};
    if (nextState != NVRMDisplayAudioPower::On) {
        const auto display = hold.display ? hold.display : sst;
        if (display)
            next = NVRMDisplayAudioHold {display, nextState};
    }
    const bool changed = hold.display != next.display || hold.state != next.state;
    hold = next;
    if (heldDisplay)
        *heldDisplay = hold.display;
    return changed;
}

bool NVDADisplayFramebuffer::finishTransition(const NVHeadTeardownHandles &td) {
    if (td.syncRouting) {
        (void)_vblank.syncRouting(_head.dpmsOff());
    }
    const bool ready = _powerState == On && !_head.dpmsOff() && _head.current();
    return _panel.setOutput(ready ? _topology.displayHandle() : 0, td.restorePanel);
}

class NVDisplayGateSet {
public:
    NVDisplayGateSet() = default;
    NVDisplayGateSet(const NVDisplayGateSet &) = delete;
    NVDisplayGateSet &operator=(const NVDisplayGateSet &) = delete;
    ~NVDisplayGateSet() { unlock(); }

    void lock(IOLock *gate) {
        IOLockLock(gate);
        _gates[_count++] = gate;
    }
    void unlock() {
        while (_count)
            IOLockUnlock(_gates[--_count]);
    }

private:
    IOLock *_gates[NVKMS_KAPI_MAX_HEADS];
    uint32_t _count = 0;
};

struct NVDADisplayFramebuffer::Refresh {
    NVDisplayTopologySnapshot snap;
    NVDisplayTopologyController::Delta delta;
    NVHeadTeardownHandles teardown;
    IOService *retired;
    uint32_t brightness;
    bool backlight;
    bool busChanged;
    bool identityChanged;
    bool changed;
    bool retire;
    bool restore;
    bool replay;
    bool notifyAudio;
    bool selected;
};

IOReturn NVDADisplayFramebuffer::prepareDisplay(Refresh &update, Request request) {
    auto &snap = update.snap;
    NVScopedLock flip(_adapter->displayFlipLock);
    const auto &head = _adapter->heads[_headIndex];
    update.retire = head.retirePending;
    update.replay |= head.replayFailed;
    if (!_pmRegistered ||
        !_panel.internal() ||
        !snap.internal ||
        snap.displayHandle != _topology.displayHandle() ||
        head.drives(snap.displayHandle))
        return kIOReturnSuccess;
    flip.unlock();

    // A MUX transfer can reverse during wake. Power only the original panel before probing AUX.
    NVScopedLock guard(_fbLock);
    IOReturn rc = kIOReturnSuccess;
    if (update.replay && !update.retire && update.selected && _powerState == On && _topology.sameSink(snap)) {
        rc = replayDisplay(update, request);
        update.replay = false;
        NVScopedLock check(_adapter->displayFlipLock);
        if (rc == kIOReturnSuccess && head.drives(snap.displayHandle))
            return kIOReturnSuccess;
    }
    snap.state = NVDisplayTopologySnapshot::State::Skipped;
    if (request == Request::Wake && _powerState == On && rc == kIOReturnSuccess)
        return kIOReturnNotReady;
    return rc;
}

void NVDADisplayFramebuffer::applyDisplay(Refresh &update) {
    auto &snap = update.snap;
    auto &delta = update.delta;
    update.identityChanged = _panel.internal() != snap.internal;
    const bool panelChanged =
        _panel.applyPanel(snap.internal, update.backlight, update.brightness, delta.newSink, update.retired);
    if (delta.newSink) {
        _head.onSinkReset();
    }
    if (__atomic_load_n(&_adapter->displayOnly, __ATOMIC_ACQUIRE)) {
        snap.vrrSupported = false;
        snap.output.vrr = NVRMVrrRange {};
        snap.output.hdrDepths = 0;
    }
    const bool outputChanged = !_head.output().caps().sameVisualCaps(snap.output);
    const bool vrrChanged = _head.isVrrSupported() != snap.vrrSupported;
    _head.updateOutput(snap.output, !delta.newSink);
    _head.setVrrSupported(snap.vrrSupported, delta.newSink);
    // An empty enumeration would otherwise remove and recreate the same firmware mode on every scan.
    const bool keepFirmware =
        !snap.modeCount && _head.usesFirmware() && !__atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE);
    const bool standardChanged = !keepFirmware && _catalog.replaceStandard(snap.modes, snap.modeCount);
    delta.capsChanged = !delta.newSink && (outputChanged || vrrChanged || standardChanged);
    update.changed = delta.changed || delta.capsChanged || panelChanged;
    if (delta.capsChanged) {
        const bool wasSelected = _head.current() != nullptr;
        _head.onCapsChanged();
        _catalog.clearDetailed();
        if (wasSelected) {
            update.retire = true;
            _head.syncFallbackAndDefaultSelection(_catalog);
        }
    } else if (delta.newSink || !_topology.connected()) {
        _catalog.clearDetailed();
        _head.syncFallbackAndDefaultSelection(_catalog);
    }
}

IOReturn NVDADisplayFramebuffer::replayDisplay(Refresh &update, Request request) {
    auto &td = update.teardown;
    auto rc = _head.applyDpms(sink(), false, td);
    // Direct wake has changePower's retry. A rejected preserved scanout owns no teardown resources.
    if (request == Request::Detect && rc == kIOReturnIOError && !td.dev && _powerState == On)
        rc = _head.applyDpms(sink(), false, td);
    return rc;
}

IOReturn NVDADisplayFramebuffer::publishDisplay(Refresh &update, Request request) {
    // A replay may drop the local gate for scanout allocation. Never carry a peer's gate across it.
    NVScopedLock guard(_fbLock);
    auto &td = update.teardown;
    IOReturn result = kIOReturnSuccess;
    // A rejected disable leaves the hardware scanout intact and the teardown handles empty.
    if (update.retire && !_head.disable(td) && !_head.disable(td)) {
        NVScopedLock flip(_adapter->displayFlipLock);
        auto &head = _adapter->heads[_headIndex];
        if (!head.retirePending)
            NVRM_LOG("head[%u] failed to retire the previous display after retry", _headIndex);
        head.retirePending = true;
        result = kIOReturnNotReady;
    }
    if (update.replay && _powerState == On) {
        // A newly detected sink needs a new mode from IOGraphics, never the previous sink's scanout.
        if (update.selected && !update.retire && !update.delta.newSink && _topology.connected()) {
            result = replayDisplay(update, request);
        } else {
            _head.applyDpms(NVDisplaySink {}, false, td);
        }
    }
    update.notifyAudio = syncAudioHoldLocked();
    if (!update.snap.resolved()) {
        // Pending retirement can complete while the replacement panel is still unpowered.
        if (td.syncRouting)
            _vblank.syncRouting(true);
        return result;
    }
    update.restore = result == kIOReturnSuccess && finishTransition(td);
    guard.unlock();

    const auto &snap = update.snap;
    if (update.delta.newSink || update.delta.capsChanged || !_topology.connected())
        removeProperty(kIOFBDetailedTimingsKey);
    if (_pmRegistered && (update.delta.changed || update.delta.capsChanged))
        _catalog.publishLimits(
            this, _adapter->nvkmsResInfo, snap.output, _adapter->info.classes.clsDisplay, snap.vrrSupported);
    if (update.delta.changed)
        setProperty(kIOFBAVSignalTypeKey, static_cast<uint64_t>(snap.avSignalType), 32);
    if (update.busChanged)
        NVDisplayTopologyController::publishBus(this, snap.signalFormat);
    if (update.identityChanged) {
        if (snap.internal) {
            uint32_t type = 2;
            setProperty("connector-type", &type, sizeof(type));
            setProperty("built-in", this, 0);
        } else {
            removeProperty("built-in");
            removeProperty("connector-type");
        }
    }
#ifdef DEBUG
    if (update.changed && __atomic_load_n(&_adapter->numHeads, __ATOMIC_ACQUIRE))
        NVRMOpenRegistry::publishDisplayMask(_adapter, _headIndex, _head.online(_topology.connected()));
#endif
    return result;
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
    if (__atomic_load_n(&adapter->numHeads, __ATOMIC_ACQUIRE))
        reconcileDisplays(adapter, Request::Detect, probe, changedDisplay);
}

IOReturn NVDADisplayFramebuffer::reconcileDisplays(NVRMOpenAdapter *adapter,
                                                   Request request,
                                                   NVDADisplayFramebuffer *target,
                                                   NvKmsKapiDisplay changedDisplay,
                                                   NVDADisplayFramebuffer *const *initial) {
    using State = NVDisplayTopologySnapshot::State;
    const bool starting = initial != nullptr;
    NVDADisplayFramebuffer *heads[NVKMS_KAPI_MAX_HEADS] {};
    if (starting)
        memcpy(heads, initial, sizeof(heads));
    else
        retainFramebuffers(adapter, heads);
    Refresh *updates[NVKMS_KAPI_MAX_HEADS] {};
    NVDisplayTopologySnapshot *snapshots[NVKMS_KAPI_MAX_HEADS] {};
    bool notify[NVKMS_KAPI_MAX_HEADS] {};
    bool notifyAudio = false;
    IOReturn result = kIOReturnSuccess;
    // All transactions take the retained set in head order. Never wait for a refresh while holding a reader gate.
    NVDisplayGateSet refresh;
    for (auto *fb : heads) {
        if (fb)
            refresh.lock(fb->_topology._refreshLock);
    }
    const bool external = !starting && hasExternalDisplay(adapter);
    bool any = false;
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = heads[h];
        if (!fb || (request == Request::Wake && fb != target))
            continue;
        NVScopedLock guard(fb->_fbLock);
        const bool wake = request == Request::Wake;
        if (fb->_stopping || fb->_powerState != On || (!wake && fb->_head.dpmsOff())) {
            if (wake && fb->_stopping)
                result = kIOReturnNotReady;
            continue;
        }
        const bool selected = fb->_head.current() != nullptr;
        guard.unlock();
        auto *update = static_cast<Refresh *>(IOMallocZero(sizeof(Refresh)));
        if (!update) {
            static uint32_t failures;
            const auto n = __atomic_add_fetch(&failures, 1U, __ATOMIC_RELAXED);
            if (!(n & (n - 1U)))
                NVRM_LOG("head[%u] display allocation failed (%u failures)", h, n);
            result = kIOReturnNoMemory;
            continue;
        }
        updates[h] = update;
        update->snap.signalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
        snapshots[h] = &update->snap;
        update->replay = wake;
        update->selected = selected;
        any = true;
    }

    // Keep the probed device alive until each staged profile is accepted or discarded.
    NVNvkmsDeviceRef dev(adapter);
    if (any && dev.get()) {
        NVDisplayTopologyController::probe(
            adapter, changedDisplay, snapshots[0] && heads[0]->_head.ownsBootConsole(), snapshots);
    }
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = heads[h];
        auto *update = updates[h];
        if (request == Request::Wake && fb == target && (!update || !update->snap.resolved())) {
            NVScopedLock guard(fb->_fbLock);
            if (!fb->_stopping && fb->_powerState == On) {
                const bool pending = fb->_head.deferReplay(fb->_topology.connected());
                if (pending && result == kIOReturnSuccess)
                    result = kIOReturnNotReady;
                notifyAudio |= fb->syncAudioHoldLocked();
            }
            continue;
        }
        if (!update)
            continue;
        auto &snap = update->snap;
        if (starting && !snap.modeCount) {
            fb->_head.probeBootConsole();
            if (fb->_head.hasBootRange() && snap.state != State::Connected)
                snap.state = State::Disconnected;
        }
        if (!snap.resolved())
            continue;
        if (!starting) {
            const auto rc = fb->prepareDisplay(*update, request);
            if (rc != kIOReturnSuccess)
                result = rc;
        }
        if (snap.displayHandle)
            NVRMOpenRegistry::nvkmsFinalizeOutput(dev.get(), snap.displayHandle, snap.state == State::Connected);
        if (!snap.resolved())
            continue;
        update->backlight = fb->_panel.probe(snap.internal, snap.displayHandle, snap.signalFormat, update->brightness);
    }
    dev.release();

    // Publish routes and framebuffer identities together. No KAPI calls under the topology lock.
    NVDisplayGateSet readers;
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        if (updates[h] && updates[h]->snap.resolved())
            readers.lock(heads[h]->_fbLock);
    }
    {
        NVScopedLock guard(adapter->displayTopologyLock);
        for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
            auto *fb = heads[h];
            auto *update = updates[h];
            if (!update)
                continue;
            auto &snap = update->snap;
            if (!snap.resolved())
                continue;
            const auto binding = snap.binding();
            update->retire |= fb->_topology.connected() && !fb->_topology.matches(binding);
            update->busChanged = fb->_pmRegistered && fb->_topology.signalFormat() != snap.signalFormat;
            update->delta = fb->_topology.applySnapshot(snap, changedDisplay && changedDisplay == snap.displayHandle);
            adapter->bindings[h] = binding;
        }
    }
    for (uint32_t h = NVKMS_KAPI_MAX_HEADS; h-- > 0;) {
        auto *fb = heads[h];
        if (!fb)
            continue;
        auto *update = updates[h];
        if (update && update->snap.resolved()) {
            fb->applyDisplay(*update);
        }
    }
    readers.unlock();
    const bool externalChanged = !starting && external != hasExternalDisplay(adapter);
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = heads[h];
        if (!fb)
            continue;
        if (updates[h] && (updates[h]->snap.resolved() || updates[h]->retire)) {
            const auto rc = fb->publishDisplay(*updates[h], request);
            if (rc != kIOReturnSuccess)
                result = rc;
            notify[h] = !starting && updates[h]->changed;
        }
        if (!starting && !notify[h] && (externalChanged || (request == Request::Detect && fb == target))) {
            NVScopedLock guard(fb->_fbLock);
            if (!fb->_stopping && fb->_powerState == On && fb->_panel.internal()) {
                // A lid change can alter logical enablement without changing the panel's EDID.
                const bool selected = fb->_head.current() != nullptr;
                const bool hasModes = fb->_catalog.count() != 0;
                guard.unlock();
                notify[h] = externalChanged || ((selected || hasModes) && fb->connectionEnabled() != selected);
            }
        }
    }
    refresh.unlock();
    // Teardown can visit peers, and IOGraphics callbacks can synchronously request another probe.
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = heads[h];
        if (!fb)
            continue;
        if (auto *update = updates[h]) {
            fb->_head.releaseTeardown(update->teardown);
            notifyAudio |= update->notifyAudio;
            if (update->restore)
                fb->_panel.restore();
            if (update->retired || (!starting && update->changed))
                fb->_panel.publishHandler(fb, update->retired);
            IOFree(update, sizeof(*update));
        }
    }
    if (notifyAudio)
        NVRMOpenRegistry::notifyDisplayAudio(adapter);
    // A connect callback may immediately need a peer's retired BAR1 range.
    for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
        auto *fb = heads[h];
        if (!fb)
            continue;
        if (notify[h])
            fb->_topology.notifyConnectInterrupt(fb->_fbLock);
        if (!starting)
            fb->release();
    }
    return result;
}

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
    if (!_panel.internal()) {
        guard.unlock();
        refresh.unlock();
        return reconcileDisplays(_adapter, Request::Wake, this, 0);
    }
    NVHeadTeardownHandles td {};
    const auto rc = _head.applyDpms(sink(), false, td);
    const bool notifyAudio = syncAudioHoldLocked();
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
    if (notifyAudio)
        NVRMOpenRegistry::notifyDisplayAudio(_adapter);
    if (rc == kIOReturnNoDevice)
        return reconcileDisplays(_adapter, Request::Wake, this, 0);
    if (rc == kIOReturnSuccess)
        refreshDisplays(_adapter, 0);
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
    const auto replay = [&](NVHeadTeardownHandles &td) { return _head.replay(sink(), td); };
    {
        auto refresh = _topology.serializeRefresh();
        if (_pmRegistered)
            return transition(refresh, replay);
        _catalog.publishLimits(
            this, _adapter->nvkmsResInfo, _head.output().caps(), _adapter->info.classes.clsDisplay, isVrrSupported());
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
    return retryAperture(failedMode, rc);
}

IOReturn NVDADisplayFramebuffer::retryAperture(IODisplayModeID failedMode, IOReturn rc) {
    if (!failedMode)
        return rc;
    // Fragmentation can still reject a full frame. Retire that attempt before requesting the smallest mode.
    auto retry = _topology.serializeRefresh();
    return transition(retry, [&](NVHeadTeardownHandles &td) {
        const auto *mode = _catalog.smallestMode(failedMode);
        return mode ? _head.selectMode(sink(), _catalog, mode->modeId, 0, td) : rc;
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

void NVDADisplayFramebuffer::disableAcceleration() {
    auto *system = getGraphicsSystemWorkLoop();
    if (!system)
        return;
    const auto rc = system->runAction(
        [](OSObject *owner, void *, void *, void *, void *) -> IOReturn {
            auto *fb = static_cast<NVDADisplayFramebuffer *>(owner);
            auto apply = [](OSObject *target, void *, void *, void *, void *) -> IOReturn {
                return static_cast<NVDADisplayFramebuffer *>(target)->disableAccelerationGated();
            };
            // The controller is created no later than open, under the system gate.
            auto *controller = fb->getWorkLoop();
            return controller ? controller->runAction(apply, fb) : apply(fb, nullptr, nullptr, nullptr, nullptr);
        },
        this);
    // IOGraphics clears the mode alias and cached capabilities on a connect change, even when SDR survives.
    if (rc == kIOReturnSuccess)
        _topology.notifyConnectInterrupt(_fbLock);
}

IOReturn NVDADisplayFramebuffer::disableAccelerationGated() {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping || !_catalog.disableAcceleration())
        return kIOReturnNotReady;
    const auto *mode = _catalog.find(_head.modeId()).mode;
    const auto *current = _head.current();
    const bool changeMode = current && (!mode || _head.depth() || _head.hdrEnabled(*current));
    const bool handback = _head.disableAcceleration();
    const bool reselect = current && current->hasKapiMode && _topology.displayHandle() && (changeMode || handback);
    _pendingHandback = kIOWSAA_DriverOpen;
    guard.unlock();
    removeProperty(kIOFBDetailedTimingsKey);
    _catalog.publishLimits(
        this, _adapter->nvkmsResInfo, _head.output().caps(), _adapter->info.classes.clsDisplay, false);
    refresh.unlock();
    if (!reselect)
        return kIOReturnSuccess;

    const bool resume = opened && !suspendFramebuffer(this, true);
    auto select = _topology.serializeRefresh();
    IODisplayModeID failedMode = 0;
    auto rc = transition(select, [&](NVHeadTeardownHandles &td) {
        const auto *next = _catalog.find(_head.modeId()).mode;
        if (!next)
            next = _catalog.preferredMode();
        const auto id = next ? next->modeId : NVDisplayModeCatalog::kOfflineModeId;
        const auto result = _head.selectMode(sink(), _catalog, id, 0, td);
        if (td.apertureFailed)
            failedMode = id;
        return result;
    });
    rc = retryAperture(failedMode, rc);
    if (rc != kIOReturnSuccess) {
        NVRM_LOG("Failed to select a display-only mode for head %u (0x%x)", _headIndex, rc);
        if (setDisplayMode(NVDisplayModeCatalog::kOfflineModeId, 0) != kIOReturnSuccess)
            NVRM_LOG("Failed to take head %u offline after accelerator startup failed", _headIndex);
    }
    // doSetup replaces the old range only when the new mode has an aperture.
    if (userAccessRanges)
        userAccessRanges->removeObject(kIOFBSystemAperture);
    if (resume)
        suspendFramebuffer(this, false);
    return kIOReturnSuccess;
}

IODeviceMemory *NVDADisplayFramebuffer::getVRAMRange() {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    return _stopping ? nullptr : _head.copyVRAMRange(_topology.displayHandle());
}

const char *NVDADisplayFramebuffer::getPixelFormats() {
    return __atomic_load_n(&_adapter->displayOnly, __ATOMIC_ACQUIRE) ? IO32BitDirectPixels "\0" : kNVPixelFormats;
}

IOItemCount NVDADisplayFramebuffer::getDisplayModeCount() {
    NVScopedLock guard(_fbLock);
    return _catalog.snapshotModeIds(_panel.internal());
}

IOReturn NVDADisplayFramebuffer::getDisplayModes(IODisplayModeID *ids) {
    NVScopedLock guard(_fbLock);
    return _catalog.copyAdvertisedModeIds(ids);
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
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping)
        return kIOReturnNotReady;
    const auto display = _topology.displayHandle();
    NVDisplayOutput output;
    bool hdrOverride = false;
    _head.copyOutputPolicy(output, hdrOverride);
    guard.unlock();
    NVNvkmsDeviceRef dev(_adapter);
    return _catalog.validateTiming(
        _adapter, dev.get(), display, description, size, output, _adapter->info.classes.clsDisplay, hdrOverride);
}

IOReturn NVDADisplayFramebuffer::setDetailedTimings(OSArray *array) {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    if (_stopping) {
        return kIOReturnNotReady;
    }
    const auto display = _topology.displayHandle();
    NVDisplayOutput output;
    bool hdrOverride = false;
    _head.copyOutputPolicy(output, hdrOverride);
    guard.unlock();
    NVNvkmsDeviceRef dev(_adapter);
    NVDisplayModeCatalog::DetailedStage stage;
    const auto rc = _catalog.prepareDetailed(
        _adapter, dev.get(), display, array, output, _adapter->info.classes.clsDisplay, hdrOverride, stage);
    if (rc != kIOReturnSuccess)
        return rc;

    OSObject *previousProp = copyProperty(kIOFBDetailedTimingsKey);
    const bool hasAccepted = stage.accepted && stage.accepted->getCount() > 0;
    if (hasAccepted && !setProperty(kIOFBDetailedTimingsKey, stage.accepted)) {
        OSSafeReleaseNULL(previousProp);
        return kIOReturnNoMemory;
    }
    guard.lock();
    if (_stopping || display != _topology.displayHandle() || !_head.output().samePolicy(output)) {
        guard.unlock();
        if (hasAccepted) {
            if (previousProp) {
                setProperty(kIOFBDetailedTimingsKey, previousProp);
            } else {
                removeProperty(kIOFBDetailedTimingsKey);
            }
        }
        OSSafeReleaseNULL(previousProp);
        return kIOReturnNotReady;
    }
    _catalog.commitDetailed(stage);
    guard.unlock();
    if (!hasAccepted) {
        removeProperty(kIOFBDetailedTimingsKey);
    }
    OSSafeReleaseNULL(previousProp);
    refresh.unlock();
#ifdef DEBUG
    if (dev.get()) {
        NVRMOpenRegistry::flushNvkmsPreflightStats(dev.get());
    }
#endif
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
