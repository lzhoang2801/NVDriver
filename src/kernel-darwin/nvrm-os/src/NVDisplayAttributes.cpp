//
// NVDisplayAttributes.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <IOKit/IOPlatformExpert.h>
#include <pexpert/pexpert.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

static uintptr_t connectionDepthMask(uint16_t encoding, uint32_t bpc) {
    const unsigned shift = encoding == kIOPixelEncodingYCbCr422   ? NVRMOutputCaps::k422
                           : encoding == kIOPixelEncodingYCbCr444 ? NVRMOutputCaps::k444
                                                                  : 0U;
    return static_cast<uintptr_t>(colorBpcToMask(bpc)) << shift;
}

uint32_t NVDisplayOutput::modes() const {
    uint32_t mask = NVRMOutputCaps::lane(_caps.depths, 0) ? RGB : 0U;
    if (NVRMOutputCaps::lane(_caps.depths, NVRMOutputCaps::k444)) {
        mask |= YCbCr444;
    }
    if (NVRMOutputCaps::lane(_caps.depths, NVRMOutputCaps::k422)) {
        mask |= YCbCr422;
    }
    return _caps.selectableRange ? mask | RGBLimited : mask;
}

void NVDisplayOutput::update(const NVRMOutputCaps &caps, bool sameSink) {
    if (sameSink && _caps == caps) {
        return;
    }
    _caps = caps;
    if (!(modes() & _mode)) {
        _mode = Auto;
    }
    _depths &= caps.depths;
    _controllerLimits = 0;
}

IOReturn NVDisplayOutput::request(IOSelect attribute, uintptr_t value) {
    if (value > UINT32_MAX) {
        return kIOReturnBadArgument;
    }
    const auto mask = static_cast<uint32_t>(value);
    if (attribute == kConnectionColorMode) {
        if (mask != Auto && (!(mask & modes()) || (mask & (mask - 1U)))) {
            return kIOReturnUnsupported;
        }
        _mode = mask;
        return kIOReturnSuccess;
    }
    if (attribute == kConnectionColorDepthsSupported) {
        // IOGraphics forwards the sink mask immediately before its per-encoding depth ceilings.
        _controllerLimits = 0;
        for (unsigned shift = 0; shift <= NVRMOutputCaps::k422; shift += NVRMOutputCaps::k444) {
            const auto bits = mask & _caps.depths & (NVRMOutputCaps::kLaneMask << shift);
            if (bits) {
                _controllerLimits |= 1U << (__builtin_clz(1U) - __builtin_clz(bits));
            }
        }
        return kIOReturnSuccess;
    }
    if (attribute != kConnectionControllerColorDepth) {
        return kIOReturnUnsupported;
    }
    const bool limits = _controllerLimits && mask == _controllerLimits;
    _controllerLimits = 0;
    if (!mask || (mask & ~_caps.depths)) {
        return kIOReturnUnsupported;
    }
    for (unsigned shift = 0; shift <= NVRMOutputCaps::k422; shift += NVRMOutputCaps::k444) {
        const auto bits = NVRMOutputCaps::lane(mask, shift);
        if (bits & (bits - 1U)) {
            return kIOReturnBadArgument;
        }
    }
    _depths = limits ? 0 : mask;
    return kIOReturnSuccess;
}

NVDisplayOutput::Choice NVDisplayOutput::choose(NvKmsKapiDevice *dev,
                                                NvKmsKapiDisplay display,
                                                const NvKmsKapiDisplayModeTimings &wire,
                                                bool hdr) const {
    const Choice unsupported {
        NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB, 0U, false, kIOColorimetryNativeRGB, false, false};
    if (hdr && !_caps.hdrDepths) {
        return unsupported;
    }
    // A catalog description has no live display and can only report an unambiguous choice.
    const bool describe = !dev && !display;
    if (!describe && _caps.hdmi && NVRMOpenRegistry::nvkmsNeeds420(dev, display, wire)) {
        // NVKMS rejects BT.2100 with 4:2:0 even when timing validation accepts deep color.
        if (hdr || _mode != Auto) {
            return unsupported;
        }
        return {NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN,
                8U,
                false,
                linkColorimetry(kIOPixelEncodingYCbCr420, wire.vVisible, false),
                true,
                true};
    }
    if (!describe && !hdr && !_caps.hdmi && !NVRMOutputCaps::lane(_depths, 0) && _mode == Auto) {
        const auto rgb = NVRMOutputCaps::lane(_caps.depths, 0);
        // NVKMS can step down to 6 bpc on a constrained link only with automatic depth.
        const bool only8 = rgb == kIOBitsPerColorComponent8;
        return {NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN,
                only8 ? 8U : 0U,
                false,
                kIOColorimetryNativeRGB,
                false,
                true};
    }
    const auto depths = hdr ? _caps.hdrDepths : _caps.depths;
    if (describe && _mode == Auto && (depths & (depths - 1U)))
        return unsupported;
    auto select = [&](uint32_t mode) -> Choice {
        const bool y422 = mode == YCbCr422;
        const bool y444 = mode == YCbCr444;
        const unsigned shift = y422 ? NVRMOutputCaps::k422 : y444 ? NVRMOutputCaps::k444 : 0U;
        const auto format = y422   ? NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr422
                            : y444 ? NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr444
                                   : NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB;
        const uint32_t requested = NVRMOutputCaps::lane(_depths, shift);
        auto available = NVRMOutputCaps::lane(depths, shift);
        if (describe && (available & (available - 1U)))
            return unsupported;
        if (_caps.tmdsKHz) {
            static constexpr uint64_t kMaxTmds10Hz = 324000000ULL;
            const auto limit = _caps.tmdsKHz * 1000ULL;
            if (wire.pixelClockHz > limit) {
                return unsupported;
            }
            if (!y422) {
                if (wire.pixelClockHz > kMaxTmds10Hz || wire.pixelClockHz * 10ULL > limit * 8U) {
                    available &= ~uint32_t {kIOBitsPerColorComponent10};
                }
                if (wire.pixelClockHz * 12ULL > limit * 8U) {
                    available &= ~uint32_t {kIOBitsPerColorComponent12};
                }
            }
        } else if (y422 && _caps.tmds422KHz && wire.pixelClockHz > _caps.tmds422KHz * 1000ULL) {
            return unsupported;
        }
        const auto ceiling = requested ? requested : colorBpcToMask(hdr ? 12U : 8U);
        // HDR tries 10 before 12. SDR steps down from the requested ceiling.
        for (uint32_t i = 0; i < (hdr ? 2U : 4U); ++i) {
            const auto bpc = hdr ? 10U + 2U * i : 12U - 2U * i;
            const auto bit = colorBpcToMask(bpc);
            if (bit <= ceiling &&
                (available & bit) &&
                (describe || NVRMOpenRegistry::nvkmsValidateWire(dev, display, wire, format, bpc, false))) {
                const auto encoding = y422   ? kIOPixelEncodingYCbCr422
                                      : y444 ? kIOPixelEncodingYCbCr444
                                             : kIOPixelEncodingRGB444;
                return {format, bpc, mode == RGBLimited, linkColorimetry(encoding, wire.vVisible, hdr), false, true};
            }
        }
        return unsupported;
    };
    auto choice = select(_mode);
    if (!choice.valid && hdr && _mode == Auto) {
        choice = select(YCbCr444);
        if (!choice.valid) {
            choice = select(YCbCr422);
        }
    }
    return choice;
}

IOReturn NVDADisplayFramebuffer::changePower(bool off) {
    if (!off) {
        auto rc = replayHead();
        // A rejected preserved scanout can be retried with fresh storage.
        if (rc == kIOReturnIOError)
            rc = replayHead();
        return rc;
    }
    // Hold and pause audio before disabling the link so blanking never races a Detect or HDA scan.
    NvKmsKapiDisplay pauseDisplay = 0;
    bool blanking = false;
    {
        NVScopedLock guard(_fbLock);
        if (!_stopping) {
            ++_blankingAudio;
            blanking = true;
            syncAudioHoldLocked(&pauseDisplay);
        }
    }
    if (pauseDisplay)
        NVRMOpenRegistry::notifyDisplayAudio(_adapter, pauseDisplay);
    auto refresh = _topology.serializeRefresh();
    return transition(refresh, [&](NVHeadTeardownHandles &td) { return _head.applyDpms(sink(), true, td); }, blanking);
}

IOReturn NVDADisplayFramebuffer::setSystemPowerState(unsigned long state) {
    if (state > On) {
        return kIOReturnBadArgument;
    }
    unsigned long previous;
    {
        NVScopedLock guard(_fbLock);
        previous = _powerState;
        if (previous == state) {
            NVScopedLock flip(_adapter->displayFlipLock);
            if (state != On || !_adapter->heads[_headIndex].replayFailed)
                return kIOReturnSuccess;
            flip.unlock();
            guard.unlock();
            return changePower(false);
        }
    }

    const bool poweringOff = state == Sleep || previous == On;
    if (poweringOff) {
        handleEvent(kIOFBNotifyWillPowerOff, nullptr);
        if (state == Sleep) {
            handleEvent(kIOFBNotifyWillSleep, reinterpret_cast<void *>(true));
        }
    } else {
        handleEvent(kIOFBNotifyWillPowerOn, nullptr);
        if (previous == Sleep) {
            handleEvent(kIOFBNotifyDidWake, reinterpret_cast<void *>(true));
        }
    }

    {
        NVScopedLock guard(_fbLock);
        _powerState = state;
    }
    IOReturn rc = kIOReturnSuccess;
    if (state == On || previous == On) {
        rc = changePower(state != On);
    }
    // DidPowerOn opens the display pipe for transactions. DarkWake only restores paging.
    if (poweringOff) {
        handleEvent(kIOFBNotifyDidPowerOff, nullptr);
    } else if (state == On) {
        handleEvent(kIOFBNotifyDidPowerOn, nullptr);
    }
    return rc;
}

IOReturn NVDADisplayFramebuffer::getAttribute(IOSelect attribute, uintptr_t *value) {
    if (!value) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kIOHardwareCursorAttribute:
        *value = _head.cursorDimension() != 0U;
        return kIOReturnSuccess;
    case kIOMirrorAttribute:
    case kIOMirrorDefaultAttribute:
        *value = 0U;
        return kIOReturnSuccess;
    case kIOVRAMSaveAttribute:
    case kIOFBDisplayState: {
        NVScopedLock fbGuard(_fbLock);
        const bool active = _head.hasActiveScanout(_topology.displayHandle(), attribute == kIOVRAMSaveAttribute);
        *value = attribute == kIOVRAMSaveAttribute
                     ? active && (!_bindingHandback || boundToAperture(_bindingHandback))
                     : (active && !_head.dpmsOff() ? kIOFBDisplayState_AlreadyActive : 0U);
        return kIOReturnSuccess;
    }
    case kIOFBVariableRefreshRate: {
        *value = isVrrSupported() ? 1U : 0U;
        return kIOReturnSuccess;
    }
    case kIOWindowServerActiveAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _head.wsaaState();
        return kIOReturnSuccess;
    }
    case kIOPowerStateAttribute:
    case kIOPowerAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _powerState;
        return kIOReturnSuccess;
    }
    default:
        return super::getAttribute(attribute, value);
    }
}

// PE retains a bare KVA even if the last framebuffer stops without a successor.
static IOBufferMemoryDescriptor *gWiredConsole;

void NVDADisplayFramebuffer::protectConsoleAtStop() {
    // IOFramebuffer::stop has already offered the console to the remaining framebuffers.
    auto *system = getGraphicsSystemWorkLoop();
    auto *platform = IOService::getPlatform();
    PE_Video video {};
    NVScopedLock access(NVRMOpenRegistry::getConsoleAccessLock());
    if (!system ||
        !platform ||
        platform->getConsoleInfo(&video) != kIOReturnSuccess ||
        !video.v_baseAddr ||
        !video.v_rowBytes ||
        !video.v_height)
        return;
    const auto &boot = _adapter->bootConsole;
    auto *held = _adapter->platformConsoleMap;
    uint64_t length = 0;
    if (fVramMap && fVramMap->getVirtualAddress() == video.v_baseAddr)
        length = fVramMap->getLength();
    else if (held && held->getVirtualAddress() == video.v_baseAddr)
        length = held->getLength();
    else if (_head.ownsBootConsole() &&
             boot.kind == BootConsole::Kind::EfiBar1Base &&
             __atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE) &&
             (video.v_baseAddr & ~3ULL) == boot.video.v_baseAddr)
        length = boot.bytes;
    if (video.v_height > length / video.v_rowBytes)
        return;
    access.unlock();
    const uint64_t bytes = static_cast<uint64_t>(video.v_height) * video.v_rowBytes;
    auto *buffer = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionInOut, bytes, PAGE_SIZE);
    if (!buffer)
        return;
    system->runAction(
        [](OSObject *, void *context, void *previous, void *, void *) -> IOReturn {
            auto *pe = IOService::getPlatform();
            auto *&backing = *static_cast<IOBufferMemoryDescriptor **>(context);
            const auto address = reinterpret_cast<uintptr_t>(backing->getBytesNoCopy());
            const auto base = static_cast<PE_Video *>(previous)->v_baseAddr;
            NVScopedLock guard(NVRMOpenRegistry::getConsoleAccessLock());
            PE_Video current {};
            if (!address ||
                pe->getConsoleInfo(&current) != kIOReturnSuccess ||
                current.v_baseAddr != base ||
                !current.v_rowBytes ||
                !current.v_height ||
                current.v_height > backing->getLength() / current.v_rowBytes ||
                pe->setConsoleInfo(nullptr, kPEReleaseScreen) != kIOReturnSuccess)
                return kIOReturnNotReady;
            current.v_baseAddr = address;
            const auto rc = pe->setConsoleInfo(&current, kPEBaseAddressChange);
            if (pe->getConsoleInfo(&current) != kIOReturnSuccess || current.v_baseAddr == address) {
                auto *old = gWiredConsole;
                gWiredConsole = backing;
                backing = old;
            } else if (current.v_baseAddr == base && !NVRMOpenRegistry::bootConsoleHeldLocked()) {
                pe->setConsoleInfo(nullptr, kPEEnableScreen);
                pe->setConsoleInfo(nullptr, kPEAcquireScreen);
            }
            return rc;
        },
        nullptr,
        &buffer,
        &video);
    OSSafeReleaseNULL(buffer);
}

IOReturn NVDADisplayFramebuffer::setupForCurrentConfig() {
    // Close ignores a failed WSAA dispatch. A subsequent gated setup can finish the same handback.
    if (_pendingHandback != kIOWSAA_DriverOpen)
        return bindHandback(true);
    auto *previous = fVramMap;
    if (previous)
        previous->retain();
    const auto rc = super::setupForCurrentConfig();
    retireApertureMap(previous);
    return rc;
}

void NVDADisplayFramebuffer::retireApertureMap(IOMemoryMap *map) {
    // findConsole publishes a virtual address without retaining its map and can keep it across a rejected setup.
    IOMemoryMap *displaced = nullptr;
    IOBufferMemoryDescriptor *wired = nullptr;
    bool firmwareDisplaced = false;
    {
        NVScopedLock guard(NVRMOpenRegistry::getConsoleAccessLock());
        PE_Video video {};
        const bool known = getPlatform()->getConsoleInfo(&video) == kIOReturnSuccess && video.v_baseAddr;
        firmwareDisplaced = known &&
                            _adapter->bootConsole.kind == BootConsole::Kind::EfiBar1Base &&
                            (video.v_baseAddr & ~3ULL) != _adapter->bootConsole.video.v_baseAddr;
        if (known &&
            gWiredConsole &&
            reinterpret_cast<uintptr_t>(gWiredConsole->getBytesNoCopy()) != video.v_baseAddr) {
            wired = gWiredConsole;
            gWiredConsole = nullptr;
        }
        auto *&held = _adapter->platformConsoleMap;
        if (known && held && held->getVirtualAddress() != video.v_baseAddr) {
            displaced = held;
            held = nullptr;
        }
        if (!held && map && (!known || map->getVirtualAddress() == video.v_baseAddr)) {
            held = map;
            map = nullptr;
        }
    }
    OSSafeReleaseNULL(wired);
    OSSafeReleaseNULL(displaced);
    OSSafeReleaseNULL(map);
    if (firmwareDisplaced && __atomic_load_n(&_adapter->consoleDisabled, __ATOMIC_ACQUIRE)) {
        NVNvkmsDeviceRef dev(_adapter);
        NVRMOpenRegistry::drainScanoutBackings(_adapter, dev.get());
    }
}

bool NVDADisplayFramebuffer::boundToAperture(IODeviceMemory *range) const {
    return fVramMap &&
           fVramMap->getMemoryDescriptor() == range &&
           fVramMap->getLength() >= range->getLength() &&
           fFrameBuffer &&
           reinterpret_cast<uintptr_t>(fFrameBuffer) == fVramMap->getVirtualAddress() &&
           !fVramMapOffset &&
           userAccessRanges &&
           userAccessRanges->getObject(kIOFBSystemAperture) == range;
}

IOReturn NVDADisplayFramebuffer::bindHandback(bool willChangeSent) {
    auto refresh = _topology.serializeRefresh();
    NVScopedLock guard(_fbLock);
    const auto display = _topology.displayHandle();
    const auto state = _pendingHandback;
    const bool active = !_stopping && _head.hasActiveScanout(display, false);
    auto *range = active ? _head.copyVRAMRange(display) : nullptr;
    IOReturn rc = _stopping ? kIOReturnNotReady : kIOReturnSuccess;
    if (active && !range)
        rc = kIOReturnNoResources;
    IOMemoryMap *retiring = nullptr;
    if (willChangeSent || (range && !boundToAperture(range))) {
        guard.unlock();
        // Pin a validated WC map before letting doSetup release its previous binding.
        auto *map = range ? range->map(kIOMapWriteCombineCache) : nullptr;
        const bool valid = map &&
                           map->getMemoryDescriptor() == range &&
                           map->getVirtualAddress() &&
                           map->getLength() >= range->getLength() &&
                           userAccessRanges;
        // Keep the prior publication alive until the new binding survives Darwin setup.
        auto *oldRange = userAccessRanges ? userAccessRanges->getObject(kIOFBSystemAperture) : nullptr;
        auto *oldMap = fVramMap;
        const auto oldBase = fFrameBuffer;
        const auto oldOffset = fVramMapOffset;
        if (oldRange)
            oldRange->retain();
        if (oldMap)
            oldMap->retain();
        guard.lock();
        _bindingHandback = valid ? range : nullptr;
        guard.unlock();
        refresh.unlock();
        if (valid || willChangeSent) {
            if (!willChangeSent)
                deliverFramebufferNotification(kIOFBNotifyDisplayModeWillChange);
            const auto setup = super::setupForCurrentConfig();
            if (setup != kIOReturnSuccess)
                rc = setup;
        }
        OSSafeReleaseNULL(map);
        refresh.lock();
        guard.lock();
        _bindingHandback = nullptr;
        if (active && (!valid || !boundToAperture(range)))
            rc = kIOReturnNoResources;
        if (_stopping || display != _topology.displayHandle() || state != _pendingHandback)
            rc = kIOReturnNotReady;
        if (rc == kIOReturnSuccess && range) {
            auto *current = _head.copyActiveAperture(display);
            if (current != range)
                rc = kIOReturnNotReady;
            OSSafeReleaseNULL(current);
        }
        // A deferred setup selects the console after the server close has already skipped screen acquisition.
        if (rc == kIOReturnSuccess && willChangeSent && range && !_head.current()->compositorBacked()) {
            const auto base = reinterpret_cast<uintptr_t>(fFrameBuffer);
            guard.unlock();
            if (getPowerState()) {
                static constexpr uint32_t kMaxConsoleDepth = 32U;
                PE_Video video {};
                auto *platform = getPlatform();
                rc = platform->getConsoleInfo(&video);
                if (rc == kIOReturnSuccess &&
                    video.v_baseAddr == base &&
                    video.v_depth &&
                    video.v_depth <= kMaxConsoleDepth)
                    rc = platform->setConsoleInfo(nullptr, kPEAcquireScreen);
            }
            guard.lock();
        }
        if (rc != kIOReturnSuccess && !_stopping && (valid || willChangeSent)) {
            retiring = fVramMap;
            fVramMap = oldMap;
            fFrameBuffer = oldBase;
            fVramMapOffset = oldOffset;
            if (userAccessRanges) {
                userAccessRanges->removeObject(kIOFBSystemAperture);
                if (oldRange)
                    userAccessRanges->setObject(kIOFBSystemAperture, oldRange);
            }
        } else {
            retiring = oldMap;
        }
        OSSafeReleaseNULL(oldRange);
    }
    if (rc == kIOReturnSuccess) {
        rc = _head.setWsaaState(display, state);
        if (rc == kIOReturnSuccess)
            _pendingHandback = kIOWSAA_DriverOpen;
    }
    OSSafeReleaseNULL(range);
    guard.unlock();
    refresh.unlock();
    retireApertureMap(retiring);
    return rc;
}

IOReturn NVDADisplayFramebuffer::setAttribute(IOSelect attribute, uintptr_t value) {
    switch (attribute) {
    case kIOWindowServerActiveAttribute: {
        if ((value & kIOWSAA_StateMask) == kIOWSAA_Unaccelerated) {
            _pendingHandback = static_cast<uint32_t>(value);
            const auto rc = bindHandback(false);
            if (rc != kIOReturnSuccess)
                NVRM_LOG("Failed to bind the CPU framebuffer on server close (0x%x)", rc);
            return rc;
        }
        auto refresh = _topology.serializeRefresh();
        NVScopedLock guard(_fbLock);
        if (_stopping)
            return kIOReturnNotReady;
        const auto rc = _head.setWsaaState(_topology.displayHandle(), static_cast<uint32_t>(value));
        if (rc == kIOReturnSuccess)
            _pendingHandback = kIOWSAA_DriverOpen;
        return rc;
    }

    case kIOFBVariableRefreshRate: {
        NVScopedLock guard(_fbLock);
        return _stopping ? kIOReturnNotReady : _head.setVrrRequested(value != 0);
    }
    case kIOFBHDRMetaDataAttribute: {
        auto refresh = _topology.serializeRefresh();
        return transition(refresh, [&](NVHeadTeardownHandles &td) {
            return _head.applyHdr(sink(), reinterpret_cast<const IOFBHDRMetaData *>(value), td);
        });
    }
    case kIOPowerAttribute:
        return setSystemPowerState(value);
    case kIOSystemPowerAttribute:
    case kIOVRAMSaveAttribute:
        return kIOReturnSuccess;

    default:
        return super::setAttribute(attribute, value);
    }
}

bool NVDADisplayFramebuffer::hasExternalDisplay(NVRMOpenAdapter *adapter) {
    NVScopedLock guard(adapter->displayTopologyLock);
    for (const auto &binding : adapter->bindings) {
        if (binding.display &&
            binding.portId &&
            binding.portId <= adapter->physicalPortCount &&
            !adapter->physicalPorts[binding.portId - 1].internal)
            return true;
    }
    return false;
}

bool NVDADisplayFramebuffer::connectionEnabled() {
    {
        NVScopedLock guard(_fbLock);
        if (_head.usesFirmware() || !_topology.connected() || !_panel.internal())
            return _head.online(_topology.connected());
    }
    // IOGraphics supplies the effective lid state after applying desktop-mode policy.
    uintptr_t closed = 0;
    return super::getAttribute(kIOClamshellStateAttribute, &closed) != kIOReturnSuccess ||
           !closed ||
           !hasExternalDisplay(_adapter);
}

IOReturn NVDADisplayFramebuffer::getAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t *value) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kConnectionSupportsHLDDCSense:
        return kIOReturnSuccess;
    case kConnectionSupportsAppleSense: {
        NVScopedLock guard(_fbLock);
        return _panel.internal() ? kIOReturnSuccess : kIOReturnUnsupported;
    }
    case kConnectionFlags: {
        NVScopedLock guard(_fbLock);
        if (value) {
            *value = _panel.internal() ? kIOConnectionBuiltIn : 0U;
        }
        return kIOReturnSuccess;
    }
    case kConnectionChanged:
        return kIOReturnSuccess;
    case kConnectionEnable:
    case kConnectionCheckEnable:
        if (value) {
            *value = connectionEnabled();
        }
        return kIOReturnSuccess;
    case kConnectionColorModesSupported: {
        NVScopedLock guard(_fbLock);
        if (value) {
            *value = _head.output().modes();
        }
        return kIOReturnSuccess;
    }
    case kConnectionColorMode:
    case kConnectionControllerColorDepth: {
        NVScopedLock fbGuard(_fbLock);
        const auto link = _head.copyLinkState(_topology.displayHandle());
        // The legacy connection selectors have no representation for 4:2:0.
        if (!link.linkReadbackValid || (link.encoding != kIOPixelEncodingRGB444 &&
                                        link.encoding != kIOPixelEncodingYCbCr422 &&
                                        link.encoding != kIOPixelEncodingYCbCr444)) {
            return kIOReturnUnsupported;
        }
        if (value) {
            if (attribute == kConnectionColorMode) {
                *value = link.encoding == kIOPixelEncodingYCbCr422   ? NVDisplayOutput::YCbCr422
                         : link.encoding == kIOPixelEncodingYCbCr444 ? NVDisplayOutput::YCbCr444
                         : _head.limitedRange()                      ? NVDisplayOutput::RGBLimited
                                                                     : NVDisplayOutput::RGB;
            } else {
                *value = connectionDepthMask(link.encoding, link.colorBpc);
            }
        }
        return kIOReturnSuccess;
    }
    case kConnectionColorDepthsSupported:
    case kConnectionControllerDepthsSupported:
        if (value) {
            NVScopedLock fbGuard(_fbLock);
            *value = _head.output().depths();
        }
        return kIOReturnSuccess;
    case kConnectionControllerDitherControl:
        if (value) {
            *value = kIODisplayDitherDefault;
        }
        return kIOReturnSuccess;
    case kConnectionEnableAudio:
        if (value) {
            NVScopedLock guard(_fbLock);
            *value = _head.output().audio();
        }
        return kIOReturnSuccess;
    default:
        return super::getAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::setAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t value) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kConnectionPower:
        return changePower(value == kIODisplayPowerStateOff);
    case kConnectionProbe:
        NVRM_DBG("head[%u] connection probe", _headIndex);
        refreshDisplays(_adapter, 0, this);
        return kIOReturnSuccess;
    case kConnectionHandleDisplayPortEvent:
        if (value == kIODPEventStart || value == kIODPEventForceRetrain) {
            refreshDisplays(_adapter, 0);
        }
        return kIOReturnSuccess;
    case kConnectionColorMode:
    case kConnectionColorDepthsSupported:
    case kConnectionControllerColorDepth: {
        auto refresh = _topology.serializeRefresh();
        NVScopedLock guard(_fbLock);
        return _head.requestColor(attribute, value);
    }
    case kConnectionPostWake:
    case kConnectionEnableAudio:
    case kConnectionControllerDitherControl:
        return kIOReturnSuccess;
    default:
        return super::setAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::getAppleSense(
    IOIndex connectIndex, UInt32 *senseType, UInt32 *primary, UInt32 *extended, UInt32 *displayType) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    NVScopedLock guard(_fbLock);
    if (!_panel.internal()) {
        return kIOReturnUnsupported;
    }
    if (senseType) {
        *senseType = 0x40C0U | kIOConnectionBuiltIn;
    }
    if (primary) {
        *primary = 0x90U;
    }
    if (extended) {
        *extended = 0xFFU;
    }
    if (displayType) {
        *displayType = kPanelTFTConnect;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::connectFlags(IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags) {
    if (connectIndex != 0 || !flags || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (displayMode == NVDisplayModeCatalog::kOfflineModeId) {
        *flags = 0U;
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = _head.resolve(_catalog, displayMode).mode;
    if (!m) {
        return kIOReturnBadArgument;
    }
    *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (m->preferred ? kDisplayModeDefaultFlag : 0U);
    return kIOReturnSuccess;
}
