//
// NVDisplayAttributes.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <IOKit/IOLib.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

static uintptr_t connectionDepthMask(uint16_t encoding, uint32_t bpc) {
    const unsigned shift = encoding == kIOPixelEncodingYCbCr422 ? 16U : encoding == kIOPixelEncodingYCbCr444 ? 8U : 0U;
    return static_cast<uintptr_t>(colorBpcToMask(bpc)) << shift;
}

uint32_t NVDisplayOutput::modes() const {
    uint32_t mask = (_caps.depths & 0xffU) ? RGB : 0U;
    if (_caps.depths & 0xff00U) {
        mask |= YCbCr444;
    }
    if (_caps.depths & 0xff0000U) {
        mask |= YCbCr422;
    }
    return _caps.selectableRange ? mask | RGBLimited : mask;
}

void NVDisplayOutput::update(const NVRMOutputCaps &caps) {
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
        for (unsigned shift = 0; shift <= 16; shift += 8) {
            const auto bits = mask & _caps.depths & (0xffU << shift);
            if (bits) {
                _controllerLimits |= 1U << (31U - __builtin_clz(bits));
            }
        }
        return kIOReturnSuccess;
    }
    const bool limits = _controllerLimits && mask == _controllerLimits;
    _controllerLimits = 0;
    if (!mask || (mask & ~_caps.depths)) {
        return kIOReturnUnsupported;
    }
    for (unsigned shift = 0; shift <= 16; shift += 8) {
        const auto bits = mask & (0xffU << shift);
        if (bits & (bits - 1U)) {
            return kIOReturnBadArgument;
        }
    }
    _depths = limits ? 0 : mask;
    return kIOReturnSuccess;
}

NVDisplayOutput::Choice NVDisplayOutput::choose(uint64_t clockHz, bool hdr, bool needs420) const {
    if (needs420) {
        return {NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN, hdr ? 10U : 8U, false};
    }
    const bool y422 = _mode == YCbCr422;
    const bool y444 = _mode == YCbCr444;
    const unsigned shift = y422 ? 16U : y444 ? 8U : 0U;
    const auto format = y422   ? NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr422
                        : y444 ? NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_YCbCr444
                               : NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_RGB;
    const uint32_t requested = (_depths >> shift) & 0xffU;
    if (!_caps.hdmi && !requested && _mode == Auto) {
        return {NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN, hdr ? 10U : 0U, false};
    }
    const uint32_t available = (_caps.depths >> shift) & 0xffU;
    const uint32_t ceiling = requested ? requested : colorBpcToMask(hdr ? 12U : 8U);
    for (uint32_t bpc = 12; bpc >= 6; bpc -= 2) {
        const uint32_t bit = colorBpcToMask(bpc);
        if (bit > ceiling || !(available & bit) || (hdr && bpc < 10)) {
            continue;
        }
        if (!_caps.tmdsKHz || clockHz <= static_cast<uint64_t>(_caps.tmdsKHz) * 8000U / (y422 ? 8U : bpc)) {
            return {format, bpc, _mode == RGBLimited};
        }
    }
    return {format, 0U, false};
}

IOReturn NVDADisplayFramebuffer::changePower(bool off, const unsigned long *powerState) {
    return transition([&](NVHeadTeardownHandles &td) {
        const auto rc = _head.applyDpms(sink(), off, td);
        if (rc == kIOReturnSuccess && powerState) {
            _powerState = *powerState;
        }
        return rc;
    });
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
        const bool active = _head.hasActiveScanout(_topology.displayHandle());
        *value = attribute == kIOVRAMSaveAttribute
                     ? active
                     : (active && !_head.dpmsOff() ? kIOFBDisplayState_AlreadyActive : 0U);
        return kIOReturnSuccess;
    }
    case kIOFBVariableRefreshRate: {
        *value = isVrrSupported() ? 1U : 0U;
        return kIOReturnSuccess;
    }
    case kIOWindowServerActiveAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _wsaaState;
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

IOReturn NVDADisplayFramebuffer::setAttribute(IOSelect attribute, uintptr_t value) {
    switch (attribute) {
    case kIOWindowServerActiveAttribute: {
        NVScopedLock fbGuard(_fbLock);
        _wsaaState = static_cast<uint32_t>(value);
        return kIOReturnSuccess;
    }

    case kIOFBVariableRefreshRate:
        _head.setVrrRequested(value != 0);
        return kIOReturnSuccess;
    case kIOFBHDRMetaDataAttribute:
        return transition([&](NVHeadTeardownHandles &td) {
            return _head.applyHdr(sink(), reinterpret_cast<const IOFBHDRMetaData *>(value), td);
        });
    case kIOPowerAttribute: {
        const unsigned long newState = value >= 2UL ? 2UL : static_cast<unsigned long>(value);
        unsigned long oldState = 0UL;
        {
            NVScopedLock fbGuard(_fbLock);
            oldState = _powerState;
        }
        if (newState == oldState) {
            return kIOReturnSuccess;
        }
        NVRM_DBG("head[%u]: power %lu -> %lu", _headIndex, oldState, newState);
        // States 0 (sleep) and 1 (doze) blank the display; only state 2 drives scanout.
        const bool wasOn = (oldState >= 2UL);
        const bool wantOn = (newState >= 2UL);
        const bool enteringSleep = (newState == 0UL);
        const bool wakingFromSleep = (oldState == 0UL);
        // IOFramebuffer::handleEvent() checks controller->onPowerThread(); invoke synchronously outside _fbLock.
        if (wasOn && !wantOn) {
            (void)handleEvent(kIOFBNotifyWillPowerOff, nullptr);
        } else if (!wasOn && wantOn) {
            (void)handleEvent(kIOFBNotifyWillPowerOn, nullptr);
        }
        if (wasOn == wantOn) {
            {
                NVScopedLock guard(_fbLock);
                _powerState = newState;
            }
            if (enteringSleep) {
                (void)handleEvent(kIOFBNotifyWillSleep, reinterpret_cast<void *>(1));
            } else if (wakingFromSleep) {
                (void)handleEvent(kIOFBNotifyDidWake, reinterpret_cast<void *>(1));
            }
            return kIOReturnSuccess;
        }
        auto result = changePower(!wantOn, &newState);
        if (wantOn && result == kIOReturnNotReady) {
            for (unsigned attempt = 1; attempt <= 2 && result == kIOReturnNotReady; ++attempt) {
                {
                    NVScopedLock guard(_fbLock);
                    if (_stopping) {
                        break;
                    }
                }
                IOSleep(250);
                result = changePower(false, &newState);
            }
        }
        if (wantOn && result != kIOReturnSuccess) {
            NVRM_LOG("head[%u]: power %lu -> %lu failed (0x%x)", _headIndex, oldState, newState, result);
        }
        if (enteringSleep) {
            // IOFramebuffer::checkPowerWork() always acknowledges state 0, even if the adapter already suspended.
            if (result != kIOReturnSuccess) {
                NVScopedLock guard(_fbLock);
                _powerState = 0UL;
            }
            (void)handleEvent(kIOFBNotifyWillSleep, reinterpret_cast<void *>(1));
            (void)handleEvent(kIOFBNotifyDidPowerOff, nullptr);
            return result;
        }
        if (wakingFromSleep) {
            // Leaving state 0 must always deliver kIOFBNotifyDidWake(1) once so IOGraphicsAccelerator2
            // re-enables and wakes WindowServer; advance _powerState out of 0 even on DPMS failure to
            // prevent a duplicate DidWake from underflowing displayModeChangeCount.
            if (result != kIOReturnSuccess) {
                NVScopedLock guard(_fbLock);
                _powerState = 1UL;
            }
            (void)handleEvent(kIOFBNotifyDidWake, reinterpret_cast<void *>(1));
            if (result == kIOReturnSuccess && wantOn) {
                (void)handleEvent(kIOFBNotifyDidPowerOn, nullptr);
            }
            return result;
        }
        if (result == kIOReturnSuccess) {
            (void)handleEvent(wantOn ? kIOFBNotifyDidPowerOn : kIOFBNotifyDidPowerOff, nullptr);
        } else if (wasOn) {
            (void)handleEvent(kIOFBNotifyDidPowerOn, nullptr);
        }
        return result;
    }

    // System shutdown and restart messages are not display power-state transitions.
    case kIOSystemPowerAttribute:
    case kIOVRAMSaveAttribute:
        return kIOReturnSuccess;

    default:
        return super::setAttribute(attribute, value);
    }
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
            *value = isDisplayConnected();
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
        // The legacy connection selectors have no representation for 4:2:0.
        if (_head.pixelEncoding() == kIOPixelEncodingYCbCr420) {
            return kIOReturnUnsupported;
        }
        if (value) {
            if (attribute == kConnectionColorMode) {
                *value = _head.pixelEncoding() == kIOPixelEncodingYCbCr422   ? NVDisplayOutput::YCbCr422
                         : _head.pixelEncoding() == kIOPixelEncodingYCbCr444 ? NVDisplayOutput::YCbCr444
                         : _head.limitedRange()                              ? NVDisplayOutput::RGBLimited
                                                                             : NVDisplayOutput::RGB;
            } else {
                *value = connectionDepthMask(_head.pixelEncoding(), _head.colorBpc());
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
