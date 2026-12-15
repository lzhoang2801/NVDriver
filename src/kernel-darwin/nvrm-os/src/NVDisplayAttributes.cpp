//
// NVDisplayAttributes.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/graphics/IODisplay.h>
#include <IOKit/ndrvsupport/IOMacOSVideo.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

static uintptr_t connectionDepthMask(uint16_t encoding, uint32_t bpc) {
    const unsigned shift = encoding == kIOPixelEncodingYCbCr422 ? 16U : encoding == kIOPixelEncodingYCbCr444 ? 8U : 0U;
    return static_cast<uintptr_t>(colorBpcToMask(bpc)) << shift;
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
        const unsigned long newState = static_cast<unsigned long>(value);
        unsigned long oldState = 0UL;
        {
            NVScopedLock fbGuard(_fbLock);
            oldState = _powerState;
        }
        if (newState == oldState) {
            return kIOReturnSuccess;
        }
        NVRM_DBG("head[%u]: power %lu -> %lu", _headIndex, oldState, newState);
        // States 0 (sleep) and 1 (doze) blank the display; only state >= 2 drives scanout.
        const bool wasOn = (oldState >= 2UL);
        const bool wantOn = (newState >= 2UL);
        // IOFramebuffer::handleEvent() checks controller->onPowerThread(); invoke synchronously outside _fbLock.
        if (wasOn && !wantOn) {
            (void)handleEvent(kIOFBNotifyWillPowerOff, nullptr);
            (void)handleEvent(kIOFBNotifyWillPowerOff, reinterpret_cast<void *>(1));
        }
        if (wasOn == wantOn) {
            NVScopedLock guard(_fbLock);
            _powerState = newState;
            return kIOReturnSuccess;
        }
        const auto result = changePower(!wantOn, &newState);
        if (result == kIOReturnSuccess ? wantOn : wasOn) {
            (void)handleEvent(kIOFBNotifyDidPowerOn, reinterpret_cast<void *>(1));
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
    static constexpr uintptr_t kModeRGB = 0x01U;
    static constexpr uintptr_t kModeYCbCr422 = 0x10U;
    static constexpr uintptr_t kModeYCbCr444 = 0x100U;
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
    case kConnectionColorModesSupported:
        if (value) {
            *value = kModeRGB | kModeYCbCr422 | kModeYCbCr444;
        }
        return kIOReturnSuccess;
    case kConnectionColorMode:
    case kConnectionControllerColorDepth: {
        NVScopedLock fbGuard(_fbLock);
        // The legacy connection selectors have no representation for 4:2:0.
        if (_head.pixelEncoding() == kIOPixelEncodingYCbCr420) {
            return kIOReturnUnsupported;
        }
        if (value) {
            if (attribute == kConnectionColorMode) {
                *value = _head.pixelEncoding() == kIOPixelEncodingYCbCr422   ? kModeYCbCr422
                         : _head.pixelEncoding() == kIOPixelEncodingYCbCr444 ? kModeYCbCr444
                                                                             : kModeRGB;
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
            *value = kIODisplayRGBColorComponentBits8 |
                     kIODisplayRGBColorComponentBits10 |
                     kIODisplayRGBColorComponentBits12;
            if (_head.pixelEncoding() != kIOPixelEncodingYCbCr420) {
                *value |= connectionDepthMask(_head.pixelEncoding(), _head.colorBpc());
            }
        }
        return kIOReturnSuccess;
    case kConnectionControllerDitherControl:
        if (value) {
            *value = kIODisplayDitherDefault;
        }
        return kIOReturnSuccess;
    case kConnectionEnableAudio:
        if (value) {
            *value = 1U;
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
        refreshDisplayState(0, true, true);
        return kIOReturnSuccess;
    case kConnectionHandleDisplayPortEvent:
        if (value == kIODPEventStart || value == kIODPEventForceRetrain) {
            refreshDisplayState(0, true);
        }
        return kIOReturnSuccess;
    case kConnectionPostWake:
    case kConnectionEnableAudio:
    case kConnectionColorMode:
    case kConnectionControllerColorDepth:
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
