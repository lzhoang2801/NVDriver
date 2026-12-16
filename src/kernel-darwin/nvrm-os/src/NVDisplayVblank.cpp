//
// NVDisplayVblank.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <kern/thread.h>
#include <class/clc570.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

bool NVDisplayVblankController::init(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    _adapter = adapter;
    _headIndex = headIndex;
    _vblLock = IOSimpleLockAlloc();
    return _vblLock != nullptr;
}

void NVDisplayVblankController::destroy() {
    if (_vblLock) {
        IOSimpleLockFree(_vblLock);
        _vblLock = nullptr;
    }
}

void NVDisplayVblankController::stopAndDrain() {
    unbind();
    for (auto &slot : _slots) {
        drainSlot(slot);
    }
}

void NVDisplayVblankController::dispatch() {
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    if (_draining) {
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        return;
    }
    ++_dispatchInFlight;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    for (auto &slot : _slots) {
        s = IOSimpleLockLockDisableInterrupt(_vblLock);
        const auto proc = slot.enabled ? slot.proc : nullptr;
        OSObject *target = slot.target;
        void *ref = slot.ref;
        if (proc) {
            ++slot.inFlight;
        }
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        if (proc) {
            proc(target, ref);
            s = IOSimpleLockLockDisableInterrupt(_vblLock);
            const bool drained = --slot.inFlight == 0U && !slot.proc;
            IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
            if (drained) {
                thread_wakeup(&slot.inFlight);
            }
        }
    }
    s = IOSimpleLockLockDisableInterrupt(_vblLock);
    const bool drained = --_dispatchInFlight == 0U && _draining;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    if (drained) {
        thread_wakeup(&_dispatchInFlight);
    }
}

void NVDisplayVblankController::nvkmsVblankCallback(NvU64 clientData, NvU64) {
    auto *self = reinterpret_cast<NVDisplayVblankController *>(static_cast<uintptr_t>(clientData));
    if (self) {
        self->dispatch();
    }
}

void NVDisplayVblankController::rmVblankCallback(void *parm1, void *) {
    auto *self = static_cast<NVDisplayVblankController *>(parm1);
    if (self) {
        self->dispatch();
    }
}

void NVDisplayVblankController::drainSlot(NVDisplayInterruptSlot &slot) {
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    slot.proc = nullptr;
    slot.enabled = false;
    // An interrupt can already hold the caller's raw target and refCon.
    while (slot.inFlight) {
        assert_wait(&slot.inFlight, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        thread_block(THREAD_CONTINUE_NULL);
        s = IOSimpleLockLockDisableInterrupt(_vblLock);
    }
    slot.target = nullptr;
    slot.ref = nullptr;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
}

IOReturn NVDisplayVblankController::syncRouting(bool dpmsOff) {
    if (_vblankHandle || !_adapter) {
        return kIOReturnSuccess;
    }
    bool subscribed = false;
    bool enabled = false;
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    for (const auto &slot : _slots) {
        if (slot.proc) {
            subscribed = true;
            enabled |= slot.enabled;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);

    // RM addresses a hardware head. A subscription can precede the first committed modeset.
    NVNvkmsDeviceRef devRef(_adapter);
    uint32_t hwHead = NV_INVALID_HEAD;
    if (subscribed && !dpmsOff && devRef.get() && !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        hwHead = NVRMOpenRegistry::getNvkmsPrimaryHwHead(devRef.get(), _headIndex);
    }
    if (_rmVblankHandle && (_rmVblankHwHead != hwHead || hwHead >= _adapter->numHwHeads)) {
        unbind();
    }
    if (hwHead >= _adapter->numHwHeads) {
        return kIOReturnSuccess;
    }
    const bool binding = !_rmVblankHandle;
    if (binding) {
        const IOReturn rc = NVRMOpenRegistry::rmRegisterVblankCallback(
            _adapter, hwHead, &NVDisplayVblankController::rmVblankCallback, this, nullptr, &_rmVblankHandle);
        if (rc != kIOReturnSuccess) {
            NVRM_LOG("head[%u]: RM VBL registration failed on hardware head %u (0x%x)", _headIndex, hwHead, rc);
            return rc;
        }
        _rmVblankHwHead = hwHead;
        NVRM_DBG("head[%u]: RM VBL on hardware head %u", _headIndex, hwHead);
    }
    // A modeset may disarm the hardware interrupt without changing the head assignment.
    const IOReturn rc = NVRMOpenRegistry::rmSetVblankNotification(_adapter, _rmVblankHandle, enabled);
    if (rc != kIOReturnSuccess) {
        NVRM_LOG("head[%u]: RM VBL notification failed (0x%x)", _headIndex, rc);
        if (binding) {
            unbind();
        }
    }
    return rc;
}

void NVDisplayVblankController::unbind() {
    IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    _draining = true;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    if (_vblankHandle && _adapter) {
        NVNvkmsDeviceRef devRef(_adapter);
        auto *dev = devRef.get();
        if (dev &&
            !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) &&
            _adapter->nvkmsKapiTable.unregisterVblankIntrCallback) {
            _adapter->nvkmsKapiTable.unregisterVblankIntrCallback(dev, _headIndex, _vblankHandle);
        }
        _vblankHandle = nullptr;
    }
    if (_rmVblankHandle && _adapter) {
        NVRMOpenRegistry::rmUnregisterVblankCallback(_adapter, _rmVblankHandle);
        _rmVblankHandle = 0;
        _rmVblankHwHead = NV_INVALID_HEAD;
    }
    // A dispatch can be between slots even when neither slot has an outstanding callback.
    s = IOSimpleLockLockDisableInterrupt(_vblLock);
    while (_dispatchInFlight) {
        assert_wait(&_dispatchInFlight, THREAD_UNINT);
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        thread_block(THREAD_CONTINUE_NULL);
        s = IOSimpleLockLockDisableInterrupt(_vblLock);
    }
    _draining = false;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
}

IOReturn NVDisplayVblankController::registerSubscriber(
    IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef, bool dpmsOff) {
    if (!_adapter || _headIndex >= _adapter->numHwHeads) {
        return kIOReturnUnsupported;
    }
    *interruptRef = nullptr;
    // IOFramebuffer and IOAccelDisplayPipe toggle independent subscriptions to one hardware source.
    NVDisplayInterruptSlot *available = nullptr;
    for (auto &slot : _slots) {
        if (!slot.proc) {
            available = &slot;
            break;
        }
    }
    if (!available) {
        return kIOReturnNoResources;
    }
    if (!_vblankHandle && !_slots[0].proc && !_slots[1].proc) {
        const auto &kapi = _adapter->nvkmsKapiTable;
        if (_adapter->info.classes.clsDisplay != NVC570_DISPLAY &&
            kapi.registerVblankIntrCallback &&
            kapi.unregisterVblankIntrCallback) {
            NVNvkmsDeviceRef devRef(_adapter);
            if (auto *dev = devRef.get()) {
                _vblankHandle = kapi.registerVblankIntrCallback(dev,
                                                                _headIndex,
                                                                &NVDisplayVblankController::nvkmsVblankCallback,
                                                                static_cast<NvU64>(reinterpret_cast<uintptr_t>(this)));
            }
        }
    }
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    available->proc = proc;
    available->target = target;
    available->ref = ref;
    available->enabled = true;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    const IOReturn rc = syncRouting(dpmsOff);
    if (rc != kIOReturnSuccess) {
        drainSlot(*available);
        return rc;
    }
    *interruptRef = available;
    return kIOReturnSuccess;
}

IOReturn NVDisplayVblankController::unregisterSubscriber(void *interruptRef, bool dpmsOff) {
    for (auto &slot : _slots) {
        if (interruptRef == &slot && slot.proc) {
            drainSlot(slot);
            if (!_slots[0].proc && !_slots[1].proc) {
                unbind();
            } else {
                (void)syncRouting(dpmsOff);
            }
            return kIOReturnSuccess;
        }
    }
    return kIOReturnBadArgument;
}

IOReturn NVDisplayVblankController::setSubscriberEnabled(void *interruptRef, bool enabled, bool dpmsOff) {
    for (auto &slot : _slots) {
        if (interruptRef == &slot && slot.proc) {
            const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
            slot.enabled = enabled;
            IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
            return syncRouting(dpmsOff);
        }
    }
    return kIOReturnBadArgument;
}
