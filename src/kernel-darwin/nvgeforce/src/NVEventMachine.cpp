//
// NVEventMachine.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>
#include <IOKit/IOLib.h>

#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"

OSDefineMetaClassAndStructors(NVEventMachine, super);

NVEventMachine *NVEventMachine::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on the object returned by newEventMachine().
    auto *em = OSTypeAlloc(NVEventMachine);
    if (em == nullptr) {
        return nullptr;
    }
    em->_accel = accel;
    return em;
}

void NVEventMachine::free() {
    for (auto &history : _forced) {
        history.discardOlder();
    }
    if (_forceLock) {
        IOLockFree(_forceLock);
    }
    _accel = nullptr;
    super::free();
}

bool NVEventMachine::init(IOGraphicsAccelerator2 *accel, unsigned int timeoutMs, int numStamps) {
    static_assert(kMaxTrackedStamps == NVAccelerator::kNVNumStamps, "NVEventMachine stamp capacity mismatch");
    _forceLock = IOLockAlloc();
    if (!_forceLock || !super::init(accel, timeoutMs, numStamps)) {
        return false;
    }
    NVAccelerator *nvAccel = (_accel != nullptr) ? _accel : OSDynamicCast(NVAccelerator, accel);
    if (nvAccel != nullptr && nvAccel->getStampCpuPtr() != nullptr) {
        setStampBaseAddress(static_cast<volatile unsigned int *>(nvAccel->getStampCpuPtr()));
    }
    return true;
}

bool NVEventMachine::getLastWrittenStamp(int stampIndex, uint32_t *outValue) const {
    if (outValue == nullptr || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kMaxTrackedStamps) {
        return false;
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    const uint64_t written = __atomic_load_n(&_lastWrittenStamp[idx], __ATOMIC_ACQUIRE);
    if (!(written & kWritten)) {
        return false;
    }
    *outValue = static_cast<uint32_t>(written);
    return true;
}

void NVEventMachine::ForcedHistory::discardOlder() {
    while (older) {
        auto *block = older;
        older = block->older;
        IOFree(block, sizeof(*block));
    }
}

bool NVEventMachine::ForcedHistory::expire(uint32_t current) {
    bool active = false;
    for (auto *block = this; block; block = block->older) {
        for (auto &range : block->ranges) {
            if (range.low != range.high && current - range.high >= (1U << 29)) {
                range = ForcedInterval {};
            }
            active |= range.low != range.high;
        }
        if (block->older && current - block->older->ranges[0].high >= (1U << 29)) {
            block->discardOlder();
            break;
        }
    }
    return active;
}

void NVEventMachine::expireForcedLocked(uint32_t index, uint32_t current) const {
    if (!_forced[index].expire(current)) {
        __atomic_fetch_and(&_forcedSlotMask[index >> 6], ~(1ULL << (index & 63U)), __ATOMIC_RELEASE);
    }
}

NVEventMachine::ForcedInterval *NVEventMachine::ForcedHistory::reserve(uint32_t current) {
    expire(current);
    if (ranges[0].high == current && ranges[0].low != current) {
        return &ranges[0];
    }
    constexpr unsigned last = sizeof(ranges) / sizeof(ranges[0]) - 1;
    if (ranges[last].low != ranges[last].high) {
        // Preserve older failures across disjoint resets, including clean stamps between them.
        auto *block = static_cast<ForcedHistory *>(IOMalloc(sizeof(ForcedHistory)));
        if (!block) {
            // Under memory pressure fail closed across the newest gap.
            return &ranges[0];
        }
        *block = *this;
        older = block;
        memset(ranges, 0, sizeof(ranges));
    } else {
        memmove(&ranges[1], &ranges[0], last * sizeof(ranges[0]));
    }
    ranges[0] = ForcedInterval {current, current};
    return &ranges[0];
}

bool NVEventMachine::ForcedHistory::contains(uint32_t stamp) const {
    for (auto *block = this; block; block = block->older) {
        for (const auto &range : block->ranges) {
            // Modular membership in (low, high], including a wrapped high of zero.
            if (stamp - range.low - 1U < range.high - range.low) {
                return true;
            }
        }
    }
    return false;
}

bool NVEventMachine::isEventHardwareComplete(const IOAccelEvent *event) const {
    if (!event) {
        return true;
    }
    auto *base = _accel ? static_cast<volatile uint8_t *>(_accel->getStampCpuPtr()) : nullptr;
    if (!base || (reinterpret_cast<uintptr_t>(event) & 7U)) {
        return false;
    }
    for (const auto &entry : event->entries) {
        // The family publishes the index and target as a single eight-byte entry.
        const uint64_t pair = __atomic_load_n(reinterpret_cast<const uint64_t *>(&entry), __ATOMIC_ACQUIRE);
        const uint32_t index = static_cast<uint32_t>(pair);
        if (index == UINT32_MAX) {
            continue;
        }
        if (index >= kMaxTrackedStamps) {
            return false;
        }
        const uint32_t offset = _accel->getStampOffset(static_cast<int>(index));
        if (offset == UINT32_MAX) {
            return false;
        }
        const uint32_t target = static_cast<uint32_t>(pair >> 32);
        const auto *slot = reinterpret_cast<volatile uint32_t *>(base + offset);
        // Read the stamp before its bit. A forced advance publishes the bit first.
        const uint32_t current = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        if (static_cast<int32_t>(target - current) > 0) {
            return false;
        }
        if (!(__atomic_load_n(&_forcedSlotMask[index >> 6], __ATOMIC_ACQUIRE) & (1ULL << (index & 63U)))) {
            continue;
        }
        NVScopedLock guard(_forceLock);
        expireForcedLocked(index, __atomic_load_n(slot, __ATOMIC_ACQUIRE));
        if (_forced[index].contains(target)) {
            return false;
        }
    }
    return true;
}

bool NVEventMachine::advanceStampSlotToAtLeast(int stampIndex, uint32_t targetStamp, bool resetRecorded) {
    if (_accel == nullptr || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kMaxTrackedStamps) {
        return false;
    }
    const uint32_t off = _accel->getStampOffset(stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return false;
    }
    auto *slot = reinterpret_cast<volatile uint32_t *>(base + off);
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    bool notify = false;
    uint32_t cur;
    {
        NVScopedLock guard(_forceLock);
        cur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        while (static_cast<int32_t>(targetStamp - cur) > 0) {
            if (!resetRecorded && !notify) {
                _accel->recordChannelReset(stampIndex);
                notify = true;
            }
            __atomic_fetch_or(&_forcedSlotMask[idx >> 6], 1ULL << (idx & 63U), __ATOMIC_RELEASE);
            if (__atomic_compare_exchange_n(slot, &cur, targetStamp, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                // Readers observing the bit must take _forceLock before consulting history.
                _forced[idx].reserve(cur)->high = targetStamp;
                cur = targetStamp;
                break;
            }
            // Hardware won the race. Never mark its completed stamps as forced.
            expireForcedLocked(idx, cur);
        }
    }
    if ((__atomic_load_n(&_waiterMask[idx >> 6], __ATOMIC_ACQUIRE) & (1ULL << (idx & 63U))) != 0ULL) {
        signalStamp(stampIndex, cur);
    }
    return notify;
}

void NVEventMachine::enableStampInterrupt(int stampIndex) {
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        __atomic_fetch_or(&_waiterMask[idx >> 6], 1ULL << (idx & 63U), __ATOMIC_ACQ_REL);
    }
    super::enableStampInterrupt(stampIndex);
}

void NVEventMachine::disableStampInterrupt(int stampIndex) {
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        __atomic_fetch_and(&_waiterMask[idx >> 6], ~(1ULL << (idx & 63U)), __ATOMIC_ACQ_REL);
    }
    super::disableStampInterrupt(stampIndex);
}

void NVEventMachine::signalWaitingStamps() {
    if (_accel == nullptr) {
        return;
    }
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    for (uint32_t word = 0; word < kMaxTrackedStamps / 64; ++word) {
        uint64_t mask = __atomic_load_n(&_waiterMask[word], __ATOMIC_ACQUIRE);
        while (mask != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(mask));
            mask &= mask - 1ULL;
            const int idx = static_cast<int>((word << 6) | bit);
            uint32_t cur = 0;
            if (base != nullptr) {
                const uint32_t off = _accel->getStampOffset(idx);
                if (off != UINT32_MAX) {
                    cur = *reinterpret_cast<volatile uint32_t *>(base + off);
                }
            }
            // Lock-free wakeup for IOAccelEventMachine2::waitForStamp/waitForAnyStamp even while the
            // accelerator lock is held during eviction or pageoff.
            signalStamp(idx, cur);
        }
    }
}

IOAccelChannel2 *NVEventMachine::eventTimeout(int stampIndex) {
    NVGFX_LOG("NVEventMachine: stamp %d timed out", stampIndex);
    if (_accel == nullptr) {
        return nullptr;
    }
    uint32_t lastWritten = 0;
    if (NVChannel *ch = _accel->lookupChannelForStamp(stampIndex)) {
        ch->recoverIfFaulted(true);
        ch->release();
    } else if (getLastWrittenStamp(stampIndex, &lastWritten)) {
        if (advanceStampSlotToAtLeast(stampIndex, lastWritten)) {
            _accel->notifyChannelReset();
        }
        _accel->signalStampsUpdated();
    }
    signalWaitingStamps();
    return nullptr;
}

void NVEventMachine::onHardwareInterrupt(uint32_t engineMask) {
    if (_accel == nullptr) {
        return;
    }
    // Wake waitForStamp/finishEvent waiters lock-free before fence_collector and channel scans.
    signalWaitingStamps();
    if ((engineMask & NVRM_EVENT_MASK_RC_ERROR) != 0U) {
        signalAllStamps();
    }
    _accel->signalStampsUpdated();
    _accel->wakeAllChannels();
    if ((engineMask & NVRM_EVENT_MASK_RC_ERROR) != 0U) {
        _accel->scheduleRcRecovery();
    }
}

void NVEventMachine::writeStamp(int stampIndex, vendevtCommandRec *cmdRec, unsigned int value) {
    // Publish validity and the target together, including a wrapped target of zero.
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        // Retire old intervals even if the slot goes a full wrap without a display query.
        if ((value & ((1U << 28) - 1U)) == 0 && _accel) {
            auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
            const uint32_t offset = _accel->getStampOffset(stampIndex);
            if (base && offset != UINT32_MAX) {
                NVScopedLock guard(_forceLock);
                const auto *slot = reinterpret_cast<volatile uint32_t *>(base + offset);
                expireForcedLocked(idx, __atomic_load_n(slot, __ATOMIC_ACQUIRE));
            }
        }
        uint64_t cur = __atomic_load_n(&_lastWrittenStamp[idx], __ATOMIC_ACQUIRE);
        while (!(cur & kWritten) || static_cast<int32_t>(value - static_cast<uint32_t>(cur)) > 0) {
            if (__atomic_compare_exchange_n(
                    &_lastWrittenStamp[idx], &cur, kWritten | value, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                break;
            }
        }
    }
    if (cmdRec != nullptr) {
        cmdRec->value = value;
        cmdRec->stampIndex = stampIndex;
    }
}

void NVEventMachine::prepareBarrier(vendevtBarrierRec *barrierRec) {
    if (barrierRec != nullptr) {
        barrierRec->count = 0;
    }
}

bool NVEventMachine::completeBarrier(vendevtBarrierRec *barrierRec) {
    return barrierRec && barrierRec->count <= kIOAccelEventMaxEntries;
}

void NVEventMachine::writeBarrierElement(vendevtBarrierRec *barrierRec, int stampIndex, unsigned int value) {
    if (!barrierRec || barrierRec->count > kIOAccelEventMaxEntries) {
        return;
    }
    for (uint32_t i = 0; i < barrierRec->count; ++i) {
        auto &entry = barrierRec->entries[i];
        if (entry.stampIndex == stampIndex) {
            if (static_cast<int32_t>(value - entry.value) > 0) {
                entry.value = value;
            }
            return;
        }
    }
    if (static_cast<uint32_t>(stampIndex) >= kMaxTrackedStamps || barrierRec->count == kIOAccelEventMaxEntries) {
        // writeEventBarrierCommand returns void. Preserve failure until validBarrier rejects the submit.
        barrierRec->count = UINT32_MAX;
        return;
    }
    barrierRec->entries[barrierRec->count++] = vendevtBarrierEntry {stampIndex, value};
}
