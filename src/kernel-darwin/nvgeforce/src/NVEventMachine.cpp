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
    if (__atomic_load_n(&_hasWrittenStamp[idx], __ATOMIC_ACQUIRE) == 0) {
        return false;
    }
    *outValue = __atomic_load_n(&_lastWrittenStamp[idx], __ATOMIC_ACQUIRE);
    return true;
}

void NVEventMachine::ForcedHistory::discardOlder() {
    while (older) {
        auto *block = older;
        older = block->older;
        IOFree(block, sizeof(*block));
    }
}

void NVEventMachine::ForcedHistory::expire(uint32_t current) {
    for (auto *block = this; block; block = block->older) {
        for (auto &range : block->ranges) {
            if (range.low != range.high && current - range.high >= (1U << 29)) {
                range = ForcedInterval {};
            }
        }
        if (block->older && current - block->older->ranges[0].high >= (1U << 29)) {
            block->discardOlder();
            break;
        }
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

bool NVEventMachine::ForcedHistory::isEmpty() const {
    for (auto *block = this; block; block = block->older) {
        for (const auto &range : block->ranges) {
            if (range.low != range.high) {
                return false;
            }
        }
    }
    return true;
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
        const uint32_t current = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        if (static_cast<int32_t>(target - current) > 0) {
            return false;
        }
        // Fast lock-free path when this stamp slot has no active forced-advance intervals.
        const uint64_t slotBit = 1ULL << (index & 63U);
        if ((__atomic_load_n(&_forcedSlotMask[index >> 6], __ATOMIC_ACQUIRE) & slotBit) != 0ULL) {
            NVScopedLock guard(_forceLock);
            const uint32_t lockedCur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
            if (static_cast<int32_t>(target - lockedCur) > 0) {
                return false;
            }
            _forced[index].expire(lockedCur);
            if (_forced[index].isEmpty()) {
                __atomic_fetch_and(&_forcedSlotMask[index >> 6], ~slotBit, __ATOMIC_RELEASE);
            } else if (_forced[index].contains(target)) {
                return false;
            }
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
    bool notify = false;
    {
        NVScopedLock guard(_forceLock);
        uint32_t cur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        while (static_cast<int32_t>(targetStamp - cur) > 0) {
            if (!resetRecorded && !notify) {
                _accel->recordChannelReset(stampIndex);
                notify = true;
            }
            auto *next = _forced[stampIndex].reserve(cur);
            const auto saved = *next;
            next->high = targetStamp;
            // Publish forced mask bit before updating the stamp slot so lock-free readers always observe it.
            __atomic_fetch_or(&_forcedSlotMask[static_cast<uint32_t>(stampIndex) >> 6],
                              1ULL << (static_cast<uint32_t>(stampIndex) & 63U),
                              __ATOMIC_RELEASE);
            if (__atomic_compare_exchange_n(slot, &cur, targetStamp, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
                __asm__ __volatile__("sfence" ::: "memory");
                break;
            }
            // Hardware won the race. Exclude everything it actually completed.
            *next = saved;
        }
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    if ((__atomic_load_n(&_waiterMask[idx >> 6], __ATOMIC_ACQUIRE) & (1ULL << (idx & 63U))) != 0ULL) {
        signalStamp(stampIndex, targetStamp);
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
    for (uint32_t word = 0; word < 2U; ++word) {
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
    NVGFX_LOG("NVEventMachine: stamp %d timed out; scheduling channel restart", stampIndex);
    if (_accel == nullptr) {
        return nullptr;
    }
    uint32_t lastWritten = 0;
    if (NVChannel *ch = _accel->lookupChannelForStamp(stampIndex)) {
        ch->restart();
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
    // Record target stamp for GPU host semaphore release; never fake CPU completion.
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        // Retire old intervals even if the slot goes a full wrap without a display query.
        if ((value & ((1U << 28) - 1U)) == 0 && _accel) {
            auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
            const uint32_t offset = _accel->getStampOffset(stampIndex);
            if (base && offset != UINT32_MAX) {
                NVScopedLock guard(_forceLock);
                const auto *slot = reinterpret_cast<volatile uint32_t *>(base + offset);
                _forced[idx].expire(__atomic_load_n(slot, __ATOMIC_ACQUIRE));
            }
        }
        if (__atomic_load_n(&_hasWrittenStamp[idx], __ATOMIC_ACQUIRE) == 0) {
            __atomic_store_n(&_lastWrittenStamp[idx], value, __ATOMIC_RELEASE);
            __atomic_store_n(&_hasWrittenStamp[idx], 1U, __ATOMIC_RELEASE);
        } else {
            uint32_t cur = __atomic_load_n(&_lastWrittenStamp[idx], __ATOMIC_ACQUIRE);
            while (static_cast<int32_t>(value - cur) > 0) {
                if (__atomic_compare_exchange_n(
                        &_lastWrittenStamp[idx], &cur, value, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
                    break;
                }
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

bool NVEventMachine::completeBarrier(vendevtBarrierRec *barrierRec) { return (barrierRec != nullptr); }

void NVEventMachine::writeBarrierElement(vendevtBarrierRec *barrierRec, int stampIndex, unsigned int value) {
    if (barrierRec == nullptr || barrierRec->count >= 8U) {
        return;
    }
    const uint32_t idx = barrierRec->count;
    barrierRec->entries[idx].stampIndex = stampIndex;
    barrierRec->entries[idx].value = value;
    barrierRec->count = idx + 1U;
}
