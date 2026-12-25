//
// NVEventMachine.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nveventmachine_hpp
#define nvgeforce_nveventmachine_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>
#include "ioaccel_abi/ioaccel_family2.hpp"

class NVAccelerator;

class NVEventMachine : public IOAccelEventMachineFast2 {
    OSDeclareDefaultStructors(NVEventMachine);
    typedef IOAccelEventMachineFast2 super;

private:
    static constexpr uint32_t kMaxTrackedStamps = 128U;
    NVAccelerator *_accel = nullptr;
    static constexpr uint64_t kWritten = 1ULL << 32;
    uint64_t _lastWrittenStamp[kMaxTrackedStamps] {};
    struct ForcedInterval {
        uint32_t low;
        uint32_t high;
    };
    struct ForcedHistory {
        ForcedInterval ranges[8];
        ForcedHistory *older;

        void discardOlder();
        bool expire(uint32_t current);
        ForcedInterval *reserve(uint32_t current);
        bool contains(uint32_t stamp) const;
    };
    IOLock *_forceLock = nullptr;
    mutable ForcedHistory _forced[kMaxTrackedStamps] {};
    mutable uint64_t _forcedSlotMask[kMaxTrackedStamps / 64] {};
    void expireForcedLocked(uint32_t index, uint32_t current) const;
    uint64_t _waiterMask[kMaxTrackedStamps / 64] {};

public:
    static NVEventMachine *withAccelerator(NVAccelerator *accel);

    void onHardwareInterrupt(uint32_t engineMask);
    void signalWaitingStamps();
    bool getLastWrittenStamp(int stampIndex, uint32_t *outValue) const;
    bool isEventHardwareComplete(const IOAccelEvent *event) const;
    // True requests a client notification after dropping the channel lock.
    bool advanceStampSlotToAtLeast(int stampIndex, uint32_t targetStamp, bool resetRecorded = false);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *accel, unsigned int timeoutMs, int numStamps) APPLE_KEXT_OVERRIDE;
    virtual IOAccelChannel2 *eventTimeout(int stampIndex) APPLE_KEXT_OVERRIDE;
    virtual void enableStampInterrupt(int stampIndex) APPLE_KEXT_OVERRIDE;
    virtual void disableStampInterrupt(int stampIndex) APPLE_KEXT_OVERRIDE;
    virtual void writeStamp(int stampIndex, vendevtCommandRec *cmdRec, unsigned int value) APPLE_KEXT_OVERRIDE;
    virtual void prepareBarrier(vendevtBarrierRec *barrierRec) APPLE_KEXT_OVERRIDE;
    virtual bool completeBarrier(vendevtBarrierRec *barrierRec) APPLE_KEXT_OVERRIDE;
    virtual void writeBarrierElement(vendevtBarrierRec *barrierRec,
                                     int stampIndex,
                                     unsigned int value) APPLE_KEXT_OVERRIDE;
};

#endif
