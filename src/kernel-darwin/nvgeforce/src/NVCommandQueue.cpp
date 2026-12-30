//
// NVCommandQueue.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <kern/clock.h>
#include <drf.h>
#include <nvidia/classes/clc597.h>
#include <nvidia/classes/clc86f.h>
#ifdef DEBUG
#include <pexpert/pexpert.h>
#endif

#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "../../../NVGpuCapabilities.h"

OSDefineMetaClassAndStructors(NVSegmentResourceList, super);

void NVSegmentResourceList::free() {
    if (_dynWriteBits != nullptr) {
        IOFree(_dynWriteBits, _numGroups);
        _dynWriteBits = nullptr;
    }
    if (_dynResIds != nullptr) {
        IOFree(_dynResIds, static_cast<size_t>(_numGroups) * kSlotsPerGroup * sizeof(uint32_t));
        _dynResIds = nullptr;
    }
    _numGroups = 0;
    super::free();
}

bool NVSegmentResourceList::initWithSharedResourceList(IOAccelShared2 *shared,
                                                       const IOAccelSegmentResourceListHeader *header,
                                                       IOAccelDeviceShmem *shmem) {
    if (!super::initWithSharedResourceList(shared, header, shmem)) {
        return false;
    }
    const uint32_t resCount = getResourceCount();
    const uint32_t numGroups = resCount >> 3;
    _numGroups = numGroups;
    if (numGroups == 0 || header == nullptr) {
        return true;
    }

    uint8_t *bits = _inlineWriteBits;
    uint32_t *resIds = _inlineResIds;
    if (numGroups > kInlineGroups) {
        _dynWriteBits = static_cast<uint8_t *>(IOMallocZero(numGroups));
        _dynResIds =
            static_cast<uint32_t *>(IOMallocZero(static_cast<size_t>(numGroups) * kSlotsPerGroup * sizeof(uint32_t)));
        if (_dynWriteBits == nullptr || _dynResIds == nullptr) {
            if (_dynWriteBits != nullptr) {
                IOFree(_dynWriteBits, numGroups);
                _dynWriteBits = nullptr;
            }
            if (_dynResIds != nullptr) {
                IOFree(_dynResIds, static_cast<size_t>(numGroups) * kSlotsPerGroup * sizeof(uint32_t));
                _dynResIds = nullptr;
            }
            _numGroups = 0;
            return true;
        }
        bits = _dynWriteBits;
        resIds = _dynResIds;
    } else {
        memset(_inlineWriteBits, 0, numGroups);
        memset(_inlineResIds, 0, static_cast<size_t>(numGroups) * kSlotsPerGroup * sizeof(uint32_t));
    }

    const auto *hdrBytes = reinterpret_cast<const uint8_t *>(header);
    const uint32_t hdrGroups = *reinterpret_cast<const uint32_t *>(hdrBytes + 0x14U);
    const uint32_t parseGroups = (hdrGroups < numGroups) ? hdrGroups : numGroups;
    for (uint32_t g = 0; g < parseGroups; ++g) {
        // Each 0x58-byte group starts at header + 0x18. Resource IDs are at +0x00, flags at +0x48, count at +0x56.
        const uint8_t *grp = hdrBytes + 0x18U + static_cast<size_t>(g) * 0x58U;
        const uint16_t cnt = *reinterpret_cast<const uint16_t *>(grp + 0x56U);
        const auto *grpIds = reinterpret_cast<const uint32_t *>(grp);
        uint8_t mask = 0;
        for (uint32_t s = 0; s < cnt && s < kSlotsPerGroup; ++s) {
            resIds[g * kSlotsPerGroup + s] = grpIds[s];
            const uint16_t flags = *reinterpret_cast<const uint16_t *>(grp + 0x48U + s * sizeof(uint16_t));
            if ((flags & 0x9U) != 0) {
                mask |= static_cast<uint8_t>(1U << s);
            }
        }
        bits[g] = mask;
    }
    return true;
}

bool NVSegmentResourceList::isResourceWrite(uint32_t index) const {
    const uint32_t g = index >> 3;
    if (g >= _numGroups) {
        return true;
    }
    const uint8_t *bits = (_dynWriteBits != nullptr) ? _dynWriteBits : _inlineWriteBits;
    return (bits[g] & static_cast<uint8_t>(1U << (index & 7U))) != 0;
}

IOAccelResource2 *NVSegmentResourceList::findResourceById(uint32_t resourceId) const {
    if (resourceId == 0 || _numGroups == 0) {
        return nullptr;
    }
    const uint32_t resCount = getResourceCount();
    IOAccelResource2 *const *resources = getResources();
    if (resources == nullptr) {
        return nullptr;
    }
    const uint32_t *resIds = (_dynResIds != nullptr) ? _dynResIds : _inlineResIds;
    for (uint32_t g = 0; g < _numGroups; ++g) {
        for (uint32_t s = 0; s < kSlotsPerGroup; ++s) {
            if (resIds[g * kSlotsPerGroup + s] == resourceId) {
                const uint32_t idx = (g << 3) | s;
                return (idx < resCount) ? resources[idx] : nullptr;
            }
        }
    }
    return nullptr;
}

bool NVSegmentResourceList::matchesPteKinds(const IOAccelKernelCommand *command,
                                            uint32_t size,
                                            NVRMVASpaceHandle *vas) const {
    if (size < sizeof(NVKernelCmdRequirePteKinds))
        return false;
    const auto *pkt = reinterpret_cast<const NVKernelCmdRequirePteKinds *>(command);
    const uint32_t count = pkt->count;
    if (pkt->version != kNVPteRequirementsVersion ||
        !count ||
        count > getResourceCount() ||
        size != sizeof(*pkt) + sizeof(NVPteRequirement) * count)
        return false;
    const auto *requirements = reinterpret_cast<const NVPteRequirement *>(pkt + 1);
    uint32_t previous = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto item = requirements[i];
        if (item.resourceId <= previous)
            return false;
        auto *root = OSDynamicCast(NVResource, findResourceById(item.resourceId));
        if (!root || !root->matchesPreparedKind(vas, item.kind))
            return false;
        previous = item.resourceId;
    }
    return true;
}

OSDefineMetaClassAndStructors(NVBlockFence, super);

NVBlockFence *NVBlockFence::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on the object returned by newBlockFence().
    auto *fence = OSTypeAlloc(NVBlockFence);
    if (fence == nullptr) {
        return nullptr;
    }
    fence->_accel = accel;
    return fence;
}

void NVBlockFence::Submission::unlink() {
    if (previous) {
        *previous = next;
        if (next) {
            next->previous = previous;
        }
        previous = nullptr;
    }
}

void NVBlockFence::retireSubmissions() {
    for (auto &entry : _submissions) {
        if (entry.channel) {
            NVScopedLock guard(entry.channel->_ringLock);
            entry.unlink();
            guard.unlock();
            OSSafeReleaseNULL(entry.channel);
        }
    }
}

void NVBlockFence::notifyClient() {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winvalid-offsetof"
    static_assert(offsetof(NVBlockFence, _eventFenceError) == 0xc0, "ABI offset mismatch for event fence error");
#pragma clang diagnostic pop
    retireSubmissions();
    // A reset during encoding can precede the family's insertion of this fence into the live list.
    if (!_eventFenceError) {
        _eventFenceError = resetError();
    }
    super::notifyClient();
}

void NVBlockFence::free() {
    retireSubmissions();
    OSSafeReleaseNULL(_submitter);
    OSSafeReleaseNULL(_startChannel);
    OSSafeReleaseNULL(_endChannel);
    _startSlot = -1;
    _endSlot = -1;
    _startTag = 0;
    _endTag = 0;
    _hasTimestamps = false;
    _accel = nullptr;
    super::free();
}

void NVBlockFence::recordStartSlot(NVChannel *channel, int32_t slot, uint32_t tag) {
    if (channel == nullptr || slot < 0 || tag == 0 || _startChannel != nullptr) {
        return;
    }
    channel->retain();
    _startChannel = channel;
    _startSlot = slot;
    _startTag = tag;
    _hasTimestamps = true;
}

void NVBlockFence::recordEndSlot(NVChannel *channel, int32_t slot, uint32_t tag) {
    if (channel == nullptr || slot < 0 || tag == 0) {
        return;
    }
    if (_endChannel != channel) {
        channel->retain();
        OSSafeReleaseNULL(_endChannel);
        _endChannel = channel;
    }
    _endSlot = slot;
    _endTag = tag;
    _hasTimestamps = true;
}

void NVBlockFence::getHostTime(unsigned long long *outStart, unsigned long long *outEnd) {
    unsigned long long fallbackStart = 0;
    unsigned long long fallbackEnd = 0;
    super::getHostTime(&fallbackStart, &fallbackEnd);

    if (_hasTimestamps &&
        _accel != nullptr &&
        _startChannel != nullptr &&
        _endChannel != nullptr &&
        _startSlot >= 0 &&
        _endSlot >= 0 &&
        _startTag != 0 &&
        _endTag != 0) {
        const uint64_t startNs = _startChannel->readTimestampStartNs(_startSlot, _startTag);
        const uint64_t endNs = _endChannel->readTimestampEndNs(_endSlot, _endTag);
        static constexpr uint64_t kMaxReasonableSpanNs = 60ULL * 1000000000ULL;
        if (startNs != 0 && endNs >= startNs && (endNs - startNs) <= kMaxReasonableSpanNs) {
            uint64_t startTicks = 0;
            uint64_t endTicks = 0;
            if (_accel->gpuPtimerRangeToHostTicks(startNs, endNs, startTicks, endTicks)) {
                if (outStart != nullptr)
                    *outStart = startTicks;
                if (outEnd != nullptr)
                    *outEnd = endTicks;
                return;
            }
        }
    }

    if (outStart != nullptr)
        *outStart = fallbackStart;
    if (outEnd != nullptr)
        *outEnd = fallbackEnd;
}

OSDefineMetaClassAndStructors(NVChannel, super);

static constexpr uint32_t kHostMethodSetObject = 0x0000U;
static constexpr uint32_t kHostMethodNonStallIntr = 0x0020U;
static constexpr uint32_t kHostMethodSemAddrLo = 0x005CU;
static constexpr uint32_t kHostMethodWfi = NVC86F_WFI;
static constexpr uint32_t kHostMemOpDwords = 5U;
static constexpr uint32_t kMethodInvalTexDataNoWfi = 0x1288U;
static constexpr uint32_t k3DMethodInvalShCachesNoWfi = 0x0DA4U;
static constexpr uint32_t kCompMethodInvalShCachesNoWfi = 0x1698U;
static constexpr uint32_t kInvalGlobalAndConst = (1U << 4) | (1U << 12);

static constexpr uint32_t kClsGpfifoHopperA = HOPPER_CHANNEL_GPFIFO_A;
static constexpr uint32_t kClsGpfifoBlackwellA = 0xC96FU;

static constexpr uint32_t kCopySubch = 4U;
static constexpr uint32_t kCopyMethodLaunchDma = 0x0300U;
static constexpr uint32_t kCopyMethodOffsetInUpper = 0x0400U;
static constexpr uint32_t kCopyMethodOffsetOutUpper = 0x0408U;
static constexpr uint32_t kCopyMethodPitchIn = 0x0410U;
static constexpr uint32_t kCopyMethodLineLengthIn = 0x0418U;
static constexpr uint32_t kCopyMethodRemapConstA = 0x0700U;
static constexpr uint32_t kCopyMethodSetDstBlockSize = 0x070CU;
static constexpr uint32_t kCopyMethodSetSrcBlockSize = 0x0728U;
static constexpr uint32_t kCopyMethodSrcOriginX = 0x0744U;
static constexpr uint32_t kCopyMethodDstOriginX = 0x074CU;

static constexpr uint32_t kLaunchDmaPipelined = 0x1U;
static constexpr uint32_t kLaunchDmaNonPipelined = 0x2U;
static constexpr uint32_t kLaunchDmaFlushEnable = (1U << 2);
static constexpr uint32_t kLaunchDmaSrcPitch = (1U << 7);
static constexpr uint32_t kLaunchDmaDstPitch = (1U << 8);
static constexpr uint32_t kLaunchDmaMultiLine = (1U << 9);
static constexpr uint32_t kLaunchDmaRemapEnable = (1U << 10);

static constexpr uint32_t kRemapConstA4B = (4U << 0) | (4U << 4) | (4U << 8) | (4U << 12) | (3U << 16);
static constexpr uint32_t kRemapConstA1B = (4U << 0) | (6U << 4) | (6U << 8) | (6U << 12) | (0U << 16);

static constexpr uint32_t kSemExecReleaseNoWfi32 =
    NVDEF(NVC86F, SEM_EXECUTE, OPERATION, RELEASE) | NVDEF(NVC86F, SEM_EXECUTE, PAYLOAD_SIZE, 32BIT);
static constexpr uint32_t kSemExecReleaseWfi32 = kSemExecReleaseNoWfi32 | NVDEF(NVC86F, SEM_EXECUTE, RELEASE_WFI, EN);
static constexpr uint32_t kSemExecReleaseTimestamp32 =
    kSemExecReleaseNoWfi32 | NVDEF(NVC86F, SEM_EXECUTE, RELEASE_TIMESTAMP, EN);
static constexpr uint32_t kSemExecAcqCircGeq32 =
    0x3U | (1U << 12); // OPERATION_ACQ_CIRC_GEQ | ACQUIRE_SWITCH_TSG_EN | PAYLOAD_SIZE_32BIT

static constexpr uint32_t kGpEntry1OpcodeSetPbExtBase = 0x4U;
// Reserve one cache line for the packet and its GPU-written release word outside the circular allocator.
static constexpr uint32_t kProgressPacketDwords = 8U;
static constexpr uint32_t kProgressDwords = 2U * kProgressPacketDwords;

static inline uint32_t makeIncMethodHeader(uint32_t subch, uint32_t byteOffset, uint32_t count) {
    return (0x1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 0x7U) << 13) | ((byteOffset >> 2) & 0xFFFU);
}

static inline uint32_t makeImmdMethodHeader(uint32_t subch, uint32_t byteOffset, uint32_t immVal) {
    return (0x4U << 29) | ((immVal & 0x1FFFU) << 16) | ((subch & 0x7U) << 13) | ((byteOffset >> 2) & 0xFFFU);
}

static inline void emitHostMemOp(uint32_t *pb, uint32_t &n, uint32_t operation) {
    // Hardware requires MEM_OP_A/B/C/D to be pushed together on every MEM_OP_D trigger.
    pb[n++] = makeIncMethodHeader(0, NVC86F_MEM_OP_A, 4);
    pb[n++] = 0U;
    pb[n++] = 0U;
    pb[n++] = NVDEF(NVC86F, MEM_OP_C, MEMBAR_TYPE, SYS_MEMBAR);
    pb[n++] = static_cast<uint32_t>(NVVAL(NVC86F, MEM_OP_D, OPERATION, operation));
}

static constexpr uint32_t sysmemInvalidateDwords(uint32_t gpfifo, bool wfiEmitted = false) {
    return 3U * kHostMemOpDwords + (gpfifo >= kClsGpfifoHopperA && !wfiEmitted ? 1U : 0U);
}

static inline void emitSysmemInvalidate(uint32_t *pb, uint32_t &n, uint32_t gpfifo, bool wfiEmitted = false) {
    if (gpfifo >= kClsGpfifoHopperA && !wfiEmitted) {
        pb[n++] = makeImmdMethodHeader(0, kHostMethodWfi, NVC86F_WFI_SCOPE_ALL);
    }
    emitHostMemOp(pb, n, NVC86F_MEM_OP_D_OPERATION_MEMBAR);
    emitHostMemOp(pb, n, NVC86F_MEM_OP_D_OPERATION_L2_SYSMEM_INVALIDATE);
    emitHostMemOp(pb, n, NVC86F_MEM_OP_D_OPERATION_MEMBAR);
}

static inline void emitStamp(uint32_t *pb,
                             uint32_t &n,
                             uint32_t gpfifo,
                             uint64_t semVa,
                             uint32_t value,
                             bool sysmemWrite,
                             bool wfiEmitted = false) {
    const bool explicitWfi = wfiEmitted || sysmemWrite || gpfifo >= kClsGpfifoHopperA;
    if (explicitWfi && !wfiEmitted)
        pb[n++] = makeImmdMethodHeader(0, kHostMethodWfi, NVC86F_WFI_SCOPE_ALL);
    if (sysmemWrite) {
        emitHostMemOp(pb, n, NVC86F_MEM_OP_D_OPERATION_L2_FLUSH_DIRTY);
        emitHostMemOp(pb, n, NVC86F_MEM_OP_D_OPERATION_MEMBAR);
    }
    pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
    pb[n++] = static_cast<uint32_t>(semVa);
    pb[n++] = static_cast<uint32_t>(semVa >> 32);
    pb[n++] = value;
    pb[n++] = 0U;
    pb[n++] = explicitWfi ? kSemExecReleaseNoWfi32 : kSemExecReleaseWfi32;
    pb[n++] = makeImmdMethodHeader(0, kHostMethodNonStallIntr, 0U);
}

static constexpr uint32_t stampDwords(bool sysmemWrite) {
    // At most one WFI, a six-word release and an interrupt.
    return 8U + (sysmemWrite ? 2U * kHostMemOpDwords : 0U);
}

static inline void emitShaderInvalidates(
    uint32_t *pb, uint32_t &n, uint32_t engine, uint32_t graphics, uint32_t compute, uint32_t flags) {
    if (engine == NVRM_ENGINE_GR && graphics) {
        pb[n++] = makeImmdMethodHeader(0, k3DMethodInvalShCachesNoWfi, kInvalGlobalAndConst);
        pb[n++] = makeImmdMethodHeader(0, kMethodInvalTexDataNoWfi, 0U);
    }
    if (compute &&
        (engine == NVRM_ENGINE_ASYNC_COMPUTE || (engine == NVRM_ENGINE_GR && !(flags & kNVSubmitFlagNoCompute)))) {
        pb[n++] = makeImmdMethodHeader(1, kCompMethodInvalShCachesNoWfi, kInvalGlobalAndConst);
        pb[n++] = makeImmdMethodHeader(1, kMethodInvalTexDataNoWfi, 0U);
    }
}

NVChannel *NVChannel::withAccelerator(NVAccelerator *accel,
                                      uint32_t engineType,
                                      uint32_t entries,
                                      NVRMVASpaceHandle *vaspace,
                                      uint64_t stampBaseGpuVa,
                                      bool allowReserveStamp,
                                      uint64_t tsPoolBaseGpuVa) {
    NVAccelerator::GpuUse use(accel);
    if (!use || !accel->getRmAdapter())
        return nullptr;
    if (vaspace != nullptr && stampBaseGpuVa == 0) {
        NVGFX_LOG("NVChannel: missing per-task stamp GPU VA for user VASpace");
        return nullptr;
    }
    const int stampIdx = accel->allocStampIndex(allowReserveStamp);
    if (stampIdx < 0) {
        return nullptr;
    }
    auto *ch = OSTypeAlloc(NVChannel);
    if (ch == nullptr) {
        accel->freeStampIndex(stampIdx);
        return nullptr;
    }
    ch->_accel = accel;
    ch->_stampIndex = stampIdx;
    if (!ch->init(accel, stampIdx)) {
        ch->release();
        return nullptr;
    }

    ch->_stampBaseVa = (stampBaseGpuVa != 0) ? stampBaseGpuVa : accel->getStampBaseGpuVa();
    ch->_engineType = engineType;
    ch->_submitLock = IOLockAlloc();
    ch->_ringLock = IOLockAlloc();
    ch->_sharedSubmitLock = IOLockAlloc();
    if (ch->_submitLock == nullptr || ch->_ringLock == nullptr || ch->_sharedSubmitLock == nullptr) {
        ch->release();
        return nullptr;
    }

    NVRMChannelCreateParams params {};
    params.gpfifoEntries = entries;
    params.engineType = engineType;
    params.vaspace = vaspace;

    if (nvrm_kpi_channel_alloc(accel->getRmAdapter(), &params, &ch->_rmChannel, &ch->_chanInfo) != kIOReturnSuccess) {
        ch->release();
        return nullptr;
    }

    ch->_usablePushbufDwords = ch->_chanInfo.pushbufDwords;
    if (!ch->hasHardwareGpGet()) {
        if (!ch->_chanInfo.pushbufCpuAddr ||
            !ch->_chanInfo.pushbufGpuVa ||
            ch->_usablePushbufDwords <= kProgressDwords) {
            ch->release();
            return nullptr;
        }
        ch->_usablePushbufDwords -= kProgressDwords;
    }
    const uint64_t tsPoolBase =
        (tsPoolBaseGpuVa != 0) ? tsPoolBaseGpuVa : ((vaspace == nullptr) ? accel->getTsPoolBaseGpuVa() : 0ULL);
    uint8_t *tsPoolCpu = accel->getTsPoolCpuPtr();
    if (tsPoolCpu != nullptr && tsPoolBase != 0 && static_cast<uint32_t>(stampIdx) < NVAccelerator::kNVNumStamps) {
        const size_t chOff = static_cast<size_t>(stampIdx) * NVAccelerator::kNVTsChannelBytes;
        ch->_tsRingCpu = tsPoolCpu + chOff;
        ch->_tsRingGpuVa = tsPoolBase + static_cast<uint64_t>(chOff);
        memset(const_cast<uint8_t *>(ch->_tsRingCpu), 0, kTsSlotCount * kTsSlotBytes);
    }

    ch->_pendingEvent.entries[0].stampIndex = stampIdx;
    ch->_pendingEvent.entries[0].targetStamp = 0;
    for (uint32_t i = 1; i < kIOAccelEventMaxEntries; ++i) {
        ch->_pendingEvent.entries[i].stampIndex = -1;
        ch->_pendingEvent.entries[i].targetStamp = 0;
    }

    if (!accel->registerChannelForStamp(stampIdx, ch)) {
        ch->release();
        return nullptr;
    }
    return ch;
}

// IOAccel passes these values to Metal for translation into MTLCommandBufferError.
enum NVCommandBufferCallbackError : uint32_t {
    kIOAccelCallbackInternal = 1,
    kIOAccelCallbackTimeout = 2,
    kIOAccelCallbackInnocentVictim = 5,
    kIOAccelCallbackPageFault = 11,
};

bool NVChannel::shutdown() {
    uint32_t state = Shutdown::Active;
    if (!__atomic_compare_exchange_n(
            &_shutdownState, &state, Shutdown::Draining, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return state == Shutdown::Stopped || state == Shutdown::Deferred;
    if (_accel != nullptr && _stampIndex >= 0) {
        // Drain in-flight work and retire allocated stamps before destroying the HW channel.
        if (_ringLock != nullptr) {
            IOLockLock(_ringLock);
            if (_recovering) {
                // Reporting can reenter shutdown. Keep timeout lookup valid until recovery advances the stamp.
                _sleeping = true;
                __atomic_store_n(&_shutdownState, Shutdown::Deferred, __ATOMIC_RELEASE);
                IOLockUnlock(_ringLock);
                return true;
            }
            const uint32_t startGen = _resetGeneration;
            IOReturn drainRc = kIOReturnSuccess;
            if (_hasSubmittedStamp && hasPendingStamp()) {
                drainRc = waitForLastStampLocked(true);
            }
            bool notify = drainRc != kIOReturnSuccess && _resetGeneration == startGen;
            _sleeping = true;
            if (notify || _unfenced || _stopUnconfirmed) {
                notify = true;
                if (!resetLocked(kIOAccelCallbackInternal)) {
                    // The registry retains this channel and its stamp until a confirmed stop.
                    __atomic_store_n(&_shutdownState, Shutdown::Active, __ATOMIC_RELEASE);
                    IOLockUnlock(_ringLock);
                    _accel->notifyChannelReset();
                    _accel->wakeAllChannels();
                    return false;
                }
            }
            uint32_t targetStamp = _lastSubmittedStamp;
            bool hasTarget = _hasSubmittedStamp;
            if (NVEventMachine *em = _accel->getEventMachine()) {
                uint32_t lastWritten = 0;
                if (em->getLastWrittenStamp(_stampIndex, &lastWritten)) {
                    if (!hasTarget || static_cast<int32_t>(lastWritten - targetStamp) > 0) {
                        targetStamp = lastWritten;
                        hasTarget = true;
                    }
                }
                if (hasTarget) {
                    notify |= em->advanceStampSlotToAtLeast(_stampIndex, targetStamp, notify);
                }
            }
            IOLockUnlock(_ringLock);
            if (notify) {
                _accel->notifyChannelReset();
            }
            _accel->signalStampsUpdated();
        }
    }
    finishShutdown();
    return true;
}

void NVChannel::finishShutdown() {
    if (_accel) {
        if (_stampIndex >= 0) {
            _accel->unregisterChannelForStamp(_stampIndex, this);
        }
        _accel->wakeAllChannels();
    }
    __atomic_store_n(&_shutdownState, Shutdown::Stopped, __ATOMIC_RELEASE);
}

void NVChannel::free() {
    if (_rmChannel != nullptr && _accel != nullptr && _accel->getRmAdapter() != nullptr) {
        nvrm_kpi_channel_free(_accel->getRmAdapter(), _rmChannel);
        _rmChannel = nullptr;
    }
    OSSafeReleaseNULL(_nvkTask);
    if (_sharedSubmitLock != nullptr) {
        IOLockFree(_sharedSubmitLock);
        _sharedSubmitLock = nullptr;
    }
    if (_ringLock != nullptr) {
        IOLockFree(_ringLock);
        _ringLock = nullptr;
    }
    if (_submitLock != nullptr) {
        IOLockFree(_submitLock);
        _submitLock = nullptr;
    }
    if (_accel != nullptr && _stampIndex >= 0) {
        _accel->freeStampIndex(_stampIndex);
        _stampIndex = -1;
    }
    _accel = nullptr;
    super::free();
}

void NVChannel::lockSharedSubmit() {
    if (_sharedSubmitLock != nullptr) {
        IOLockLock(_sharedSubmitLock);
    }
}

void NVChannel::unlockSharedSubmit() {
    if (_sharedSubmitLock != nullptr) {
        IOLockUnlock(_sharedSubmitLock);
    }
}

void NVChannel::sweepRetiredPushbufLocked() {
    if (_accel == nullptr || _stampIndex < 0 || _pbFenceHead == _pbFenceTail) {
        return;
    }
    const uint32_t off = _accel->getStampOffset(_stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return;
    }
    const uint32_t curStamp = *reinterpret_cast<volatile uint32_t *>(base + off);
    const uint32_t gpMask = (_chanInfo.gpfifoEntries > 0) ? (_chanInfo.gpfifoEntries - 1U) : 0U;
    while (_pbFenceHead != _pbFenceTail) {
        const NVPbFence &f = _pbFences[_pbFenceHead & (kPbFenceRingSize - 1U)];
        if (static_cast<int32_t>(curStamp - f.stampValue) < 0) {
            break;
        }
        if (f.pbEndTotal > _pbRetiredTotal) {
            _pbRetiredTotal = f.pbEndTotal;
        }
        _retiredGpGet = f.gpPut & gpMask;
        ++_pbFenceHead;
    }
}

bool NVChannel::hasHardwareGpGet() const {
    return _chanInfo.clsGpfifo < kClsGpfifoBlackwellA && _chanInfo.userdCpuAddr;
}

IOReturn NVChannel::waitForGpfifoSpaceLocked(uint32_t neededSlots, const SubmitContext &submit) {
    if (_chanInfo.gpfifoEntries == 0) {
        return kIOReturnSuccess;
    }
    if (!_accel) {
        return kIOReturnNotReady;
    }
    const uint32_t entries = _chanInfo.gpfifoEntries;
    const uint32_t mask = entries - 1U;
    if (neededSlots >= entries) {
        return kIOReturnBadArgument;
    }

    const bool hasHwGpGet = hasHardwareGpGet();
    const uint32_t startGen = _resetGeneration;
    bool kicked = false;
    uint64_t finalDeadline = 0;
    clock_interval_to_deadline(2000U, kMillisecondScale, &finalDeadline);

    for (;;) {
        const uint64_t epoch = _accel->channelWaitEpoch();
        if (!canSubmitLocked(submit)) {
            return kIOReturnNotReady;
        }
        if (_resetGeneration != startGen) {
            return kIOReturnAborted;
        }
        uint32_t gpGet = _retiredGpGet & mask;
        if (hasHwGpGet) {
            // NV_RAMUSERD_GP_GET is at byte offset 0x88 (dword 0x22) on pre-Blackwell GPUs.
            gpGet = _chanInfo.userdCpuAddr[0x22] & mask;
        } else {
            sweepRetiredPushbufLocked();
            if (!hasPendingStamp()) {
                _retiredGpGet = _lastStampGpPut & mask;
            }
            gpGet = _retiredGpGet & mask;
        }
        const uint32_t used = (_gpPut - gpGet) & mask;
        const uint32_t freeSlots = (entries - 1U) - used;
        if (freeSlots >= neededSlots) {
            return kIOReturnSuccess;
        }
        if (!kicked && _accel != nullptr && _rmChannel != nullptr) {
            nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
            kicked = true;
        }
        uint32_t errCode = 0;
        if (_accel != nullptr && nvrm_kpi_channel_get_error(_accel->getRmAdapter(), _rmChannel, &errCode)) {
            return kIOReturnAborted;
        }

        uint64_t now = 0;
        clock_get_uptime(&now);
        if (now >= finalDeadline) {
            return kIOReturnTimeout;
        }
        uint64_t sliceDeadline = 0;
        clock_interval_to_deadline(hasHwGpGet ? 1U : 10U, kMillisecondScale, &sliceDeadline);
        if (sliceDeadline > finalDeadline) {
            sliceDeadline = finalDeadline;
        }

        _accel->waitForChannelProgress(_ringLock, epoch, sliceDeadline);
    }
}

IOReturn NVChannel::waitForStampValueLocked(uint32_t targetStamp,
                                            bool allowWhileSleeping,
                                            const SubmitContext &submit) {
    if (_stopUnconfirmed || _accel == nullptr || _rmChannel == nullptr || _stampIndex < 0) {
        return kIOReturnNotReady;
    }
    const uint32_t off = _accel->getStampOffset(_stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return kIOReturnNotReady;
    }

    return waitForSemaphoreLocked(
        reinterpret_cast<volatile uint32_t *>(base + off), targetStamp, allowWhileSleeping, submit);
}

IOReturn NVChannel::waitForSemaphoreLocked(volatile uint32_t *word,
                                           uint32_t target,
                                           bool allowWhileSleeping,
                                           const SubmitContext &submit) {
    const uint32_t startGen = _resetGeneration;
    bool kicked = false;
    uint64_t finalDeadline = 0;
    clock_interval_to_deadline(5000U, kMillisecondScale, &finalDeadline);

    for (;;) {
        const uint64_t epoch = _accel->channelWaitEpoch();
        if (!canSubmitLocked(submit, allowWhileSleeping)) {
            return kIOReturnNotReady;
        }
        if (_resetGeneration != startGen) {
            return kIOReturnAborted;
        }
        if (static_cast<int32_t>(target - *word) <= 0) {
            sweepRetiredPushbufLocked();
            return kIOReturnSuccess;
        }
        if (!kicked) {
            nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
            kicked = true;
        }
        uint32_t errCode = 0;
        if (nvrm_kpi_channel_get_error(_accel->getRmAdapter(), _rmChannel, &errCode)) {
            return kIOReturnAborted;
        }

        uint64_t now = 0;
        clock_get_uptime(&now);
        if (now >= finalDeadline) {
            return kIOReturnTimeout;
        }
        uint64_t sliceDeadline = 0;
        clock_interval_to_deadline(100U, kMillisecondScale, &sliceDeadline);
        if (sliceDeadline > finalDeadline) {
            sliceDeadline = finalDeadline;
        }

        _accel->waitForChannelProgress(_ringLock, epoch, sliceDeadline);
    }
}

IOReturn NVChannel::waitForLastStampLocked(bool allowWhileSleeping) {
    if (!_hasSubmittedStamp) {
        return kIOReturnSuccess;
    }
    const IOReturn rc = waitForStampValueLocked(_lastSubmittedStamp, allowWhileSleeping, {});
    if (rc == kIOReturnSuccess) {
        const uint32_t mask = (_chanInfo.gpfifoEntries > 0) ? (_chanInfo.gpfifoEntries - 1U) : 0U;
        _retiredGpGet = _lastStampGpPut & mask;
    }
    return rc;
}

IOReturn NVChannel::reservePushbufSpaceLocked(uint32_t dwords,
                                              uint32_t *outStartDword,
                                              uint64_t *outBaseTotal,
                                              const SubmitContext &submit) {
    const uint32_t cap = _usablePushbufDwords;
    if (dwords == 0 || dwords > cap || outStartDword == nullptr || outBaseTotal == nullptr) {
        return kIOReturnBadArgument;
    }
    const uint32_t startGen = _resetGeneration;

    for (;;) {
        if (!canSubmitLocked(submit)) {
            return kIOReturnNotReady;
        }
        if (_resetGeneration != startGen) {
            return kIOReturnAborted;
        }
        sweepRetiredPushbufLocked();
        const uint32_t off = static_cast<uint32_t>(_pbPutTotal % cap);
        const uint64_t skip = dwords > cap - off ? cap - off : 0U;
        if (_pbRetiredTotal == _pbPutTotal && skip) {
            // An empty ring can discard padding without waiting for a new stamp.
            _pbPutTotal += skip;
            _pbRetiredTotal = _pbPutTotal;
            *outBaseTotal = _pbPutTotal;
            *outStartDword = 0;
            return kIOReturnSuccess;
        }
        if ((_pbPutTotal - _pbRetiredTotal) + skip + dwords <= cap) {
            *outBaseTotal = _pbPutTotal + skip;
            *outStartDword = skip ? 0U : off;
            return kIOReturnSuccess;
        }
        if (_pbFenceHead == _pbFenceTail) {
            // An earlier stamp cannot retire a subsequently appended prologue.
            return kIOReturnNoSpace;
        }
        const uint32_t oldestStamp = _pbFences[_pbFenceHead & (kPbFenceRingSize - 1U)].stampValue;
        const IOReturn rc = waitForStampValueLocked(oldestStamp, false, submit);
        if (rc != kIOReturnSuccess) {
            return rc;
        }
    }
}

IOReturn NVChannel::drainGpfifoLocked(const SubmitContext &submit) {
    if (_stopUnconfirmed || !_accel || !_rmChannel)
        return kIOReturnNotReady;
    // The private release covers this prefix only. Publishing the command's event here would retire live resources.
    auto *pb = _chanInfo.pushbufCpuAddr + _usablePushbufDwords;
    const uint64_t va = _chanInfo.pushbufGpuVa + _usablePushbufDwords * sizeof(uint32_t);
    volatile uint32_t *word = pb + kProgressPacketDwords;
    if (!_progressTarget) {
        const uint64_t semVa = va + kProgressPacketDwords * sizeof(uint32_t);
        const uint32_t next = *word + 1U;
        const uint32_t target = next ? next : 1U;
        pb[0] = makeImmdMethodHeader(0, kHostMethodWfi, 1U);
        pb[1] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[2] = static_cast<uint32_t>(semVa);
        pb[3] = static_cast<uint32_t>(semVa >> 32);
        pb[4] = target;
        pb[5] = 0;
        pb[6] = kSemExecReleaseNoWfi32;
        pb[7] = makeImmdMethodHeader(0, kHostMethodNonStallIntr, 0U);
        const IOReturn rc = writeGpfifoLocked(va, kProgressPacketDwords, true, submit);
        if (rc != kIOReturnSuccess)
            return rc;
        _progressTarget = target;
    }
    const IOReturn rc = waitForSemaphoreLocked(word, _progressTarget, false, submit);
    if (rc != kIOReturnSuccess)
        return rc;
    _progressTarget = 0;
    _retiredGpGet = _lastStampGpPut = _gpPut;
    _pbFenceHead = _pbFenceTail;
    _pbRetiredTotal = _pbPutTotal;
    return kIOReturnSuccess;
}

IOReturn NVChannel::appendGpfifoLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync, const SubmitContext &submit) {
    if (!hasHardwareGpGet()) {
        const uint32_t mask = _chanInfo.gpfifoEntries - 1U;
        const uint32_t unstamped = (_gpPut - _lastStampGpPut) & mask;
        // Both the next entry and the private release may need SET_PB_SEGMENT_EXTENDED_BASE.
        const uint32_t maxSlots = _chanInfo.extendedBaseSupported ? 2U : 1U;
        if (_progressTarget || unstamped + 2U * maxSlots > mask) {
            const IOReturn rc = drainGpfifoLocked(submit);
            if (rc != kIOReturnSuccess)
                return rc;
        }
    }
    return writeGpfifoLocked(gpuVa, dwordCount, sync, submit);
}

void NVChannel::writeGpfifoNoWaitLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync) {
    auto *ring = static_cast<volatile uint64_t *>(_chanInfo.gpfifoCpuAddr);
    const uint32_t mask = _chanInfo.gpfifoEntries - 1U;

    const bool needExtBase = (_chanInfo.extendedBaseSupported != 0) &&
                             (!_extBaseValid || static_cast<uint32_t>((gpuVa >> 40) & 0x1FFFFULL) != _extendedBase);
    if (needExtBase) {
        const uint32_t extBase = static_cast<uint32_t>((gpuVa >> 40) & 0x1FFFFULL);
        // SET_PB_SEGMENT_EXTENDED_BASE: entry0[24:8] = gpuVa[56:40], entry1[7:0] = 0x4, length = 0.
        const uint32_t extLo = (extBase & 0x1FFFFU) << 8;
        const uint32_t extHi = kGpEntry1OpcodeSetPbExtBase;
        ring[_gpPut & mask] = static_cast<uint64_t>(extLo) | (static_cast<uint64_t>(extHi) << 32);
        _gpPut = (_gpPut + 1U) & mask;
        _extendedBase = extBase;
        _extBaseValid = true;
    }

    // GP_ENTRY0: FETCH_UNCONDITIONAL(0) | gpuVa[31:2].
    // GP_ENTRY1: gpuVa[39:32] | LEVEL_MAIN(0<<9) | dwords[30:10] | sync(1<<31).
    const uint32_t lo = static_cast<uint32_t>(gpuVa & 0xFFFFFFFCULL);
    const uint32_t hi =
        static_cast<uint32_t>((gpuVa >> 32) & 0xFFULL) | ((dwordCount & 0x1FFFFFU) << 10) | (sync ? (1U << 31) : 0U);
    ring[_gpPut & mask] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    _gpPut = (_gpPut + 1U) & mask;
    _unfenced = true;
}

IOReturn NVChannel::writeGpfifoLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync, const SubmitContext &submit) {
    const bool needExtBase = (_chanInfo.extendedBaseSupported != 0) &&
                             (!_extBaseValid || static_cast<uint32_t>((gpuVa >> 40) & 0x1FFFFULL) != _extendedBase);
    const IOReturn spaceRc = waitForGpfifoSpaceLocked(needExtBase ? 2U : 1U, submit);
    if (spaceRc != kIOReturnSuccess) {
        return spaceRc;
    }

    // Space waits drop the ring lock. A different channel can fail the same fence without changing our generation.
    if (!canSubmitLocked(submit)) {
        return kIOReturnNotReady;
    }
    writeGpfifoNoWaitLocked(gpuVa, dwordCount, sync);
    return kIOReturnSuccess;
}

IOReturn NVChannel::appendEntriesLocked(const NVGpfifoWireEntry *entries,
                                        uint32_t count,
                                        uint32_t generation,
                                        uint32_t &submitted,
                                        const SubmitContext &submit) {
    const bool zcull = _chanInfo.zcullReady && *_chanInfo.zcullReady;
    const uint32_t maxSlotsPerEntry = _chanInfo.extendedBaseSupported ? 2U : 1U;
    const uint32_t mask = _chanInfo.gpfifoEntries - 1U;

    for (uint32_t i = 0; i < count;) {
        if (_resetGeneration != generation)
            return kIOReturnAborted;

        // Group contiguous kNVGpfifoIncomplete entries into an atomic chain so an incomplete
        // method is never split across a GPFIFO drain, wrap, or extended-base wait.
        uint32_t chainEnd = i;
        while (chainEnd < count && (entries[chainEnd].flags & kNVGpfifoIncomplete) != 0) {
            ++chainEnd;
        }
        if (chainEnd >= count) {
            return kIOReturnBadArgument;
        }

        if (chainEnd == i) {
            const auto &entry = entries[i++];
            if (!entry.gpu_va || !entry.dword_count || (!zcull && (entry.flags & kNVGpfifoOptionalZcull)))
                continue;
            const auto rc =
                appendGpfifoLocked(entry.gpu_va, entry.dword_count, (entry.flags & kNVGpfifoSync) != 0, submit);
            if (rc != kIOReturnSuccess)
                return rc;
            ++submitted;
            continue;
        }

        const uint32_t chainLen = (chainEnd - i) + 1U;
        for (uint32_t j = i; j <= chainEnd; ++j) {
            if (!entries[j].gpu_va || !entries[j].dword_count)
                return kIOReturnBadArgument;
        }
        const uint32_t neededSlots = chainLen * maxSlotsPerEntry;
        if (neededSlots + maxSlotsPerEntry > mask) {
            return kIOReturnBadArgument;
        }
        if (!hasHardwareGpGet()) {
            const uint32_t unstamped = (_gpPut - _lastStampGpPut) & mask;
            if (_progressTarget || unstamped + neededSlots + maxSlotsPerEntry > mask) {
                const IOReturn drc = drainGpfifoLocked(submit);
                if (drc != kIOReturnSuccess)
                    return drc;
                if (_resetGeneration != generation)
                    return kIOReturnAborted;
            }
        }
        const IOReturn spaceRc = waitForGpfifoSpaceLocked(neededSlots, submit);
        if (spaceRc != kIOReturnSuccess)
            return spaceRc;
        if (_resetGeneration != generation)
            return kIOReturnAborted;
        if (!canSubmitLocked(submit))
            return kIOReturnNotReady;

        for (uint32_t j = i; j <= chainEnd; ++j) {
            const auto &entry = entries[j];
            writeGpfifoNoWaitLocked(entry.gpu_va, entry.dword_count, (entry.flags & kNVGpfifoSync) != 0);
            ++submitted;
        }
        i = chainEnd + 1U;
    }
    return kIOReturnSuccess;
}

IOReturn NVChannel::submitGpfifoEntries(const NVGpfifoWireEntry *entries, uint32_t count, bool kickDoorbell) {
    if (entries == nullptr || count == 0 || _rmChannel == nullptr || _chanInfo.gpfifoCpuAddr == nullptr) {
        return kIOReturnBadArgument;
    }
    if (_chanInfo.gpfifoEntries == 0 || _submitLock == nullptr || _ringLock == nullptr) {
        return kIOReturnNotReady;
    }

    IOLockLock(_submitLock);
    IOLockLock(_ringLock);
    const SubmitContext submit {};
    if (!canSubmitLocked(submit)) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }
    const uint32_t startGen = _resetGeneration;
    uint32_t submitted = 0;
    const IOReturn rc = appendEntriesLocked(entries, count, startGen, submitted, submit);
    if (submitted > 0 && kickDoorbell && _resetGeneration == startGen && !_sleeping) {
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }
    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

void NVChannel::flushDoorbell() {
    if (_ringLock == nullptr || _accel == nullptr || _rmChannel == nullptr) {
        return;
    }
    IOLockLock(_ringLock);
    if (!_sleeping && !_recovering) {
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }
    IOLockUnlock(_ringLock);
}

uint64_t NVChannel::resolveStampGpuVa(int stampIndex) const {
    if (_accel == nullptr || _stampBaseVa == 0) {
        return 0;
    }
    const uint32_t off = _accel->getStampOffset(stampIndex);
    if (off == UINT32_MAX) {
        return 0;
    }
    return _stampBaseVa + static_cast<uint64_t>(off);
}

uint64_t NVChannel::getTimestampStartGpuVa(int32_t slot) const {
    if (_tsRingGpuVa == 0 || slot < 0 || static_cast<uint32_t>(slot) >= kTsSlotCount) {
        return 0;
    }
    return _tsRingGpuVa + static_cast<uint64_t>(slot) * kTsSlotBytes;
}

uint64_t NVChannel::getTimestampEndGpuVa(int32_t slot) const {
    if (_tsRingGpuVa == 0 || slot < 0 || static_cast<uint32_t>(slot) >= kTsSlotCount) {
        return 0;
    }
    return _tsRingGpuVa + static_cast<uint64_t>(slot) * kTsSlotBytes + 16ULL;
}

int32_t NVChannel::allocTimestampSlot(uint32_t *outTag) {
    if (_tsRingCpu == nullptr || _tsRingGpuVa == 0) {
        if (outTag != nullptr) {
            *outTag = 0U;
        }
        return -1;
    }
    uint32_t seq = __atomic_fetch_add(&_tsSlotCursor, 1U, __ATOMIC_RELAXED) + 1U;
    if (seq == 0) {
        seq = __atomic_fetch_add(&_tsSlotCursor, 1U, __ATOMIC_RELAXED) + 1U;
    }
    const uint32_t slot = (seq - 1U) & (kTsSlotCount - 1U);
    __atomic_store_n(&_tsSlotTags[slot], seq, __ATOMIC_RELEASE);
    auto *slotBase = reinterpret_cast<volatile uint64_t *>(_tsRingCpu + static_cast<size_t>(slot) * kTsSlotBytes);
    slotBase[0] = 0ULL;
    slotBase[1] = 0ULL;
    slotBase[2] = 0ULL;
    slotBase[3] = 0ULL;
    if (outTag != nullptr) {
        *outTag = seq;
    }
    return static_cast<int32_t>(slot);
}

uint64_t NVChannel::readTimestampStartNs(int32_t slot, uint32_t expectedTag) const {
    if (_tsRingCpu == nullptr || slot < 0 || static_cast<uint32_t>(slot) >= kTsSlotCount || expectedTag == 0) {
        return 0;
    }
    if (__atomic_load_n(&_tsSlotTags[slot], __ATOMIC_ACQUIRE) != expectedTag) {
        return 0;
    }
    const auto *slotBase =
        reinterpret_cast<const volatile uint64_t *>(_tsRingCpu + static_cast<size_t>(slot) * kTsSlotBytes);
    const uint32_t payload = static_cast<uint32_t>(slotBase[0] & 0xFFFFFFFFULL);
    const uint64_t tsNs = slotBase[1];
    if (payload != expectedTag || __atomic_load_n(&_tsSlotTags[slot], __ATOMIC_ACQUIRE) != expectedTag) {
        return 0;
    }
    return tsNs;
}

uint64_t NVChannel::readTimestampEndNs(int32_t slot, uint32_t expectedTag) const {
    if (_tsRingCpu == nullptr || slot < 0 || static_cast<uint32_t>(slot) >= kTsSlotCount || expectedTag == 0) {
        return 0;
    }
    if (__atomic_load_n(&_tsSlotTags[slot], __ATOMIC_ACQUIRE) != expectedTag) {
        return 0;
    }
    const auto *slotBase =
        reinterpret_cast<const volatile uint64_t *>(_tsRingCpu + static_cast<size_t>(slot) * kTsSlotBytes);
    const uint32_t payload = static_cast<uint32_t>(slotBase[2] & 0xFFFFFFFFULL);
    const uint64_t tsNs = slotBase[3];
    if (payload != expectedTag || __atomic_load_n(&_tsSlotTags[slot], __ATOMIC_ACQUIRE) != expectedTag) {
        return 0;
    }
    return tsNs;
}

void NVChannel::attachOwnerQueue(NVCommandQueue *queue) {
    // IOAccel calls commandQueueStop before free. Hold a live owner until that detach.
    NVScopedLock guard(_ringLock);
    queue->retain();
    _ownerQueue = queue;
}

void NVChannel::detachOwnerQueue(NVCommandQueue *queue) {
    NVScopedLock guard(_ringLock);
    if (_ownerQueue == queue) {
        _ownerQueue = nullptr;
        guard.unlock();
        queue->release();
    }
}

void NVChannel::commitForeignInvalidationsLocked() {
    for (uint32_t i = 0; i < _pendingForeignCount; ++i) {
        const auto &p = _pendingForeign[i];
        auto &inv = _invalForeign[p.index];
        if (inv.gen != p.gen || static_cast<int32_t>(p.stamp - inv.stamp) > 0) {
            inv.stamp = p.stamp;
            inv.gen = p.gen;
        }
    }
    _pendingForeignCount = 0;
}

void NVChannel::resetForeignInvalidationsLocked() {
    memset(_invalForeign, 0, sizeof(_invalForeign));
    _pendingForeignCount = 0;
}

void NVChannel::mergeDependency(IOAccelEvent *source, IOAccelEvent *merged, bool *foreign) {
    // IOAccel can discard an already completed wait. Its producer still wrote through L2.
    if (foreign) {
        for (const auto &entry : source->entries) {
            const int index = __atomic_load_n(&entry.stampIndex, __ATOMIC_ACQUIRE);
            if (index < 0 || index == _stampIndex || static_cast<uint32_t>(index) >= 128U) {
                continue;
            }
            const uint32_t target = __atomic_load_n(&entry.targetStamp, __ATOMIC_ACQUIRE);
            const uint32_t gen = _accel ? _accel->getStampSlotGen(index) : 0U;
            const auto &inv = _invalForeign[index];
            if (gen != 0U && inv.gen == gen && static_cast<uint32_t>(inv.stamp - target) < (1U << 29)) {
                continue;
            }
            *foreign = true;
            if (gen != 0U) {
                bool updated = false;
                for (uint32_t i = 0; i < _pendingForeignCount; ++i) {
                    if (_pendingForeign[i].index == static_cast<uint16_t>(index)) {
                        if (_pendingForeign[i].gen != gen ||
                            static_cast<int32_t>(target - _pendingForeign[i].stamp) > 0) {
                            _pendingForeign[i].stamp = target;
                            _pendingForeign[i].gen = gen;
                        }
                        updated = true;
                        break;
                    }
                }
                if (!updated && _pendingForeignCount < kMaxPendingForeign) {
                    _pendingForeign[_pendingForeignCount++] = {static_cast<uint16_t>(index), target, gen};
                }
            }
        }
    }
    mergeEventExcluding(source, merged);
}

bool NVChannel::validBarrier(const vendevtBarrierRec *barrier) const {
    if (!barrier) {
        return true;
    }
    if (barrier->count > kIOAccelEventMaxEntries) {
        return false;
    }
    for (uint32_t i = 0; i < barrier->count; ++i) {
        if (!resolveStampGpuVa(barrier->entries[i].stampIndex)) {
            return false;
        }
    }
    return true;
}

static constexpr uint32_t kInterlockSetupDwords = 13U + 5U + 1U;

static void emitFragmentInterlock(uint32_t *pb, uint32_t &n, uint64_t bank, uint64_t tickets, bool clear) {
    if (clear) {
        constexpr uint32_t rowEntries = 1U << 15;
        constexpr uint32_t pitch = rowEntries * sizeof(uint32_t);
        static_assert(NVRM_INTERLOCK_ENTRIES % rowEntries == 0);
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodRemapConstA, 3);
        pb[n++] = 0;
        pb[n++] = 0;
        pb[n++] = kRemapConstA4B;
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetOutUpper, 6);
        pb[n++] = static_cast<uint32_t>(tickets >> 32);
        pb[n++] = static_cast<uint32_t>(tickets);
        pb[n++] = pitch;
        pb[n++] = pitch;
        pb[n++] = rowEntries;
        pb[n++] = NVRM_INTERLOCK_ENTRIES / rowEntries;
        pb[n++] = makeImmdMethodHeader(kCopySubch,
                                       kCopyMethodLaunchDma,
                                       kLaunchDmaNonPipelined |
                                           kLaunchDmaFlushEnable |
                                           kLaunchDmaSrcPitch |
                                           kLaunchDmaDstPitch |
                                           kLaunchDmaRemapEnable |
                                           kLaunchDmaMultiLine);
        pb[n++] = makeImmdMethodHeader(0, kHostMethodWfi, 1U);
    }
    constexpr uint32_t fragmentGroup = 4;
    pb[n++] = makeIncMethodHeader(0, NVC597_SET_CONSTANT_BUFFER_SELECTOR_A, 3);
    pb[n++] = NVRM_INTERLOCK_CBUF_BYTES;
    pb[n++] = static_cast<uint32_t>(bank >> 32);
    pb[n++] = static_cast<uint32_t>(bank);
    pb[n++] = makeImmdMethodHeader(
        0,
        NVC597_BIND_GROUP_CONSTANT_BUFFER(fragmentGroup),
        NVDEF(NVC597, BIND_GROUP_CONSTANT_BUFFER, VALID, TRUE) |
            NVVAL(NVC597, BIND_GROUP_CONSTANT_BUFFER, SHADER_SLOT, NV_FRAGMENT_INTERLOCK_CBUF_INDEX));
    pb[n++] = makeImmdMethodHeader(0, k3DMethodInvalShCachesNoWfi, kInvalGlobalAndConst);
}

IOReturn NVChannel::emitPrologueAndBarrierLocked(const vendevtBarrierRec *barrier,
                                                 bool needSysmemRead,
                                                 bool needInterSegmentWfi,
                                                 bool forceCacheInval,
                                                 uint32_t submitFlags,
                                                 int32_t startTsSlot,
                                                 uint32_t startTsTag,
                                                 const SubmitContext &submit) {
    if (_rmChannel == nullptr ||
        _accel == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr ||
        _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr ||
        _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }

    if (!validBarrier(barrier)) {
        return kIOReturnBadArgument;
    }
    const uint32_t barrierCount = barrier ? barrier->count : 0U;
    const uint64_t startTsVa = getTimestampStartGpuVa(startTsSlot);
    const bool hasStartTs = (startTsVa != 0);
    const bool bindInterlock = (submitFlags & kNVSubmitFlagFragmentInterlock) && !_interlockBound;
    const uint32_t maxDwords =
        10U +
        (needInterSegmentWfi ? 1U : 0U) +
        (barrierCount * 6U) +
        (needSysmemRead ? sysmemInvalidateDwords(_chanInfo.clsGpfifo, needInterSegmentWfi) : 0U) +
        4U +
        (hasStartTs ? 6U : 0U) +
        (bindInterlock ? kInterlockSetupDwords : 0U);
    if (maxDwords > _usablePushbufDwords) {
        return kIOReturnBadArgument;
    }

    const bool deferredCompute = needsComputeInvalidate() && !(submitFlags & kNVSubmitFlagNoCompute);
    if (!_needSubchBind &&
        !bindInterlock &&
        !deferredCompute &&
        barrierCount == 0 &&
        !needSysmemRead &&
        !needInterSegmentWfi &&
        !forceCacheInval &&
        !hasStartTs) {
        return kIOReturnSuccess;
    }

    uint32_t startDword = 0;
    uint64_t baseTotal = 0;
    // The prologue cannot retire until the terminal stamp and optional end timestamp fit.
    const IOReturn spaceRc =
        reservePushbufSpaceLocked(maxDwords + stampDwords(true) + 6U, &startDword, &baseTotal, submit);
    if (spaceRc != kIOReturnSuccess) {
        return spaceRc;
    }

    uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
    uint32_t n = 0;

    const bool boundSubch = _needSubchBind;
    if (boundSubch) {
        const auto &cls = _accel->getGpuInfo().classes;
        if (_engineType == NVRM_ENGINE_GR) {
            if (cls.clsEng3D != 0) {
                pb[n++] = makeIncMethodHeader(0, kHostMethodSetObject, 1);
                pb[n++] = cls.clsEng3D;
            }
            if (cls.clsCompute != 0) {
                pb[n++] = makeIncMethodHeader(1, kHostMethodSetObject, 1);
                pb[n++] = cls.clsCompute;
            }
            if (cls.clsM2mf != 0) {
                pb[n++] = makeIncMethodHeader(2, kHostMethodSetObject, 1);
                pb[n++] = cls.clsM2mf;
            }
            if (cls.clsEng2D != 0) {
                pb[n++] = makeIncMethodHeader(3, kHostMethodSetObject, 1);
                pb[n++] = cls.clsEng2D;
            }
        } else if (_engineType == NVRM_ENGINE_ASYNC_COMPUTE) {
            if (cls.clsCompute != 0) {
                pb[n++] = makeIncMethodHeader(1, kHostMethodSetObject, 1);
                pb[n++] = cls.clsCompute;
            }
        }
        // Dedicated media channels have a single engine object and no copy engine.
        const uint32_t subch4 = _engineType == NVRM_ENGINE_NVDEC   ? cls.clsNvdec
                                : _engineType == NVRM_ENGINE_NVENC ? cls.clsNvenc
                                                                   : cls.clsCopy;
        if (subch4 != 0) {
            pb[n++] = makeIncMethodHeader(4, kHostMethodSetObject, 1);
            pb[n++] = subch4;
        }
    }

    if (needInterSegmentWfi) {
        // Order consecutive coalesced segments on the same channel without emitting an intermediate stamp.
        pb[n++] = makeImmdMethodHeader(0, kHostMethodWfi, 1U);
    }

    for (uint32_t i = 0; i < barrierCount; ++i) {
        const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(semVa >> 32);
        pb[n++] = barrier->entries[i].value;
        pb[n++] = 0U;
        pb[n++] = kSemExecAcqCircGeq32;
    }

    if (needSysmemRead) {
        emitSysmemInvalidate(pb, n, _chanInfo.clsGpfifo, needInterSegmentWfi);
    }

    const bool invalidate = barrierCount || forceCacheInval || needInterSegmentWfi;
    if (invalidate || deferredCompute) {
        const auto &cls = _accel->getGpuInfo().classes;
        emitShaderInvalidates(pb, n, _engineType, invalidate ? cls.clsEng3D : 0U, cls.clsCompute, submitFlags);
    }

    if (bindInterlock) {
        const uint64_t bank = _chanInfo.pushbufGpuVa + _chanInfo.pushbufDwords * sizeof(uint32_t);
        emitFragmentInterlock(pb, n, bank, _interlockVa, !_interlockInitialized);
    }

    if (hasStartTs) {
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(startTsVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(startTsVa >> 32);
        pb[n++] = (startTsTag != 0) ? startTsTag : 1U;
        pb[n++] = 0U;
        pb[n++] = kSemExecReleaseTimestamp32;
    }

    IOReturn rc = kIOReturnSuccess;
    if (n > 0) {
        const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
        rc = appendGpfifoLocked(
            segGpuVa, n, (invalidate || deferredCompute || needSysmemRead || boundSubch || bindInterlock), submit);
        if (rc == kIOReturnSuccess) {
            _pbPutTotal = baseTotal + static_cast<uint64_t>(n);
            if (bindInterlock) {
                _interlockInitialized = true;
                _interlockBound = true;
            }
            if (_engineType == NVRM_ENGINE_GR && (invalidate || deferredCompute)) {
                __atomic_store_n(&_computeCachesStale, (submitFlags & kNVSubmitFlagNoCompute) != 0, __ATOMIC_RELEASE);
            }
            if (invalidate) {
                commitForeignInvalidationsLocked();
            }
            if (boundSubch) {
                __atomic_store_n(&_needSubchBind, false, __ATOMIC_RELEASE);
            }
        }
    }
    return rc;
}

IOReturn NVChannel::submitGpfifoWithPrologue(const NVGpfifoWireEntry *entries,
                                             uint32_t count,
                                             bool emitPrologue,
                                             const vendevtBarrierRec *barrier,
                                             bool needSysmemRead,
                                             bool needInterSegmentWfi,
                                             bool forceCacheInval,
                                             int32_t startTsSlot,
                                             uint32_t startTsTag,
                                             bool kickDoorbell,
                                             bool *outEmitted,
                                             uint32_t submitFlags,
                                             NVBlockFence *fence) {
    if (outEmitted) {
        *outEmitted = false;
    }
    if (entries == nullptr || count == 0 || _rmChannel == nullptr || _chanInfo.gpfifoCpuAddr == nullptr) {
        return kIOReturnBadArgument;
    }
    if (_chanInfo.gpfifoEntries == 0 || _submitLock == nullptr || _ringLock == nullptr) {
        return kIOReturnNotReady;
    }

    const bool interlock = (submitFlags & kNVSubmitFlagFragmentInterlock) != 0;
    if (interlock &&
        (_engineType != NVRM_ENGINE_GR || (submitFlags & (kNVSubmitFlagComputeOnly | kNVSubmitFlagAsyncCopy))))
        return kIOReturnBadArgument;
    IOLockLock(_submitLock);
    if (interlock && !_interlockVa) {
        const auto status = nvrm_kpi_channel_interlock(_rmChannel, &_interlockVa);
        if (status != kIOReturnSuccess) {
            IOLockUnlock(_submitLock);
            return status;
        }
    }
    IOLockLock(_ringLock);
    const bool computeOnly = (submitFlags & kNVSubmitFlagComputeOnly) != 0;
    const SubmitContext submit {fence, nullptr};
    if (!canSubmitLocked(submit) || ((submitFlags & kNVSubmitFlagReuseChannel) && !metalReady(computeOnly))) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }
    const uint32_t startGen = _resetGeneration;
    IOReturn rc = kIOReturnSuccess;
    const uint32_t startPut = _gpPut;
    if (emitPrologue ||
        (interlock && !_interlockBound) ||
        (needsComputeInvalidate() && !(submitFlags & kNVSubmitFlagNoCompute))) {
        rc = emitPrologueAndBarrierLocked(barrier,
                                          needSysmemRead,
                                          needInterSegmentWfi,
                                          forceCacheInval,
                                          submitFlags,
                                          startTsSlot,
                                          startTsTag,
                                          submit);
        if (rc != kIOReturnSuccess) {
            IOLockUnlock(_ringLock);
            IOLockUnlock(_submitLock);
            return rc;
        }
    }
    uint32_t submitted = 0;
    rc = appendEntriesLocked(entries, count, startGen, submitted, submit);
    if (fence && _resetGeneration == startGen && (submitted || _gpPut != startPut)) {
        trackSubmissionLocked(fence);
    }
    // A copy can bind subchannels without installing Metal state.
    if ((submitFlags & kNVSubmitFlagInitChannel) && rc == kIOReturnSuccess && submitted && _resetGeneration == startGen)
        __atomic_store_n(&_metalReady[computeOnly], true, __ATOMIC_RELEASE);
    if (outEmitted && _resetGeneration == startGen) {
        *outEmitted = submitted > 0 || _gpPut != startPut;
    }
    if (submitted > 0 && kickDoorbell && _resetGeneration == startGen && !_sleeping) {
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }
    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

uint32_t NVChannel::getCompletedStamp() const {
    if (_accel == nullptr || _stampIndex < 0) {
        return 0;
    }
    const uint32_t off = _accel->getStampOffset(_stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return 0;
    }
    return *reinterpret_cast<volatile uint32_t *>(base + off);
}

IOReturn NVChannel::waitForStampValue(uint32_t targetStamp) {
    if (_ringLock == nullptr) {
        return kIOReturnNotReady;
    }
    IOLockLock(_ringLock);
    const IOReturn rc = waitForStampValueLocked(targetStamp, true, {});
    IOLockUnlock(_ringLock);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    return stampCompletedByHardware(targetStamp) ? kIOReturnSuccess : kIOReturnAborted;
}

bool NVChannel::stampCompletedByHardware(uint32_t stamp) const {
    auto *em = _accel ? _accel->getEventMachine() : nullptr;
    if (!em || _stampIndex < 0) {
        return false;
    }
    alignas(8) IOAccelEvent event {};
    em->initEvent(&event);
    event.entries[0].stampIndex = _stampIndex;
    event.entries[0].targetStamp = stamp;
    return em->isEventHardwareComplete(&event);
}

void NVChannel::recordOwnStampFenceLocked(uint32_t stampValue) {
    _lastSubmittedStamp = stampValue;
    _hasSubmittedStamp = true;
    _lastStampGpPut = _gpPut;
    _unfenced = false;
    sweepRetiredPushbufLocked();
    if ((_pbFenceTail - _pbFenceHead) >= kPbFenceRingSize) {
        // A later fence covers the previous tail. Never drop the oldest live range.
        --_pbFenceTail;
    }
    NVPbFence &slot = _pbFences[_pbFenceTail & (kPbFenceRingSize - 1U)];
    slot.stampValue = stampValue;
    slot.gpPut = _gpPut;
    slot.pbEndTotal = _pbPutTotal;
    ++_pbFenceTail;
}

IOReturn NVChannel::emitBarrierAndStamp(const vendevtBarrierRec *barrier,
                                        const vendevtCommandRec *stamp,
                                        bool needSysmemWrite,
                                        int32_t endTsSlot,
                                        uint32_t endTsTag,
                                        NVBlockFence *fence) {
    if (_rmChannel == nullptr ||
        _accel == nullptr ||
        _submitLock == nullptr ||
        _ringLock == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr ||
        _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr ||
        _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }

    if (!validBarrier(barrier)) {
        return kIOReturnBadArgument;
    }
    const uint32_t barrierCount = barrier ? barrier->count : 0U;
    if (stamp && (stamp->stampIndex < 0 || !resolveStampGpuVa(stamp->stampIndex))) {
        return kIOReturnBadArgument;
    }
    const bool hasStamp = stamp != nullptr;
    const uint64_t endTsVa = getTimestampEndGpuVa(endTsSlot);
    const bool hasEndTs = (endTsVa != 0);
    if (barrierCount == 0 && !hasStamp && !hasEndTs) {
        return kIOReturnSuccess;
    }

    const uint32_t maxDwords =
        (barrierCount * 6U) + (hasEndTs ? 6U : 0U) + (hasStamp ? stampDwords(needSysmemWrite) : (hasEndTs ? 1U : 0U));
    if (maxDwords == 0 || maxDwords > _usablePushbufDwords) {
        return kIOReturnBadArgument;
    }

    IOLockLock(_submitLock);
    IOLockLock(_ringLock);
    const SubmitContext submit {fence, stamp};
    if (!canSubmitLocked(submit)) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }

    uint32_t startDword = 0;
    uint64_t baseTotal = 0;
    const IOReturn spaceRc = reservePushbufSpaceLocked(maxDwords, &startDword, &baseTotal, submit);
    if (spaceRc != kIOReturnSuccess) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return spaceRc;
    }

    uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
    uint32_t n = 0;

    for (uint32_t i = 0; i < barrierCount; ++i) {
        const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(semVa >> 32);
        pb[n++] = barrier->entries[i].value;
        pb[n++] = 0U;
        pb[n++] = kSemExecAcqCircGeq32;
    }

    if (hasEndTs) {
        pb[n++] = makeImmdMethodHeader(0, kHostMethodWfi, NVC86F_WFI_SCOPE_ALL);
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(endTsVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(endTsVa >> 32);
        pb[n++] = (endTsTag != 0) ? endTsTag : 1U;
        pb[n++] = 0U;
        pb[n++] = kSemExecReleaseTimestamp32;
    }

    bool trackOwnStamp = false;
    if (hasStamp) {
        const uint64_t semVa = resolveStampGpuVa(stamp->stampIndex);
        if (semVa != 0) {
            emitStamp(pb, n, _chanInfo.clsGpfifo, semVa, stamp->value, needSysmemWrite, hasEndTs);
            if (stamp->stampIndex == _stampIndex) {
                trackOwnStamp = true;
            }
        }
    }

    IOReturn rc = kIOReturnSuccess;
    if (n > 0) {
        const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
        rc = appendGpfifoLocked(segGpuVa, n, needSysmemWrite, submit);
        if (rc == kIOReturnSuccess) {
            _pbPutTotal = baseTotal + static_cast<uint64_t>(n);
            if (trackOwnStamp) {
                recordOwnStampFenceLocked(stamp->value);
            }
            if (fence) {
                trackSubmissionLocked(fence, stamp);
            }
            nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
        }
    }

    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

static inline uint32_t encodeBlockSizeWord(uint8_t yLog2, uint8_t zLog2, uint8_t bwKind, bool isBlackwell) {
    // GOB height is always Fermi 8 (1 << 12). Blackwell adds KIND_BPP at bits [17:16].
    uint32_t v =
        ((static_cast<uint32_t>(yLog2) & 0xFU) << 4) | ((static_cast<uint32_t>(zLog2) & 0xFU) << 8) | (1U << 12);
    if (isBlackwell) {
        v |= (static_cast<uint32_t>(bwKind) & 0x3U) << 16;
    }
    return v;
}

IOReturn NVChannel::emitPagingZero(uint64_t dstGpuVa,
                                   uint64_t sizeBytes,
                                   const vendevtBarrierRec *barrier,
                                   const vendevtCommandRec *stamp) {
    if (_rmChannel == nullptr ||
        _accel == nullptr ||
        _submitLock == nullptr ||
        _ringLock == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr ||
        _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr ||
        _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }
    if (dstGpuVa == 0 || sizeBytes == 0) {
        return kIOReturnBadArgument;
    }

    if (!validBarrier(barrier)) {
        return kIOReturnBadArgument;
    }
    const uint32_t barrierCount = barrier ? barrier->count : 0U;
    if (stamp && (stamp->stampIndex < 0 || !resolveStampGpuVa(stamp->stampIndex))) {
        return kIOReturnBadArgument;
    }
    const bool hasStamp = stamp != nullptr;

    IOLockLock(_submitLock);
    IOLockLock(_ringLock);
    const SubmitContext submit {nullptr, stamp};
    if (!canSubmitLocked(submit)) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }

    // Reserve worst-case dwords for subch bind + barrier + 2D 4B fill + byte tail + stamp.
    static constexpr uint32_t kMaxDim = 1U << 15;
    const uint64_t chunkCap = static_cast<uint64_t>(kMaxDim) * static_cast<uint64_t>(kMaxDim) * 4ULL;
    const uint32_t fullChunks = static_cast<uint32_t>((sizeBytes + chunkCap - 1ULL) / chunkCap);
    const uint32_t maxDwords = 4U + (barrierCount * 6U) + 12U + (fullChunks + 3U) * 12U + 16U + (hasStamp ? 18U : 0U);
    if (maxDwords > _usablePushbufDwords) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnBadArgument;
    }

    uint32_t startDword = 0;
    uint64_t baseTotal = 0;
    const IOReturn spaceRc = reservePushbufSpaceLocked(maxDwords, &startDword, &baseTotal, submit);
    if (spaceRc != kIOReturnSuccess) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return spaceRc;
    }

    uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
    uint32_t n = 0;

    const bool boundSubch = _needSubchBind;
    if (boundSubch && _accel->getGpuInfo().classes.clsCopy != 0) {
        pb[n++] = makeIncMethodHeader(kCopySubch, kHostMethodSetObject, 1);
        pb[n++] = _accel->getGpuInfo().classes.clsCopy;
    }

    for (uint32_t i = 0; i < barrierCount; ++i) {
        const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(semVa >> 32);
        pb[n++] = barrier->entries[i].value;
        pb[n++] = 0U;
        pb[n++] = kSemExecAcqCircGeq32;
    }

    uint64_t va = dstGpuVa;
    uint64_t rem = sizeBytes;

    if ((va & 3ULL) != 0 && rem > 0) {
        uint64_t head = 4ULL - (va & 3ULL);
        if (head > rem) {
            head = rem;
        }
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodRemapConstA, 3);
        pb[n++] = 0U;
        pb[n++] = 0U;
        pb[n++] = kRemapConstA1B;
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetOutUpper, 6);
        pb[n++] = static_cast<uint32_t>(va >> 32);
        pb[n++] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(head);
        pb[n++] = static_cast<uint32_t>(head);
        pb[n++] = static_cast<uint32_t>(head);
        pb[n++] = 1U;
        const uint32_t headXfer =
            (rem == head) ? (kLaunchDmaNonPipelined | kLaunchDmaFlushEnable) : kLaunchDmaPipelined;
        pb[n++] = makeImmdMethodHeader(kCopySubch,
                                       kCopyMethodLaunchDma,
                                       headXfer | kLaunchDmaSrcPitch | kLaunchDmaDstPitch | kLaunchDmaRemapEnable);
        va += head;
        rem -= head;
    }

    if (rem >= 4ULL) {
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodRemapConstA, 3);
        pb[n++] = 0U;
        pb[n++] = 0U;
        pb[n++] = kRemapConstA4B;
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodPitchIn, 2);
        pb[n++] = kMaxDim * 4U;
        pb[n++] = kMaxDim * 4U;

        while (rem >= 4ULL) {
            uint64_t w = 0;
            uint64_t h = 1;
            if (rem >= chunkCap) {
                w = kMaxDim;
                h = kMaxDim;
            } else if (rem >= static_cast<uint64_t>(kMaxDim) * 4ULL) {
                w = kMaxDim;
                h = rem / (static_cast<uint64_t>(kMaxDim) * 4ULL);
            } else {
                w = rem / 4ULL;
                h = 1;
            }
            const uint64_t bytes = w * h * 4ULL;
            const uint32_t chunkXfer =
                (rem == bytes) ? (kLaunchDmaNonPipelined | kLaunchDmaFlushEnable) : kLaunchDmaPipelined;
            pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetOutUpper, 2);
            pb[n++] = static_cast<uint32_t>(va >> 32);
            pb[n++] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
            pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodLineLengthIn, 2);
            pb[n++] = static_cast<uint32_t>(w);
            pb[n++] = static_cast<uint32_t>(h);
            pb[n++] = makeImmdMethodHeader(kCopySubch,
                                           kCopyMethodLaunchDma,
                                           chunkXfer |
                                               kLaunchDmaSrcPitch |
                                               kLaunchDmaDstPitch |
                                               kLaunchDmaRemapEnable |
                                               ((h > 1ULL) ? kLaunchDmaMultiLine : 0U));
            va += bytes;
            rem -= bytes;
        }
    }

    if (rem > 0) {
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodRemapConstA, 3);
        pb[n++] = 0U;
        pb[n++] = 0U;
        pb[n++] = kRemapConstA1B;
        pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetOutUpper, 6);
        pb[n++] = static_cast<uint32_t>(va >> 32);
        pb[n++] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(rem);
        pb[n++] = static_cast<uint32_t>(rem);
        pb[n++] = static_cast<uint32_t>(rem);
        pb[n++] = 1U;
        pb[n++] = makeImmdMethodHeader(kCopySubch,
                                       kCopyMethodLaunchDma,
                                       kLaunchDmaNonPipelined |
                                           kLaunchDmaFlushEnable |
                                           kLaunchDmaSrcPitch |
                                           kLaunchDmaDstPitch |
                                           kLaunchDmaRemapEnable);
    }

    bool trackOwnStamp = false;
    if (hasStamp) {
        const uint64_t semVa = resolveStampGpuVa(stamp->stampIndex);
        if (semVa != 0) {
            emitStamp(pb, n, _chanInfo.clsGpfifo, semVa, stamp->value, false);
            if (stamp->stampIndex == _stampIndex) {
                trackOwnStamp = true;
            }
        }
    }

    const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
    const IOReturn rc = appendGpfifoLocked(segGpuVa, n, true, submit);
    if (rc == kIOReturnSuccess) {
        _pbPutTotal = baseTotal + static_cast<uint64_t>(n);
        if (boundSubch) {
            __atomic_store_n(&_needSubchBind, false, __ATOMIC_RELEASE);
        }
        if (trackOwnStamp) {
            recordOwnStampFenceLocked(stamp->value);
        }
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }
    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

IOReturn NVChannel::emitPagingZeroRanges(uint64_t dstBaseVa,
                                         const NVPagingZeroRange *ranges,
                                         uint32_t rangeCount,
                                         const vendevtBarrierRec *barrier,
                                         const vendevtCommandRec *stamp) {
    if (_rmChannel == nullptr ||
        _accel == nullptr ||
        _submitLock == nullptr ||
        _ringLock == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr ||
        _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr ||
        _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }
    if (dstBaseVa == 0 || ranges == nullptr || rangeCount == 0) {
        return kIOReturnBadArgument;
    }

    static constexpr uint32_t kMaxDim = 1U << 15;
    const uint64_t rowBytes = static_cast<uint64_t>(kMaxDim) * 4ULL;
    const uint64_t chunkCap = rowBytes * static_cast<uint64_t>(kMaxDim);
    uint64_t totalFills = 0;
    for (uint32_t i = 0; i < rangeCount; ++i) {
        if (ranges[i].length == 0) {
            continue;
        }
        if (((dstBaseVa + ranges[i].offset) & 3ULL) != 0 || (ranges[i].length & 3ULL) != 0) {
            return kIOReturnBadArgument;
        }
        totalFills += ((ranges[i].length + chunkCap - 1ULL) / chunkCap) + 2ULL;
    }
    if (totalFills == 0 || totalFills > 1024ULL) {
        return kIOReturnBadArgument;
    }

    if (!validBarrier(barrier)) {
        return kIOReturnBadArgument;
    }
    const uint32_t barrierCount = barrier ? barrier->count : 0U;
    if (stamp && (stamp->stampIndex < 0 || !resolveStampGpuVa(stamp->stampIndex))) {
        return kIOReturnBadArgument;
    }
    const bool hasStamp = stamp != nullptr;
    const uint32_t maxDwords =
        4U + (barrierCount * 6U) + 8U + static_cast<uint32_t>(totalFills) * 8U + (hasStamp ? 18U : 0U);
    if (maxDwords > _usablePushbufDwords) {
        return kIOReturnBadArgument;
    }

    IOLockLock(_submitLock);
    IOLockLock(_ringLock);
    const SubmitContext submit {nullptr, stamp};
    if (!canSubmitLocked(submit)) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }

    uint32_t startDword = 0;
    uint64_t baseTotal = 0;
    const IOReturn spaceRc = reservePushbufSpaceLocked(maxDwords, &startDword, &baseTotal, submit);
    if (spaceRc != kIOReturnSuccess) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return spaceRc;
    }

    uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
    uint32_t n = 0;

    const bool boundSubch = _needSubchBind;
    if (boundSubch && _accel->getGpuInfo().classes.clsCopy != 0) {
        pb[n++] = makeIncMethodHeader(kCopySubch, kHostMethodSetObject, 1);
        pb[n++] = _accel->getGpuInfo().classes.clsCopy;
    }

    for (uint32_t i = 0; i < barrierCount; ++i) {
        const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(semVa >> 32);
        pb[n++] = barrier->entries[i].value;
        pb[n++] = 0U;
        pb[n++] = kSemExecAcqCircGeq32;
    }

    pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodRemapConstA, 3);
    pb[n++] = 0U;
    pb[n++] = 0U;
    pb[n++] = kRemapConstA4B;
    pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodPitchIn, 2);
    pb[n++] = kMaxDim * 4U;
    pb[n++] = kMaxDim * 4U;

    uint32_t lastValidZeroRange = rangeCount;
    for (uint32_t r = rangeCount; r > 0; --r) {
        if (ranges[r - 1].length >= 4ULL) {
            lastValidZeroRange = r - 1;
            break;
        }
    }
    for (uint32_t r = 0; r < rangeCount; ++r) {
        uint64_t va = dstBaseVa + ranges[r].offset;
        uint64_t rem = ranges[r].length;
        while (rem >= 4ULL) {
            uint64_t w = 0;
            uint64_t h = 1;
            if (rem >= chunkCap) {
                w = kMaxDim;
                h = kMaxDim;
            } else if (rem >= rowBytes) {
                w = kMaxDim;
                h = rem / rowBytes;
            } else {
                w = rem / 4ULL;
                h = 1;
            }
            const uint64_t bytes = w * h * 4ULL;
            const bool isFinal = (r == lastValidZeroRange && (rem - bytes) < 4ULL);
            const uint32_t xferFlags = isFinal ? (kLaunchDmaNonPipelined | kLaunchDmaFlushEnable) : kLaunchDmaPipelined;
            pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetOutUpper, 2);
            pb[n++] = static_cast<uint32_t>(va >> 32);
            pb[n++] = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
            pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodLineLengthIn, 2);
            pb[n++] = static_cast<uint32_t>(w);
            pb[n++] = static_cast<uint32_t>(h);
            pb[n++] = makeImmdMethodHeader(kCopySubch,
                                           kCopyMethodLaunchDma,
                                           xferFlags |
                                               kLaunchDmaSrcPitch |
                                               kLaunchDmaDstPitch |
                                               kLaunchDmaRemapEnable |
                                               ((h > 1ULL) ? kLaunchDmaMultiLine : 0U));
            va += bytes;
            rem -= bytes;
        }
    }

    bool trackOwnStamp = false;
    if (hasStamp) {
        const uint64_t semVa = resolveStampGpuVa(stamp->stampIndex);
        if (semVa != 0) {
            emitStamp(pb, n, _chanInfo.clsGpfifo, semVa, stamp->value, false);
            if (stamp->stampIndex == _stampIndex) {
                trackOwnStamp = true;
            }
        }
    }

    const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
    const IOReturn rc = appendGpfifoLocked(segGpuVa, n, true, submit);
    if (rc == kIOReturnSuccess) {
        _pbPutTotal = baseTotal + static_cast<uint64_t>(n);
        if (boundSubch) {
            __atomic_store_n(&_needSubchBind, false, __ATOMIC_RELEASE);
        }
        if (trackOwnStamp) {
            recordOwnStampFenceLocked(stamp->value);
        }
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }
    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

IOReturn NVChannel::emitPagingCopyLinear(uint64_t srcGpuVa,
                                         uint64_t dstGpuVa,
                                         uint64_t sizeBytes,
                                         bool srcIsSysmem,
                                         bool dstIsSysmem,
                                         const vendevtBarrierRec *barrier,
                                         const vendevtCommandRec *stamp) {
    NVPagingLinearCopyRange range {0ULL, 0ULL, sizeBytes};
    return emitPagingCopyLinearMulti(srcGpuVa, dstGpuVa, &range, 1U, srcIsSysmem, dstIsSysmem, barrier, stamp);
}

IOReturn NVChannel::emitPagingCopyLinearMulti(uint64_t srcBaseVa,
                                              uint64_t dstBaseVa,
                                              const NVPagingLinearCopyRange *ranges,
                                              uint32_t rangeCount,
                                              bool srcIsSysmem,
                                              bool dstIsSysmem,
                                              const vendevtBarrierRec *barrier,
                                              const vendevtCommandRec *stamp,
                                              NVBlockFence *fence) {
    if (_rmChannel == nullptr ||
        _accel == nullptr ||
        _submitLock == nullptr ||
        _ringLock == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr ||
        _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr ||
        _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }
    if (srcBaseVa == 0 || dstBaseVa == 0 || ranges == nullptr || rangeCount == 0) {
        return kIOReturnBadArgument;
    }

    if (!validBarrier(barrier)) {
        return kIOReturnBadArgument;
    }
    const uint32_t barrierCount = barrier ? barrier->count : 0U;
    if (stamp && (stamp->stampIndex < 0 || !resolveStampGpuVa(stamp->stampIndex))) {
        return kIOReturnBadArgument;
    }
    const bool hasStamp = stamp != nullptr;

    static constexpr uint32_t kLineBytes = 1U << 17; // 128 KiB
    static constexpr uint32_t kMaxLines = 1U << 15;  // 32768 lines -> 4 GiB per LAUNCH_DMA
    const uint64_t maxChunk = static_cast<uint64_t>(kLineBytes) * static_cast<uint64_t>(kMaxLines);
    uint64_t totalChunks = 0;
    for (uint32_t i = 0; i < rangeCount; ++i) {
        if (ranges[i].length == 0) {
            continue;
        }
        totalChunks += ((ranges[i].length + maxChunk - 1ULL) / maxChunk) + 1ULL;
    }
    if (totalChunks == 0 || totalChunks > 4096ULL) {
        return kIOReturnBadArgument;
    }
    const uint32_t maxDwords = 2U +
                               (barrierCount * 6U) +
                               (srcIsSysmem ? sysmemInvalidateDwords(_chanInfo.clsGpfifo) : 0U) +
                               static_cast<uint32_t>(totalChunks) * 10U +
                               (hasStamp ? stampDwords(dstIsSysmem) : 0U);
    if (maxDwords > _usablePushbufDwords) {
        return kIOReturnBadArgument;
    }

    IOLockLock(_submitLock);
    IOLockLock(_ringLock);
    const SubmitContext submit {fence, stamp};
    if (!canSubmitLocked(submit)) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }

    uint32_t startDword = 0;
    uint64_t baseTotal = 0;
    const IOReturn spaceRc = reservePushbufSpaceLocked(maxDwords, &startDword, &baseTotal, submit);
    if (spaceRc != kIOReturnSuccess) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return spaceRc;
    }

    uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
    uint32_t n = 0;

    const bool boundSubch = _needSubchBind;
    if (boundSubch && _accel->getGpuInfo().classes.clsCopy != 0) {
        pb[n++] = makeIncMethodHeader(kCopySubch, kHostMethodSetObject, 1);
        pb[n++] = _accel->getGpuInfo().classes.clsCopy;
    }

    for (uint32_t i = 0; i < barrierCount; ++i) {
        const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(semVa >> 32);
        pb[n++] = barrier->entries[i].value;
        pb[n++] = 0U;
        pb[n++] = kSemExecAcqCircGeq32;
    }

    if (srcIsSysmem) {
        emitSysmemInvalidate(pb, n, _chanInfo.clsGpfifo);
    }

    uint32_t lastNonEmptyRange = rangeCount;
    for (uint32_t r = rangeCount; r > 0; --r) {
        if (ranges[r - 1].length > 0) {
            lastNonEmptyRange = r - 1;
            break;
        }
    }
    for (uint32_t r = 0; r < rangeCount; ++r) {
        uint64_t rem = ranges[r].length;
        if (rem == 0) {
            continue;
        }
        uint64_t src = srcBaseVa + ranges[r].srcOff;
        uint64_t dst = dstBaseVa + ranges[r].dstOff;
        while (rem > 0) {
            const uint32_t lineLen = (rem >= kLineBytes) ? kLineBytes : static_cast<uint32_t>(rem);
            const uint32_t lineCnt =
                (rem >= kLineBytes)
                    ? static_cast<uint32_t>((rem / kLineBytes > kMaxLines) ? kMaxLines : (rem / kLineBytes))
                    : 1U;
            const uint64_t chunk = static_cast<uint64_t>(lineLen) * static_cast<uint64_t>(lineCnt);
            const bool isFinalLaunch = (r == lastNonEmptyRange && rem == chunk);
            const uint32_t xferFlags =
                isFinalLaunch ? (kLaunchDmaNonPipelined | kLaunchDmaFlushEnable) : kLaunchDmaPipelined;

            pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetInUpper, 8);
            pb[n++] = static_cast<uint32_t>(src >> 32);
            pb[n++] = static_cast<uint32_t>(src & 0xFFFFFFFFULL);
            pb[n++] = static_cast<uint32_t>(dst >> 32);
            pb[n++] = static_cast<uint32_t>(dst & 0xFFFFFFFFULL);
            pb[n++] = lineLen;
            pb[n++] = lineLen;
            pb[n++] = lineLen;
            pb[n++] = lineCnt;
            pb[n++] = makeImmdMethodHeader(
                kCopySubch,
                kCopyMethodLaunchDma,
                xferFlags | kLaunchDmaSrcPitch | kLaunchDmaDstPitch | ((lineCnt > 1U) ? kLaunchDmaMultiLine : 0U));

            src += chunk;
            dst += chunk;
            rem -= chunk;
        }
    }

    bool trackOwnStamp = false;
    if (hasStamp) {
        const uint64_t semVa = resolveStampGpuVa(stamp->stampIndex);
        if (semVa != 0) {
            emitStamp(pb, n, _chanInfo.clsGpfifo, semVa, stamp->value, dstIsSysmem);
            if (stamp->stampIndex == _stampIndex) {
                trackOwnStamp = true;
            }
        }
    }

    const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
    const IOReturn rc = appendGpfifoLocked(segGpuVa, n, true, submit);
    if (rc == kIOReturnSuccess) {
        _pbPutTotal = baseTotal + static_cast<uint64_t>(n);
        if (boundSubch) {
            __atomic_store_n(&_needSubchBind, false, __ATOMIC_RELEASE);
        }
        if (trackOwnStamp) {
            recordOwnStampFenceLocked(stamp->value);
        }
        if (fence) {
            trackSubmissionLocked(fence, stamp);
        }
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }
    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

IOReturn NVChannel::emitPagingCopyTexture(uint64_t linearBaseVa,
                                          uint64_t tiledBaseVa,
                                          const NVPagingTexBlitDesc *blits,
                                          uint32_t blitCount,
                                          bool srcIsSysmem,
                                          bool dstIsSysmem,
                                          const vendevtBarrierRec *barrier,
                                          const vendevtCommandRec *stamp,
                                          NVBlockFence *fence) {
    if (_rmChannel == nullptr ||
        _accel == nullptr ||
        _submitLock == nullptr ||
        _ringLock == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr ||
        _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr ||
        _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }
    if (linearBaseVa == 0 || tiledBaseVa == 0 || blits == nullptr || blitCount == 0) {
        return kIOReturnBadArgument;
    }

    if (!validBarrier(barrier)) {
        return kIOReturnBadArgument;
    }
    const uint32_t barrierCount = barrier ? barrier->count : 0U;
    const uint64_t stampVa = stamp && stamp->stampIndex >= 0 ? resolveStampGpuVa(stamp->stampIndex) : 0;
    // The mapping lifetime is covered by one terminal stamp. Reserve the entire transfer before publishing any work.
    const uint32_t overhead = 2U +
                              barrierCount * 6U +
                              (srcIsSysmem ? sysmemInvalidateDwords(_chanInfo.clsGpfifo) : 0U) +
                              stampDwords(dstIsSysmem);
    static constexpr uint32_t kDwordsPerBlit = 20U;
    if (!stampVa || _usablePushbufDwords < overhead || blitCount > (_usablePushbufDwords - overhead) / kDwordsPerBlit) {
        return kIOReturnBadArgument;
    }
    const uint32_t maxDwords = overhead + blitCount * kDwordsPerBlit;
    // Blackwell 8/16-bpp GOB kind bits in SET_DST/SRC_BLOCK_SIZE apply to BLACKWELL_DMA_COPY_B (GB20x, 0xCAB5+).
    const bool isBlackwellB = (_accel->getGpuInfo().classes.clsCopy >= kClsCopyBlackwellB);

    IOLockLock(_submitLock);
    IOLockLock(_ringLock);
    const SubmitContext submit {fence, stamp};
    if (!canSubmitLocked(submit)) {
        IOLockUnlock(_ringLock);
        IOLockUnlock(_submitLock);
        return kIOReturnNotReady;
    }
    uint32_t startDword = 0;
    uint64_t baseTotal = 0;
    IOReturn rc = reservePushbufSpaceLocked(maxDwords, &startDword, &baseTotal, submit);
    if (rc == kIOReturnSuccess) {
        uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
        uint32_t n = 0;

        const bool boundSubch = _needSubchBind;
        if (boundSubch && _accel->getGpuInfo().classes.clsCopy != 0) {
            pb[n++] = makeIncMethodHeader(kCopySubch, kHostMethodSetObject, 1);
            pb[n++] = _accel->getGpuInfo().classes.clsCopy;
        }

        for (uint32_t i = 0; i < barrierCount; ++i) {
            const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
            pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
            pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
            pb[n++] = static_cast<uint32_t>(semVa >> 32);
            pb[n++] = barrier->entries[i].value;
            pb[n++] = 0U;
            pb[n++] = kSemExecAcqCircGeq32;
        }
        if (srcIsSysmem) {
            emitSysmemInvalidate(pb, n, _chanInfo.clsGpfifo);
        }

        uint32_t lastValidBlit = blitCount;
        for (uint32_t b = blitCount; b > 0; --b) {
            const NVPagingTexBlitDesc &d = blits[b - 1];
            if (d.lineBytes > 0 && d.heightEl > 0) {
                lastValidBlit = b - 1;
                break;
            }
        }
        for (uint32_t b = 0; b < blitCount; ++b) {
            const NVPagingTexBlitDesc &d = blits[b];
            if (d.lineBytes == 0 || d.heightEl == 0) {
                continue;
            }
            const bool toTiled = (d.linearToTiled != 0);
            uint64_t cacheVa = tiledBaseVa + d.tiledOffsetBytes;
            if (d.pitchLinear)
                cacheVa += static_cast<uint64_t>(d.tiledOriginYEl) * d.tiledRowPitch + d.tiledOriginXBytes;
            const uint64_t srcVa = toTiled ? linearBaseVa + d.linearOffsetBytes : cacheVa;
            const uint64_t dstVa = toTiled ? cacheVa : linearBaseVa + d.linearOffsetBytes;
            const uint32_t srcPitch = toTiled ? d.linearRowPitch : d.tiledRowPitch;
            const uint32_t dstPitch = toTiled ? d.tiledRowPitch : d.linearRowPitch;

            pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodOffsetInUpper, 8);
            pb[n++] = static_cast<uint32_t>(srcVa >> 32);
            pb[n++] = static_cast<uint32_t>(srcVa & 0xFFFFFFFFULL);
            pb[n++] = static_cast<uint32_t>(dstVa >> 32);
            pb[n++] = static_cast<uint32_t>(dstVa & 0xFFFFFFFFULL);
            pb[n++] = srcPitch;
            pb[n++] = dstPitch;
            pb[n++] = d.lineBytes;
            pb[n++] = d.heightEl;

            const uint32_t blkWord = encodeBlockSizeWord(d.yLog2, d.zLog2, d.blackwellGobKind, isBlackwellB);
            uint32_t layoutBits = kLaunchDmaSrcPitch | kLaunchDmaDstPitch;
            if (!d.pitchLinear && toTiled) {
                layoutBits = kLaunchDmaSrcPitch;
                pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodSetDstBlockSize, 5);
                pb[n++] = blkWord;
                pb[n++] = d.tiledFullWidthBytes;
                pb[n++] = d.tiledFullHeightEl;
                pb[n++] = d.tiledDepthEl;
                pb[n++] = d.tiledLayer;
                pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodDstOriginX, 2);
                pb[n++] = d.tiledOriginXBytes;
                pb[n++] = d.tiledOriginYEl;
            } else if (!d.pitchLinear) {
                layoutBits = kLaunchDmaDstPitch;
                pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodSetSrcBlockSize, 5);
                pb[n++] = blkWord;
                pb[n++] = d.tiledFullWidthBytes;
                pb[n++] = d.tiledFullHeightEl;
                pb[n++] = d.tiledDepthEl;
                pb[n++] = d.tiledLayer;
                pb[n++] = makeIncMethodHeader(kCopySubch, kCopyMethodSrcOriginX, 2);
                pb[n++] = d.tiledOriginXBytes;
                pb[n++] = d.tiledOriginYEl;
            }

            const bool isFinalBlit = (b == lastValidBlit);
            const uint32_t xferFlags =
                isFinalBlit ? (kLaunchDmaNonPipelined | kLaunchDmaFlushEnable) : kLaunchDmaPipelined;
            pb[n++] =
                makeImmdMethodHeader(kCopySubch, kCopyMethodLaunchDma, xferFlags | kLaunchDmaMultiLine | layoutBits);
        }

        emitStamp(pb, n, _chanInfo.clsGpfifo, stampVa, stamp->value, dstIsSysmem);

        const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
        rc = appendGpfifoLocked(segGpuVa, n, true, submit);
        if (rc == kIOReturnSuccess) {
            _pbPutTotal = baseTotal + n;
            if (boundSubch) {
                __atomic_store_n(&_needSubchBind, false, __ATOMIC_RELEASE);
            }
            if (stamp->stampIndex == _stampIndex) {
                recordOwnStampFenceLocked(stamp->value);
            }
            if (fence) {
                trackSubmissionLocked(fence, stamp);
            }
            nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
        }
    }
    IOLockUnlock(_ringLock);
    IOLockUnlock(_submitLock);
    return rc;
}

bool NVChannel::hasPendingStamp() const {
    if (_accel == nullptr || _stampIndex < 0 || !_hasSubmittedStamp) {
        return false;
    }
    const uint32_t off = _accel->getStampOffset(_stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return false;
    }
    const uint32_t cur = *reinterpret_cast<volatile uint32_t *>(base + off);
    return static_cast<int32_t>(_lastSubmittedStamp - cur) > 0;
}

IOAccelEvent *NVChannel::getFirstPendingEvent() {
    if (_accel == nullptr || _stampIndex < 0 || !_hasSubmittedStamp) {
        return nullptr;
    }
    const uint32_t off = _accel->getStampOffset(_stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return nullptr;
    }
    const uint32_t cur = *reinterpret_cast<volatile uint32_t *>(base + off);
    if (static_cast<int32_t>(_lastSubmittedStamp - cur) <= 0) {
        return nullptr;
    }
    _pendingEvent.entries[0].stampIndex = _stampIndex;
    _pendingEvent.entries[0].targetStamp = _lastSubmittedStamp;
    for (uint32_t i = 1; i < kIOAccelEventMaxEntries; ++i) {
        _pendingEvent.entries[i].stampIndex = -1;
        _pendingEvent.entries[i].targetStamp = 0;
    }
    return &_pendingEvent;
}

IOReturn NVChannel::submitCommands(IOAccelCommandDescriptor *desc) {
    (void)desc;
    vendevtCommandRec stampRec {};
    stampRec.stampIndex = -1;
    writeStampCommand(nullptr, &stampRec);
    if (stampRec.stampIndex >= 0) {
        return emitBarrierAndStamp(nullptr, &stampRec);
    }
    return kIOReturnSuccess;
}

bool NVChannel::canSubmitLocked(const SubmitContext &submit, bool allowWhileSleeping) const {
    if (_recovering || (_sleeping && !allowWhileSleeping) || (submit.fence && submit.fence->resetError())) {
        return false;
    }
    // Recovery can retire an allocated stamp before the corresponding packet reaches the ring.
    return !submit.stamp ||
           submit.stamp->stampIndex != _stampIndex ||
           static_cast<int32_t>(submit.stamp->value - getCompletedStamp()) > 0;
}

void NVChannel::trackSubmissionLocked(NVBlockFence *fence, const vendevtCommandRec *stamp) {
    using Slot = NVBlockFence::Submission::Slot;
    const auto slot = this == _accel->getPagingChannel()         ? Slot::Paging
                      : _engineType == NVRM_ENGINE_GR            ? Slot::Graphics
                      : _engineType == NVRM_ENGINE_ASYNC_COMPUTE ? Slot::Compute
                                                                 : Slot::Copy;
    auto &entry = fence->_submissions[slot];
    entry.stamped = stamp && stamp->stampIndex == _stampIndex;
    if (entry.stamped) {
        entry.stamp = stamp->value;
    }
    if (_submissions == &entry) {
        return;
    }
    entry.unlink();
    if (!entry.channel) {
        retain();
        entry.channel = this;
        entry.fence = fence;
    }
    entry.previous = &_submissions;
    entry.next = _submissions;
    if (_submissions) {
        _submissions->previous = &entry.next;
    }
    _submissions = &entry;
}

void NVChannel::failSubmissionsLocked(uint32_t error) {
    const uint32_t completed = getCompletedStamp();
    auto *fm = _accel->getFenceMachine();
    _recovering = true;
    if (!_submissions && _ownerQueue && hasPendingStamp()) {
        auto *owner = _ownerQueue;
        owner->retain();
        IOLockUnlock(_ringLock);
        owner->affectedByHardwareReset(true, error);
        owner->release();
        IOLockLock(_ringLock);
    }
    // The list is newest first. Only a dedicated queue has a single submission order.
    NVBlockFence::Submission *oldest = nullptr;
    for (auto *entry = _submissions; entry;) {
        auto *next = entry->next;
        if (entry->stamped && static_cast<int32_t>(entry->stamp - completed) <= 0)
            entry->unlink();
        else
            oldest = entry;
        entry = next;
    }

    // Latch every loss before dropping the ring lock. Notification can retire another fence in the meantime.
    const bool queueFault = _ownerQueue && (error == kIOAccelCallbackPageFault || error == kIOAccelCallbackTimeout);
    for (auto *entry = _submissions; entry;) {
        auto *next = entry->next;
        const uint32_t status = queueFault && entry != oldest ? kIOAccelCallbackInnocentVictim : error;
        uint32_t expected = 0;
        if (!__atomic_compare_exchange_n(
                &entry->fence->_resetError, &expected, status, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED) ||
            !fm) {
            entry->unlink();
        }
        entry = next;
    }
    while (_submissions) {
        auto *fence = _submissions->fence;
        _submissions->unlink();
        const auto id = reinterpret_cast<uintptr_t>(fence);
        const uint32_t status = fence->resetError();
        auto *submitter = fence->_submitter;
        submitter->retain();
        IOLockUnlock(_ringLock);
        fm->setErrorOnEventFenceWithID(submitter, id, status);
        submitter->release();
        IOLockLock(_ringLock);
    }
    _recovering = false;
}

static uint32_t mapRcErrorToCallbackError(uint32_t rcErrorCode, bool timedOut) {
    switch (rcErrorCode) {
    case 31U:
        return kIOAccelCallbackPageFault;
    case 8U:
        return kIOAccelCallbackTimeout;
    case 0U:
    case 43U: // Reset verification alone does not establish a timeout.
        return timedOut ? kIOAccelCallbackTimeout : kIOAccelCallbackInternal;
    default:
        return kIOAccelCallbackInternal;
    }
}

void NVChannel::recoverIfFaulted(bool timedOut) {
    NVScopedLock guard(_ringLock);
    if (_recovering ||
        (timedOut && (_sleeping || (!hasPendingStamp() && !_unfenced))) ||
        !_accel ||
        !_rmChannel ||
        __atomic_load_n(&_shutdownState, __ATOMIC_ACQUIRE) != Shutdown::Active) {
        return;
    }
    uint32_t errCode = 0;
    if (!nvrm_kpi_channel_get_error(_accel->getRmAdapter(), _rmChannel, &errCode) && !timedOut) {
        return;
    }
    if (errCode) {
        NVGFX_LOG("NVChannel: RC fault %u on stamp %d", errCode, _stampIndex);
    }
    restartLocked(guard, mapRcErrorToCallbackError(errCode, timedOut));
}

bool NVChannel::bindNvkTask(NVTask *task) {
    if (!task)
        return false;
    if (!_nvkTask) {
        task->retain();
        _nvkTask = task;
    }
    return _nvkTask == task;
}

void NVChannel::quiesceForSleep() {
    NVScopedLock submit(_submitLock);
    NVScopedLock ring(_ringLock);
    if (_sleeping || __atomic_load_n(&_shutdownState, __ATOMIC_ACQUIRE) != Shutdown::Active)
        return;
    _sleeping = true;
    _accel->wakeAllChannels();
    const uint32_t generation = _resetGeneration;
    const auto rc = waitForLastStampLocked(true);
    if (_resetGeneration == generation && (rc != kIOReturnSuccess || _unfenced || _stopUnconfirmed)) {
        submit.unlock();
        restartLocked(ring, rc == kIOReturnTimeout ? kIOAccelCallbackTimeout : kIOAccelCallbackInternal);
    }
}

void NVChannel::resumeFromSleep() {
    if (_ringLock == nullptr) {
        return;
    }
    IOLockLock(_ringLock);
    _extBaseValid = false;
    // Sleep restores the existing GR context and its ticket counters.
    _interlockBound = false;
    for (auto &ready : _metalReady)
        __atomic_store_n(&ready, false, __ATOMIC_RELEASE);
    __atomic_store_n(&_computeCachesStale, false, __ATOMIC_RELEASE);
    resetForeignInvalidationsLocked();
    __atomic_store_n(&_needSubchBind, true, __ATOMIC_RELEASE);
    _sleeping = _offline || _stopUnconfirmed;
    IOLockUnlock(_ringLock);
}

void NVChannel::setPriority(uint32_t priorityLevel) {
    if (_accel != nullptr && _rmChannel != nullptr && _accel->getRmAdapter() != nullptr) {
        (void)nvrm_kpi_channel_set_priority(_accel->getRmAdapter(), _rmChannel, priorityLevel);
    }
}

void NVChannel::abortUnsentStamp(uint32_t stampValue) {
    if (_accel == nullptr || _stampIndex < 0 || _ringLock == nullptr) {
        return;
    }
    IOLockLock(_ringLock);
    bool needRestart = _unfenced || _stopUnconfirmed;
    if (_recovering || (!needRestart && static_cast<int32_t>(stampValue - getCompletedStamp()) <= 0)) {
        IOLockUnlock(_ringLock);
        return;
    }
    const uint32_t startGen = _resetGeneration;
    if (_hasSubmittedStamp && hasPendingStamp()) {
        const IOReturn drainRc = waitForLastStampLocked(true);
        if (_resetGeneration != startGen) {
            IOLockUnlock(_ringLock);
            return;
        }
        needRestart |= drainRc != kIOReturnSuccess;
    }
    if (!_hasSubmittedStamp || static_cast<int32_t>(stampValue - _lastSubmittedStamp) > 0) {
        _lastSubmittedStamp = stampValue;
        _hasSubmittedStamp = true;
    }
    if (needRestart) {
        // Include the aborted stamp in the restart's single reset and notification.
        IOLockUnlock(_ringLock);
        restart();
        return;
    }
    NVEventMachine *em = _accel->getEventMachine();
    const bool notify = em && em->advanceStampSlotToAtLeast(_stampIndex, stampValue);
    IOLockUnlock(_ringLock);
    if (notify) {
        _accel->notifyChannelReset();
    }
    _accel->signalStampsUpdated();
    _accel->wakeAllChannels();
}

void NVChannel::restart() {
    if (_ringLock == nullptr) {
        return;
    }
    NVScopedLock guard(_ringLock);
    if (!_recovering && __atomic_load_n(&_shutdownState, __ATOMIC_ACQUIRE) == Shutdown::Active) {
        restartLocked(guard, kIOAccelCallbackInternal);
    }
}

void NVChannel::restartLocked(NVScopedLock &guard, uint32_t error) {
#ifdef DEBUG
    int debug = 0;
    if (PE_parse_boot_argn("-nvrmdbg", &debug, sizeof(debug))) {
        const uint32_t preHwGet = (_chanInfo.userdCpuAddr != nullptr) ? _chanInfo.userdCpuAddr[0x22] : 0xDEADU;
        const uint32_t preHwPut = (_chanInfo.userdCpuAddr != nullptr) ? _chanInfo.userdCpuAddr[0x23] : 0xDEADU;
        uint32_t errCode = 0;
        const bool hasErr = (_accel != nullptr && _rmChannel != nullptr && _accel->getRmAdapter() != nullptr)
                                ? nvrm_kpi_channel_get_error(_accel->getRmAdapter(), _rmChannel, &errCode)
                                : false;
        uint64_t gpuTs = 0;
        if (_accel != nullptr && _accel->getRmAdapter() != nullptr) {
            (void)nvrm_kpi_read_ptimer(_accel->getRmAdapter(), &gpuTs);
        }
        NVGFX_LOG("NVChannel::restart pre-reset: stamp=%d eng=%u swPut=%u hwGet=%u hwPut=%u tok=0x%x "
                  "db=%u stampVal=%u lastStamp=%u err=%u:0x%x ptimer=%llu",
                  _stampIndex,
                  _engineType,
                  _gpPut,
                  preHwGet,
                  preHwPut,
                  _chanInfo.doorbellToken,
                  (_chanInfo.doorbellCpuAddr != nullptr) ? 1U : 0U,
                  getCompletedStamp(),
                  _lastSubmittedStamp,
                  hasErr ? 1U : 0U,
                  errCode,
                  gpuTs);
    }
#endif
    if (!resetLocked(error)) {
        guard.unlock();
        if (_accel) {
            _accel->notifyChannelReset();
            _accel->wakeAllChannels();
        }
        return;
    }
    // Advance the channel's stamp slot to cover all submitted and written stamps so waiters unwind cleanly.
    if (_accel != nullptr && _stampIndex >= 0) {
        uint32_t targetStamp = _lastSubmittedStamp;
        bool hasTarget = _hasSubmittedStamp;
        NVEventMachine *em = _accel->getEventMachine();
        if (em != nullptr) {
            uint32_t lastWritten = 0;
            if (em->getLastWrittenStamp(_stampIndex, &lastWritten)) {
                if (!hasTarget || static_cast<int32_t>(lastWritten - targetStamp) > 0) {
                    targetStamp = lastWritten;
                    hasTarget = true;
                }
            }
            if (hasTarget) {
                _lastSubmittedStamp = targetStamp;
                _hasSubmittedStamp = true;
                em->advanceStampSlotToAtLeast(_stampIndex, targetStamp, true);
            }
        }
    }
    const bool deferred = __atomic_load_n(&_shutdownState, __ATOMIC_ACQUIRE) == Shutdown::Deferred;
    guard.unlock();

    if (_accel != nullptr) {
        _accel->notifyChannelReset();
        _accel->signalStampsUpdated();
        if (deferred) {
            finishShutdown();
        } else {
            _accel->wakeAllChannels();
        }
    }
}

bool NVChannel::resetLocked(uint32_t error) {
    uint32_t hwGpGet = 0;
    const auto rc = _offline ? kIOReturnOffline
                             : (_accel && _rmChannel && _accel->getRmAdapter()
                                    ? nvrm_kpi_channel_reset(_accel->getRmAdapter(), _rmChannel, 0U, &hwGpGet)
                                    : kIOReturnNotReady);
    ++_resetGeneration;
    if (_accel) {
        _accel->recordChannelReset(_stampIndex);
    }
    _offline = rc == kIOReturnOffline;
    _stopUnconfirmed = rc != kIOReturnSuccess && !_offline;
    if (rc != kIOReturnSuccess) {
        _sleeping = true;
        NVGFX_LOG("NVChannel: recovery status 0x%x on stamp %d", rc, _stampIndex);
    }
    if (_stopUnconfirmed) {
        return false;
    }
    failSubmissionsLocked(error);
    _unfenced = false;
    _progressTarget = 0;
    const uint32_t mask = (_chanInfo.gpfifoEntries > 0) ? (_chanInfo.gpfifoEntries - 1U) : 0U;
    _gpPut = hwGpGet & mask;
    _retiredGpGet = _gpPut;
    _lastStampGpPut = _gpPut;
    _pbPutTotal = 0;
    _pbRetiredTotal = 0;
    _pbFenceHead = 0;
    _pbFenceTail = 0;
    _extBaseValid = false;
    _interlockInitialized = false;
    _interlockBound = false;
    for (auto &ready : _metalReady)
        __atomic_store_n(&ready, false, __ATOMIC_RELEASE);
    __atomic_store_n(&_computeCachesStale, false, __ATOMIC_RELEASE);
    resetForeignInvalidationsLocked();
    __atomic_store_n(&_needSubchBind, true, __ATOMIC_RELEASE);
    return true;
}

OSDefineMetaClassAndStructors(NVCommandQueue, super);

NVCommandQueue *NVCommandQueue::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on the object returned by newCommandQueue().
    auto *q = OSTypeAlloc(NVCommandQueue);
    if (q == nullptr) {
        return nullptr;
    }
    q->_accel = accel;
    return q;
}

void NVCommandQueue::teardownChannel(NVChannel *&ch, bool isShared) {
    if (!ch) {
        return;
    }
    if (!isShared) {
        ch->detachOwnerQueue(this);
        ch->shutdown();
    }
    OSSafeReleaseNULL(ch);
}

void NVCommandQueue::free() {
    flushCoalescedBatch();
    _activeChannel = nullptr;
    _currentCbFence = nullptr;
    _cbTsChannel = nullptr;
    _cbTsSlot = -1;
    _cbTsTag = 0;
    _needPostWaitCacheInval = false;
    _lastQueueStampIdx = -1;
    _lastQueueStampVal = 0;
    teardownChannel(_copyChannel, false);
    teardownChannel(_computeChannel, false);
    teardownChannel(_channel, _channelIsShared);
    _channelIsShared = false;
    _accel = nullptr;
    super::free();
}

void NVCommandQueue::affectedByHardwareReset(bool causedReset, unsigned int reason) {
    if (!causedReset) {
        return;
    }
    const uint32_t errCode = reason ? reason : kIOAccelCallbackInternal;
    if (_accel != nullptr) {
        if (IOAccelFenceMachine *fm = _accel->getFenceMachine()) {
            fm->guiltyForHardwareReset(this, errCode);
        }
    }
}

NVChannel *NVCommandQueue::ensureGrChannel(bool isNvk) {
    if (_channel != nullptr) {
        return _channel;
    }
    if (_accel == nullptr) {
        return nullptr;
    }
    auto *nvTask = OSDynamicCast(NVTask, getGPUTask());
    NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;
    const uint64_t stampBaseVa = (nvTask != nullptr) ? nvTask->getStampBaseGpuVa() : 0;
    const uint64_t tsPoolBaseVa = (nvTask != nullptr) ? nvTask->getTsPoolBaseGpuVa() : 0;
    _channel = NVChannel::withAccelerator(_accel, NVRM_ENGINE_GR, 1024, vas, stampBaseVa, false, tsPoolBaseVa);
    if (_channel != nullptr) {
        _channelIsShared = false;
        _channel->attachOwnerQueue(this);
        if (_priorityLevel != NVRM_CHANNEL_PRIORITY_MEDIUM) {
            _channel->setPriority(_priorityLevel);
        }
        return _channel;
    }
    // NVK keeps queue-local hardware state across submissions.
    if (!isNvk && nvTask != nullptr) {
        _channel = nvTask->acquireFallbackChannel();
        if (_channel != nullptr) {
            _channelIsShared = true;
            return _channel;
        }
    }
    return nullptr;
}

NVChannel *NVCommandQueue::ensureComputeChannel(bool isNvk) {
    if (_computeChannel != nullptr) {
        return _computeChannel;
    }
    if (_channel != nullptr || _accel == nullptr || _accel->getGpuInfo().asyncComputeSupported == 0) {
        return ensureGrChannel(isNvk);
    }
    if (_computeChannelTried) {
        return ensureGrChannel(isNvk);
    }
    _computeChannelTried = true;
    auto *nvTask = OSDynamicCast(NVTask, getGPUTask());
    NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;
    const uint64_t stampBaseVa = (nvTask != nullptr) ? nvTask->getStampBaseGpuVa() : 0;
    const uint64_t tsPoolBaseVa = (nvTask != nullptr) ? nvTask->getTsPoolBaseGpuVa() : 0;
    _computeChannel =
        NVChannel::withAccelerator(_accel, NVRM_ENGINE_ASYNC_COMPUTE, 1024, vas, stampBaseVa, false, tsPoolBaseVa);
    if (_computeChannel != nullptr) {
        _computeChannel->attachOwnerQueue(this);
        if (_priorityLevel != NVRM_CHANNEL_PRIORITY_MEDIUM) {
            _computeChannel->setPriority(_priorityLevel);
        }
        return _computeChannel;
    }
    return ensureGrChannel(isNvk);
}

NVChannel *NVCommandQueue::ensureCopyChannel(bool isNvk) {
    if (_copyChannel != nullptr) {
        return _copyChannel;
    }
    if (_copyChannelTried || _accel == nullptr) {
        if (_computeChannel != nullptr) {
            return _computeChannel;
        }
        return ensureGrChannel(isNvk);
    }
    _copyChannelTried = true;
    auto *nvTask = OSDynamicCast(NVTask, getGPUTask());
    NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;
    const uint64_t stampBaseVa = (nvTask != nullptr) ? nvTask->getStampBaseGpuVa() : 0;
    const uint64_t tsPoolBaseVa = (nvTask != nullptr) ? nvTask->getTsPoolBaseGpuVa() : 0;
    _copyChannel = NVChannel::withAccelerator(_accel, NVRM_ENGINE_COPY, 1024, vas, stampBaseVa, false, tsPoolBaseVa);
    if (_copyChannel != nullptr) {
        _copyChannel->attachOwnerQueue(this);
        if (_priorityLevel != NVRM_CHANNEL_PRIORITY_MEDIUM) {
            _copyChannel->setPriority(_priorityLevel);
        }
        return _copyChannel;
    }
    if (_computeChannel != nullptr) {
        return _computeChannel;
    }
    return ensureGrChannel(isNvk);
}

static uint32_t mapQueuePriorityToRm(eIOAccelCommandQueuePriority priority) {
    switch (static_cast<int32_t>(priority)) {
    case 0:
    case 4:
        return NVRM_CHANNEL_PRIORITY_HIGH;
    case 2:
    case 3:
    case 5:
        return NVRM_CHANNEL_PRIORITY_LOW;
    default:
        return NVRM_CHANNEL_PRIORITY_MEDIUM;
    }
}

IOReturn NVCommandQueue::setPriority(eIOAccelCommandQueuePriority priority) {
    NVAccelerator::GpuUse use(_accel);
    if (!use)
        return kIOReturnNotReady;
    const IOReturn rc = super::setPriority(priority);
    _priorityLevel = mapQueuePriorityToRm(priority);
    if (_channel != nullptr && !_channelIsShared) {
        _channel->setPriority(_priorityLevel);
    }
    if (_computeChannel != nullptr) {
        _computeChannel->setPriority(_priorityLevel);
    }
    if (_copyChannel != nullptr) {
        _copyChannel->setPriority(_priorityLevel);
    }
    return rc;
}

bool NVCommandQueue::commandQueueStart() {
    // Allocate hardware channels lazily on first submission so idle queues do not consume stamps.
    return super::commandQueueStart();
}

void NVCommandQueue::commandQueueStop() {
    flushCoalescedBatch();
    _inCoalescedBatch = false;
    _activeChannel = nullptr;
    _currentCbFence = nullptr;
    _cbTsChannel = nullptr;
    _cbTsSlot = -1;
    _cbTsTag = 0;
    _cbNeedStartTimestamp = false;
    _needPostWaitCacheInval = false;
    _lastQueueStampIdx = -1;
    _lastQueueStampVal = 0;
    teardownChannel(_copyChannel, false);
    teardownChannel(_computeChannel, false);
    teardownChannel(_channel, _channelIsShared);
    _channelIsShared = false;
    _computeChannelTried = false;
    _copyChannelTried = false;
    super::commandQueueStop();
}

void NVCommandQueue::flushCoalescedBatch() {
    NVChannel *ch = _coalescedChannel;
    if (ch != nullptr) {
        auto *raw = reinterpret_cast<uint8_t *>(this);
        if (_coalescedSubmitted) {
            ch->incrementStamp();
            ch->setEventStamp(reinterpret_cast<IOAccelEvent *>(raw + 0x668));
            vendevtCommandRec stampRec {};
            stampRec.stampIndex = -1;
            ch->writeStampCommand(nullptr, &stampRec);
            const int32_t endTsSlot = (_cbTsChannel == ch) ? _cbTsSlot : -1;
            const uint32_t endTsTag = (endTsSlot >= 0) ? _cbTsTag : 0U;
            IOReturn stampRc = kIOReturnError;
            if (stampRec.stampIndex >= 0) {
                stampRc = ch->emitBarrierAndStamp(
                    nullptr, &stampRec, _coalescedNeedSysmemWrite, endTsSlot, endTsTag, _currentCbFence);
            }
            if (stampRc == kIOReturnSuccess && stampRec.stampIndex >= 0) {
                _lastQueueStampIdx = stampRec.stampIndex;
                _lastQueueStampVal = stampRec.value;
            }
            if (stampRc != kIOReturnSuccess) {
                if (stampRec.stampIndex >= 0) {
                    ch->abortUnsentStamp(stampRec.value);
                } else {
                    ch->restart();
                }
                NVGFX_LOG("NVCommandQueue: coalesced stamp submission failed (0x%x)", stampRc);
                failSubmission(stampRc);
            }
        }
        for (uint32_t k = 0; k < _coalescedResListCount; ++k) {
            IOAccelSegmentResourceList *rl = _coalescedResLists[k];
            if (rl == nullptr) {
                continue;
            }
            const uint32_t cnt = rl->getResourceCount();
            IOAccelResource2 *const *res = rl->getResources();
            if (res != nullptr) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    if (res[i] != nullptr) {
                        res[i]->removeFromChannel(ch);
                    }
                }
            }
        }
    }
    _coalescedChannel = nullptr;
    _coalescedSubmitted = false;
    _coalescedNeedSysmemWrite = false;
    _coalescedResListCount = 0;
}

void NVCommandQueue::beginCoalescedSegment() {
    flushCoalescedBatch();
    _inCoalescedBatch = true;
}

void NVCommandQueue::endCoalescedSegment() {
    flushCoalescedBatch();
    _inCoalescedBatch = false;
}

void NVCommandQueue::processCommandBuffer(unsigned int segShmemId, unsigned int cmdShmemId) {
    auto *raw = reinterpret_cast<uint8_t *>(this);
    auto *rawFence = *reinterpret_cast<IOAccelBlockFence *const *>(raw + 0x608);
    _currentCbFence = OSDynamicCast(NVBlockFence, rawFence);
    NVAccelerator::GpuUse use(_accel);
    if (!use) {
        failSubmission(kIOReturnNotReady);
        _currentCbFence = nullptr;
        return;
    }
    if (_currentCbFence && !_currentCbFence->_submitter) {
        retain();
        _currentCbFence->_submitter = this;
    }
    _cbTsChannel = nullptr;
    _cbTsSlot = -1;
    _cbTsTag = 0;
    _cbNeedStartTimestamp = false;

    super::processCommandBuffer(segShmemId, cmdShmemId);

    flushCoalescedBatch();
    _currentCbFence = nullptr;
    _cbTsChannel = nullptr;
    _cbTsSlot = -1;
    _cbTsTag = 0;
    _cbNeedStartTimestamp = false;
}

void NVCommandQueue::processKernelCommand(const IOAccelKernelCommand *cmdStart, const IOAccelKernelCommand *cmdEnd) {
    // IOAccel owns shared-event timelines and timed waits, including cross-process producers.
    if (cmdStart && cmdEnd && cmdStart < cmdEnd) {
        const bool wait = cmdStart->type == 5U || cmdStart->type == 11U;
        if (wait || cmdStart->type == 4U) {
            flushCoalescedBatch();
            if (submissionStatus() != 0) {
                return;
            }
            _needPostWaitCacheInval |= wait;
        }
    }
    super::processKernelCommand(cmdStart, cmdEnd);
}

IOAccelSegmentResourceList *NVCommandQueue::parseSegmentList(IOAccelShared2 *shared,
                                                             const IOAccelSegmentResourceListHeader *header,
                                                             IOAccelDeviceShmem *shmem) {
    if (shared == nullptr || header == nullptr || shmem == nullptr) {
        return nullptr;
    }
    auto *resList = OSTypeAlloc(NVSegmentResourceList);
    if (resList == nullptr) {
        return nullptr;
    }
    if (!resList->initWithSharedResourceList(shared, header, shmem)) {
        NVGFX_LOG("NVCommandQueue::parseSegmentList failed to initialize resource list");
        resList->release();
        return nullptr;
    }
    return resList;
}

void NVCommandQueue::processSegmentKernelCommands(IOAccelSegmentResourceList *resourceList,
                                                  const IOAccelKernelCommand *cmdStart,
                                                  const IOAccelKernelCommand *cmdEnd) {
    uint32_t resCount = 0;
    IOAccelResource2 *const *resources = nullptr;
    _pendingBarrier.count = 0;
    _needSegmentPrologue = false;

    auto *nvResList = OSDynamicCast(NVSegmentResourceList, resourceList);
    bool hasRequirements = false;
    bool allExplicit = true;
    bool allGraphics = true;
    bool hasGpfifo = false;
    bool isNvk = false;
    bool needsChannel = false;
    bool hasKernelSyncCmd = false;
    bool allAsyncCopy = true;
    bool allComputeOnly = true;
    uint32_t aggFlags = 0;
    if (cmdStart != nullptr && cmdEnd != nullptr && cmdStart < cmdEnd) {
        const auto *cur = reinterpret_cast<const uint8_t *>(cmdStart);
        const auto *end = reinterpret_cast<const uint8_t *>(cmdEnd);
        while (cur < end) {
            const auto *c = reinterpret_cast<const IOAccelKernelCommand *>(cur);
            const size_t remaining = static_cast<size_t>(end - cur);
            const uint32_t size = remaining < sizeof(*c) ? 0 : c->size;
            if (size < sizeof(*c) || size > remaining || size % alignof(uint32_t)) {
                failSubmission(kIOReturnBadArgument);
                return;
            }
            needsChannel |= c->type >= kNVKernelCmdGpfifoSubmit && c->type != kNVKernelCmdRequirePteKinds;
            if (c->type == kNVKernelCmdRequirePteKinds) {
                // IOAccel has prepared this list. Check the entire segment before its first GPFIFO write.
                auto *task = OSDynamicCast(NVTask, getGPUTask());
                if (hasRequirements ||
                    !nvResList ||
                    !task ||
                    !nvResList->matchesPteKinds(c, size, task->getRmVASpace())) {
                    failSubmission(kIOReturnNotReady);
                    return;
                }
                hasRequirements = true;
            } else if (c->type == kNVKernelCmdGpfifoSubmit && size >= sizeof(NVKernelCmdGpfifoSubmit)) {
                const auto *pkt = reinterpret_cast<const NVKernelCmdGpfifoSubmit *>(c);
                hasGpfifo = true;
                const uint32_t flags = pkt->header.flags;
                isNvk |= (flags & kNVSubmitFlagNvk) != 0;
                allExplicit &= (flags & kNVSubmitFlagExplicitCoherency) != 0;
                allGraphics &= (flags & (kNVSubmitFlagNoCompute | kNVSubmitFlagComputeOnly | kNVSubmitFlagAsyncCopy)) ==
                               kNVSubmitFlagNoCompute;
                if (flags & kNVSubmitFlagExplicitCoherency) {
                    aggFlags |= flags;
                }
                if ((pkt->header.flags & kNVSubmitFlagAsyncCopy) == 0) {
                    allAsyncCopy = false;
                }
                if ((pkt->header.flags & kNVSubmitFlagComputeOnly) == 0) {
                    allComputeOnly = false;
                }
            } else {
                hasKernelSyncCmd = true;
            }
            cur += size;
        }
    }

    const bool hasExplicitFlags = hasGpfifo && allExplicit;
    _segNeedSysmemRead = !hasExplicitFlags || (aggFlags & kNVSubmitFlagNeedSysmemRead);
    _segNeedSysmemWrite = !hasExplicitFlags || (aggFlags & kNVSubmitFlagNeedSysmemWrite);
    _segNoCompute = hasExplicitFlags && allGraphics && !hasKernelSyncCmd;
    _segForeign = false;
    const bool wantAsyncCopy = hasExplicitFlags && allAsyncCopy && !hasKernelSyncCmd;
    const bool wantComputeOnly = hasExplicitFlags && allComputeOnly && !wantAsyncCopy;
    // A pipelined prologue cannot initialize a channel that its predecessor failed to acquire.
    if (aggFlags & kNVSubmitFlagReuseChannel) {
        NVChannel *prior = wantComputeOnly && _computeChannel ? _computeChannel : _channel;
        if (wantAsyncCopy || !prior || !prior->metalReady(wantComputeOnly)) {
            failSubmission(kIOReturnNotReady);
            return;
        }
    }
    NVChannel *activeCh = wantAsyncCopy ? ensureCopyChannel(isNvk)
                                        : (wantComputeOnly ? ensureComputeChannel(isNvk) : ensureGrChannel(isNvk));

    if (_inCoalescedBatch &&
        _coalescedChannel != nullptr &&
        (_coalescedChannel != activeCh || hasKernelSyncCmd || _coalescedResListCount >= kMaxCoalescedResLists)) {
        flushCoalescedBatch();
        if (submissionStatus() != 0)
            return;
    }
    if (needsChannel && !activeCh) {
        failSubmission(kIOReturnNoResources);
        return;
    }

    const bool usingSharedCh = (_channelIsShared && activeCh != nullptr && activeCh == _channel);
    if (isNvk && activeCh && (usingSharedCh || !activeCh->bindNvkTask(OSDynamicCast(NVTask, getGPUTask())))) {
        failSubmission(kIOReturnNoResources);
        return;
    }
    if (usingSharedCh) {
        flushCoalescedBatch();
        activeCh->lockSharedSubmit();
    }

    const bool isContinuation =
        (!usingSharedCh && _inCoalescedBatch && _coalescedChannel == activeCh && _coalescedSubmitted);
    _segNeedInterSegWfi = isContinuation;
    _activeChannel = activeCh;

    _cbNeedStartTimestamp = false;
    if (hasGpfifo && _currentCbFence != nullptr) {
        if (_cbTsSlot < 0 || _cbTsChannel != activeCh) {
            uint32_t tag = 0;
            const int32_t slot = activeCh->allocTimestampSlot(&tag);
            if (slot >= 0 && tag != 0) {
                if (_cbTsSlot < 0) {
                    _currentCbFence->recordStartSlot(activeCh, slot, tag);
                    _cbNeedStartTimestamp = true;
                }
                _currentCbFence->recordEndSlot(activeCh, slot, tag);
                _cbTsChannel = activeCh;
                _cbTsSlot = slot;
                _cbTsTag = tag;
            }
        }
    }

    if (activeCh != nullptr && _accel != nullptr) {
        activeCh->clearPendingForeign();
        NVEventMachine *em = _accel->getEventMachine();
        if (em != nullptr) {
            em->initEvent(&_pendingBarrierEvent);
        }
        if (resourceList != nullptr) {
            resCount = resourceList->getResourceCount();
            resources = resourceList->getResources();
            if (resources != nullptr) {
                for (uint32_t i = 0; i < resCount; ++i) {
                    if (resources[i] != nullptr) {
                        const bool isWrite = (nvResList != nullptr) ? nvResList->isResourceWrite(i) : true;
                        auto *storageRes = nvMergeResourceEventsIntoBarrier(
                            activeCh, resources[i], em ? &_pendingBarrierEvent : nullptr, isWrite, &_segForeign);
                        resources[i]->addToChannel(activeCh, isWrite ? 1U : 0U);
                        if (auto *nvRes = OSDynamicCast(NVResource, storageRes)) {
                            if (nvRes->isGpuBackedBySysmem()) {
                                _segNeedSysmemRead = true;
                                if (isWrite) {
                                    _segNeedSysmemWrite = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (em != nullptr) {
            auto *raw = reinterpret_cast<uint8_t *>(this);
            activeCh->mergeDependency(
                reinterpret_cast<IOAccelEvent *>(raw + 0x668), &_pendingBarrierEvent, &_segForeign);
            // Preserve Metal single-queue FIFO ordering whenever work switches between GR, Compute, and Copy channels.
            if (_lastQueueStampIdx >= 0 && _lastQueueStampIdx != activeCh->getStampIndex()) {
                IOAccelEvent prevQueueEv {};
                em->initEvent(&prevQueueEv);
                prevQueueEv.entries[0].stampIndex = _lastQueueStampIdx;
                prevQueueEv.entries[0].targetStamp = _lastQueueStampVal;
                activeCh->mergeDependency(&prevQueueEv, &_pendingBarrierEvent, &_segForeign);
            }
            activeCh->writeEventBarrierCommand(nullptr, &_pendingBarrierEvent, &_pendingBarrier);
        }
        _needSegmentPrologue = (_pendingBarrier.count > 0 ||
                                _segForeign ||
                                _cbNeedStartTimestamp ||
                                _segNeedSysmemRead ||
                                _segNeedInterSegWfi ||
                                _needPostWaitCacheInval ||
                                (!_segNoCompute && activeCh->needsComputeInvalidate()) ||
                                activeCh->needsSubchBind());
    }

    _segmentSubmitted = false;
    super::processSegmentKernelCommands(resourceList, cmdStart, cmdEnd);

    if (activeCh != nullptr) {
        auto *raw = reinterpret_cast<uint8_t *>(this);
        if (!usingSharedCh && _inCoalescedBatch && !hasKernelSyncCmd && submissionStatus() == 0 && _segmentSubmitted) {
            _coalescedChannel = activeCh;
            _coalescedSubmitted = true;
            if (_segNeedSysmemWrite) {
                _coalescedNeedSysmemWrite = true;
            }
            if (resourceList != nullptr && _coalescedResListCount < kMaxCoalescedResLists) {
                _coalescedResLists[_coalescedResListCount++] = resourceList;
            } else if (resources != nullptr) {
                for (uint32_t i = 0; i < resCount; ++i) {
                    if (resources[i] != nullptr) {
                        resources[i]->removeFromChannel(activeCh);
                    }
                }
            }
        } else {
            if (_inCoalescedBatch && _coalescedChannel == activeCh) {
                if (_segmentSubmitted) {
                    _coalescedSubmitted = true;
                    if (_segNeedSysmemWrite) {
                        _coalescedNeedSysmemWrite = true;
                    }
                }
                flushCoalescedBatch();
            } else if (_segmentSubmitted) {
                // Advance this channel's stamp before removeFromChannel() so both the command buffer
                // completion event (+0x668) and every resource mapping carry the new hardware stamp.
                activeCh->incrementStamp();
                activeCh->setEventStamp(reinterpret_cast<IOAccelEvent *>(raw + 0x668));
                vendevtCommandRec stampRec {};
                stampRec.stampIndex = -1;
                activeCh->writeStampCommand(nullptr, &stampRec);
                const int32_t endTsSlot = (_cbTsChannel == activeCh) ? _cbTsSlot : -1;
                const uint32_t endTsTag = (endTsSlot >= 0) ? _cbTsTag : 0U;
                IOReturn stampRc = kIOReturnError;
                if (stampRec.stampIndex >= 0) {
                    stampRc = activeCh->emitBarrierAndStamp(
                        nullptr, &stampRec, _segNeedSysmemWrite, endTsSlot, endTsTag, _currentCbFence);
                }
                if (stampRc == kIOReturnSuccess && stampRec.stampIndex >= 0) {
                    _lastQueueStampIdx = stampRec.stampIndex;
                    _lastQueueStampVal = stampRec.value;
                }
                if (stampRc != kIOReturnSuccess) {
                    if (stampRec.stampIndex >= 0) {
                        activeCh->abortUnsentStamp(stampRec.value);
                    } else {
                        activeCh->restart();
                    }
                    NVGFX_LOG("NVCommandQueue: hardware stamp submission failed (0x%x)", stampRc);
                    failSubmission(stampRc);
                }
            }
            if (resources != nullptr) {
                for (uint32_t i = 0; i < resCount; ++i) {
                    if (resources[i] != nullptr) {
                        resources[i]->removeFromChannel(activeCh);
                    }
                }
            }
        }
    }
    if (activeCh != nullptr) {
        activeCh->clearPendingForeign();
    }
    if (usingSharedCh) {
        activeCh->unlockSharedSubmit();
    }
    _activeChannel = nullptr;
    _needSegmentPrologue = false;
    _cbNeedStartTimestamp = false;
    _pendingBarrier.count = 0;
    _segmentSubmitted = false;
    _segNeedSysmemRead = true;
    _segNeedSysmemWrite = true;
    _segNeedInterSegWfi = false;
}

uint32_t &NVCommandQueue::submissionStatus() {
    return *reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(this) + 0x610);
}

void NVCommandQueue::failSubmission(IOReturn status) {
    // IOAccel tests queue status between packets. The error setter only marks the fence.
    const uint32_t reset = _currentCbFence ? _currentCbFence->resetError() : 0U;
    submissionStatus() = reset ? reset : static_cast<uint32_t>(status);
    setSubmissionError(submissionStatus());
}

IOReturn NVCommandQueue::syncResource(IOAccelSegmentResourceList *resourceList,
                                      NVChannel *channel,
                                      const NVKernelCmdSyncResource &pkt) {
    auto *list = OSDynamicCast(NVSegmentResourceList, resourceList);
    auto *em = _accel ? _accel->getEventMachine() : nullptr;
    if (!list || !em) {
        return kIOReturnBadArgument;
    }
    auto *view = list->findResourceById(pkt.resourceId);
    if (!view) {
        return kIOReturnBadArgument;
    }

    auto *completion = reinterpret_cast<IOAccelEvent *>(reinterpret_cast<uint8_t *>(this) + 0x668);
    IOAccelEvent waitEv {};
    IOAccelEvent syncEv {};
    em->initEvent(&waitEv);
    em->initEvent(&syncEv);
    if (_segmentSubmitted) {
        // The paging channel must wait for work already emitted on the producer channel.
        channel->incrementStamp();
        channel->setEventStamp(completion);
        channel->setEventStamp(&waitEv);
        vendevtCommandRec stamp {};
        stamp.stampIndex = -1;
        channel->writeStampCommand(nullptr, &stamp);
        if (stamp.stampIndex < 0) {
            channel->restart();
            return kIOReturnError;
        }
        const int32_t slot = (_cbTsChannel == channel) ? _cbTsSlot : -1;
        const IOReturn rc = channel->emitBarrierAndStamp(
            nullptr, &stamp, _segNeedSysmemWrite, slot, slot >= 0 ? _cbTsTag : 0U, _currentCbFence);
        if (rc != kIOReturnSuccess) {
            channel->abortUnsentStamp(stamp.value);
            return rc;
        }
        _lastQueueStampIdx = stamp.stampIndex;
        _lastQueueStampVal = stamp.value;
        _segmentSubmitted = false;
    } else {
        em->mergeEvent(completion, &waitEv);
        if (_lastQueueStampIdx >= 0) {
            IOAccelEvent prior {};
            em->initEvent(&prior);
            prior.entries[0].stampIndex = _lastQueueStampIdx;
            prior.entries[0].targetStamp = _lastQueueStampVal;
            em->mergeEvent(&prior, &waitEv);
        }
    }
    auto *paging = _accel->getPagingChannel();
    auto *storage = nvMergeResourceEventsIntoBarrier(paging ? paging : channel, view, &waitEv, true);
    auto *resource = OSDynamicCast(NVResource, storage);
    if (!resource) {
        return kIOReturnBadArgument;
    }
    const auto result = resource->syncResourceAsync(pkt.op,
                                                    pkt.flags,
                                                    pkt.slice,
                                                    pkt.level,
                                                    pkt.reserved,
                                                    pkt.offset,
                                                    pkt.length,
                                                    &waitEv,
                                                    &syncEv,
                                                    _currentCbFence);
    if (result == NVResource::SyncResult::Shared) {
        return kIOReturnSuccess;
    }
    if (syncEv.entries[0].stampIndex < 0) {
        return kIOReturnError;
    }
    // A racing CPU write invalidates the result, but the issued copy must still retire.
    em->mergeEvent(&syncEv, completion);
    _lastQueueStampIdx = syncEv.entries[0].stampIndex;
    _lastQueueStampVal = syncEv.entries[0].targetStamp;
    channel->mergeDependency(&syncEv, &_pendingBarrierEvent, &_needPostWaitCacheInval);
    channel->writeEventBarrierCommand(nullptr, &_pendingBarrierEvent, &_pendingBarrier);
    _needSegmentPrologue = true;
    return result == NVResource::SyncResult::Submitted ? kIOReturnSuccess : kIOReturnError;
}

void NVCommandQueue::processSegmentKernelCommand(IOAccelSegmentResourceList *resourceList,
                                                 const IOAccelKernelCommand *cmdStart,
                                                 const IOAccelKernelCommand *cmdEnd) {
    if (submissionStatus() != 0 || cmdStart == nullptr || cmdEnd == nullptr || cmdStart >= cmdEnd) {
        return;
    }

    if (cmdStart->type == kNVKernelCmdRequirePteKinds)
        return;
    if (cmdStart->type < kNVKernelCmdGpfifoSubmit) {
        super::processSegmentKernelCommand(resourceList, cmdStart, cmdEnd);
        return;
    }

    // Only the channel registered for this segment can retire its resources.
    NVChannel *activeCh = _activeChannel;
    if (activeCh == nullptr) {
        failSubmission(kIOReturnNoResources);
        return;
    }

    const uint64_t availBytes =
        static_cast<uint64_t>(reinterpret_cast<const uint8_t *>(cmdEnd) - reinterpret_cast<const uint8_t *>(cmdStart));

    if (cmdStart->type == kNVKernelCmdGpfifoSubmit) {
        if (cmdStart->size >= sizeof(NVKernelCmdGpfifoSubmit) && cmdStart->size <= availBytes) {
            const auto *pkt = reinterpret_cast<const NVKernelCmdGpfifoSubmit *>(cmdStart);
            const uint64_t maxEntries =
                (cmdStart->size - offsetof(NVKernelCmdGpfifoSubmit, entries)) / sizeof(NVGpfifoWireEntry);
            const uint32_t count = pkt->header.entryCount;
            if (count > maxEntries) {
                failSubmission(kIOReturnBadArgument);
                return;
            }
            if (count > 0) {
                const bool emitPro = _needSegmentPrologue;
                const int32_t startTsSlot =
                    (emitPro && _cbNeedStartTimestamp && _cbTsChannel == activeCh) ? _cbTsSlot : -1;
                const uint32_t startTsTag = (startTsSlot >= 0) ? _cbTsTag : 0U;
                const bool forceCacheInval = emitPro && (_needPostWaitCacheInval || _segForeign);
                // Fuse prologue + user GPFIFO into one _ringLock critical section. Defer doorbell until epilogue.
                bool emitted = false;
                const IOReturn rc = activeCh->submitGpfifoWithPrologue(
                    pkt->entries,
                    count,
                    emitPro,
                    &_pendingBarrier,
                    _segNeedSysmemRead || _needPostWaitCacheInval,
                    _segNeedInterSegWfi,
                    forceCacheInval,
                    startTsSlot,
                    startTsTag,
                    false,
                    &emitted,
                    _segNoCompute ? pkt->header.flags : pkt->header.flags & ~kNVSubmitFlagNoCompute,
                    _currentCbFence);
                if (emitPro && (emitted || rc == kIOReturnSuccess)) {
                    _needSegmentPrologue = false;
                    _cbNeedStartTimestamp = false;
                    _needPostWaitCacheInval = false;
                    _segForeign = false;
                    _pendingBarrier.count = 0;
                    if (_accel != nullptr && _accel->getEventMachine() != nullptr) {
                        _accel->getEventMachine()->initEvent(&_pendingBarrierEvent);
                    }
                    _segNeedInterSegWfi = false;
                }
                if (rc != kIOReturnSuccess) {
                    NVGFX_LOG("NVCommandQueue: submitGpfifoWithPrologue failed (0x%x)", rc);
                    failSubmission(rc);
                }
                // Ring pressure can publish a prefix before a later entry fails.
                if (!emitted && rc != kIOReturnSuccess) {
                    return;
                } else {
                    _segmentSubmitted = true;
                    // Mark written dual-backed resources dirty chronologically after prior SYS_TO_VID syncs.
                    if (resourceList != nullptr) {
                        auto *nvResList = OSDynamicCast(NVSegmentResourceList, resourceList);
                        const uint32_t rcCount = resourceList->getResourceCount();
                        IOAccelResource2 *const *rcArr = resourceList->getResources();
                        if (rcArr != nullptr) {
                            for (uint32_t i = 0; i < rcCount; ++i) {
                                if (rcArr[i] != nullptr && (nvResList == nullptr || nvResList->isResourceWrite(i))) {
                                    // Calls IOSurfaceDeviceCache::setCurrent() on 0x82 wrappers and updates valid bits.
                                    rcArr[i]->dirtyLevel(0U, 0U);
                                    if (auto *nvRes = OSDynamicCast(NVResource, rcArr[i])) {
                                        nvRes->markGpuVidWrite();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            failSubmission(kIOReturnBadArgument);
        }
    } else if (cmdStart->type == kNVKernelCmdSyncResource) {
        IOReturn rc = kIOReturnBadArgument;
        if (cmdStart->size >= sizeof(NVKernelCmdSyncResource) && cmdStart->size <= availBytes) {
            rc = syncResource(resourceList, activeCh, *reinterpret_cast<const NVKernelCmdSyncResource *>(cmdStart));
        }
        if (rc != kIOReturnSuccess) {
            failSubmission(rc);
        }
    } else if (cmdStart->type == kNVKernelCmdStampRelease) {
        if (cmdStart->size >= sizeof(NVKernelCmdStampRelease) && cmdStart->size <= availBytes) {
            const auto *pkt = reinterpret_cast<const NVKernelCmdStampRelease *>(cmdStart);
            vendevtCommandRec rec {};
            rec.stampIndex = pkt->stampIndex;
            rec.value = pkt->stampValue;
            const IOReturn rc =
                activeCh->emitBarrierAndStamp(nullptr, &rec, _segNeedSysmemWrite, -1, 0, _currentCbFence);
            if (rc != kIOReturnSuccess) {
                NVGFX_LOG("NVCommandQueue: emitBarrierAndStamp failed (0x%x)", rc);
                failSubmission(rc);
            } else {
                _segmentSubmitted = true;
            }
        } else {
            failSubmission(kIOReturnBadArgument);
        }
    }
}
