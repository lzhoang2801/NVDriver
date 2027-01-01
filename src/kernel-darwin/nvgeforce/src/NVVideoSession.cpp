//
// NVVideoSession.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoSession.hpp"
#include "NVGeForce/NVAccelerator.hpp"

bool NVVideoSession::init(NVAccelerator *owner, uint32_t type, uint32_t codecID) {
    InitStage stage;
    return init(owner, type, codecID, stage) == kIOReturnSuccess;
}

IOReturn NVVideoSession::init(NVAccelerator *owner, uint32_t type, uint32_t codecID, InitStage &stage) {
    accel = owner;
    codec = codecID;
    auto *rm = accel->getRmAdapter();
    stage = InitStage::Stamps;
    if (!accel->getStampRmMemory() ||
        !accel->getStampCpuPtr() ||
        accel->getStampMemSize() <
            NVAccelerator::kNVStampResetGenOffset + NVAccelerator::kNVNumStamps * sizeof(uint32_t))
        return kIOReturnNotReady;
    stage = InitStage::VaSpace;
    auto rc = nvrm_kpi_vaspace_alloc(rm, 0, kNVVideoVaSize, &vas);
    if (rc != kIOReturnSuccess)
        return rc;
    stage = InitStage::Stamps;
    rc = nvrm_kpi_map_gpu_va(rm, vas, accel->getStampRmMemory(), 0, 0, accel->getStampMemSize(), 0, &stamps);
    if (rc != kIOReturnSuccess)
        return rc;
    if (!stamps)
        return kIOReturnVMError;
    stage = InitStage::Engine;
    engine = NVChannel::withAccelerator(accel, type, 1024, vas, stamps);
    if (!engine)
        return kIOReturnNoResources;
    engineGeneration = resetGeneration(engine);
    // NVENC also depends on COPY for the initial DPB clear.
    stage = InitStage::Copy;
    copy = NVChannel::withAccelerator(accel, NVRM_ENGINE_COPY, 1024, vas, stamps);
    if (!copy)
        return kIOReturnNoResources;
    copyGeneration = resetGeneration(copy);
    vramGeneration = accel->_vramLossGeneration;
    return kIOReturnSuccess;
}

uint32_t NVVideoSession::resetGeneration(const NVChannel *channel) const {
    auto *base = static_cast<const uint8_t *>(accel->getStampCpuPtr());
    auto *generations = reinterpret_cast<const uint32_t *>(base + NVAccelerator::kNVStampResetGenOffset);
    return __atomic_load_n(&generations[channel->getStampIndex()], __ATOMIC_ACQUIRE);
}

bool NVVideoSession::stateLost() const {
    const bool engineReset = engineGeneration != resetGeneration(engine);
    const bool copyReset = copyGeneration != resetGeneration(copy);
    const bool vramLost = vramGeneration != accel->_vramLossGeneration;
    if (!engineReset && !copyReset && !vramLost)
        return false;
    NVGFX_LOG("%s codec %u lost state: engine reset %u, COPY reset %u, VRAM lost %u",
              engine->getEngineType() == NVRM_ENGINE_NVDEC ? "NVDEC" : "NVENC",
              codec,
              engineReset,
              copyReset,
              vramLost);
    return true;
}

bool NVVideoSession::shutdown() {
    failed = true;
    const bool stopped = !engine || engine->shutdown();
    return (!copy || copy->shutdown()) && stopped;
}

bool NVVideoSession::dispose() {
    if (!shutdown())
        return false;
    retireJobs();
    OSSafeReleaseNULL(copy);
    OSSafeReleaseNULL(engine);
    delete this;
    return true;
}

void NVVideoSession::close() {
    auto *owner = accel;
    if (!owner) {
        delete this;
        return;
    }
    NVAccelerator::AccelLock accelLock(owner);
    NVAccelerator::GpuUse use(owner);
    if (!use || !dispose()) {
        owner->deferVideoSession(this);
        if (!use) {
            NVAccelerator::GpuUse resumed(owner);
            if (resumed)
                owner->drainVideoSessions();
        }
    }
}

void NVAccelerator::deferVideoSession(NVVideoSession *session) {
    NVScopedLock guard(_mappingLock);
    session->next = _deferredVideo;
    _deferredVideo = session;
}

bool NVAccelerator::drainVideoSessions() {
    NVVideoSession *list;
    {
        NVScopedLock guard(_mappingLock);
        list = _deferredVideo;
        _deferredVideo = nullptr;
    }
    // A forced stamp does not establish that the channel stopped using these mappings.
    while (list) {
        auto *session = list;
        list = list->next;
        if (!session->dispose())
            deferVideoSession(session);
    }
    NVScopedLock guard(_mappingLock);
    return !_deferredVideo;
}

NVVideoSession::~NVVideoSession() {
    dpb.reset();
    if (stamps)
        nvrm_kpi_unmap_gpu_va(accel->getRmAdapter(), vas, accel->getStampRmMemory(), stamps);
    if (vas)
        nvrm_kpi_vaspace_free(accel->getRmAdapter(), vas);
}

IOReturn NVVideoSession::clearVram(uint64_t bytes, vendevtBarrierRec &barrier) {
    if (!dpb.allocate(accel, vas, bytes, true))
        return kIOReturnNoMemory;
    copy->incrementStamp();
    vendevtCommandRec stamp {};
    copy->writeStampCommand(nullptr, &stamp);
    const IOReturn rc = copy->emitPagingZero(dpb.address(), dpb.length(), nullptr, &stamp);
    if (rc != kIOReturnSuccess) {
        copy->abortUnsentStamp(stamp.value);
        return rc;
    }
    barrier.count = 1;
    barrier.entries[0] = vendevtBarrierEntry {stamp.stampIndex, stamp.value};
    return kIOReturnSuccess;
}

IOReturn NVVideoSession::submit(const NVGpfifoWireEntry &entry,
                                const vendevtBarrierRec &barrier,
                                uint32_t *stampValue) {
    IOReturn rc = engine->submitGpfifoWithPrologue(&entry, 1, true, &barrier, true, false, false, -1, 0);
    if (rc != kIOReturnSuccess)
        return rc;
    engine->incrementStamp();
    vendevtCommandRec stamp {};
    engine->writeStampCommand(nullptr, &stamp);
    rc = engine->emitBarrierAndStamp(nullptr, &stamp, true);
    if (rc != kIOReturnSuccess)
        engine->abortUnsentStamp(stamp.value);
    else if (stampValue)
        *stampValue = stamp.value;
    return rc;
}
