//
// NVVideoSession.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideosession_hpp
#define nvgeforce_nvvideosession_hpp

#include "NVVideoResources.hpp"

class NVVideoSession {
    friend class NVAccelerator;
    friend class NVVideoContext;
    NVVideoSession *next = nullptr;
    virtual void retireJobs() {}
    bool dispose();

protected:
    NVVideoSession() = default;
    NVVideoSession(const NVVideoSession &) = delete;
    NVVideoSession &operator=(const NVVideoSession &) = delete;
    virtual ~NVVideoSession();

    NVAccelerator *accel = nullptr;
    NVRMVASpaceHandle *vas = nullptr;
    NVChannel *engine = nullptr;
    NVChannel *copy = nullptr;
    uint64_t stamps = 0;
    uint64_t generation = 0;
    uint32_t codec = 0;
    uint64_t frame = 0, retired = 0;
    bool failed = false;
    NVVideoBuffer dpb {};

    void close();
    bool init(NVAccelerator *owner, uint32_t type, uint32_t codecID);
    uint64_t resetGeneration() const;
    bool shutdown();
    IOReturn clearVram(uint64_t bytes, vendevtBarrierRec &barrier);
    IOReturn submit(const NVGpfifoWireEntry &entry, const vendevtBarrierRec &barrier, uint32_t *stampValue = nullptr);
};

#endif
