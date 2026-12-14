//
// NVVideoContext.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvvideocontext_hpp
#define nvgeforce_nvvideocontext_hpp

#include "ioaccel_abi/ioaccel_family2.hpp"

class NVAccelerator;
struct NVVideoSession;
struct NVVideoDecode;

class NVVideoContext : public IOAccelVideoContext2 {
    OSDeclareDefaultStructors(NVVideoContext);
    typedef IOAccelVideoContext2 super;

    NVAccelerator *_accel = nullptr;
    NVVideoSession *_session = nullptr;

    void releaseSession();
    IOReturn encode(const NVVideoDecode &request, bool retire);
    IOReturn decode(const NVVideoDecode &request);

public:
    static NVVideoContext *withAccelerator(NVAccelerator *accel);
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void contextStop() APPLE_KEXT_OVERRIDE;
    virtual void processSidebandToken(IOAccelCommandStreamInfo &info) APPLE_KEXT_OVERRIDE;
    virtual void discardSidebandToken(IOAccelCommandStreamInfo &info) APPLE_KEXT_OVERRIDE;
};

#endif
