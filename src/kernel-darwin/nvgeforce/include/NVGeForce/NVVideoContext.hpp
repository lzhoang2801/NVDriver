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
class NVChannel;
class NVVideoDecoder;
class NVVideoEncodeSession;
struct NVVideoRequest;

class NVVideoContext : public IOAccelVideoContext2 {
    OSDeclareDefaultStructors(NVVideoContext);
    typedef IOAccelVideoContext2 super;

    NVAccelerator *_accel = nullptr;
    NVVideoDecoder *_decoder = nullptr;
    NVVideoEncodeSession *_encoder = nullptr;

    void releaseDecoder();
    void releaseEncoder();
    IOAccelEvent *eventSlots(uint32_t index);
    void publish(NVChannel *channel, IOAccelEvent *slot);
    IOReturn retireDecode(const NVVideoRequest &request);
    IOReturn encode(const NVVideoRequest &request, bool retire);
    IOReturn decode(const NVVideoRequest &request);

public:
    static NVVideoContext *withAccelerator(NVAccelerator *accel);
    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual void contextStop() APPLE_KEXT_OVERRIDE;
    virtual void processSidebandToken(IOAccelCommandStreamInfo &info) APPLE_KEXT_OVERRIDE;
    virtual void discardSidebandToken(IOAccelCommandStreamInfo &info) APPLE_KEXT_OVERRIDE;
};

#endif
