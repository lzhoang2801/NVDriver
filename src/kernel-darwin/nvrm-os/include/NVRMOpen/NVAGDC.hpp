//
// NVAGDC.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_agdc_hpp
#define nvrmopen_agdc_hpp

#include <stddef.h>
#include <stdint.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>

struct AGDCClientState_t;
struct NVRMOpenAdapter;

class AppleGraphicsDeviceControl : public IOService {
    OSDeclareAbstractStructors(AppleGraphicsDeviceControl);

public:
    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual bool terminate(IOOptionBits options = 0) APPLE_KEXT_OVERRIDE;
    virtual IOReturn message(UInt32 type, IOService *provider, void *argument = NULL) APPLE_KEXT_OVERRIDE;
    virtual IOReturn newUserClient(task_t owningTask,
                                   void *securityID,
                                   UInt32 type,
                                   OSDictionary *properties,
                                   IOUserClient **handler) APPLE_KEXT_OVERRIDE;

    virtual IOReturn vendor_doDeviceAttribute(uint32_t attribute,
                                              unsigned long *inBuf,
                                              unsigned long inSize,
                                              unsigned long *outBuf,
                                              unsigned long *outSize,
                                              IOExternalMethodArguments *args) = 0;
    virtual IOReturn vendor_doDeviceAttribute(uint32_t attribute,
                                              unsigned long *inBuf,
                                              unsigned long inSize,
                                              unsigned long *outBuf,
                                              unsigned long *outSize,
                                              AGDCClientState_t *clientState);
    virtual void _RESERVEDAppleGraphicsDeviceControl0();
    virtual void _RESERVEDAppleGraphicsDeviceControl1();
    virtual void _RESERVEDAppleGraphicsDeviceControl2();
    virtual void _RESERVEDAppleGraphicsDeviceControl3();
    virtual void _RESERVEDAppleGraphicsDeviceControl4();
    virtual void _RESERVEDAppleGraphicsDeviceControl5();
    virtual void _RESERVEDAppleGraphicsDeviceControl6();
    virtual void _RESERVEDAppleGraphicsDeviceControl7();

protected:
    uint8_t _agdcOpaque[0x88];
};
static_assert(sizeof(AppleGraphicsDeviceControl) == 0x110, "AppleGraphicsDeviceControl ABI size mismatch");

enum : uint32_t {
    kAGDCVendorInfo = 0x0001U,
    kAGDCVendorControllerEnable = 0x0002U,
    kAGDCFBDPLinkConfig = 0x0706U,
    kAGDCFBGetExtendedCapability = 0x0711U,
    kAGDCFBSDPPacket = 0x0713U,
    kAGDCLinkConfig = 0x0921U,
    kAGDCPortStatus = 0x0925U,
    kAGDCCallbackCapabilities = 0x0927U,
    kAGDCPortEnableStatus = 0x0940U,
    kAGDCPortCapability = 0x0941U,
    kAGDCPortEnabledFeature = 0x0942U,
    kAGDCVrrCapability = 0x0979U,
    kAGDCGPUCapability = 0x0980U,
    kAGDCStreamAssociate = 0x0981U,
    kAGDCStreamAssociation = 0x0985U,
    kAGDCStreamGetEDID = 0x0986U,
    kAGDCStreamState = 0x0987U,
    kAGDCDPStreamConfig = 0x0988U,
};

enum : uint32_t {
    kAGDCExtCapCSC = 0x0001U,
    kAGDCExtCapGamma = 0x0002U,
    kAGDCExtCapDegamma = 0x0004U,
    kAGDCExtCapPlaneScaler = 0x0010U,
    kAGDCExtCapCursor = 0x8000U,
};

struct __attribute__((packed)) AGDCVendorInfo_t {
    uint32_t version;
    char name[32];
    uint32_t vendorID;
    uint32_t vendorType;
};
static_assert(sizeof(AGDCVendorInfo_t) == 0x2c, "AGDCVendorInfo_t size mismatch");

struct __attribute__((packed)) AGDCStreamAddress_t {
    uint32_t port; // 1-based physical port index
    uint32_t stream;
};
static_assert(sizeof(AGDCStreamAddress_t) == 0x08, "AGDCStreamAddress_t size mismatch");

struct __attribute__((packed)) AGDCGPUCapability_t {
    uint64_t portMap;
    uint64_t mstPortMap;
    uint64_t nonDpPortMap;
    uint64_t dpPortMap;
    uint32_t maxNonDpStreams;
    uint32_t maxDpStreams;
    uint32_t maxMstStreams;
    uint32_t maxTotalStreams;
    uint32_t fbCount;
    // Raw kernel object pointers; AppleGraphicsDeviceControl translates them to registry IDs for userspace.
    uint64_t gpuProviderPtr;
    uint64_t fbPtrs[8];
    uint8_t reserved[0x60];
};
static_assert(sizeof(AGDCGPUCapability_t) == 0xdc, "AGDCGPUCapability_t size mismatch");

struct __attribute__((packed)) AGDCLinkConfig_t {
    uint32_t fbIndex;
    int32_t modeID;
    uint64_t flags;
    uint8_t reserved0[0x1c];
    uint64_t pixelClockHz;
    uint64_t minPixelClockHz;
    uint64_t maxPixelClockHz;
    uint32_t hActive;
    uint32_t hBlank;
    uint32_t hSyncOffset;
    uint32_t hSyncWidth;
    uint32_t vActive;
    uint32_t vBlank;
    uint32_t vSyncOffset;
    uint32_t vSyncWidth;
    uint8_t reserved1[0x24];
    uint32_t verticalBlankingExtension;
    uint16_t pixelEncoding;
    uint16_t bitsPerColorComponent;
    uint16_t colorimetry;
    uint16_t dynamicRange;
    uint8_t reserved2a[0x06];
    uint16_t verticalBlankingMaxStretchPerFrame;
    uint16_t verticalBlankingMaxShrinkPerFrame;
    uint8_t reserved2b[0x06];
    AGDCStreamAddress_t streamAddr;
    uint32_t streamState;
};
static_assert(sizeof(AGDCLinkConfig_t) == 0xb0, "AGDCLinkConfig_t size mismatch");
static_assert(offsetof(AGDCLinkConfig_t, verticalBlankingExtension) == 0x88, "AGDCLinkConfig_t vbe offset mismatch");
static_assert(offsetof(AGDCLinkConfig_t, pixelEncoding) == 0x8c, "AGDCLinkConfig_t encoding offset mismatch");
static_assert(offsetof(AGDCLinkConfig_t, verticalBlankingMaxStretchPerFrame) == 0x9a,
              "AGDCLinkConfig_t vrr stretch offset mismatch");
static_assert(offsetof(AGDCLinkConfig_t, verticalBlankingMaxShrinkPerFrame) == 0x9c,
              "AGDCLinkConfig_t vrr shrink offset mismatch");
static_assert(offsetof(AGDCLinkConfig_t, streamAddr) == 0xa4, "AGDCLinkConfig_t streamAddr offset mismatch");

struct __attribute__((packed)) AGDCFBGetExtendedCapability_t {
    uint32_t fbIndex;
    uint32_t capType;
    uint32_t count;
    uint8_t entries[8][0x32c];
};
static_assert(sizeof(AGDCFBGetExtendedCapability_t) == 0x196c, "AGDCFBGetExtendedCapability_t size mismatch");

struct __attribute__((packed)) AGDCPortStatus_t {
    AGDCStreamAddress_t addr;
    uint32_t status;
};
static_assert(sizeof(AGDCPortStatus_t) == 0x0c, "AGDCPortStatus_t size mismatch");

struct __attribute__((packed)) AGDCDPLinkConfig_t {
    uint16_t version;
    uint8_t curLinkRate;
    uint8_t reserved0[8];
    uint8_t curLaneCount;
    uint8_t reserved1[4];
    uint8_t maxLinkRate;
    uint8_t maxLaneCount;
    uint8_t reserved2[6];
    uint8_t maxBpcMask;
    uint8_t reserved3[2];
    uint8_t active;
};
static_assert(sizeof(AGDCDPLinkConfig_t) == 0x1c, "AGDCDPLinkConfig_t size mismatch");

struct __attribute__((packed)) AGDCDPStreamConfig_t {
    AGDCStreamAddress_t addr;
    AGDCDPLinkConfig_t link;
};
static_assert(sizeof(AGDCDPStreamConfig_t) == 0x24, "AGDCDPStreamConfig_t size mismatch");

struct __attribute__((packed)) AGDCFBDPLinkConfig_t {
    uint32_t fbIndex;
    AGDCDPLinkConfig_t link;
};
static_assert(sizeof(AGDCFBDPLinkConfig_t) == 0x20, "AGDCFBDPLinkConfig_t size mismatch");

struct __attribute__((packed)) AGDCFBSDPPacket_t {
    uint32_t type;
    uint32_t fbIndex;
    uint8_t payload[12];
};
static_assert(sizeof(AGDCFBSDPPacket_t) == 0x14, "AGDCFBSDPPacket_t size mismatch");

struct __attribute__((packed)) AGDCPortCapability_t {
    AGDCStreamAddress_t addr;
    uint32_t flags;
    uint32_t flags2;
    uint8_t reserved[0x20];
};
static_assert(sizeof(AGDCPortCapability_t) == 0x30, "AGDCPortCapability_t size mismatch");

struct __attribute__((packed)) AGDCCallbackCapabilityFlags_t {
    uint32_t flags;
};
static_assert(sizeof(AGDCCallbackCapabilityFlags_t) == 0x04, "AGDCCallbackCapabilityFlags_t size mismatch");

struct __attribute__((packed)) AGDCPortEnable_t {
    AGDCStreamAddress_t addr;
    uint32_t enabled;
};
static_assert(sizeof(AGDCPortEnable_t) == 0x0c, "AGDCPortEnable_t size mismatch");

struct __attribute__((packed)) AGDCPortEnabledFeature_t {
    AGDCStreamAddress_t addr;
    uint32_t featureFlags;
    uint8_t reserved[0x20];
};
static_assert(sizeof(AGDCPortEnabledFeature_t) == 0x2c, "AGDCPortEnabledFeature_t size mismatch");

struct __attribute__((packed)) AGDCStreamSetState_t {
    AGDCStreamAddress_t addr;
    uint32_t state;
};
static_assert(sizeof(AGDCStreamSetState_t) == 0x0c, "AGDCStreamSetState_t size mismatch");

struct __attribute__((packed)) AGDCVrrCapability_t {
    uint32_t vrrCapFlags;
    uint8_t reserved[0x40];
};
static_assert(sizeof(AGDCVrrCapability_t) == 0x44, "AGDCVrrCapability_t size mismatch");

struct __attribute__((packed)) AGDCStreamAssociate_t {
    uint32_t fbIndex;
    AGDCStreamAddress_t addr;
};
static_assert(sizeof(AGDCStreamAssociate_t) == 0x0c, "AGDCStreamAssociate_t size mismatch");

struct __attribute__((packed)) AGDCStreamGetEDID_t {
    AGDCStreamAddress_t addr;
    uint32_t blockIndex;
    uint8_t edid[128];
    uint32_t status;
};
static_assert(sizeof(AGDCStreamGetEDID_t) == 0x90, "AGDCStreamGetEDID_t size mismatch");

class NVDC : public AppleGraphicsDeviceControl {
    OSDeclareDefaultStructors(NVDC);
    typedef AppleGraphicsDeviceControl super;

private:
    NVRMOpenAdapter *_adapter = nullptr;
    uint32_t _controllerEnabled = 1U;

    __attribute__((noinline)) IOReturn handleVendorInfo(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleGPUCapability(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleLinkConfig(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleExtendedCapability(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handlePortStatus(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleCallbackCapabilities(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handlePortEnableStatus(void *inOutBuf, unsigned long *inOutSize, bool isSet);
    __attribute__((noinline)) IOReturn handlePortCapability(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handlePortEnabledFeature(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleDPStreamConfig(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleFBDPLinkConfig(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleSDPPacket(void *inOutBuf, unsigned long bufSize);
    __attribute__((noinline)) IOReturn handleVrrCapability(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleStreamAssociate(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleStreamGetEDID(void *outBuf, unsigned long *outSize);
    __attribute__((noinline)) IOReturn handleStreamState(void *inOutBuf, unsigned long *inOutSize, bool isSet);

public:
    static NVDC *withAdapter(NVRMOpenAdapter *adapter);

    virtual bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void free() APPLE_KEXT_OVERRIDE;

    using AppleGraphicsDeviceControl::vendor_doDeviceAttribute;
    virtual IOReturn vendor_doDeviceAttribute(uint32_t attribute,
                                              unsigned long *inBuf,
                                              unsigned long inSize,
                                              unsigned long *outBuf,
                                              unsigned long *outSize,
                                              IOExternalMethodArguments *args) APPLE_KEXT_OVERRIDE;
};

#endif
