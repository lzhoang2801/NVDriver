//
// ioaccel_types.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_ioaccel_types_hpp
#define nvgeforce_ioaccel_types_hpp

#include <stdint.h>
#include <libkern/OSBase.h>
#include <libkern/c++/OSObject.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/graphics/IOAccelerator.h>
#include <IOKit/graphics/IOFramebuffer.h>

#ifndef APPLE_KEXT_OVERRIDE
#define APPLE_KEXT_OVERRIDE override
#endif

class IOSurface : public OSObject {
public:
    size_t getWidth() const;
    size_t getHeight() const;
    uint32_t getPixelFormat() const;
    uint32_t getPlaneCount() const;
    uint32_t getBytesPerElement() const;
    uint32_t getElementWidth() const;
    uint32_t getElementHeight() const;
    size_t getAllocSize() const;
    size_t getClientAlignedOffset() const;
    size_t getPlaneSize(unsigned int plane) const;
    size_t getPlaneWidth(unsigned int plane) const;
    size_t getPlaneHeight(unsigned int plane) const;
    size_t getPlaneBytesPerElement(unsigned int plane) const;
    size_t getPlaneBytesPerRow(unsigned int plane) const;
    size_t getPlaneOffset(unsigned int plane) const;
    bool isSysMemOnly() const;
    bool isDisplayable() const;
    uint32_t getSurfaceID() const;
    IOMemoryDescriptor *getMemoryDescriptor() const;
    IOReturn lockSurface(unsigned int options, unsigned int *seed);
    IOReturn unlockSurface(unsigned int options, unsigned int *seed);
};

class IOSurfaceRoot : public IOService {
public:
    IOSurface *lookupSurface(unsigned int surfaceID, task_t task);
};

class IOGraphicsAccelerator2;
class IOAccelSubmitter2;
class IOAccelCommandQueue;
class IOAccelChannel2;
class IOAccelFIFOChannel2;
class IOAccelEventMachine2;
class IOAccelEventMachineFast2;
class IOAccelFenceMachine;
class IOAccelEventFence;
class IOAccelBlockFence;
class IOAccelBlockFencePort2;
class IOAccelDisplayMachine;
class IOAccelDisplayPipe;
class IOAccelDisplayPipeTransaction2;
class IOAccelDisplayPipeGammaTable2;
class IOAccelShared2;
class IOAccelSharedUserClient2;
class IOAccelResource2;
class IOAccelMemory;
class IOAccelSysMemory;
class IOAccelVidMemory;
class IOAccelMemoryMap;
class IOAccelTask;
class IOAccelContext2;
class IOAccelVideoContext2;
class IOAccelSurface;
class IOAccelDevice2;
class IOAccelSegmentResourceList;
class IOAccelStatistics2;

struct APPLE_KEXT_OVERRIDE;
struct Fn;
struct IOAccel2DContext2;
struct IOAccelAllocationInfo;
struct IOAccelCLContext2;
struct IOAccelClientSharedRO;
struct IOAccelClientSharedRW;
struct IOAccelCommandDescriptor;
struct IOAccelCommandStreamInfo;
struct IOAccelConfig;
struct IOAccelContextConfig;
struct IOAccelContextGetDataBufferIn;
struct IOAccelContextGetDataBufferOut;
struct IOAccelDeviceRegion;
struct IOAccelDeviceShmem;
struct IOAccelDisplayPipeScaler;
struct IOAccelDrawable2;
struct IOAccelEventQueue;
struct IOAccelGLContext2;
struct IOAccelGetResourceInfoReturnData;
struct IOAccelNewResourceArgs;
struct IOAccelRemoteMemory;
struct IOAccelResourcePrivate;
struct IOAccelSegmentResourceListHeader;
struct IOAccelSidebandBufferHeader;
struct IORangeAllocator;
struct IOSleep;
struct OSSet;

enum IOAccelStereoMode : int32_t { IOAccelStereoMode_Default = 0 };
enum eIOAccelCommandQueuePriority : int32_t { eIOAccelCommandQueuePriority_Default = 0 };
enum eIOAccelSurfaceShapeBits : int32_t { eIOAccelSurfaceShapeBits_Default = 0 };
enum eLockType : int32_t { eLockType_Default = 0 };

struct IOAccelKernelCommand {
    uint32_t type; // < 0x10000: family, >= 0x10000: vendor-private
    uint32_t size; // total bytes including header (>= 8, 4-byte aligned)
};
static_assert(sizeof(IOAccelKernelCommand) == 8, "IOAccelKernelCommand must be 8 bytes");

// Fixed 8-slot hardware stamp vector; unused slots carry stampIndex == -1.
static constexpr uint32_t kIOAccelEventMaxEntries = 8U;

struct IOAccelEventEntry {
    int32_t stampIndex;
    uint32_t targetStamp;
};
static_assert(sizeof(IOAccelEventEntry) == 8, "IOAccelEventEntry must be 8 bytes");

struct IOAccelEvent {
    IOAccelEventEntry entries[kIOAccelEventMaxEntries];
};
static_assert(sizeof(IOAccelEvent) == 64, "IOAccelEvent must be 64 bytes");

struct IOAccelDisplayPipeVRRTimeStampInfo {
    uint64_t samples[5];
};
static_assert(sizeof(IOAccelDisplayPipeVRRTimeStampInfo) == 40, "IOAccelDisplayPipeVRRTimeStampInfo size mismatch");

struct vendevtCommandRec {
    uint32_t value;
    int32_t stampIndex;
};

struct vendevtBarrierEntry {
    int32_t stampIndex;
    uint32_t value;
};

struct vendevtBarrierRec {
    uint32_t count;
    vendevtBarrierEntry entries[8];
};

#endif
