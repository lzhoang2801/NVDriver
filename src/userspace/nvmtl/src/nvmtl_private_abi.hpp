//
// nvmtl_private_abi.hpp
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_PRIVATE_ABI_HPP
#define NVMTL_PRIVATE_ABI_HPP

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

static inline bool nvmtl_optional_flag(id object, SEL selector) {
    return [object respondsToSelector:selector] && reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(object, selector);
}

typedef struct __IOAccelDevice *IOAccelDeviceRef;
typedef struct __IOAccelShared *IOAccelSharedRef;
typedef struct __IOAccelCommandQueue *IOAccelCommandQueueRef;
typedef struct __IOAccelResource *IOAccelResourceRef;
typedef struct MTLIOAccelCommandBufferStorage MTLIOAccelCommandBufferStorage;

// Matches IOAccelSharedUserClient2::new_resource (minimum 0x68 bytes).
typedef struct IOAccelNewResourceData {
    uint32_t type;          // +0x00 (0x40 = buffer/sysmem, 0x82 = IOSurface)
    uint32_t cache_mode;    // +0x04
    uint16_t plane_width;   // +0x08
    uint16_t plane_height;  // +0x0A
    uint32_t plane_pitch;   // +0x0C
    uint32_t pad10[4];      // +0x10..+0x1F
    uint8_t version_tag;    // +0x20 (must be 1 or 6)
    uint8_t pad21[3];       // +0x21..+0x23
    uint32_t flags;         // +0x24
    uint64_t alignment;     // +0x28
    uint64_t map_address;   // +0x30
    uint64_t map_length;    // +0x38
    uint32_t surface_id;    // +0x40
    uint32_t surface_plane; // +0x44
    uint64_t surface_flags; // +0x48
    uint64_t virtual_size;  // +0x50
    uint64_t resident_size; // +0x58
    uint64_t extra;         // +0x60
} IOAccelNewResourceData;

typedef struct IOAccelNewResourceArgs {
    IOAccelNewResourceData data;
} IOAccelNewResourceArgs;

static_assert(sizeof(IOAccelNewResourceArgs) == 0x68, "IOAccelNewResourceArgs must be 0x68 bytes");

static constexpr uint32_t kNVGpfifoOptionalZcull = 1u << 1;
static constexpr uint32_t kNVResArgsMagic = 0x4E565231u;
static constexpr uint32_t kNVResFlagBar1CpuVisible = (1u << 0);
static constexpr uint32_t kNVResFlagCompressed = (1u << 1);
static constexpr uint32_t kNVResFlagLinearShadow = (1u << 2);
static constexpr uint32_t kNVResFlagDepthZ16 = (1u << 3);
static constexpr uint32_t kNVResFlagDepthZ24S8 = (1u << 4);
static constexpr uint32_t kNVResFlagDepthZ32F = (1u << 5);
static constexpr uint32_t kNVResFlagDepthZ32FS8 = (1u << 6);
static constexpr uint32_t kNVResFlagStencilS8 = (1u << 7);
static constexpr uint32_t kNVResFlagStatusPage = (1u << 8);
static constexpr uint32_t kNVResFlagBlockLinear = (1u << 10);
static constexpr uint32_t kNVResFlagManagedConstants = (1u << 13);

static constexpr uint32_t kNVStatusPageMagic = 0x4E565350u;
static constexpr uint32_t kNVStatusPageVersion = 1u;

typedef struct NVSharedStatusPage {
    uint32_t magic;
    uint32_t version;
    uint32_t channelResetGen;
    uint32_t reservedDisplayMask;
    uint32_t ptimerSeq;
    uint32_t pmResumeGen;
    uint64_t ptimerCalibHostNs;
    uint64_t ptimerCalibGpuNs;
} NVSharedStatusPage;
static_assert(sizeof(NVSharedStatusPage) == 40u, "NVSharedStatusPage must be 40 bytes");

typedef struct NVAccelNewResourceArgs {
    IOAccelNewResourceArgs base;
    uint32_t nvMagic;
    uint32_t nvFlags;
    uint64_t nvReserved;
} NVAccelNewResourceArgs;
static_assert(sizeof(NVAccelNewResourceArgs) == 0x78, "NVAccelNewResourceArgs must be 0x78 bytes");

typedef struct NVTexLinearLevelInfo {
    uint64_t tiledOffsetBytes;
    uint64_t linearOffsetBytes;
    uint32_t tiledRowStrideBytes;
    uint32_t linearRowPitch;
    uint32_t linearSliceStrideBytes;
    uint16_t widthEl;
    uint16_t heightEl;
    uint16_t depthEl;
    uint8_t yLog2;
    uint8_t zLog2;
    uint8_t blackwellGobKind;
    uint8_t reserved[3];
} NVTexLinearLevelInfo;
static_assert(sizeof(NVTexLinearLevelInfo) == 40u, "NVTexLinearLevelInfo must be 40 bytes");

typedef struct NVTexLinearShadowInfo {
    uint64_t tiledArrayStrideBytes;
    uint64_t linearSliceStrideBytes;
    uint32_t bpp;
    uint16_t mipLevels;
    uint16_t arrayLen;
    uint8_t blockWidth;
    uint8_t blockHeight;
    uint8_t is3D;
    uint8_t reserved;
    uint32_t reserved2;
    NVTexLinearLevelInfo levels[16];
} NVTexLinearShadowInfo;
static_assert(sizeof(NVTexLinearShadowInfo) == 672u, "NVTexLinearShadowInfo must be 672 bytes");

typedef struct NVAccelNewTextureResourceArgs {
    NVAccelNewResourceArgs header;
    NVTexLinearShadowInfo linearShadow;
} NVAccelNewTextureResourceArgs;
static_assert(sizeof(NVAccelNewTextureResourceArgs) == 792u, "NVAccelNewTextureResourceArgs must be 792 bytes");

static constexpr uint32_t kNVResInfoMagic = 0x4E564931u;
static constexpr uint32_t kNVResInfoFlagBar1Mapped = (1u << 0);
static constexpr uint32_t kNVResInfoFlagCompressed = (1u << 1);
static constexpr uint32_t kNVResInfoFlagVram = (1u << 2);
static constexpr uint32_t kNVResInfoFlagBlockLinear = (1u << 3);
static constexpr uint32_t kNVResInfoFlagStatusMapped = (1u << 4);
static constexpr uint32_t kNVResInfoFlagPteVerified = (1u << 5);
static constexpr uint32_t kNVResInfoFlagPitchLinear = (1u << 6);

static constexpr uint32_t kNVDirtyVendorTexRectBase = 0x10000000u;

enum NVSurfaceInfoWord : unsigned {
    kNVSurfaceTilePitch,
    kNVSurfaceGeometry,
    kNVSurfaceWidth,
    kNVSurfaceHeight,
    kNVSurfaceLinearPitch,
    kNVSurfaceInfoWords
};

struct NVSurfaceGeometry {
    uint8_t yLog2;
    uint8_t zLog2;
    uint8_t gobKind;
    uint8_t bytesPerPixel;
};
static_assert(sizeof(NVSurfaceGeometry) == sizeof(uint32_t));

typedef struct NVResourceInfoReturn {
    uint32_t magic;
    uint32_t flags;
    uint64_t bar1UserVa;
    uint64_t sizeBytes;
    uint32_t pteKind;
    uint32_t reserved[kNVSurfaceInfoWords];
} NVResourceInfoReturn;
static_assert(sizeof(NVResourceInfoReturn) == 0x30, "NVResourceInfoReturn must be 0x30 bytes");

// Matches IOAccelerator.framework IOAccelResourceInfo passed by value to IOAccelResourceListAddResource*.
typedef struct NVIOAccelResourceInfo {
    IOSurfaceRef iosurface;
    uint64_t resourceSize : 56;
    uint64_t iosurfaceField : 7;
    uint64_t isRemote : 1;
    uint32_t resourceID;
    uint32_t reserved;
} NVIOAccelResourceInfo;
static_assert(sizeof(NVIOAccelResourceInfo) == 0x18, "NVIOAccelResourceInfo must be 0x18 bytes");
static_assert(offsetof(NVIOAccelResourceInfo, resourceID) == 0x10,
              "NVIOAccelResourceInfo::resourceID must be at +0x10");

typedef void (*NVMTLStorageBeginSegFn)(MTLIOAccelCommandBufferStorage *, void *);
typedef void (*NVMTLStorageEndSegFn)(MTLIOAccelCommandBufferStorage *);
typedef void (*NVMTLStorageGrowKCmdFn)(MTLIOAccelCommandBufferStorage *, uint32_t);
typedef int32_t (*NVIOAccelResListAddFn)(void *, const NVIOAccelResourceInfo *, uint32_t);
typedef void (*NVIOAccelSharedSetupDirtyRingFn)(IOAccelSharedRef);
typedef void (*NVIOAccelSharedFlushDirtyRingFn)(IOAccelSharedRef, uint32_t);
typedef uint32_t (*NVIOAccelResDirtyBufFn)(IOAccelResourceRef, uint64_t, uint64_t);
typedef uint32_t (*NVIOAccelResDirtyFaceLvlsFn)(IOAccelResourceRef, uint32_t, uint32_t);
typedef uint32_t (*NVIOAccelResDirtyVendorFn)(IOAccelResourceRef, uint32_t, uint64_t);
typedef bool (*NVIOAccelResGetInfoFn)(IOAccelResourceRef, void *, size_t);

struct NVMTLDynamicABI {
    NVMTLStorageBeginSegFn beginSegment;
    NVMTLStorageEndSegFn endSegment;
    NVMTLStorageGrowKCmdFn growKernelCommandBuffer;

    NVIOAccelResListAddFn resourceListAddResource;
    NVIOAccelResListAddFn resourceListAddResourceNoThreshold;
    NVIOAccelSharedSetupDirtyRingFn sharedSetupDirtyRing;
    NVIOAccelSharedFlushDirtyRingFn sharedFlushDirtyRing;
    NVIOAccelResDirtyBufFn resourceDirtyBufferRange;
    NVIOAccelResDirtyFaceLvlsFn resourceDirtyFaceLevels;
    NVIOAccelResDirtyVendorFn resourceDirtyVendorCommand;
    NVIOAccelResGetInfoFn resourceGetInfo;

    ptrdiff_t ivarSegmentByteThreshold;
    ptrdiff_t ivarLimitsMaxComputeTgMem;
    ptrdiff_t ivarHeapResource;
    bool initialized;
};

// Avoids NSGetSizeAndAlignment, which throws on ObjC bitfield encodings.
static inline ptrdiff_t nvmtl_find_limits_u32_field(const char *enc, const char *fieldName) {
    if (!enc || !fieldName || *enc != '{') {
        return -1;
    }
    const char *p = strchr(enc, '=');
    if (!p) {
        return -1;
    }
    ++p;
    const size_t targetLen = strlen(fieldName);
    size_t offset = 0u;
    while (*p && *p != '}') {
        if (*p != '"') {
            return -1;
        }
        const char *nameStart = ++p;
        const char *nameEnd = strchr(nameStart, '"');
        if (!nameEnd) {
            return -1;
        }
        p = nameEnd + 1;
        while (*p == 'r' || *p == 'n' || *p == 'N' || *p == 'o' || *p == 'O' || *p == 'R' || *p == 'V' || *p == 'A') {
            ++p;
        }
        size_t sz = 0u;
        size_t al = 0u;
        const char code = *p;
        switch (code) {
        case 'c':
        case 'C':
        case 'B':
            sz = al = 1u;
            ++p;
            break;
        case 's':
        case 'S':
            sz = al = 2u;
            ++p;
            break;
        case 'i':
        case 'I':
        case 'l':
        case 'L':
        case 'f':
            sz = al = 4u;
            ++p;
            break;
        case 'q':
        case 'Q':
        case 'd':
        case '*':
        case '#':
        case ':':
            sz = al = 8u;
            ++p;
            break;
        default:
            return -1;
        }
        if (offset > SIZE_MAX - (al - 1u)) {
            return -1;
        }
        offset = (offset + al - 1u) & ~(al - 1u);
        if (static_cast<size_t>(nameEnd - nameStart) == targetLen &&
            memcmp(nameStart, fieldName, targetLen) == 0 &&
            sz == sizeof(uint32_t) &&
            code == 'I' &&
            offset <= static_cast<size_t>(PTRDIFF_MAX)) {
            return static_cast<ptrdiff_t>(offset);
        }
        if (offset > SIZE_MAX - sz) {
            return -1;
        }
        offset += sz;
    }
    return -1;
}

static inline const NVMTLDynamicABI *nvmtl_get_abi(void) {
    static NVMTLDynamicABI gAbi {};
    static dispatch_once_t gOnce;
    dispatch_once(&gOnce, ^{
        void *ioa =
            dlopen("/System/Library/PrivateFrameworks/IOAccelerator.framework/IOAccelerator", RTLD_LAZY | RTLD_LOCAL);
        void *symScope = RTLD_DEFAULT;

        gAbi.beginSegment =
            reinterpret_cast<NVMTLStorageBeginSegFn>(dlsym(symScope, "MTLIOAccelCommandBufferStorageBeginSegment"));
        gAbi.endSegment =
            reinterpret_cast<NVMTLStorageEndSegFn>(dlsym(symScope, "MTLIOAccelCommandBufferStorageEndSegment"));
        gAbi.growKernelCommandBuffer = reinterpret_cast<NVMTLStorageGrowKCmdFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGrowKernelCommandBuffer"));

        void *ioaScope = ioa ? ioa : symScope;
        gAbi.resourceListAddResource =
            reinterpret_cast<NVIOAccelResListAddFn>(dlsym(ioaScope, "IOAccelResourceListAddResource"));
        gAbi.resourceListAddResourceNoThreshold =
            reinterpret_cast<NVIOAccelResListAddFn>(dlsym(ioaScope, "IOAccelResourceListAddResourceNoThreshold"));
        gAbi.sharedSetupDirtyRing =
            reinterpret_cast<NVIOAccelSharedSetupDirtyRingFn>(dlsym(ioaScope, "IOAccelSharedSetupDirtyRing"));
        gAbi.sharedFlushDirtyRing =
            reinterpret_cast<NVIOAccelSharedFlushDirtyRingFn>(dlsym(ioaScope, "IOAccelSharedFlushDirtyRing"));
        gAbi.resourceDirtyBufferRange =
            reinterpret_cast<NVIOAccelResDirtyBufFn>(dlsym(ioaScope, "IOAccelResourceDirtyBufferRange"));
        gAbi.resourceDirtyFaceLevels =
            reinterpret_cast<NVIOAccelResDirtyFaceLvlsFn>(dlsym(ioaScope, "IOAccelResourceDirtyFaceLevels"));
        gAbi.resourceDirtyVendorCommand =
            reinterpret_cast<NVIOAccelResDirtyVendorFn>(dlsym(ioaScope, "IOAccelResourceDirtyVendorCommand"));
        gAbi.resourceGetInfo = reinterpret_cast<NVIOAccelResGetInfoFn>(dlsym(ioaScope, "IOAccelResourceGetInfo"));

        gAbi.ivarSegmentByteThreshold = -1;
        gAbi.ivarLimitsMaxComputeTgMem = -1;
        gAbi.ivarHeapResource = -1;

        Class clsDev = objc_lookUpClass("MTLIOAccelDevice");
        if (clsDev) {
            Ivar ivt = class_getInstanceVariable(clsDev, "_segmentByteThreshold");
            if (ivt) {
                gAbi.ivarSegmentByteThreshold = ivar_getOffset(ivt);
            }
        }
        Class clsBaseDev = objc_lookUpClass("_MTLDevice");
        if (clsBaseDev) {
            Ivar ivl = class_getInstanceVariable(clsBaseDev, "_limits");
            if (ivl) {
                const ptrdiff_t fieldOff =
                    nvmtl_find_limits_u32_field(ivar_getTypeEncoding(ivl), "maxComputeThreadgroupMemory");
                if (fieldOff >= 0) {
                    gAbi.ivarLimitsMaxComputeTgMem = ivar_getOffset(ivl) + fieldOff;
                }
            }
        }
        Class clsHeap = objc_lookUpClass("MTLIOAccelHeap");
        if (clsHeap) {
            Ivar iv = class_getInstanceVariable(clsHeap, "_resource");
            if (iv) {
                gAbi.ivarHeapResource = ivar_getOffset(iv);
            }
        }
        gAbi.initialized = true;
    });
    return &gAbi;
}

@interface MTLIOAccelDevice : NSObject
@property(readonly) BOOL requiresRaytracingEmulation;
@property(readonly) BOOL supportsRaytracing;
- (nullable instancetype)initWithAcceleratorPort:(io_service_t)acceleratorPort;
- (BOOL)isHeadless;
- (BOOL)isRemovable;
- (IOAccelDeviceRef)deviceRef;
- (IOAccelSharedRef)sharedRef;
- (uint64_t)registryID;
- (NSString *)name;
- (void)initLimits;
- (NSUInteger)minConstantBufferAlignmentBytes;
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments;
- (NSUInteger)maxBufferLength;
- (NSUInteger)currentAllocatedSize;
- (uint64_t)recommendedMaxWorkingSetSize;
- (void)setDeviceProfile:(uint32_t)profile;
- (unsigned long long)featureProfile;
- (nullable id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                                        options:(nullable MTLCompileOptions *)options
                                          error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLLibrary>)newDefaultLibrary;
- (nullable id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLFence>)newFence;
@end

@interface MTLBufferDescriptor : NSObject
@property(nonatomic) NSUInteger length;
@property(nonatomic) MTLResourceOptions resourceOptions;
@property(nonatomic, nullable) void *contents;
@property(nonatomic) BOOL noCopy;
@property(nonatomic, copy, nullable) void (^deallocator)(void *, NSUInteger);
@property(nonatomic, nullable) IOSurfaceRef iosurface;
@end

@interface MTLIOAccelCommandQueue : NSObject
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                  maxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLCommandQueueDescriptor *)descriptor API_AVAILABLE(macos(15.0));
- (void)commandBufferDidComplete:(id)buffer
                       startTime:(unsigned long long)startTime
                  completionTime:(unsigned long long)completionTime
                           error:(nullable NSError *)error;
- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

enum class NVMTLSegmentProvider : uint8_t { None, ObjectiveC, Storage };

static inline NVMTLSegmentProvider nvmtl_segment_provider(bool begin, bool end, const NVMTLDynamicABI &abi) {
    if (begin && end)
        return NVMTLSegmentProvider::ObjectiveC;
    return abi.beginSegment && abi.endSegment ? NVMTLSegmentProvider::Storage : NVMTLSegmentProvider::None;
}

@interface MTLIOAccelCommandBuffer : NSObject
- (nullable instancetype)initWithQueue:(MTLIOAccelCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode;
- (BOOL)synchronousDebugMode;
- (MTLCommandBufferStatus)status;
- (nullable NSError *)error;
- (void)commit;
- (void)commitAndReset;
- (void)enqueue;
- (BOOL)commitAndWaitUntilSubmitted;
- (void)commitAndHold;
- (void)commitWithDeadline:(uint64_t)deadline;
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline;
- (void)addSynchronizationNotification:(BOOL (^)(id, const void *))notification;
- (void)addPurgedResource:(id)resource;
- (void)addPurgedHeap:(id)heap;
- (void)setProtectionOptions:(NSUInteger)options;
- (void)_debugBytes:(const char *)bytes length:(NSUInteger)length output_type:(unsigned int)type;
- (void)encodeSubmitSleepMS:(unsigned int)milliseconds;
- (void)setSegmentListLockedPeerIndex:(unsigned int)index;
- (void)_encodePurgedResources;
- (void)kernelCommandCollectTimeStamp;
- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder;
- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:
    (MTLAccelerationStructurePassDescriptor *)descriptor;
- (nullable id<MTLBlitCommandEncoder>)progressTrackingBlitCommandEncoder;
- (nullable id<MTLComputeCommandEncoder>)progressTrackingComputeCommandEncoder;
- (nullable id<MTLRenderCommandEncoder>)progressTrackingRenderCommandEncoder;
- (void)commitEncoder;
- (BOOL)isProfilingEnabled;
- (void)presentDrawable:(id<MTLDrawable>)drawable;
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time;
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration;
- (void)presentDrawable:(id<MTLDrawable>)drawable options:(nullable id)options;
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout;
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event;
- (void)waitUntilScheduled;
- (void)waitUntilCompleted;
- (void)addScheduledHandler:(MTLCommandBufferHandler)block;
- (void)addCompletedHandler:(MTLCommandBufferHandler)block;
- (void)didScheduleWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error;
- (void)didCompleteWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error;
- (void)pushDebugGroup:(NSString *)string;
- (void)popDebugGroup;
- (void)setCurrentCommandEncoder:(nullable id)encoder;
- (void)getCurrentKernelCommandBufferStart:(void *_Nullable *_Nullable)start
                                   current:(void *_Nullable *_Nullable)current
                                       end:(void *_Nullable *_Nullable)end;
- (void)getCurrentKernelCommandBufferPointer:(void *_Nullable *_Nullable)current end:(void *_Nullable *_Nullable)end;
- (void)setCurrentKernelCommandBufferPointer:(void *)current;
- (nullable void *)_reserveKernelCommandBufferSpace:(NSUInteger)size;
- (void)growKernelCommandBuffer:(NSUInteger)size;
- (nullable const void *)getSegmentListHeader;
- (void)beginSegment:(void *)kernelCommandPtr;
- (void)endCurrentSegment;
- (nullable void *)akResourceList;
- (nullable void *)akPrivateResourceList;
- (nullable void *)ioAccelResourceList;
- (nullable MTLIOAccelCommandBufferStorage *)commandBufferStorage;
@property(readonly) id device;
@property(readonly) id commandQueue;
@property(nullable, copy) NSString *label;
@end

@interface MTLIOAccelResource : NSObject
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                                options:(MTLResourceOptions)options
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable instancetype)initWithResource:(MTLIOAccelResource *)resource;
- (IOAccelResourceRef)resourceRef;
- (nullable void *)virtualAddress;
- (uint64_t)gpuAddress;
- (NSUInteger)allocatedSize;
- (uint64_t)resourceSize;
- (uint32_t)resourceID;
- (nullable IOSurfaceRef)iosurface;
- (BOOL)isWriteComplete;
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@property(readonly) MTLStorageMode storageMode;
@property(readonly) MTLCPUCacheMode cpuCacheMode;
@property(readonly) MTLHazardTrackingMode hazardTrackingMode;
@property(readonly) MTLResourceOptions resourceOptions;
@end

@interface MTLIOAccelBuffer : MTLIOAccelResource
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                                pointer:(nullable void *)pointer
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                             sysMemSize:(NSUInteger)sysMemSize
                             vidMemSize:(NSUInteger)vidMemSize
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                              iosurface:(IOSurfaceRef)iosurface
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable instancetype)initWithHeap:(id)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length;
- (nullable instancetype)initStandinWithDevice:(MTLIOAccelDevice *)device
                                   bytesNoCopy:(nullable void *)pointer
                                        length:(NSUInteger)length
                                   deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable void *)contents;
- (NSUInteger)length;
- (void)didModifyRange:(NSRange)range;
@end

@interface MTLIOAccelTexture : MTLIOAccelResource
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                             sysMemSize:(NSUInteger)sysMemSize
                         sysMemRowBytes:(NSUInteger)sysMemRowBytes
                             vidMemSize:(NSUInteger)vidMemSize
                         vidMemRowBytes:(NSUInteger)vidMemRowBytes
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                  plane:(NSUInteger)plane
                                  field:(NSUInteger)field
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable instancetype)initWithTexture:(MTLIOAccelTexture *)texture
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             textureType:(MTLTextureType)textureType
                                  levels:(NSRange)levelRange
                                  slices:(NSRange)sliceRange
                                 swizzle:(MTLTextureSwizzleChannels)swizzle;
- (nullable instancetype)initWithBuffer:(MTLIOAccelBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                           sysMemOffset:(NSUInteger)sysMemOffset
                         sysMemRowBytes:(NSUInteger)sysMemRowBytes
                             vidMemSize:(NSUInteger)vidMemSize
                         vidMemRowBytes:(NSUInteger)vidMemRowBytes
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize
                        isStrideTexture:(BOOL)isStrideTexture;
- (nullable instancetype)initWithHeap:(id)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(MTLIOAccelDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor;
@property(readonly) MTLTextureType textureType;
@property(readonly) MTLPixelFormat pixelFormat;
@property(readonly) NSUInteger width;
@property(readonly) NSUInteger height;
@property(readonly) NSUInteger depth;
@property(readonly) NSUInteger mipmapLevelCount;
@property(readonly) NSUInteger sampleCount;
@property(readonly) NSUInteger arrayLength;
@property(readonly) MTLTextureUsage usage;
@property(readonly, nullable) IOSurfaceRef iosurface;
@property(readonly) NSUInteger iosurfacePlane;
@property(readonly, nullable) id buffer;
@property(readonly) NSUInteger bufferOffset;
@property(readonly) NSUInteger bufferBytesPerRow;
@property(readonly, nullable) id parentTexture;
@property(readonly) NSUInteger parentRelativeLevel;
@property(readonly) NSUInteger parentRelativeSlice;
@end

@interface MTLIOAccelRenderCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor;
- (void)pushDebugGroup:(NSString *)string;
- (void)popDebugGroup;
- (void)insertDebugSignpost:(NSString *)string;
- (void)endEncoding;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

@interface MTLIOAccelParallelRenderCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer
                          renderPassDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor;
- (void)endEncoding;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

@interface MTLIOAccelComputeCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer;
- (void)endEncoding;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

@interface MTLIOAccelBlitCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer;
- (void)endEncoding;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

@interface _MTLSamplerState : NSObject
- (nullable instancetype)initWithDevice:(id)device samplerDescriptor:(MTLSamplerDescriptor *)descriptor;
@property(readonly) id device;
@property(nullable, readonly) NSString *label;
@end

@interface _MTLDepthStencilState : NSObject
- (nullable instancetype)initWithDevice:(id)device depthStencilDescriptor:(MTLDepthStencilDescriptor *)descriptor;
@property(readonly) id device;
@property(nullable, readonly) NSString *label;
@end

@interface _MTLRenderPipelineState : NSObject
- (nullable instancetype)initWithDevice:(id)device pipelineStateDescriptor:(MTLRenderPipelineDescriptor *)descriptor;
- (nullable instancetype)initWithDevice:(id)device
      meshRenderPipelineStateDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
             objectThreadExecutionWidth:(NSUInteger)objectThreadExecutionWidth
               meshThreadExecutionWidth:(NSUInteger)meshThreadExecutionWidth
        maxTotalThreadgroupsPerMeshGrid:(NSUInteger)maxTotalThreadgroupsPerMeshGrid;
@property(readonly) id device;
@property(nullable, readonly) NSString *label;
@end

@interface _MTLComputePipelineState : NSObject
- (nullable instancetype)initWithDevice:(id)device pipelineStateDescriptor:(MTLComputePipelineDescriptor *)descriptor;
@property(readonly) id device;
@property(nullable, readonly) NSString *label;
@end

@interface _MTLHeap : NSObject
- (nullable instancetype)initWithType:(MTLHeapType)type options:(MTLResourceOptions)options;
@property(nullable, copy) NSString *label;
@property(readonly) MTLStorageMode storageMode;
@property(readonly) MTLCPUCacheMode cpuCacheMode;
@property(readonly) MTLHazardTrackingMode hazardTrackingMode;
@property(readonly) MTLHeapType type;
@property(readonly) MTLResourceOptions resourceOptions;
@end

@interface MTLIOAccelHeap : _MTLHeap
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                                   size:(NSUInteger)size
                                options:(MTLResourceOptions)options
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize
                                   desc:(MTLHeapDescriptor *)desc;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                                   size:(NSUInteger)size
                                options:(MTLResourceOptions)options
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable MTLIOAccelResource *)newSubResourceWithLength:(NSUInteger)length
                                                alignment:(NSUInteger)alignment
                                                  options:(MTLResourceOptions)options
                                                   offset:(NSUInteger *)offset;
- (nullable MTLIOAccelResource *)newSubResourceAtOffset:(NSUInteger)offset
                                             withLength:(NSUInteger)length
                                              alignment:(NSUInteger)alignment
                                                options:(MTLResourceOptions)options;
- (NSUInteger)size;
- (NSUInteger)usedSize;
- (NSUInteger)currentAllocatedSize;
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment;
- (uint64_t)gpuAddress;
- (id)device;
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state;
@end

@interface MTLIOAccelFence : NSObject
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device fenceIndex:(uint32_t)fenceIndex;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

typedef struct {
    uint32_t tier : 1;
    uint32_t hasGlobalDataRelocationRender : 1;
    uint32_t hasGlobalDataRelocationCompute : 1;
    uint32_t reserved : 29;
} NVMTLIndirectArgumentBufferCapabilities;

@interface _MTLIndirectArgumentBufferLayout : NSObject
@property(readonly) id<MTLDevice> device;
- (void)setStructType:(nullable MTLStructType *)structType withDevice:(nullable id<MTLDevice>)device;
@property(readonly) BOOL bufferLayoutMatchesFrontEndLayout;
@property(readonly) NSUInteger encodedLength;
@property(readonly) NSUInteger alignment;
@property(readonly) uint32_t hashValue;
@property(readonly) uint32_t hashOffset;
@property(readonly) uint32_t hashMask;
@property(readonly) uint32_t hashSignature;
- (nullable id)bufferLayoutForResourceAtIndex:(NSUInteger)index;
- (NSUInteger)constantOffsetAtIndex:(NSUInteger)index;
@end

@interface _MTLIndirectArgumentEncoder : NSObject
@property(readonly) id<MTLDevice> device;
@property(readonly, nullable) _MTLIndirectArgumentBufferLayout *layout;
@property(nullable, copy) NSString *label;
- (nullable instancetype)initWithLayout:(nullable _MTLIndirectArgumentBufferLayout *)layout
                                 device:(nullable id<MTLDevice>)device;
@end

@interface MTLIOAccelIndirectCommandBuffer : MTLIOAccelResource
@property(readonly) NSUInteger size;
@property(readonly) MTLIndirectCommandBufferDescriptor *descriptor;
@property(readonly) MTLIOAccelBuffer *privateICBuffer;
- (nullable instancetype)initWithBuffer:(MTLIOAccelBuffer *)buffer
                             descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                        maxCommandCount:(NSUInteger)maxCommandCount;
@end

@interface _MTLIndirectComputeCommand : NSObject
@end

@interface _MTLIndirectRenderCommand : NSObject
@end

@interface _MTLFunctionHandle : NSObject
- (nullable instancetype)initWithFunctionType:(MTLFunctionType)type name:(NSString *)name device:(id<MTLDevice>)device;
@property(readonly) MTLFunctionType functionType;
@property(readonly) NSString *name;
@property(readonly) id<MTLDevice> device;
@property(readonly) MTLResourceID gpuResourceID;
@property(readonly) NSUInteger resourceIndex;
@end

@interface MTLIOAccelVisibleFunctionTable : MTLIOAccelResource
@property(readonly) uint64_t gpuAddress;
@property(readonly) uint64_t gpuHandle;
@property(readonly) MTLResourceID gpuResourceID;
@end

@interface MTLIOAccelIntersectionFunctionTable : MTLIOAccelResource
- (nullable instancetype)initWithVisibleFunctionTable:(MTLIOAccelVisibleFunctionTable *)table;
@property(readonly) MTLIOAccelVisibleFunctionTable *visibleFunctionTable;
@end

@interface MTLIOAccelAccelerationStructure : MTLIOAccelResource
@property(readonly) MTLIOAccelBuffer *buffer;
@property(readonly) NSUInteger bufferOffset;
@end

static inline bool nvmtl_is_acceleration_structure(id resource) {
    static Class cls = objc_lookUpClass("MTLIOAccelAccelerationStructure");
    return [resource isKindOfClass:cls] && [resource respondsToSelector:@selector(buffer)];
}

@interface _MTLDynamicLibrary : NSObject
- (nullable instancetype)initWithLibrary:(id<MTLLibrary>)library
                              binaryData:(nullable NSData *)binaryData
                                  device:(id<MTLDevice>)device
                                   error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithURL:(NSURL *)url
                              device:(id<MTLDevice>)device
                               error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithURL:(NSURL *)url
                              device:(id<MTLDevice>)device
                             options:(NSUInteger)options
                               error:(NSError *_Nullable *_Nullable)error;
@property(readonly) id<MTLDevice> device;
@property(readonly) NSString *installName;
@property(readonly, nullable) NSData *binaryData;
@property(readonly, nullable) NSData *airData;
@property(readonly, nullable) NSArray<NSString *> *exportedFunctions;
@property(nullable, copy) NSString *label;
- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error;
@end

static inline IOAccelResourceRef nvmtl_resolve_resource_ref(MTLIOAccelResource *res) {
    if (!res || ![res respondsToSelector:@selector(resourceRef)]) {
        return nullptr;
    }
    return [res resourceRef];
}

static inline bool nvmtl_is_glvm_version_token(const std::string &token) {
    if (token.empty() || token.size() > 12u) {
        return false;
    }
    for (char ch : token) {
        if (ch < '0' || ch > '9') {
            return false;
        }
    }
    return true;
}

static inline std::vector<std::string> nvmtl_collect_glvm_plugin_candidates(const char *glLibDir,
                                                                            const char *gpuCompilerVersionsDir) {
    std::vector<std::string> candidates;
    if (!glLibDir || !*glLibDir) {
        return candidates;
    }
    const std::string glBase(glLibDir);
    std::string currentVer;

    if (gpuCompilerVersionsDir && *gpuCompilerVersionsDir) {
        const std::string currentLink = std::string(gpuCompilerVersionsDir) + "/Current";
        char targetBuf[PATH_MAX] {};
        const ssize_t n = readlink(currentLink.c_str(), targetBuf, sizeof(targetBuf) - 1u);
        if (n > 0) {
            std::string target(targetBuf, static_cast<size_t>(n));
            while (!target.empty() && target.back() == '/') {
                target.pop_back();
            }
            const size_t slash = target.find_last_of('/');
            const std::string base = (slash == std::string::npos) ? target : target.substr(slash + 1u);
            if (nvmtl_is_glvm_version_token(base)) {
                currentVer = base;
                candidates.push_back(glBase + "/libGLVMPlugin" + currentVer + ".dylib");
            }
        }
    }

    std::vector<std::string> discovered;
    if (DIR *dir = opendir(glLibDir)) {
        static constexpr char kPrefix[] = "libGLVMPlugin";
        static constexpr char kSuffix[] = ".dylib";
        static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1u;
        static constexpr size_t kSuffixLen = sizeof(kSuffix) - 1u;
        while (struct dirent *ent = readdir(dir)) {
            const std::string name(ent->d_name);
            if (name.size() > kPrefixLen + kSuffixLen &&
                name.compare(0u, kPrefixLen, kPrefix) == 0 &&
                name.compare(name.size() - kSuffixLen, kSuffixLen, kSuffix) == 0) {
                const std::string ver = name.substr(kPrefixLen, name.size() - kPrefixLen - kSuffixLen);
                if (nvmtl_is_glvm_version_token(ver)) {
                    discovered.push_back(ver);
                }
            }
        }
        closedir(dir);
    }

    if (gpuCompilerVersionsDir && *gpuCompilerVersionsDir) {
        if (DIR *dir = opendir(gpuCompilerVersionsDir)) {
            while (struct dirent *ent = readdir(dir)) {
                const std::string name(ent->d_name);
                if (nvmtl_is_glvm_version_token(name)) {
                    discovered.push_back(name);
                }
            }
            closedir(dir);
        }
    }

    std::sort(discovered.begin(), discovered.end(), [](const std::string &a, const std::string &b) {
        const unsigned long long va = strtoull(a.c_str(), nullptr, 10);
        const unsigned long long vb = strtoull(b.c_str(), nullptr, 10);
        if (va != vb) {
            return va > vb;
        }
        return a > b;
    });
    discovered.erase(std::unique(discovered.begin(), discovered.end()), discovered.end());

    for (const std::string &ver : discovered) {
        if (ver != currentVer) {
            candidates.push_back(glBase + "/libGLVMPlugin" + ver + ".dylib");
        }
    }
    candidates.push_back(glBase + "/libGLVMPlugin.dylib");
    return candidates;
}

#endif
