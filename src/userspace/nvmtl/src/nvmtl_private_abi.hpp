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
#import <objc/runtime.h>

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

static constexpr uint32_t kNVStatusPageMagic = 0x4E565350u;
static constexpr uint32_t kNVStatusPageVersion = 1u;
static constexpr uint32_t kNVStatusPageFlagHasFallbackInfo = (1u << 0);
static constexpr uint32_t kNVStatusPageFlagFallbackChannelActive = (1u << 1);

typedef struct NVSharedStatusPage {
    uint32_t magic;
    uint32_t version;
    uint32_t channelResetGen;
    uint32_t reservedDisplayMask;
    uint32_t ptimerSeq;
    uint32_t vramPressureTier;
    uint64_t ptimerCalibHostNs;
    uint64_t ptimerCalibGpuNs;
    uint32_t flags;
    uint32_t reserved0;
} NVSharedStatusPage;
static_assert(sizeof(NVSharedStatusPage) == 48u, "NVSharedStatusPage must be 48 bytes");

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

static constexpr uint32_t kNVDirtyVendorTexRectBase = 0x10000000u;

typedef struct NVResourceInfoReturn {
    uint32_t magic;
    uint32_t flags;
    uint64_t bar1UserVa;
    uint64_t sizeBytes;
    uint32_t pteKind;
    uint32_t reserved[5];
} NVResourceInfoReturn;
static_assert(sizeof(NVResourceInfoReturn) == 0x30, "NVResourceInfoReturn must be 0x30 bytes");

static constexpr size_t kNVMTLStorageKernelCmdStartOff = 0x28u;
static constexpr size_t kNVMTLStorageKernelCmdCurOff = 0x30u;
static constexpr size_t kNVMTLStorageKernelCmdEndOff = 0x38u;
static constexpr size_t kNVMTLStorageSegmentListHeaderOff = 0x58u;
static constexpr size_t kNVMTLStorageSegmentListCurOff = 0x60u;
static constexpr size_t kNVMTLStorageSegmentListResListOff = 0x68u;
static constexpr size_t kNVMTLStorageResourceListOff = 0x70u;
static constexpr size_t kNVMTLResourceInfoOff = 0x20u;
static constexpr size_t kNVMTLResourcePrivateRefOff = 0x70u;

typedef void (*NVMTLStorageBeginSegFn)(MTLIOAccelCommandBufferStorage *, void *);
typedef void (*NVMTLStorageEndSegFn)(MTLIOAccelCommandBufferStorage *);
typedef void (*NVMTLStorageGrowKCmdFn)(MTLIOAccelCommandBufferStorage *, uint32_t);
typedef void (*NVMTLStorageGetSegListFn)(MTLIOAccelCommandBufferStorage *, void **, void **, void **);
typedef void (*NVMTLStorageGrowSegListFn)(MTLIOAccelCommandBufferStorage *);
// IOAccelResourceListAddResource* takes (&storage->resourceList, &res->_res.info, usage).
typedef int32_t (*NVIOAccelResListAddFn)(void *, void *, uint32_t);
typedef uint64_t (*NVIOAccelResGpuVaFn)(IOAccelResourceRef);
typedef void *(*NVIOAccelResDataBytesFn)(IOAccelResourceRef);
typedef uint64_t (*NVIOAccelResDataSizeFn)(IOAccelResourceRef);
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
    NVMTLStorageGetSegListFn getSegmentListPointers;
    NVMTLStorageGrowSegListFn growSegmentList;
    NVIOAccelResListAddFn resourceListAddResource;
    NVIOAccelResListAddFn resourceListAddResourceNoThreshold;
    NVIOAccelResGpuVaFn resourceGetGpuVa;
    NVIOAccelResDataBytesFn resourceGetDataBytes;
    NVIOAccelResDataSizeFn resourceGetDataSize;
    NVIOAccelSharedSetupDirtyRingFn sharedSetupDirtyRing;
    NVIOAccelSharedFlushDirtyRingFn sharedFlushDirtyRing;
    NVIOAccelResDirtyBufFn resourceDirtyBufferRange;
    NVIOAccelResDirtyFaceLvlsFn resourceDirtyFaceLevels;
    NVIOAccelResDirtyVendorFn resourceDirtyVendorCommand;
    NVIOAccelResGetInfoFn resourceGetInfo;

    ptrdiff_t ivarCmdBufStorage;
    ptrdiff_t ivarDeviceRef;
    ptrdiff_t ivarSharedRef;
    ptrdiff_t ivarSegmentByteThreshold;
    ptrdiff_t ivarLimitsMaxComputeTgMem;
    ptrdiff_t ivarResourceRes;
    ptrdiff_t ivarHeapResource;
    bool initialized;
};

static inline ptrdiff_t nvmtl_find_struct_u32_field(Ivar iv, const char *fieldName) {
    if (!iv || !fieldName) {
        return -1;
    }
    const char *enc = ivar_getTypeEncoding(iv);
    if (!enc || *enc != '{') {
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
        NSUInteger fieldSize = 0u;
        NSUInteger fieldAlign = 0u;
        const char *next = NSGetSizeAndAlignment(p, &fieldSize, &fieldAlign);
        if (!next || next == p || fieldAlign == 0u) {
            return -1;
        }
        offset = (offset + fieldAlign - 1u) & ~(fieldAlign - 1u);
        if (static_cast<size_t>(nameEnd - nameStart) == targetLen &&
            memcmp(nameStart, fieldName, targetLen) == 0 &&
            fieldSize == sizeof(uint32_t) &&
            *p == 'I') {
            return ivar_getOffset(iv) + static_cast<ptrdiff_t>(offset);
        }
        offset += fieldSize;
        p = next;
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
        gAbi.getSegmentListPointers = reinterpret_cast<NVMTLStorageGetSegListFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGetSegmentListPointers"));
        gAbi.growSegmentList = reinterpret_cast<NVMTLStorageGrowSegListFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGrowSegmentList"));

        void *ioaScope = ioa ? ioa : symScope;
        gAbi.resourceListAddResource =
            reinterpret_cast<NVIOAccelResListAddFn>(dlsym(ioaScope, "IOAccelResourceListAddResource"));
        gAbi.resourceListAddResourceNoThreshold =
            reinterpret_cast<NVIOAccelResListAddFn>(dlsym(ioaScope, "IOAccelResourceListAddResourceNoThreshold"));
        gAbi.resourceGetGpuVa =
            reinterpret_cast<NVIOAccelResGpuVaFn>(dlsym(ioaScope, "IOAccelResourceGetGPUVirtualAddress"));
        gAbi.resourceGetDataBytes =
            reinterpret_cast<NVIOAccelResDataBytesFn>(dlsym(ioaScope, "IOAccelResourceGetDataBytes"));
        gAbi.resourceGetDataSize =
            reinterpret_cast<NVIOAccelResDataSizeFn>(dlsym(ioaScope, "IOAccelResourceGetDataSize"));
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

        // Resolve private ivar offsets dynamically so layout shifts across OS releases remain safe.
        gAbi.ivarCmdBufStorage = -1;
        gAbi.ivarDeviceRef = -1;
        gAbi.ivarSharedRef = -1;
        gAbi.ivarSegmentByteThreshold = -1;
        gAbi.ivarLimitsMaxComputeTgMem = -1;
        gAbi.ivarResourceRes = -1;
        gAbi.ivarHeapResource = -1;

        Class clsCmdBuf = objc_lookUpClass("MTLIOAccelCommandBuffer");
        if (clsCmdBuf) {
            Ivar iv = class_getInstanceVariable(clsCmdBuf, "_storage");
            if (iv) {
                gAbi.ivarCmdBufStorage = ivar_getOffset(iv);
            }
        }
        Class clsDev = objc_lookUpClass("MTLIOAccelDevice");
        if (clsDev) {
            Ivar iv = class_getInstanceVariable(clsDev, "_deviceRef");
            if (iv) {
                gAbi.ivarDeviceRef = ivar_getOffset(iv);
            }
            Ivar ivs = class_getInstanceVariable(clsDev, "_sharedRef");
            if (ivs) {
                gAbi.ivarSharedRef = ivar_getOffset(ivs);
            }
            Ivar ivt = class_getInstanceVariable(clsDev, "_segmentByteThreshold");
            if (ivt) {
                gAbi.ivarSegmentByteThreshold = ivar_getOffset(ivt);
            }
        }
        Class clsBaseDev = objc_lookUpClass("_MTLDevice");
        if (clsBaseDev) {
            Ivar ivl = class_getInstanceVariable(clsBaseDev, "_limits");
            gAbi.ivarLimitsMaxComputeTgMem = nvmtl_find_struct_u32_field(ivl, "maxComputeThreadgroupMemory");
        }
        Class clsRes = objc_lookUpClass("MTLIOAccelResource");
        if (clsRes) {
            Ivar iv = class_getInstanceVariable(clsRes, "_res");
            if (iv) {
                gAbi.ivarResourceRes = ivar_getOffset(iv);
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
- (nullable instancetype)initWithAcceleratorPort:(io_service_t)acceleratorPort;
- (IOAccelDeviceRef)deviceRef;
- (IOAccelSharedRef)sharedRef;
- (uint64_t)registryID;
- (NSString *)name;
- (void)initLimits;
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
- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count;
@property(readonly) id device;
@property(nullable, copy) NSString *label;
@end

@interface MTLIOAccelCommandBuffer : NSObject
- (nullable instancetype)initWithQueue:(MTLIOAccelCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode;
- (void)commit;
- (void)commitAndReset;
- (BOOL)commitAndWaitUntilSubmitted;
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline;
- (void)commitEncoder;
- (void)presentDrawable:(id<MTLDrawable>)drawable;
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value;
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout;
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event;
- (void)setProtectionOptions:(uint64_t)protectionOptions;
- (void)encodeSubmitSleepMS:(unsigned int)ms;
- (void)setSegmentListLockedPeerIndex:(unsigned int)peerIndex;
- (void)_debugBytes:(nullable const char *)bytes length:(NSUInteger)length output_type:(unsigned int)outputType;
- (void)kernelCommandCollectTimeStamp;
- (void)waitUntilScheduled;
- (void)waitUntilCompleted;
- (void)addScheduledHandler:(MTLCommandBufferHandler)block;
- (void)addCompletedHandler:(MTLCommandBufferHandler)block;
- (void)didCompleteWithStartTime:(unsigned long long)startTime
                         endTime:(unsigned long long)endTime
                           error:(nullable NSError *)error;
- (void)pushDebugGroup:(NSString *)string;
- (void)popDebugGroup;
- (void)setCurrentCommandEncoder:(nullable id)encoder;
- (void)getCurrentKernelCommandBufferStart:(void *_Nullable *_Nullable)start
                                   current:(void *_Nullable *_Nullable)current
                                       end:(void *_Nullable *_Nullable)end;
- (void)setCurrentKernelCommandBufferPointer:(void *)current;
- (nullable void *)_reserveKernelCommandBufferSpace:(NSUInteger)size;
- (void)growKernelCommandBuffer:(NSUInteger)size;
- (void)beginSegment:(void *)kernelCommandPtr;
- (void)endCurrentSegment;
- (void)getSegmentListPointerStart:(void *_Nullable *_Nullable)start
                           current:(void *_Nullable *_Nullable)current
                               end:(void *_Nullable *_Nullable)end;
- (nullable void *)akResourceList;
- (nullable void *)akPrivateResourceList;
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
- (uint64_t)resourceID;
- (BOOL)isWriteComplete;
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state;
- (nullable id<MTLHeap>)heap;
- (BOOL)isAliasable;
- (void)makeAliasable;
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
                                  slices:(NSRange)sliceRange;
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
@property(readonly) BOOL bufferLayoutMatchesFrontEndLayout;
@property(readonly) NSUInteger encodedLength;
@property(readonly) NSUInteger alignment;
@property(readonly) uint32_t hashValue;
@property(readonly) uint32_t hashOffset;
@property(readonly) uint32_t hashMask;
@property(readonly) uint32_t hashSignature;
- (void)setStructType:(nullable MTLStructType *)structType withDevice:(nullable id<MTLDevice>)device;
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

#endif
