//
// NVMTLResources.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <objc/message.h>
#import <os/log.h>

#include "../../../NVGpuCapabilities.h"
#include "cl9097.h"
#include "cl9297.h"
#include "clb097tex.h"
#include "clb197tex.h"
#include "clcb97.h"
#include "clcb97tex.h"
#include "clcd97.h"
#include "clce97.h"
#include "nvidia/hwref/turing/tu102/dev_mmu.h"
#include "drf.h"
#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" size_t IOSurfaceGetSizeOfPlane(IOSurfaceRef surface, size_t plane) __attribute__((weak_import));
extern "C" Boolean IOSurfaceIsDisplayable(IOSurfaceRef surface) __attribute__((weak_import));
extern "C" size_t IOSurfaceGetOffsetOfPlane(IOSurfaceRef surface, size_t plane) __attribute__((weak_import));

@interface MTLIOAccelTexture (NVMTLTextureUpdates)
- (void)didModifyData;
@end

static constexpr uint64_t kBigPageMask = (64ull * 1024ull) - 1;
static constexpr uint64_t kPageMask4K = kNVMTLPageBytes - 1;
enum : uint32_t {
    kSystemMemory = 0,
    kVideoMemory = 0x40,
    kSurfaceResource = 0x82,
    kVideoMemoryWithShadow = 0xC0,
};

static uint32_t resourceCacheMode(MTLResourceOptions options) {
    MTLCPUCacheMode mode = static_cast<MTLCPUCacheMode>(options & MTLResourceCPUCacheModeMask);
    return (mode == MTLCPUCacheModeWriteCombined) ? kIOMapWriteCombineCache : 0u;
}

static uint64_t pageAlign4K(uint64_t bytes) { return (bytes + kPageMask4K) & ~kPageMask4K; }

static uint64_t privateVramSize(uint64_t bytes, bool dedicated) {
    const uint64_t mask = dedicated || bytes > NV_VRAM_SUBALLOC_MAX_BYTES ? kBigPageMask : kPageMask4K;
    return bytes > UINT64_MAX - mask ? 0 : (bytes + mask) & ~mask;
}

bool nvmtl_preflight_zcull(const NVMTLDeviceInfo *dev, uint32_t width, uint32_t height, NVMTLZcullLayout *out) {
    if (!dev || !out || !width || !height || width > NVMTL_MAX_2D_DIMENSION || height > NVMTL_MAX_2D_DIMENSION)
        return false;
    const auto *profile = nv_gpu_profile(dev->sm);
    const auto &t = dev->zcull;
    if (!profile ||
        profile->classes.eng3d != dev->cls_eng3d ||
        !t.widthAlignPixels ||
        !t.heightAlignPixels ||
        !t.subregionWidthAlignPixels ||
        !t.subregionHeightAlignPixels ||
        !t.pixelSquaresByAliquots ||
        !t.aliquotTotal ||
        t.aliquotTotal > DRF_MASK(NV9097_SET_ZCULL_REGION_LOCATION_ALIQUOT_COUNT) ||
        !t.zcullRegionByteMultiplier ||
        !t.zcullRegionHeaderSize ||
        !t.zcullSubregionHeaderSize ||
        !t.subregionCount ||
        t.subregionCount > NVMTL_ZCULL_MAX_SUBREGIONS)
        return false;
    auto ceilDiv = [](uint64_t n, uint32_t d) { return n / d + (n % d != 0); };
    const uint64_t w = ceilDiv(width, t.subregionWidthAlignPixels) * t.subregionWidthAlignPixels;
    const uint64_t h = ceilDiv(height, t.subregionHeightAlignPixels) * t.subregionHeightAlignPixels;
    if (w > DRF_MASK(NV9097_SET_ZCULL_REGION_SIZE_A_WIDTH) || h > DRF_MASK(NV9097_SET_ZCULL_REGION_SIZE_B_HEIGHT))
        return false;
    const uint64_t q = ceilDiv(ceilDiv(w * h, t.pixelSquaresByAliquots), t.subregionCount);
    const uint64_t normalized = q * t.subregionCount;
    // NIL tries at most 8q / 2 aliquots per subregion and only packs allocations within the remaining budget.
    constexpr uint64_t maxFactor = 8;
    const uint64_t maxPacked = std::min(q * maxFactor / 2, uint64_t(t.aliquotTotal));
    const uint64_t maxBytes =
        uint64_t(t.aliquotTotal) * t.zcullRegionByteMultiplier + t.zcullRegionHeaderSize + t.zcullSubregionHeaderSize;
    if (!q ||
        ceilDiv(q, 2) > t.aliquotTotal ||
        normalized > DRF_MASK(NV9297_SET_ZCULL_SUBREGION_NORMALIZED_ALIQUOTS) ||
        maxPacked > DRF_MASK(NV9297_SET_ZCULL_SUBREGION_ALLOCATION_ALIQUOTS) ||
        maxBytes > UINT32_MAX)
        return false;
    out->width = static_cast<uint32_t>(w);
    out->height = static_cast<uint32_t>(h);
    out->normalized = static_cast<uint32_t>(normalized);
    return true;
}

static uint32_t depthAllocationFlags(const NVMTLTextureLayout &layout) {
    // NIL uses generic block-linear storage for D32F and both Blackwell planes.
    switch (layout.mtl_pixel_format) {
    case MTLPixelFormatDepth16Unorm:
    case MTLPixelFormatDepth24Unorm_Stencil8:
    case MTLPixelFormatDepth32Float:
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatStencil8:
        break;
    default:
        return 0;
    }
    switch (layout.pte_kind) {
    case NV_MMU_PTE_KIND_Z16:
        return kNVResFlagDepthZ16;
    case NV_MMU_PTE_KIND_S8Z24:
        return kNVResFlagDepthZ24S8;
    case NV_MMU_PTE_KIND_ZF32_X24S8:
        return kNVResFlagDepthZ32FS8;
    case NV_MMU_PTE_KIND_S8:
        return kNVResFlagStencilS8;
    case NV_MMU_PTE_KIND_GENERIC_MEMORY:
        return kNVResFlagBlockLinear;
    default:
        return 0;
    }
}

static NVMTLTextureDim toHwTexDim(MTLTextureType type) {
    switch (type) {
    case MTLTextureType1D:
    case MTLTextureType1DArray:
    case MTLTextureTypeTextureBuffer:
        return NVMTL_TEX_DIM_1D;
    case MTLTextureType3D:
        return NVMTL_TEX_DIM_3D;
    default:
        return NVMTL_TEX_DIM_2D;
    }
}

static bool textureRangeFits(NSRange range, NSUInteger limit) {
    return range.length && range.location < limit && range.length <= limit - range.location;
}

static bool validTextureViewGeometry(const NVMTLTextureLayout &layout,
                                     MTLTextureType type,
                                     NSRange levels,
                                     NSRange slices) {
    if (!textureRangeFits(levels, layout.mip_levels) ||
        layout.mip_levels > NVMTL_MAX_MIP_LEVELS ||
        !layout.width ||
        !layout.height ||
        !layout.depth ||
        !layout.sample_count)
        return false;
    const bool multisample = type == MTLTextureType2DMultisample || type == MTLTextureType2DMultisampleArray;
    if (multisample != (layout.sample_count > 1) || (multisample && layout.mip_levels != 1))
        return false;

    // A sliced volume addresses the depth of one mip, independently of the array length.
    if (layout.dim == NVMTL_TEX_DIM_3D && (type == MTLTextureType2D || type == MTLTextureType2DArray)) {
        const uint32_t depth = std::max(1u, layout.depth >> levels.location);
        return levels.length == 1 &&
               !layout.levels[levels.location].z_log2 &&
               (type == MTLTextureType2DArray || slices.length == 1) &&
               textureRangeFits(slices, depth);
    }
    if (toHwTexDim(type) != layout.dim || !textureRangeFits(slices, layout.array_len))
        return false;
    switch (type) {
    case MTLTextureTypeTextureBuffer:
        return layout.is_linear && layout.mip_levels == 1 && layout.array_len == 1;
    case MTLTextureType1D:
    case MTLTextureType2D:
    case MTLTextureType2DMultisample:
        return slices.length == 1;
    case MTLTextureType1DArray:
    case MTLTextureType2DArray:
    case MTLTextureType2DMultisampleArray:
        return true;
    case MTLTextureType3D:
        return layout.array_len == 1;
    case MTLTextureTypeCube:
    case MTLTextureTypeCubeArray:
        return !layout.is_linear &&
               std::max(1u, layout.width >> levels.location) == std::max(1u, layout.height >> levels.location) &&
               (type == MTLTextureTypeCube ? slices.length == NVMTL_CUBE_FACES : slices.length % NVMTL_CUBE_FACES == 0);
    default:
        return false;
    }
}

static NVMTLTextureViewType toHwViewType(MTLTextureType type) {
    switch (type) {
    case MTLTextureType1D:
    case MTLTextureTypeTextureBuffer:
        return NVMTL_VIEW_1D;
    case MTLTextureType1DArray:
        return NVMTL_VIEW_1D_ARRAY;
    case MTLTextureType3D:
        return NVMTL_VIEW_3D;
    case MTLTextureTypeCube:
        return NVMTL_VIEW_CUBE;
    case MTLTextureTypeCubeArray:
        return NVMTL_VIEW_CUBE_ARRAY;
    case MTLTextureType2DArray:
    case MTLTextureType2DMultisampleArray:
        return NVMTL_VIEW_2D_ARRAY;
    default:
        return NVMTL_VIEW_2D;
    }
}

static NVMTLSwizzle toHwSwizzle(MTLTextureSwizzle sw) {
    switch (sw) {
    case MTLTextureSwizzleZero:
        return NVMTL_SWIZZLE_ZERO;
    case MTLTextureSwizzleOne:
        return NVMTL_SWIZZLE_ONE;
    case MTLTextureSwizzleRed:
        return NVMTL_SWIZZLE_R;
    case MTLTextureSwizzleGreen:
        return NVMTL_SWIZZLE_G;
    case MTLTextureSwizzleBlue:
        return NVMTL_SWIZZLE_B;
    case MTLTextureSwizzleAlpha:
        return NVMTL_SWIZZLE_A;
    default:
        return NVMTL_SWIZZLE_R;
    }
}

static NVMTLAddressMode toHwAddressMode(MTLSamplerAddressMode mode) {
    if (static_cast<NSUInteger>(mode) == NVMTL_ADDR_CLAMP_TO_HALF_BORDER)
        return NVMTL_ADDR_CLAMP_TO_HALF_BORDER;
    switch (mode) {
    case MTLSamplerAddressModeRepeat:
        return NVMTL_ADDR_REPEAT;
    case MTLSamplerAddressModeMirrorRepeat:
        return NVMTL_ADDR_MIRROR_REPEAT;
    case MTLSamplerAddressModeMirrorClampToEdge:
        return NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE;
    case MTLSamplerAddressModeClampToZero:
        return NVMTL_ADDR_CLAMP_TO_ZERO;
    case MTLSamplerAddressModeClampToBorderColor:
        return NVMTL_ADDR_CLAMP_TO_BORDER;
    case MTLSamplerAddressModeClampToEdge:
    default:
        return NVMTL_ADDR_CLAMP_TO_EDGE;
    }
}

static NVMTLCompareFunc toHwCompareFunc(MTLCompareFunction fn) {
    switch (fn) {
    case MTLCompareFunctionNever:
        return NVMTL_CMP_NEVER;
    case MTLCompareFunctionLess:
        return NVMTL_CMP_LESS;
    case MTLCompareFunctionEqual:
        return NVMTL_CMP_EQUAL;
    case MTLCompareFunctionLessEqual:
        return NVMTL_CMP_LESS_EQUAL;
    case MTLCompareFunctionGreater:
        return NVMTL_CMP_GREATER;
    case MTLCompareFunctionNotEqual:
        return NVMTL_CMP_NOT_EQUAL;
    case MTLCompareFunctionGreaterEqual:
        return NVMTL_CMP_GREATER_EQUAL;
    case MTLCompareFunctionAlways:
    default:
        return NVMTL_CMP_ALWAYS;
    }
}

static NVMTLStencilOp toHwStencilOp(MTLStencilOperation op) {
    switch (op) {
    case MTLStencilOperationZero:
        return NVMTL_STENCIL_ZERO;
    case MTLStencilOperationReplace:
        return NVMTL_STENCIL_REPLACE;
    case MTLStencilOperationIncrementClamp:
        return NVMTL_STENCIL_INCR_CLAMP;
    case MTLStencilOperationDecrementClamp:
        return NVMTL_STENCIL_DECR_CLAMP;
    case MTLStencilOperationInvert:
        return NVMTL_STENCIL_INVERT;
    case MTLStencilOperationIncrementWrap:
        return NVMTL_STENCIL_INCR_WRAP;
    case MTLStencilOperationDecrementWrap:
        return NVMTL_STENCIL_DECR_WRAP;
    case MTLStencilOperationKeep:
    default:
        return NVMTL_STENCIL_KEEP;
    }
}

static bool supportsTextureFormat(NVMTLDevice *device, MTLPixelFormat format) {
    NVMTLFormatInfo info {};
    return device && nvmtl_format_lookup_for_device(device.hwInfo, format, &info);
}

static uint64_t addressAtOffset(uint64_t base, NSUInteger offset) {
    return base && offset <= UINT64_MAX - base ? base + offset : 0;
}

@implementation NVMTLBuffer {
    __weak NVMTLDevice *_nvDevice;
    NVMTLHeap *_parentHeap;
    NSUInteger _heapOffset;
    BOOL _isVramBacked;
    BOOL _isDualBackedManaged;
    BOOL _isBar1Vram;
    uint64_t _bar1Charge;
    void *_bar1CpuPtr;
    const NVSharedStatusPage *_statusPagePtr;
}

- (BOOL)isVramBacked {
    return _parentHeap ? _parentHeap.isVramBacked : _isVramBacked;
}
- (BOOL)isDualBackedManaged {
    return _parentHeap ? _parentHeap.isDualBackedManaged : _isDualBackedManaged;
}
- (BOOL)isBar1Vram {
    return _isBar1Vram;
}
- (nullable NVMTLHeap *)parentHeap {
    return _parentHeap;
}
- (NSUInteger)heapOffset {
    return _heapOffset;
}
- (nullable const NVSharedStatusPage *)statusPagePtr {
    return _statusPagePtr;
}

- (void *)contents {
    if (_isBar1Vram) {
        return _bar1CpuPtr;
    }
    return [super contents];
}

- (uint64_t)gpuAddress {
    if (_parentHeap) {
        return addressAtOffset([_parentHeap gpuAddress], _heapOffset);
    }
    return [super gpuAddress];
}

- (nullable instancetype)initStatusPageWithDevice:(NVMTLDevice *)device {
    if (!device) {
        return nil;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (!abi || !abi->resourceGetInfo) {
        return nil;
    }

    NVAccelNewResourceArgs args {};
    args.base.data.type = kSystemMemory;
    args.base.data.cache_mode = 0u;
    args.base.data.version_tag = 1u;
    args.base.data.virtual_size = kNVMTLPageBytes;
    args.base.data.resident_size = kNVMTLPageBytes;
    args.nvMagic = kNVResArgsMagic;
    args.nvFlags = kNVResFlagStatusPage;

    self = [super initWithDevice:device
                         pointer:nullptr
                          length:kNVMTLPageBytes
                         options:MTLResourceStorageModeShared
                      sysMemSize:kNVMTLPageBytes
                      vidMemSize:0u
                            args:&args.base
                        argsSize:sizeof(args)
                     deallocator:nil];
    if (!self) {
        return nil;
    }

    IOAccelResourceRef resRef = nvmtl_resolve_resource_ref(self);
    NVResourceInfoReturn info {};
    if (!resRef ||
        !abi->resourceGetInfo(resRef, &info, sizeof(info)) ||
        info.magic != kNVResInfoMagic ||
        (info.flags & kNVResInfoFlagStatusMapped) == 0u ||
        info.bar1UserVa == 0u) {
        return nil;
    }
    const auto *page = reinterpret_cast<const NVSharedStatusPage *>(static_cast<uintptr_t>(info.bar1UserVa));
    if (page->magic != kNVStatusPageMagic || page->version != kNVStatusPageVersion) {
        return nil;
    }
    _nvDevice = device;
    _statusPagePtr = page;
    return self;
}

- (void)dealloc {
    if (_bar1Charge) {
        [_nvDevice releaseBar1Bytes:_bar1Charge managed:self.storageMode == MTLStorageModeManaged];
    }
}

- (nullable instancetype)initBar1VramWithDevice:(NVMTLDevice *)device
                                         length:(NSUInteger)length
                                        options:(MTLResourceOptions)options
                                          bytes:(nullable const void *)bytes {
    if (!device || length == 0u || length > UINT64_MAX - kBigPageMask || device.bar1WcRingCap == 0u) {
        return nil;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (!abi || !abi->resourceGetInfo) {
        return nil;
    }

    const NSUInteger alignedLen = static_cast<NSUInteger>(pageAlign4K(static_cast<uint64_t>(length)));
    NVAccelNewResourceArgs args {};
    args.base.data.type = kVideoMemory;
    args.base.data.cache_mode = kIOMapWriteCombineCache;
    args.base.data.version_tag = 1u;
    args.base.data.virtual_size = alignedLen;
    args.base.data.resident_size = alignedLen;
    args.nvMagic = kNVResArgsMagic;
    args.nvFlags = kNVResFlagBar1CpuVisible;
    const BOOL managed = (options & MTLResourceStorageModeMask) == MTLResourceStorageModeManaged;
    const uint64_t charge = (length + kBigPageMask) & ~kBigPageMask;
    if (!charge || ![device reserveBar1Bytes:charge managed:managed]) {
        return nil;
    }

    self = [super initWithDevice:device
                         pointer:nullptr
                          length:length
                         options:options
                      sysMemSize:alignedLen
                      vidMemSize:alignedLen
                            args:&args.base
                        argsSize:sizeof(args)
                     deallocator:nil];
    if (!self) {
        [device releaseBar1Bytes:charge managed:managed];
        return nil;
    }
    _nvDevice = device;
    _bar1Charge = charge;

    IOAccelResourceRef resRef = nvmtl_resolve_resource_ref(self);
    NVResourceInfoReturn info {};
    if (!resRef ||
        !abi->resourceGetInfo(resRef, &info, sizeof(info)) ||
        info.magic != kNVResInfoMagic ||
        (info.flags & kNVResInfoFlagBar1Mapped) == 0u ||
        info.bar1UserVa == 0u ||
        [self gpuAddress] == 0u) {
        return nil;
    }

    _isVramBacked = YES;
    _isBar1Vram = YES;
    _bar1CpuPtr = reinterpret_cast<void *>(static_cast<uintptr_t>(info.bar1UserVa));
    if (managed && bytes) {
        memcpy(_bar1CpuPtr, bytes, length);
        __builtin_ia32_sfence();
    }
    return self;
}

- (void)didModifyRange:(NSRange)range {
    if (_isBar1Vram) {
        __builtin_ia32_sfence();
        return;
    }
    if (range.length == 0u) {
        return;
    }
    NSUInteger totalLen = [self length];
    if (range.location >= totalLen) {
        return;
    }
    NSUInteger clampedLen = range.length;
    if (clampedLen > totalLen - range.location) {
        clampedLen = totalLen - range.location;
    }
    if (_parentHeap && _parentHeap.isDualBackedManaged) {
        [_parentHeap markDirtyRangeStart:(static_cast<uint64_t>(_heapOffset) + static_cast<uint64_t>(range.location))
                                  length:static_cast<uint64_t>(clampedLen)];
        return;
    }
    if (!_isDualBackedManaged) {
        return;
    }
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev notifyDirtyBufferRangeForResource:self
                                        offset:static_cast<uint64_t>(range.location)
                                        length:static_cast<uint64_t>(clampedLen)];
    }
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                  bytes:(nullable const void *)bytes
                                 noCopy:(BOOL)noCopy
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator {
    if (!device || length == 0u) {
        return nil;
    }

    MTLStorageMode sm =
        static_cast<MTLStorageMode>((options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
    if (sm == MTLStorageModeMemoryless) {
        return nil;
    }
    BOOL isPrivate = (sm == MTLStorageModePrivate);
    BOOL isManaged = (sm == MTLStorageModeManaged);
    BOOL useVidMem = isPrivate || isManaged;

    const NSUInteger alignedLen = isPrivate && !noCopy ? privateVramSize(length, false) : pageAlign4K(length);
    if (!alignedLen)
        return nil;
    NVAccelNewResourceArgs args {};
    const BOOL constants = isManaged && !noCopy && length <= NV_HW_CBUF_MAX_BYTES;
    if (constants) {
        args.nvMagic = kNVResArgsMagic;
        args.nvFlags = kNVResFlagManagedConstants;
    }
    args.base.data.type = useVidMem ? kVideoMemory : kSystemMemory;
    args.base.data.cache_mode = resourceCacheMode(options);
    args.base.data.version_tag = 1u;
    args.base.data.virtual_size = alignedLen;
    args.base.data.resident_size = alignedLen;

    const NSUInteger vidMemSize = useVidMem ? alignedLen : 0u;
    const uint32_t argsSize = constants ? sizeof(args) : sizeof(args.base);
    void *ptrArg = noCopy ? const_cast<void *>(bytes) : nullptr;
    self = [super initWithDevice:device
                         pointer:ptrArg
                          length:length
                         options:options
                      sysMemSize:alignedLen
                      vidMemSize:vidMemSize
                            args:&args.base
                        argsSize:argsSize
                     deallocator:deallocator];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _hasExternalBacking = noCopy;
    _isVramBacked = useVidMem;
    _isDualBackedManaged = (isManaged && useVidMem);
    if (_isDualBackedManaged) {
        (void)[device ensureDirtyRingReady];
    }
    if (bytes && !noCopy && !isPrivate) {
        void *dst = [self contents];
        if (dst) {
            memcpy(dst, bytes, length);
        }
    }
    if (_isDualBackedManaged && bytes != nullptr) {
        if (!noCopy && alignedLen > length) {
            // Include the zero-padded tail so pageon() can skip a redundant VRAM clear.
            [device notifyDirtyBufferRangeForResource:self offset:0ull length:static_cast<uint64_t>(alignedLen)];
        } else {
            [self didModifyRange:NSMakeRange(0u, length)];
        }
    }
    return self;
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked {
    if (!heap || !resource || length == 0u) {
        return nil;
    }
    self = [super initWithHeap:heap resource:resource offset:offset length:length];
    if (!self) {
        return nil;
    }
    _nvDevice = heap.nvDevice;
    _parentHeap = heap;
    _heapOffset = offset;
    _isVramBacked = isVramBacked;
    _isDualBackedManaged = heap.isDualBackedManaged;
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device iosurface:(IOSurfaceRef)iosurface {
    if (!device || !iosurface) {
        return nil;
    }

    size_t allocSize = IOSurfaceGetAllocSize(iosurface);
    if (allocSize == 0u) {
        return nil;
    }
    uint64_t alignedLen = (static_cast<uint64_t>(allocSize) + kPageMask4K) & ~kPageMask4K;

    IOAccelNewResourceArgs args {};
    args.data.type = kSurfaceResource;
    args.data.version_tag = 1u;
    args.data.surface_id = IOSurfaceGetID(iosurface);
    args.data.surface_plane = 0u;
    args.data.virtual_size = alignedLen;
    args.data.resident_size = alignedLen;

    self = [super initWithDevice:device iosurface:iosurface args:&args argsSize:sizeof(args)];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _hasExternalBacking = YES;
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef ref = nvmtl_resolve_resource_ref(self);
    NVResourceInfoReturn info {};
    _isVramBacked = ref &&
                    abi &&
                    abi->resourceGetInfo &&
                    abi->resourceGetInfo(ref, &info, sizeof(info)) &&
                    info.magic == kNVResInfoMagic &&
                    (info.flags & kNVResInfoFlagVram);
    return self;
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return _isBar1Vram ? MTLPurgeableStateNonVolatile : [super setPurgeableState:state];
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow {
    if (!descriptor || !supportsTextureFormat(_nvDevice, descriptor.pixelFormat))
        return nil;
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithBuffer:self
                                                                 descriptor:descriptor
                                                                     offset:offset
                                                                bytesPerRow:bytesPerRow]);
}

- (nullable id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                                  offset:(NSUInteger)offset
                                             bytesPerRow:(NSUInteger)bytesPerRow {
    if (!descriptor || !supportsTextureFormat(_nvDevice, descriptor.pixelFormat))
        return nil;
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initTiledWithBuffer:self
                                                                      descriptor:descriptor
                                                                          offset:offset
                                                                     bytesPerRow:bytesPerRow]);
}

@end

static bool matchesSurfaceFormat(OSType fourCC, MTLPixelFormat format) {
    switch (fourCC) {
    case 'BGRA':
        return format == MTLPixelFormatBGRA8Unorm;
    case 'RGBA':
        return format == MTLPixelFormatRGBA8Unorm;
    case 'RGhA':
        return format == MTLPixelFormatRGBA16Float;
    case 'RGfA':
        return format == MTLPixelFormatRGBA32Float;
    case '2C08':
        return format == MTLPixelFormatRG8Unorm;
    case 'L016':
        return format == MTLPixelFormatR16Unorm;
    case 'L008':
        return format == MTLPixelFormatR8Unorm;
    default:
        return false;
    }
}

static bool validSurfacePlane(IOSurfaceRef surface, size_t plane, const NVMTLTextureDesc &td, size_t bpp) {
    const bool planar = IOSurfaceGetPlaneCount(surface) != 0;
    if ((planar && (!IOSurfaceGetOffsetOfPlane || !IOSurfaceGetSizeOfPlane)) ||
        !bpp ||
        IOSurfaceGetElementWidthOfPlane(surface, plane) != 1 ||
        IOSurfaceGetElementHeightOfPlane(surface, plane) != 1 ||
        IOSurfaceGetBytesPerElementOfPlane(surface, plane) != bpp)
        return false;
    const size_t width = IOSurfaceGetWidthOfPlane(surface, plane);
    const size_t height = IOSurfaceGetHeightOfPlane(surface, plane);
    const size_t pitch = td.explicit_row_stride_bytes;
    const size_t alloc = IOSurfaceGetAllocSize(surface);
    const size_t offset = planar ? IOSurfaceGetOffsetOfPlane(surface, plane) : 0;
    const size_t size = planar ? IOSurfaceGetSizeOfPlane(surface, plane) : alloc;
    if (td.width > width ||
        td.height > height ||
        !pitch ||
        pitch != IOSurfaceGetBytesPerRowOfPlane(surface, plane) ||
        width > pitch / bpp ||
        offset > alloc ||
        size > alloc)
        return false;

    // Extended pixels precede the visible origin but are included in the plane size.
    const size_t available = std::min(size, alloc - offset);
    const size_t rowBytes = width * bpp;
    return height && rowBytes <= available && height - 1 <= (available - rowBytes) / pitch;
}

static bool resolveSurfaceLayout(const NVMTLDeviceInfo *dev,
                                 NVMTLTextureDesc td,
                                 size_t planeCount,
                                 uint32_t bpp,
                                 const NVResourceInfoReturn *info,
                                 NVMTLTextureLayout &layout) {
    // Multi-plane surfaces are excluded from the kernel's device cache.
    if (!info)
        return planeCount > 1u;
    if (info->magic != kNVResInfoMagic)
        return false;
    const bool pitched = info->flags & kNVResInfoFlagPitchLinear;
    const bool tiled = info->flags & kNVResInfoFlagBlockLinear;
    if (!pitched && !tiled)
        return !(info->flags & (kNVResInfoFlagVram | kNVResInfoFlagCompressed));
    if (planeCount > 1u ||
        !(info->flags & kNVResInfoFlagVram) ||
        (info->flags & kNVResInfoFlagCompressed) ||
        (pitched && tiled) ||
        !bpp ||
        !td.width ||
        !td.height ||
        td.width > info->reserved[kNVSurfaceWidth] ||
        td.height > info->reserved[kNVSurfaceHeight] ||
        info->reserved[kNVSurfaceWidth] > td.explicit_row_stride_bytes / bpp ||
        td.explicit_row_stride_bytes != info->reserved[kNVSurfaceLinearPitch])
        return false;

    if (tiled && (td.width != info->reserved[kNVSurfaceWidth] || td.height != info->reserved[kNVSurfaceHeight]))
        return false;
    const uint32_t pitch = info->reserved[kNVSurfaceTilePitch];
    if (pitched && (!pitch ||
                    info->reserved[kNVSurfaceWidth] > pitch / bpp ||
                    info->reserved[kNVSurfaceHeight] > info->sizeBytes / pitch))
        return false;
    td.linear = pitched;
    td.explicit_row_stride_bytes = pitched ? pitch : 0u;
    if (!nvmtl_texture_layout_init(dev, &td, &layout) || layout.is_linear != pitched)
        return false;
    const auto &level = layout.levels[0];
    NVSurfaceGeometry geometry {};
    memcpy(&geometry, &info->reserved[kNVSurfaceGeometry], sizeof(geometry));
    return info->reserved[kNVSurfaceTilePitch] == level.row_stride_bytes &&
           geometry.yLog2 == level.y_log2 &&
           geometry.zLog2 == level.z_log2 &&
           geometry.gobKind == nvmtl_texture_level_bw_gob_kind(&layout, 0u) &&
           geometry.bytesPerPixel == bpp &&
           pageAlign4K(layout.size_bytes) <= info->sizeBytes;
}

static bool supportsLockedSurfaceAccess(IOSurfaceRef surface, NSUInteger plane, MTLTextureDescriptor *desc) {
    if (plane != 0 ||
        IOSurfaceGetPlaneCount(surface) != 0 ||
        !IOSurfaceIsDisplayable ||
        !IOSurfaceGetOffsetOfPlane ||
        IOSurfaceGetOffsetOfPlane(surface, plane) != 0) {
        return false;
    }
    const OSType fourCC = IOSurfaceGetPixelFormat(surface);
    const size_t width = IOSurfaceGetWidth(surface);
    const size_t height = IOSurfaceGetHeight(surface);
    if (IOSurfaceIsDisplayable(surface) &&
        ((fourCC != 'BGRA' && fourCC != 'RGBA') || desc.width != width || desc.height != height)) {
        return false;
    }
    return desc.storageMode == MTLStorageModeManaged &&
           desc.textureType == MTLTextureType2D &&
           matchesSurfaceFormat(fourCC, desc.pixelFormat) &&
           desc.mipmapLevelCount == 1 &&
           desc.arrayLength == 1 &&
           desc.sampleCount == 1 &&
           desc.depth == 1 &&
           desc.width <= width &&
           desc.height <= height;
}

static bool validLinearRegion(const NVMTLTextureLayout &layout,
                              MTLRegion region,
                              NSUInteger level,
                              NSUInteger slice,
                              NSUInteger bytesPerRow,
                              size_t elementBytes) {
    if (!elementBytes ||
        level != 0 ||
        slice != 0 ||
        region.origin.z != 0 ||
        region.size.depth != 1 ||
        region.size.width == 0 ||
        region.size.height == 0 ||
        region.origin.x >= layout.width ||
        region.size.width > layout.width - region.origin.x ||
        region.origin.y >= layout.height ||
        region.size.height > layout.height - region.origin.y) {
        return false;
    }
    if (region.size.width > SIZE_MAX / elementBytes) {
        return false;
    }
    const size_t rowBytes = region.size.width * elementBytes;
    const size_t pitch = bytesPerRow ? bytesPerRow : rowBytes;
    return region.size.height == 1 || (pitch >= rowBytes && region.size.height - 1 <= (SIZE_MAX - rowBytes) / pitch);
}

@implementation NVMTLTexture {
    __weak NVMTLDevice *_nvDevice;
    NVMTLTextureLayout _layout;
    NVMTLLinearShadowLayout _linearShadow;
    BOOL _usesLinearShadow;
    uint32_t _ticSlot;
    uint32_t _ticCount;
    uint64_t _baseGpuVa;
    void *_cpuBase;
    IOSurfaceRef _surfaceRef;
    uint32_t _surfaceBpp;
    bool _usesLockedSurfaceAccess;
    NVMTLBuffer *_backingBuffer;
    NSUInteger _backingBufferOffset;
    NVMTLTexture *_parentTex;
    NVMTLHeap *_parentHeap;
    NSUInteger _heapOffset;
    BOOL _isVramBacked;
    BOOL _isDualBackedManaged;
    BOOL _compressionCandidate;
    std::mutex _metadataLock;
    uint64_t _verifiedResetGeneration;
    uint32_t _verifiedKind;
    NVMTLBuffer *_zcullMetadata;
    MTLPixelFormat _ticPixelFormat;
    MTLTextureType _ticTextureType;
    uint32_t _ticBaseLevel;
    uint32_t _ticNumLevels;
    uint32_t _ticBaseSlice;
    uint32_t _ticSliceCount;
    MTLTextureSwizzleChannels _ticSwizzle;
}

- (void)invalidateCompressedKind {
    std::lock_guard<std::mutex> lock(_metadataLock);
    _verifiedKind = 0;
}

- (BOOL)verifyCompressedKind:(uint32_t)kind {
    std::lock_guard<std::mutex> lock(_metadataLock);
    NVMTLDevice *device = _nvDevice;
    if (!device || !kind)
        return NO;
    const uint64_t generation = device.liveChannelResetGeneration;
    if (_verifiedKind == kind && _verifiedResetGeneration == generation)
        return YES;
    const auto *abi = nvmtl_get_abi();
    IOAccelResourceRef ref = nvmtl_resolve_resource_ref(self);
    NVResourceInfoReturn info {};
    constexpr uint32_t required = kNVResInfoFlagVram | kNVResInfoFlagCompressed | kNVResInfoFlagPteVerified;
    if (!ref ||
        !abi ||
        !abi->resourceGetInfo ||
        !abi->resourceGetInfo(ref, &info, sizeof(info)) ||
        info.magic != kNVResInfoMagic ||
        (info.flags & required) != required ||
        (info.flags & (kNVResInfoFlagBar1Mapped | kNVResInfoFlagStatusMapped)) ||
        info.sizeBytes < _layout.size_bytes ||
        info.pteKind != kind ||
        generation != device.liveChannelResetGeneration)
        return NO;
    _verifiedKind = kind;
    _verifiedResetGeneration = generation;
    return YES;
}

- (nullable NVMTLBuffer *)zcullMetadataForLayout:(const NVMTLZcullLayout &)layout {
    std::lock_guard<std::mutex> lock(_metadataLock);
    if (!_zcullMetadata) {
        // CLEAR ignores backing contents. Only a STORE in this segment can enable LOAD.
        auto *buffer = static_cast<NVMTLBuffer *>([_nvDevice newBufferWithLength:layout.size
                                                                         options:MTLResourceStorageModePrivate]);
        if (!buffer.isVramBacked ||
            buffer.length < layout.size ||
            !nvmtl_zcull_address_valid(&layout, buffer.gpuAddress))
            return nil;
        _zcullMetadata = buffer;
    }
    return _zcullMetadata;
}

- (const NVMTLTextureLayout *)hwLayout {
    return &_layout;
}
- (const NVMTLLinearShadowLayout *)linearShadowLayout {
    return &_linearShadow;
}
- (BOOL)usesLinearShadow {
    return _usesLinearShadow;
}
- (uint32_t)textureHandleForSlot:(uint32_t)slot {
    return slot && _ticPixelFormat == MTLPixelFormatBGR10A2Unorm ? slot | NV_TEXTURE_HANDLE_SWAP_STORE_RB : slot;
}

- (uint32_t)shaderTextureHandle {
    uint32_t handle = [self textureHandleForSlot:_ticSlot];
    if (handle && _ticCount > 1 && _layout.sample_count == 1) {
        const bool cube = _ticTextureType == MTLTextureTypeCube || _ticTextureType == MTLTextureTypeCubeArray;
        const uint32_t maxLod = _ticCount - 1 - (cube ? NV_TEXTURE_CUBE_FACE_TIC_OFFSET : 0);
        handle |= maxLod << NV_TEXTURE_HANDLE_TIC_BITS;
    }
    return handle;
}
- (uint32_t)storageTextureHandle {
    return _ticSlot && _layout.sample_count > 1 && _ticCount == 2 ? [self textureHandleForSlot:_ticSlot + 1] : 0;
}
- (uint32_t)ticBaseLevel {
    return _ticBaseLevel;
}
- (uint32_t)ticBaseSlice {
    return _ticBaseSlice;
}
- (uint32_t)ticSliceCount {
    return _ticSliceCount;
}
- (MTLTextureSwizzleChannels)ticSwizzle {
    return _ticSwizzle;
}
- (nullable IOSurfaceRef)surfaceRef {
    return _surfaceRef;
}
- (uint64_t)textureGpuVa {
    if (_parentTex) {
        return [_parentTex textureGpuVa];
    }
    if (_parentHeap) {
        return addressAtOffset([_parentHeap gpuAddress], _heapOffset);
    }
    return _baseGpuVa;
}
- (uint64_t)gpuAddress {
    return [self textureGpuVa];
}
- (BOOL)isVramBacked {
    if (_parentTex)
        return _parentTex.isVramBacked;
    if (_parentHeap)
        return _parentHeap.isVramBacked;
    return _isVramBacked;
}
- (BOOL)isDualBackedManaged {
    if (_parentTex)
        return _parentTex.isDualBackedManaged;
    if (_isDualBackedManaged)
        return YES;
    if (_backingBuffer)
        return _backingBuffer.isDualBackedManaged;
    if (_parentHeap)
        return _parentHeap.isDualBackedManaged;
    return _isDualBackedManaged;
}
- (nullable NVMTLHeap *)parentHeap {
    return _parentHeap;
}
- (NSUInteger)heapOffset {
    return _heapOffset;
}
- (nullable void *)mappedCpuBase {
    return _cpuBase;
}
- (nullable id<MTLBuffer>)buffer {
    return _backingBuffer ? static_cast<id<MTLBuffer>>(_backingBuffer) : [super buffer];
}

- (NSUInteger)bufferOffset {
    return _backingBuffer ? _backingBufferOffset : [super bufferOffset];
}

- (nullable NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (nullable NVMTLTexture *)parentTexture {
    return _parentTex;
}

- (NVMTLTexture *)rootTexture {
    NVMTLTexture *cur = self;
    while (cur->_parentTex) {
        cur = cur->_parentTex;
    }
    return cur;
}

- (void)didModifyData {
    if ([MTLIOAccelTexture instancesRespondToSelector:_cmd]) {
        [super didModifyData];
    }
    NVMTLTexture *root = self.rootTexture;
    if (root->_usesLinearShadow && root->_isDualBackedManaged) {
        [root notifyDirtyLinearShadowSlice:0u level:0u x:0u y:0u w:root->_layout.width h:root->_layout.height];
    }
}

- (void)markDirtyByteRangeStart:(uint64_t)start length:(uint64_t)length {
    if (length == 0u) {
        return;
    }
    NVMTLTexture *root = [self rootTexture];
    if (root != self) {
        [root markDirtyByteRangeStart:start length:length];
        return;
    }
    if (_backingBuffer && !_usesLinearShadow) {
        [_backingBuffer didModifyRange:NSMakeRange(static_cast<NSUInteger>([self bufferOffset] + start),
                                                   static_cast<NSUInteger>(length))];
        return;
    }
    const uint64_t total = _layout.size_bytes;
    if (start >= total) {
        return;
    }
    if (length > total - start) {
        length = total - start;
    }
    if (_parentHeap && _parentHeap.isDualBackedManaged) {
        [_parentHeap markDirtyRangeStart:(static_cast<uint64_t>(_heapOffset) + start) length:length];
        return;
    }
    if (!_isDualBackedManaged) {
        return;
    }
    NVMTLDevice *dev = _nvDevice;
    if (dev) {
        [dev notifyDirtyBufferRangeForResource:self offset:start length:length];
    }
}

- (void)notifyDirtyLinearShadowSlice:(uint32_t)slice
                               level:(uint32_t)level
                                   x:(uint32_t)x
                                   y:(uint32_t)y
                                   w:(uint32_t)w
                                   h:(uint32_t)h {
    NVMTLTexture *root = [self rootTexture];
    if (root != self) {
        [root notifyDirtyLinearShadowSlice:slice level:level x:x y:y w:w h:h];
        return;
    }
    if (!_usesLinearShadow || !_isDualBackedManaged || w == 0u || h == 0u) {
        return;
    }
    NVMTLDevice *dev = _nvDevice;
    if (!dev) {
        return;
    }
    if (slice <= UINT16_MAX &&
        level < NVMTL_MAX_MIP_LEVELS &&
        x <= UINT16_MAX &&
        y <= UINT16_MAX &&
        w <= UINT16_MAX &&
        h <= UINT16_MAX) {
        const uint32_t opcode = kNVDirtyVendorTexRectBase | (level << 16) | (slice & UINT16_MAX);
        const uint64_t payload = static_cast<uint64_t>(x) |
                                 (static_cast<uint64_t>(y) << 16) |
                                 (static_cast<uint64_t>(w) << 32) |
                                 (static_cast<uint64_t>(h) << 48);
        [dev notifyDirtyVendorCommandForResource:self opcode:opcode payload:payload];
    } else {
        [dev notifyDirtyFaceLevelsForResource:self face:(slice < 6u ? slice : 0u) levelMask:(1u << (level & 15u))];
    }
}

static MTLTextureSwizzle composeSingleSwizzle(MTLTextureSwizzleChannels parent, MTLTextureSwizzle child) {
    switch (child) {
    case MTLTextureSwizzleZero:
        return MTLTextureSwizzleZero;
    case MTLTextureSwizzleOne:
        return MTLTextureSwizzleOne;
    case MTLTextureSwizzleRed:
        return parent.red;
    case MTLTextureSwizzleGreen:
        return parent.green;
    case MTLTextureSwizzleBlue:
        return parent.blue;
    case MTLTextureSwizzleAlpha:
        return parent.alpha;
    default:
        return child;
    }
}

static MTLTextureSwizzleChannels composeSwizzleChannels(MTLTextureSwizzleChannels parent,
                                                        MTLTextureSwizzleChannels child) {
    MTLTextureSwizzleChannels out {
        composeSingleSwizzle(parent, child.red),
        composeSingleSwizzle(parent, child.green),
        composeSingleSwizzle(parent, child.blue),
        composeSingleSwizzle(parent, child.alpha),
    };
    return out;
}

- (bool)packBufferTic:(NVMTLTicDesc *)tic device:(NVMTLDevice *)device address:(uint64_t)va {
    const NVMTLDeviceInfo *hw = device.hwInfo;
    NVMTLFormatInfo format {};
    if (!nvmtl_format_lookup_for_device(hw, _ticPixelFormat, &format) ||
        !nvmtl_buffer_pack_tic(hw, va, _ticPixelFormat, _layout.width, tic))
        return false;

    // NIL builds the buffer's identity view. Compose against its format-specific missing channels.
    const bool v2 = hw->cls_eng3d >= HOPPER_A;
    const auto shift =
        v2 ? DRF_LW_LO(tic->bits, NVCB97_TEXHEAD_V2_1DRT_X_SOURCE) : DRF_LW_LO(tic->bits, NVB097_TEXHEAD_1D_X_SOURCE);
    auto &word = tic->bits[v2 ? DRF_LW_IDX(tic->bits, NVCB97_TEXHEAD_V2_1DRT_X_SOURCE)
                              : DRF_LW_IDX(tic->bits, NVB097_TEXHEAD_1D_X_SOURCE)];
    constexpr unsigned width = DRF_BITS(DRF_MW(NVB097_TEXHEAD_1D_X_SOURCE));
    constexpr uint32_t mask = DRF_MASK(DRF_MW(NVB097_TEXHEAD_1D_X_SOURCE));
    const uint32_t sources = word >> shift;
    auto source = [&](MTLTextureSwizzle channel) -> uint32_t {
        const auto sw = toHwSwizzle(channel);
        if (sw == NVMTL_SWIZZLE_ZERO)
            return NVB097_TEXHEAD_1D_X_SOURCE_IN_ZERO;
        if (sw == NVMTL_SWIZZLE_ONE)
            return format.is_integer ? NVB097_TEXHEAD_1D_X_SOURCE_IN_ONE_INT : NVB097_TEXHEAD_1D_X_SOURCE_IN_ONE_FLOAT;
        return (sources >> (width * (sw - NVMTL_SWIZZLE_R))) & mask;
    };
    const MTLTextureSwizzle channels[] {_ticSwizzle.red, _ticSwizzle.green, _ticSwizzle.blue, _ticSwizzle.alpha};
    for (unsigned i = 0; i < std::size(channels); ++i) {
        const auto offset = shift + width * i;
        word = (word & ~(mask << offset)) | (source(channels[i]) << offset);
    }
    return true;
}

- (bool)registerTicWithDevice:(NVMTLDevice *)device
                  pixelFormat:(MTLPixelFormat)fmt
                  textureType:(MTLTextureType)texType
                    baseLevel:(uint32_t)baseLevel
                    numLevels:(uint32_t)numLevels
                    baseSlice:(uint32_t)baseSlice
                   sliceCount:(uint32_t)sliceCount
                      swizzle:(MTLTextureSwizzleChannels)swizzle {
    NVMTLFormatInfo format {};
    if (!validTextureViewGeometry(
            _layout, texType, NSMakeRange(baseLevel, numLevels), NSMakeRange(baseSlice, sliceCount)) ||
        !nvmtl_format_lookup_for_device(device.hwInfo, fmt, &format) ||
        !nvmtl_texture_view_compatible(&_layout, &format))
        return false;
    _ticPixelFormat = fmt;
    _ticTextureType = texType;
    _ticBaseLevel = baseLevel;
    _ticNumLevels = numLevels;
    _ticBaseSlice = baseSlice;
    _ticSliceCount = sliceCount;
    _ticSwizzle = swizzle;

    const MTLTextureUsage usage = self.usage;
    bool atomic = false;
    if (@available(macOS 14.0, *))
        atomic = (usage & MTLTextureUsageShaderAtomic) != 0;
    const bool writable = atomic || (usage & MTLTextureUsageShaderWrite);
    const bool shaderAccess = usage == MTLTextureUsageUnknown || writable || (usage & MTLTextureUsageShaderRead);

    static_assert(NVMTL_MAX_MIP_LEVELS - 1 <= NV_TEXTURE_HANDLE_MAX_LOD_MASK);
    NVMTLTicDesc tics[NVMTL_MAX_MIP_LEVELS + NV_TEXTURE_CUBE_FACE_TIC_OFFSET];
    _ticCount = 1;
    if (texType == MTLTextureTypeTextureBuffer || (_layout.is_linear && texType == MTLTextureType1D)) {
        if ([self packBufferTic:tics device:device address:_baseGpuVa])
            _ticSlot = [device allocTicSlotsWithDescriptors:tics count:_ticCount];
        return _ticSlot || !shaderAccess;
    }

    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = static_cast<uint64_t>(fmt);
    if (_layout.dim == NVMTL_TEX_DIM_3D && (texType == MTLTextureType2D || texType == MTLTextureType2DArray)) {
        view.view_type = NVMTL_VIEW_3D_SLICED;
    } else {
        view.view_type = toHwViewType(texType);
    }
    view.storage_access = false;
    view.base_level = baseLevel;
    view.num_levels = numLevels;
    view.base_array_layer = baseSlice;
    view.array_len = sliceCount;
    view.swizzle[0] = toHwSwizzle(swizzle.red);
    view.swizzle[1] = toHwSwizzle(swizzle.green);
    view.swizzle[2] = toHwSwizzle(swizzle.blue);
    view.swizzle[3] = toHwSwizzle(swizzle.alpha);
    view.min_lod_clamp = 0.0f;

    if (!nvmtl_texture_pack_tic(device.hwInfo, &_layout, &view, _baseGpuVa, tics))
        return !shaderAccess;
    if (view.view_type == NVMTL_VIEW_CUBE || view.view_type == NVMTL_VIEW_CUBE_ARRAY) {
        view.view_type = NVMTL_VIEW_2D_ARRAY;
        if (!nvmtl_texture_pack_tic(device.hwInfo, &_layout, &view, _baseGpuVa, &tics[_ticCount]))
            return !shaderAccess;
        ++_ticCount;
    }

    const bool msaa = _layout.sample_count > 1;
    if (format.supports_storage && (writable || usage == MTLTextureUsageUnknown)) {
        // Single-sample SUST uses the base TIC for level zero. MSAA needs the expanded storage view.
        view.storage_access = true;
        view.num_levels = 1;
        for (uint32_t level = msaa ? 0 : 1; level < numLevels; ++level) {
            view.base_level = baseLevel + level;
            if (!nvmtl_texture_pack_tic(device.hwInfo, &_layout, &view, _baseGpuVa, &tics[_ticCount]))
                return false;
            ++_ticCount;
        }
    } else if (msaa && (atomic || (writable && !(usage & MTLTextureUsageRenderTarget)))) {
        return false;
    }
    _ticSlot = [device allocTicSlotsWithDescriptors:tics count:_ticCount];
    return _ticSlot || !shaderAccess;
}

static bool canUseCompressedVramTexture(const NVMTLDeviceInfo &hw,
                                        MTLTextureDescriptor *descriptor,
                                        const NVMTLTextureLayout &layout,
                                        uint32_t depthFlags) {
    constexpr uint64_t minDepthBytes = 64ull * 1024;
    constexpr uint64_t minColorBytes = 256ull * 1024;
    constexpr MTLTextureUsage allowed =
        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    if (descriptor.storageMode != MTLStorageModePrivate ||
        descriptor.textureType != MTLTextureType2D ||
        !(descriptor.usage & MTLTextureUsageRenderTarget) ||
        (descriptor.usage & ~allowed) ||
        layout.is_linear ||
        layout.sample_count != 1 ||
        layout.mip_levels != 1 ||
        layout.array_len != 1 ||
        layout.size_bytes < (depthFlags ? minDepthBytes : minColorBytes) ||
        !layout.compressed_pte_kind ||
        layout.compressed_pte_kind == layout.pte_kind)
        return false;
    if (depthFlags) {
        const auto *profile = nv_gpu_profile(hw.sm);
        if (!profile)
            return false;
        if (profile->classes.eng3d >= BLACKWELL_A)
            return profile->classes.eng3d == BLACKWELL_B &&
                   hw.cls_eng3d == BLACKWELL_B &&
                   layout.pte_kind == NV_MMU_PTE_KIND_GENERIC_MEMORY &&
                   layout.compressed_pte_kind == NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE;
        return hw.cls_eng3d < BLACKWELL_A;
    }
    NVMTLFormatInfo fi {};
    return nvmtl_format_lookup_for_device(&hw, layout.mtl_pixel_format, &fi) &&
           fi.rt_format &&
           !fi.is_depth &&
           !fi.is_stencil &&
           !fi.is_compressed &&
           fi.block_width == 1 &&
           fi.block_height == 1 &&
           layout.compressed_pte_kind == NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE;
}

static void fillLinearShadowArgs(NVAccelNewTextureResourceArgs &extArgs,
                                 const NVMTLTextureLayout &layout,
                                 const NVMTLLinearShadowLayout &linearShadow,
                                 uint64_t baseOffset) {
    extArgs.header.nvFlags |= kNVResFlagLinearShadow;
    extArgs.linearShadow.tiledArrayStrideBytes = layout.array_stride_bytes;
    extArgs.linearShadow.linearSliceStrideBytes = baseOffset + linearShadow.slice_stride_bytes;
    extArgs.linearShadow.bpp = linearShadow.bpp;
    extArgs.linearShadow.mipLevels = static_cast<uint16_t>(linearShadow.mip_levels);
    extArgs.linearShadow.arrayLen = static_cast<uint16_t>(linearShadow.array_len);
    extArgs.linearShadow.blockWidth = linearShadow.block_width;
    extArgs.linearShadow.blockHeight = linearShadow.block_height;
    extArgs.linearShadow.is3D = linearShadow.is_3d ? 1u : 0u;
    for (uint32_t l = 0u; l < linearShadow.mip_levels; ++l) {
        NVTexLinearLevelInfo &lv = extArgs.linearShadow.levels[l];
        lv.tiledOffsetBytes = layout.levels[l].offset_bytes;
        lv.linearOffsetBytes = baseOffset + linearShadow.level_offset_bytes[l];
        lv.tiledRowStrideBytes = layout.levels[l].row_stride_bytes;
        lv.linearRowPitch = linearShadow.level_row_pitch[l];
        lv.linearSliceStrideBytes = linearShadow.level_slice_stride_bytes[l];
        lv.widthEl = linearShadow.level_width_el[l];
        lv.heightEl = linearShadow.level_height_el[l];
        lv.depthEl = linearShadow.level_depth_el[l];
        lv.yLog2 = layout.levels[l].y_log2;
        lv.zLog2 = layout.levels[l].z_log2;
        lv.blackwellGobKind = nvmtl_texture_level_bw_gob_kind(&layout, l);
    }
}

static BOOL validateTextureDescriptorForDevice(MTLTextureDescriptor *descriptor, NVMTLDevice *device) {
    if (!descriptor || !device || descriptor.storageMode == MTLStorageModeMemoryless) {
        return NO;
    }
    SEL sel = sel_registerName("validateWithDevice:");
    return ![descriptor respondsToSelector:sel] ||
           reinterpret_cast<BOOL (*)(id, SEL, id)>(objc_msgSend)(descriptor, sel, device);
}

+ (nullable instancetype)newTextureWithDevice:(NVMTLDevice *)device descriptor:(MTLTextureDescriptor *)descriptor {
    if (!device || !descriptor)
        return nil;

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    uint32_t faces = (descriptor.textureType == MTLTextureTypeCube || descriptor.textureType == MTLTextureTypeCubeArray)
                         ? NVMTL_CUBE_FACES
                         : 1u;
    td.array_len = static_cast<uint32_t>((descriptor.arrayLength ? descriptor.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    td.sample_count = static_cast<uint32_t>(descriptor.sampleCount ? descriptor.sampleCount : 1u);
    td.linear = false;

    NVMTLTextureLayout layout {};
    // Unsupported formats can abort native validation. IOAccel also requires initialization before deallocation.
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout) ||
        !validateTextureDescriptorForDevice(descriptor, device))
        return nil;
    return [[self alloc] initWithDevice:device descriptor:descriptor layout:layout];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 layout:(const NVMTLTextureLayout &)layout {
    BOOL isPrivate = (descriptor.storageMode == MTLStorageModePrivate);
    BOOL isManaged = (descriptor.storageMode == MTLStorageModeManaged);
    BOOL useVidMem = (isPrivate || isManaged);

    BOOL canLinearShadow = NO;
    NVMTLLinearShadowLayout linearShadow {};
    if (isManaged &&
        !layout.is_linear &&
        !layout.has_separate_stencil &&
        (layout.dim == NVMTL_TEX_DIM_2D || layout.dim == NVMTL_TEX_DIM_3D) &&
        layout.sample_count <= 1u &&
        layout.mip_levels >= 1u &&
        layout.mip_levels <= NVMTL_MAX_MIP_LEVELS &&
        layout.array_len >= 1u) {
        NVMTLFormatInfo fi {};
        if (nvmtl_format_lookup_for_device(device.hwInfo, layout.mtl_pixel_format, &fi) &&
            (!fi.is_depth || !fi.is_stencil || fi.block_bytes == 4u) &&
            (fi.block_width == 1u || fi.block_width == 4u) &&
            (fi.block_height == 1u || fi.block_height == 4u) &&
            (fi.block_bytes == 1u ||
             fi.block_bytes == 2u ||
             fi.block_bytes == 4u ||
             fi.block_bytes == 8u ||
             fi.block_bytes == 16u)) {
            const bool is3D = (layout.dim == NVMTL_TEX_DIM_3D);
            const uint32_t bw = fi.block_width;
            const uint32_t bh = fi.block_height;
            linearShadow.bpp = fi.block_bytes;
            linearShadow.mip_levels = layout.mip_levels;
            linearShadow.array_len = is3D ? 1u : layout.array_len;
            linearShadow.block_width = static_cast<uint8_t>(bw);
            linearShadow.block_height = static_cast<uint8_t>(bh);
            linearShadow.is_3d = is3D;
            uint64_t cursor = 0ull;
            bool layoutOk = true;
            for (uint32_t l = 0u; l < layout.mip_levels; ++l) {
                uint32_t mw = layout.width >> l;
                uint32_t mh = layout.height >> l;
                uint32_t md = is3D ? (layout.depth >> l) : 1u;
                if (mw == 0u)
                    mw = 1u;
                if (mh == 0u)
                    mh = 1u;
                if (md == 0u)
                    md = 1u;
                const uint32_t wEl = (mw + bw - 1u) / bw;
                const uint32_t hEl = (mh + bh - 1u) / bh;
                if (wEl > UINT16_MAX || hEl > UINT16_MAX || md > UINT16_MAX) {
                    layoutOk = false;
                    break;
                }
                const uint32_t pitch = (wEl * fi.block_bytes + 63u) & ~63u;
                const uint64_t sliceBytes64 = (static_cast<uint64_t>(pitch) * hEl + 255ull) & ~255ull;
                if (sliceBytes64 == 0ull || sliceBytes64 > UINT32_MAX) {
                    layoutOk = false;
                    break;
                }
                linearShadow.level_offset_bytes[l] = cursor;
                linearShadow.level_row_pitch[l] = pitch;
                linearShadow.level_slice_stride_bytes[l] = static_cast<uint32_t>(sliceBytes64);
                linearShadow.level_width_el[l] = static_cast<uint16_t>(wEl);
                linearShadow.level_height_el[l] = static_cast<uint16_t>(hEl);
                linearShadow.level_depth_el[l] = static_cast<uint16_t>(md);
                cursor += sliceBytes64 * static_cast<uint64_t>(md);
            }
            linearShadow.slice_stride_bytes = cursor;
            linearShadow.total_bytes = cursor * static_cast<uint64_t>(linearShadow.array_len);
            if (layoutOk && linearShadow.total_bytes > 0ull) {
                canLinearShadow = YES;
            }
        }
    }

    const uint32_t depthFlag = useVidMem ? depthAllocationFlags(layout) : 0u;
    const char *process = getprogname();
    const bool reqCompressed = device.compressionSupported &&
                               process &&
                               std::strcmp(process, "WindowServer") &&
                               canUseCompressedVramTexture(*device.hwInfo, descriptor, layout, depthFlag);
    const uint64_t vidAlignedSize = isPrivate ? privateVramSize(layout.size_bytes, reqCompressed || depthFlag)
                                              : (isManaged ? pageAlign4K(layout.size_bytes) : 0);
    const uint64_t sysRawSize = canLinearShadow ? linearShadow.total_bytes : layout.size_bytes;
    const uint64_t sysAlignedSize = isPrivate ? vidAlignedSize : pageAlign4K(sysRawSize);
    if (!sysAlignedSize || (useVidMem && !vidAlignedSize))
        return nil;
    const BOOL useVendorExt = (reqCompressed || canLinearShadow || depthFlag != 0u);

    NVAccelNewTextureResourceArgs extArgs {};
    extArgs.header.base.data.type = useVidMem ? kVideoMemory : kSystemMemory;
    extArgs.header.base.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    extArgs.header.base.data.plane_width = static_cast<uint16_t>(layout.width);
    extArgs.header.base.data.plane_height = static_cast<uint16_t>(layout.height);
    extArgs.header.base.data.plane_pitch =
        canLinearShadow ? linearShadow.level_row_pitch[0] : layout.levels[0].row_stride_bytes;
    extArgs.header.base.data.version_tag = 1u;
    extArgs.header.base.data.virtual_size = useVidMem ? vidAlignedSize : sysAlignedSize;
    extArgs.header.base.data.resident_size = sysAlignedSize;
    uint32_t argsSize = sizeof(extArgs.header.base);
    if (useVendorExt) {
        extArgs.header.nvMagic = kNVResArgsMagic;
        if (reqCompressed) {
            extArgs.header.nvFlags |= kNVResFlagCompressed | kNVResFlagBlockLinear;
        }
        extArgs.header.nvFlags |= depthFlag;
        argsSize = sizeof(extArgs.header);
        if (canLinearShadow) {
            fillLinearShadowArgs(extArgs, layout, linearShadow, 0u);
            argsSize = sizeof(extArgs);
        }
    }

    self = [super initWithDevice:device
                      descriptor:descriptor
                      sysMemSize:static_cast<NSUInteger>(sysAlignedSize)
                  sysMemRowBytes:extArgs.header.base.data.plane_pitch
                      vidMemSize:(useVidMem ? static_cast<NSUInteger>(vidAlignedSize) : 0u)vidMemRowBytes
                                :(useVidMem ? layout.levels[0].row_stride_bytes : 0u)args:&extArgs.header.base
                        argsSize:argsSize];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _isVramBacked = useVidMem;
    _isDualBackedManaged = (isManaged && useVidMem);
    _baseGpuVa = [super gpuAddress];
    if (_isDualBackedManaged) {
        (void)[device ensureDirtyRingReady];
        if (canLinearShadow) {
            _linearShadow = linearShadow;
            _usesLinearShadow = YES;
        }
    }

    if (!_baseGpuVa)
        return nil;
    _compressionCandidate = reqCompressed;
    if (!isPrivate)
        _cpuBase = [self virtualAddress];

    if (![self registerTicWithDevice:device
                         pixelFormat:descriptor.pixelFormat
                         textureType:descriptor.textureType
                           baseLevel:0u
                           numLevels:_layout.mip_levels
                           baseSlice:0u
                          sliceCount:_layout.array_len
                             swizzle:descriptor.swizzle])
        return nil;
    return self;
}

- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(NVMTLDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor
                         isVramBacked:(BOOL)isVramBacked {
    if (!heap || !resource || !device || !descriptor) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    uint32_t faces = (descriptor.textureType == MTLTextureTypeCube || descriptor.textureType == MTLTextureTypeCubeArray)
                         ? NVMTL_CUBE_FACES
                         : 1u;
    td.array_len = static_cast<uint32_t>((descriptor.arrayLength ? descriptor.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    td.sample_count = static_cast<uint32_t>(descriptor.sampleCount ? descriptor.sampleCount : 1u);
    td.linear = false;

    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        return nil;
    }

    self = [super initWithHeap:heap resource:resource offset:offset length:length device:device descriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _parentHeap = heap;
    _heapOffset = offset;
    _isVramBacked = isVramBacked;
    _isDualBackedManaged = heap.isDualBackedManaged;
    _baseGpuVa = addressAtOffset([heap gpuAddress], offset);
    if (!_baseGpuVa)
        return nil;

    if (descriptor.storageMode != MTLStorageModePrivate) {
        void *heapCpu = heap.backingCpuBase;
        if (heapCpu) {
            _cpuBase = static_cast<uint8_t *>(heapCpu) + offset;
        } else {
            _cpuBase = [self virtualAddress];
        }
    }

    if (![self registerTicWithDevice:device
                         pixelFormat:descriptor.pixelFormat
                         textureType:descriptor.textureType
                           baseLevel:0u
                           numLevels:_layout.mip_levels
                           baseSlice:0u
                          sliceCount:_layout.array_len
                             swizzle:descriptor.swizzle])
        return nil;
    return self;
}

+ (nullable instancetype)newTextureWithDevice:(NVMTLDevice *)device
                                   descriptor:(MTLTextureDescriptor *)descriptor
                                    iosurface:(IOSurfaceRef)iosurface
                                        plane:(NSUInteger)plane {
    if (!iosurface || !descriptor || !device) {
        return nil;
    }

    const size_t planes = IOSurfaceGetPlaneCount(iosurface);
    if ((planes ? plane >= planes : plane != 0u) ||
        plane > UINT32_MAX ||
        !descriptor.width ||
        descriptor.width > UINT16_MAX ||
        !descriptor.height ||
        descriptor.height > UINT16_MAX) {
        return nil;
    }
    const size_t rowBytes = IOSurfaceGetBytesPerRowOfPlane(iosurface, plane);
    if (!rowBytes || rowBytes > UINT32_MAX) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height);
    td.depth = 1u;
    td.array_len = 1u;
    td.mip_levels = 1u;
    td.sample_count = 1u;
    td.linear = true;
    td.explicit_row_stride_bytes = static_cast<uint32_t>(rowBytes);

    uint32_t bpp = 0;
    NVMTLFormatInfo fi {};
    if (nvmtl_format_lookup_for_device(device.hwInfo, td.mtl_pixel_format, &fi) &&
        !fi.is_compressed &&
        fi.block_width == 1u &&
        fi.block_height == 1u) {
        bpp = fi.block_bytes;
    }

    if (!validSurfacePlane(iosurface, plane, td, bpp))
        return nil;

    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout) ||
        !validateTextureDescriptorForDevice(descriptor, device))
        return nil;

    const size_t surfAlloc = IOSurfaceGetAllocSize(iosurface);
    if (surfAlloc > UINT64_MAX - kPageMask4K)
        return nil;
    uint64_t minSize = (surfAlloc > layout.size_bytes) ? static_cast<uint64_t>(surfAlloc) : layout.size_bytes;
    uint64_t alignedSize = (minSize + kPageMask4K) & ~kPageMask4K;
    IOAccelNewResourceArgs args {};
    args.data.type = kSurfaceResource;
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = static_cast<uint32_t>(rowBytes);
    args.data.version_tag = 1u;
    args.data.surface_id = IOSurfaceGetID(iosurface);
    args.data.surface_plane = static_cast<uint32_t>(plane);
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    // IOAccel teardown requires a superclass initializer even when the import fails.
    return [[self alloc] initWithDevice:device
                             descriptor:descriptor
                              iosurface:iosurface
                                   args:&args
                            textureDesc:td
                                 layout:layout
                          bytesPerPixel:bpp];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                   args:(IOAccelNewResourceArgs *)args
                            textureDesc:(const NVMTLTextureDesc &)td
                                 layout:(const NVMTLTextureLayout &)layout
                          bytesPerPixel:(uint32_t)bpp {
    const NSUInteger plane = args->data.surface_plane;
    self = [super initWithDevice:device
                      descriptor:descriptor
                       iosurface:iosurface
                           plane:plane
                           field:0u
                            args:args
                        argsSize:sizeof(*args)];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    CFRetain(iosurface);
    _surfaceRef = iosurface;
    _baseGpuVa = [super gpuAddress];

    _surfaceBpp = bpp;

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = nvmtl_resolve_resource_ref(self);
    NVResourceInfoReturn info {};
    const bool identified = resRef && abi && abi->resourceGetInfo && abi->resourceGetInfo(resRef, &info, sizeof(info));
    if (!resolveSurfaceLayout(
            device.hwInfo, td, IOSurfaceGetPlaneCount(iosurface), bpp, identified ? &info : nullptr, _layout))
        return nil;
    if (info.flags & kNVResInfoFlagVram) {
        _usesLockedSurfaceAccess = supportsLockedSurfaceAccess(iosurface, plane, descriptor);
        _isVramBacked = YES;
    }
    if (!_baseGpuVa)
        return nil;

    if (![self registerTicWithDevice:device
                         pixelFormat:descriptor.pixelFormat
                         textureType:descriptor.textureType
                           baseLevel:0u
                           numLevels:1u
                           baseSlice:0u
                          sliceCount:1u
                             swizzle:descriptor.swizzle])
        return nil;
    return self;
}

- (nullable instancetype)initTiledWithBuffer:(NVMTLBuffer *)buffer
                                  descriptor:(MTLTextureDescriptor *)descriptor
                                      offset:(NSUInteger)offset
                                 bytesPerRow:(NSUInteger)bytesPerRow {
    NVMTLDevice *device = static_cast<NVMTLDevice *>(buffer.device);
    if (!buffer ||
        !device ||
        !descriptor ||
        buffer.isVramBacked ||
        buffer.parentHeap ||
        descriptor.textureType != MTLTextureType2D ||
        descriptor.sampleCount != 1u ||
        descriptor.arrayLength != 1u ||
        descriptor.depth != 1u ||
        !descriptor.width ||
        descriptor.width > UINT16_MAX ||
        !descriptor.height ||
        descriptor.height > UINT16_MAX ||
        !descriptor.mipmapLevelCount ||
        descriptor.mipmapLevelCount > NVMTL_MAX_MIP_LEVELS ||
        !bytesPerRow ||
        bytesPerRow > UINT32_MAX ||
        !validateTextureDescriptorForDevice(descriptor, device)) {
        return nil;
    }

    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(descriptor.pixelFormat), &fi) ||
        fi.is_depth ||
        fi.is_stencil ||
        fi.is_compressed ||
        !fi.block_bytes ||
        fi.block_width != 1u ||
        fi.block_height != 1u) {
        return nil;
    }
    auto *contents = static_cast<uint8_t *>([buffer contents]);
    const uint64_t length = buffer.length;
    const uint64_t minRowBytes = descriptor.width * fi.block_bytes;
    const uint64_t sliceBytes = bytesPerRow * descriptor.height;
    if (!contents ||
        bytesPerRow < minRowBytes ||
        sliceBytes > UINT32_MAX ||
        offset > length ||
        sliceBytes - bytesPerRow + minRowBytes > length - offset) {
        return nil;
    }

    NVMTLTextureDesc td {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height);
    td.depth = 1u;
    td.array_len = 1u;
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount);
    td.sample_count = 1u;
    td.linear = false;
    NVMTLTextureLayout layout {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout) ||
        layout.is_linear ||
        !layout.size_bytes ||
        layout.size_bytes > UINT64_MAX - kPageMask4K) {
        return nil;
    }

    // Only the base level aliases the CPU backing. Generated mips belong to the tiled allocation.
    NVMTLLinearShadowLayout shadow {};
    shadow.bpp = fi.block_bytes;
    shadow.mip_levels = 1u;
    shadow.array_len = 1u;
    shadow.block_width = fi.block_width;
    shadow.block_height = fi.block_height;
    shadow.slice_stride_bytes = sliceBytes;
    shadow.total_bytes = sliceBytes;
    shadow.level_row_pitch[0] = static_cast<uint32_t>(bytesPerRow);
    shadow.level_slice_stride_bytes[0] = static_cast<uint32_t>(sliceBytes);
    shadow.level_width_el[0] = static_cast<uint16_t>(td.width);
    shadow.level_height_el[0] = static_cast<uint16_t>(td.height);
    shadow.level_depth_el[0] = 1u;

    // The kernel maps the parent from its page boundary. CPU access starts at the tile itself.
    const uint64_t pageOffset = reinterpret_cast<uintptr_t>(contents) & kPageMask4K;
    if (offset > UINT64_MAX - pageOffset - sliceBytes) {
        return nil;
    }
    const uint64_t vidAlignedSize = pageAlign4K(layout.size_bytes);
    NVAccelNewTextureResourceArgs extArgs {};
    auto &data = extArgs.header.base.data;
    data.type = kVideoMemoryWithShadow;
    data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    data.plane_width = shadow.level_width_el[0];
    data.plane_height = shadow.level_height_el[0];
    data.plane_pitch = shadow.level_row_pitch[0];
    data.version_tag = 1u;
    data.virtual_size = vidAlignedSize;
    data.resident_size = sliceBytes;
    extArgs.header.nvMagic = kNVResArgsMagic;
    fillLinearShadowArgs(extArgs, layout, shadow, offset + pageOffset);

    self = [super initWithBuffer:buffer
                      descriptor:descriptor
                    sysMemOffset:offset
                  sysMemRowBytes:bytesPerRow
                      vidMemSize:static_cast<NSUInteger>(vidAlignedSize)
                  vidMemRowBytes:layout.levels[0].row_stride_bytes
                            args:&extArgs.header.base
                        argsSize:sizeof(extArgs)
                 isStrideTexture:NO];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _linearShadow = shadow;
    _usesLinearShadow = YES;
    _backingBuffer = buffer;
    _backingBufferOffset = offset;
    _isVramBacked = YES;
    _isDualBackedManaged = YES;
    _baseGpuVa = [super gpuAddress];
    if (!_baseGpuVa)
        return nil;
    _cpuBase = contents + offset;
    (void)[device ensureDirtyRingReady];
    if (![self registerTicWithDevice:device
                         pixelFormat:descriptor.pixelFormat
                         textureType:descriptor.textureType
                           baseLevel:0u
                           numLevels:_layout.mip_levels
                           baseSlice:0u
                          sliceCount:1u
                             swizzle:descriptor.swizzle])
        return nil;
    [self didModifyData];
    return self;
}

- (nullable instancetype)initWithBuffer:(NVMTLBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow {
    NVMTLDevice *device = static_cast<NVMTLDevice *>(buffer.device);
    if (!buffer || !device || !descriptor) {
        return nil;
    }
    if (!validateTextureDescriptorForDevice(descriptor, device)) {
        return nil;
    }

    NVMTLTextureLayout layout {};
    const BOOL isTexBuf =
        (descriptor.textureType == MTLTextureTypeTextureBuffer || descriptor.textureType == MTLTextureType1D);
    if (isTexBuf) {
        NVMTLFormatInfo fi {};
        if (!nvmtl_format_lookup_for_device(device.hwInfo, static_cast<uint64_t>(descriptor.pixelFormat), &fi) ||
            descriptor.width == 0u ||
            fi.block_bytes == 0u) {
            return nil;
        }
        layout.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
        layout.pipe_format = fi.pipe_format;
        layout.dim = NVMTL_TEX_DIM_1D;
        layout.width = static_cast<uint32_t>(descriptor.width);
        layout.height = 1u;
        layout.depth = 1u;
        layout.array_len = 1u;
        layout.mip_levels = 1u;
        layout.sample_count = 1u;
        layout.is_linear = true;
        layout.size_bytes = static_cast<uint64_t>(descriptor.width) * fi.block_bytes;
        layout.levels[0].row_stride_bytes = static_cast<uint32_t>(bytesPerRow ? bytesPerRow : layout.size_bytes);
    } else {
        NVMTLTextureDesc td {};
        td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
        td.dim = toHwTexDim(descriptor.textureType);
        td.width = static_cast<uint32_t>(descriptor.width);
        td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
        td.depth = 1u;
        td.array_len = 1u;
        td.mip_levels = 1u;
        td.sample_count = 1u;
        td.linear = true;
        td.explicit_row_stride_bytes = static_cast<uint32_t>(bytesPerRow);

        if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
            return nil;
        }
    }

    uint64_t alignedSize = (layout.size_bytes + kPageMask4K) & ~kPageMask4K;
    IOAccelNewResourceArgs args {};
    args.data.type = kVideoMemory;
    args.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = static_cast<uint32_t>(bytesPerRow);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    self = [super initWithBuffer:buffer
                      descriptor:descriptor
                    sysMemOffset:offset
                  sysMemRowBytes:bytesPerRow
                      vidMemSize:0u
                  vidMemRowBytes:0u
                            args:&args
                        argsSize:sizeof(args)
                 isStrideTexture:YES];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _backingBuffer = buffer;
    _backingBufferOffset = offset;
    _isVramBacked = buffer.isVramBacked;
    _baseGpuVa = addressAtOffset([buffer gpuAddress], offset);
    if (!_baseGpuVa)
        return nil;
    void *bufPtr = [buffer contents];
    _cpuBase = bufPtr ? (static_cast<uint8_t *>(bufPtr) + offset) : nullptr;

    if (![self registerTicWithDevice:device
                         pixelFormat:descriptor.pixelFormat
                         textureType:descriptor.textureType
                           baseLevel:0u
                           numLevels:1u
                           baseSlice:0u
                          sliceCount:1u
                             swizzle:descriptor.swizzle])
        return nil;
    return self;
}

- (nullable instancetype)initWithParentTexture:(NVMTLTexture *)parent
                                   pixelFormat:(MTLPixelFormat)pixelFormat
                                   textureType:(MTLTextureType)textureType
                                        levels:(NSRange)levelRange
                                        slices:(NSRange)sliceRange
                                       swizzle:(MTLTextureSwizzleChannels)swizzle {
    const MTLTextureSwizzleChannels effSwizzle = composeSwizzleChannels(parent.ticSwizzle, swizzle);
    self = [super initWithTexture:parent
                      pixelFormat:pixelFormat
                      textureType:textureType
                           levels:levelRange
                           slices:sliceRange
                          swizzle:effSwizzle];
    if (!self) {
        return nil;
    }

    NVMTLDevice *device = static_cast<NVMTLDevice *>(parent.device);
    _nvDevice = device;
    _parentTex = parent;
    _layout = *parent.hwLayout;
    _isVramBacked = parent.isVramBacked;
    _isDualBackedManaged = parent.isDualBackedManaged;
    _baseGpuVa = parent.textureGpuVa;
    _cpuBase = parent.mappedCpuBase;

    if (![self registerTicWithDevice:device
                         pixelFormat:pixelFormat
                         textureType:textureType
                           baseLevel:parent.ticBaseLevel + static_cast<uint32_t>(levelRange.location)
                           numLevels:static_cast<uint32_t>(levelRange.length)
                           baseSlice:parent.ticBaseSlice + static_cast<uint32_t>(sliceRange.location)
                          sliceCount:static_cast<uint32_t>(sliceRange.length)
                             swizzle:effSwizzle])
        return nil;
    return self;
}

- (void)dealloc {
    NVMTLDevice *dev = _nvDevice;
    if (_ticSlot)
        [dev freeTicSlots:_ticSlot count:_ticCount];
    if (_surfaceRef) {
        CFRelease(_surfaceRef);
        _surfaceRef = nullptr;
    }
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    if (_parentTex) {
        return [_parentTex setPurgeableState:state];
    }
    if (_backingBuffer.isBar1Vram)
        return MTLPurgeableStateNonVolatile;
    const auto previous = [super setPurgeableState:state];
    if (state != MTLPurgeableStateKeepCurrent)
        [self invalidateCompressedKind];
    return previous;
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    if (!pixelBytes) {
        return;
    }
    NVMTLTexture *root = [self rootTexture];
    if (root != self && root->_surfaceRef) {
        if (!_ticBaseLevel && !_ticBaseSlice)
            [root replaceRegion:region
                    mipmapLevel:level
                          slice:slice
                      withBytes:pixelBytes
                    bytesPerRow:bytesPerRow
                  bytesPerImage:bytesPerImage];
        return;
    }
    if (_surfaceRef) {
        if (_surfaceBpp && !validLinearRegion(_layout, region, level, slice, bytesPerRow, _surfaceBpp)) {
            return;
        }
        const bool needsStaging = !_usesLockedSurfaceAccess && _isVramBacked && _nvDevice;
        const NSUInteger plane = [self iosurfacePlane];
        if (needsStaging && ![_nvDevice syncVramIOSurfaceTexture:self toSysmem:YES]) {
            os_log_error(
                OS_LOG_DEFAULT, "NVMTL: replaceRegion failed to read back IOSurface plane %lu from VRAM", plane);
            return;
        }
        const auto lockStatus = IOSurfaceLock(_surfaceRef, 0, nullptr);
        if (lockStatus != kIOReturnSuccess) {
            if (needsStaging)
                os_log_error(OS_LOG_DEFAULT,
                             "NVMTL: replaceRegion failed to lock IOSurface plane %lu (0x%x)",
                             plane,
                             lockStatus);
            return;
        }
        void *base = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBaseAddressOfPlane(_surfaceRef, plane)
                                                         : IOSurfaceGetBaseAddress(_surfaceRef);
        const size_t dstPitch = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBytesPerRowOfPlane(_surfaceRef, plane)
                                                                    : IOSurfaceGetBytesPerRow(_surfaceRef);
        if (base) {
            if (_surfaceBpp > 0u && dstPitch > 0u) {
                const size_t copyRowBytes = static_cast<size_t>(region.size.width) * _surfaceBpp;
                const size_t srcPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                uint8_t *dst = static_cast<uint8_t *>(base) +
                               static_cast<size_t>(region.origin.y) * dstPitch +
                               static_cast<size_t>(region.origin.x) * _surfaceBpp;
                const uint8_t *src = static_cast<const uint8_t *>(pixelBytes);
                for (NSUInteger y = 0u; y < region.size.height; ++y) {
                    memcpy(dst + y * dstPitch, src + y * srcPitch, copyRowBytes);
                }
            } else if (_layout.is_linear) {
                nvmtl_texture_cpu_upload(&_layout,
                                         base,
                                         static_cast<uint32_t>(level),
                                         static_cast<uint32_t>(slice),
                                         static_cast<uint32_t>(region.origin.x),
                                         static_cast<uint32_t>(region.origin.y),
                                         static_cast<uint32_t>(region.origin.z),
                                         static_cast<uint32_t>(region.size.width),
                                         static_cast<uint32_t>(region.size.height),
                                         static_cast<uint32_t>(region.size.depth),
                                         pixelBytes,
                                         bytesPerRow,
                                         bytesPerImage);
            }
        } else if (needsStaging) {
            os_log_error(OS_LOG_DEFAULT, "NVMTL: replaceRegion missing base address for IOSurface plane %lu", plane);
        }
        const auto unlockStatus = IOSurfaceUnlock(_surfaceRef, 0, nullptr);
        if (unlockStatus != kIOReturnSuccess) {
            if (needsStaging)
                os_log_error(OS_LOG_DEFAULT,
                             "NVMTL: replaceRegion failed to unlock IOSurface plane %lu (0x%x)",
                             plane,
                             unlockStatus);
            return;
        }
        if (base && needsStaging && ![_nvDevice syncVramIOSurfaceTexture:self toSysmem:NO]) {
            os_log_error(OS_LOG_DEFAULT, "NVMTL: replaceRegion failed to upload IOSurface plane %lu to VRAM", plane);
        }
        return;
    }

    if (_cpuBase) {
        const uint32_t absLevel = static_cast<uint32_t>(level + _ticBaseLevel);
        const uint32_t absSlice = static_cast<uint32_t>(slice + _ticBaseSlice);
        if (root.buffer && !root.usesLinearShadow && _layout.is_linear && _layout.dim == NVMTL_TEX_DIM_1D) {
            const size_t stride = _layout.width ? _layout.size_bytes / _layout.width : 0;
            if (_ticBaseLevel ||
                _ticBaseSlice ||
                !validLinearRegion(_layout, region, level, slice, bytesPerRow, stride))
                return;
            const size_t start = region.origin.x * stride;
            const size_t length = region.size.width * stride;
            auto *mapped = static_cast<uint8_t *>(_cpuBase) + start;
            memmove(mapped, pixelBytes, length);
            [self markDirtyByteRangeStart:start length:length];
            return;
        }
        if (root.usesLinearShadow && root.mappedCpuBase) {
            const NVMTLLinearShadowLayout *ls = root.linearShadowLayout;
            if (absLevel < ls->mip_levels &&
                (ls->is_3d ? (absSlice == 0u) : (absSlice < ls->array_len)) &&
                region.size.width > 0u &&
                region.size.height > 0u) {
                const uint32_t bw = ls->block_width ? ls->block_width : 1u;
                const uint32_t bh = ls->block_height ? ls->block_height : 1u;
                const uint32_t rx = static_cast<uint32_t>(region.origin.x);
                const uint32_t ry = static_cast<uint32_t>(region.origin.y);
                const uint32_t rw = static_cast<uint32_t>(region.size.width);
                const uint32_t rh = static_cast<uint32_t>(region.size.height);
                const uint32_t ex = rx / bw;
                const uint32_t ey = ry / bh;
                const uint32_t ew = (rw + bw - 1u) / bw;
                const uint32_t eh = (rh + bh - 1u) / bh;
                const uint32_t rzStart = ls->is_3d ? static_cast<uint32_t>(region.origin.z) : 0u;
                const uint32_t rzCount =
                    ls->is_3d ? (region.size.depth ? static_cast<uint32_t>(region.size.depth) : 1u) : 1u;
                const uint32_t levelDepth = ls->level_depth_el[absLevel] ? ls->level_depth_el[absLevel] : 1u;
                const uint32_t dstPitch = ls->level_row_pitch[absLevel];
                const size_t copyRowBytes = static_cast<size_t>(ew) * ls->bpp;
                const size_t srcPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                const size_t srcSlicePitch = bytesPerImage ? bytesPerImage : (srcPitch * eh);
                const uint64_t dstSliceStride = ls->level_slice_stride_bytes[absLevel];
                const uint8_t *srcBase = static_cast<const uint8_t *>(pixelBytes);
                uint8_t *lvlBase = static_cast<uint8_t *>(root.mappedCpuBase) +
                                   (ls->is_3d ? 0ull : (static_cast<uint64_t>(absSlice) * ls->slice_stride_bytes)) +
                                   ls->level_offset_bytes[absLevel];
                for (uint32_t z = 0u; z < rzCount; ++z) {
                    const uint32_t absZ = rzStart + z;
                    if (ls->is_3d && absZ >= levelDepth) {
                        break;
                    }
                    uint8_t *dst = lvlBase +
                                   (ls->is_3d ? (static_cast<uint64_t>(absZ) * dstSliceStride) : 0ull) +
                                   static_cast<uint64_t>(ey) * dstPitch +
                                   static_cast<uint64_t>(ex) * ls->bpp;
                    const uint8_t *src = srcBase + static_cast<size_t>(z) * srcSlicePitch;
                    if (srcPitch == dstPitch && copyRowBytes == dstPitch) {
                        memcpy(dst, src, static_cast<size_t>(dstPitch) * eh);
                    } else {
                        for (uint32_t y = 0u; y < eh; ++y) {
                            memcpy(dst + static_cast<size_t>(y) * dstPitch,
                                   src + static_cast<size_t>(y) * srcPitch,
                                   copyRowBytes);
                        }
                    }
                }
                if (ls->is_3d) {
                    if (rzCount <= 8u) {
                        for (uint32_t z = 0u; z < rzCount && (rzStart + z) < levelDepth; ++z) {
                            [root notifyDirtyLinearShadowSlice:(rzStart + z) level:absLevel x:rx y:ry w:rw h:rh];
                        }
                    } else if (_nvDevice) {
                        [_nvDevice notifyDirtyFaceLevelsForResource:root face:0u levelMask:(1u << (absLevel & 15u))];
                    }
                } else {
                    [root notifyDirtyLinearShadowSlice:absSlice level:absLevel x:rx y:ry w:rw h:rh];
                }
            }
            return;
        }
        nvmtl_texture_cpu_upload(&_layout,
                                 _cpuBase,
                                 absLevel,
                                 absSlice,
                                 static_cast<uint32_t>(region.origin.x),
                                 static_cast<uint32_t>(region.origin.y),
                                 static_cast<uint32_t>(region.origin.z),
                                 static_cast<uint32_t>(region.size.width),
                                 static_cast<uint32_t>(region.size.height),
                                 static_cast<uint32_t>(region.size.depth),
                                 pixelBytes,
                                 bytesPerRow,
                                 bytesPerImage);

        if (_layout.size_bytes > 0u) {
            uint64_t dirtyStart = 0u;
            uint64_t dirtyLen = _layout.size_bytes;
            if (absLevel < _layout.mip_levels && _layout.dim != NVMTL_TEX_DIM_3D) {
                const uint64_t sliceStride =
                    _layout.array_stride_bytes ? _layout.array_stride_bytes : _layout.size_bytes;
                const uint64_t sliceBase = static_cast<uint64_t>(absSlice) * sliceStride;
                const uint64_t lvlOff = _layout.levels[absLevel].offset_bytes;
                const uint64_t nextOff =
                    (absLevel + 1u < _layout.mip_levels) ? _layout.levels[absLevel + 1u].offset_bytes : sliceStride;
                if (sliceBase + lvlOff < _layout.size_bytes && nextOff > lvlOff) {
                    dirtyStart = sliceBase + lvlOff;
                    dirtyLen = nextOff - lvlOff;
                }
            }
            [self markDirtyByteRangeStart:dirtyStart length:dirtyLen];
        }
    }
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region
            mipmapLevel:level
                  slice:0u
              withBytes:pixelBytes
            bytesPerRow:bytesPerRow
          bytesPerImage:0u];
}

- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice {
    if (!pixelBytes) {
        return;
    }
    NVMTLTexture *root = [self rootTexture];
    if (root != self && root->_surfaceRef) {
        if (!_ticBaseLevel && !_ticBaseSlice)
            [root getBytes:pixelBytes
                  bytesPerRow:bytesPerRow
                bytesPerImage:bytesPerImage
                   fromRegion:region
                  mipmapLevel:level
                        slice:slice];
        return;
    }
    if (_surfaceRef) {
        if (_surfaceBpp && !validLinearRegion(_layout, region, level, slice, bytesPerRow, _surfaceBpp)) {
            return;
        }
        const bool needsStaging = !_usesLockedSurfaceAccess && _isVramBacked && _nvDevice;
        if (needsStaging && ![_nvDevice syncVramIOSurfaceTexture:self toSysmem:YES]) {
            return;
        }
        const NSUInteger plane = [self iosurfacePlane];
        if (IOSurfaceLock(_surfaceRef, kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) {
            return;
        }
        const void *base = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBaseAddressOfPlane(_surfaceRef, plane)
                                                               : IOSurfaceGetBaseAddress(_surfaceRef);
        const size_t srcPitch = IOSurfaceGetPlaneCount(_surfaceRef) ? IOSurfaceGetBytesPerRowOfPlane(_surfaceRef, plane)
                                                                    : IOSurfaceGetBytesPerRow(_surfaceRef);
        if (base) {
            if (_surfaceBpp > 0u && srcPitch > 0u) {
                const size_t copyRowBytes = static_cast<size_t>(region.size.width) * _surfaceBpp;
                const size_t dstPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                const uint8_t *src = static_cast<const uint8_t *>(base) +
                                     static_cast<size_t>(region.origin.y) * srcPitch +
                                     static_cast<size_t>(region.origin.x) * _surfaceBpp;
                uint8_t *dst = static_cast<uint8_t *>(pixelBytes);
                for (NSUInteger y = 0u; y < region.size.height; ++y) {
                    memcpy(dst + y * dstPitch, src + y * srcPitch, copyRowBytes);
                }
            } else if (_layout.is_linear) {
                nvmtl_texture_cpu_download(&_layout,
                                           base,
                                           static_cast<uint32_t>(level),
                                           static_cast<uint32_t>(slice),
                                           static_cast<uint32_t>(region.origin.x),
                                           static_cast<uint32_t>(region.origin.y),
                                           static_cast<uint32_t>(region.origin.z),
                                           static_cast<uint32_t>(region.size.width),
                                           static_cast<uint32_t>(region.size.height),
                                           static_cast<uint32_t>(region.size.depth),
                                           pixelBytes,
                                           bytesPerRow,
                                           bytesPerImage);
            }
        }
        (void)IOSurfaceUnlock(_surfaceRef, kIOSurfaceLockReadOnly, nullptr);
        return;
    }

    if (_cpuBase) {
        const uint32_t absLevel = static_cast<uint32_t>(level + _ticBaseLevel);
        const uint32_t absSlice = static_cast<uint32_t>(slice + _ticBaseSlice);
        if (root.buffer && !root.usesLinearShadow && _layout.is_linear && _layout.dim == NVMTL_TEX_DIM_1D) {
            const size_t stride = _layout.width ? _layout.size_bytes / _layout.width : 0;
            if (_ticBaseLevel ||
                _ticBaseSlice ||
                !validLinearRegion(_layout, region, level, slice, bytesPerRow, stride))
                return;
            const size_t start = region.origin.x * stride;
            const size_t length = region.size.width * stride;
            auto *mapped = static_cast<uint8_t *>(_cpuBase) + start;
            memmove(pixelBytes, mapped, length);
            return;
        }
        if (root.usesLinearShadow && root.mappedCpuBase) {
            const NVMTLLinearShadowLayout *ls = root.linearShadowLayout;
            if (absLevel < ls->mip_levels &&
                (ls->is_3d ? (absSlice == 0u) : (absSlice < ls->array_len)) &&
                region.size.width > 0u &&
                region.size.height > 0u) {
                const uint32_t bw = ls->block_width ? ls->block_width : 1u;
                const uint32_t bh = ls->block_height ? ls->block_height : 1u;
                const uint32_t ex = static_cast<uint32_t>(region.origin.x) / bw;
                const uint32_t ey = static_cast<uint32_t>(region.origin.y) / bh;
                const uint32_t ew = (static_cast<uint32_t>(region.size.width) + bw - 1u) / bw;
                const uint32_t eh = (static_cast<uint32_t>(region.size.height) + bh - 1u) / bh;
                const uint32_t rzStart = ls->is_3d ? static_cast<uint32_t>(region.origin.z) : 0u;
                const uint32_t rzCount =
                    ls->is_3d ? (region.size.depth ? static_cast<uint32_t>(region.size.depth) : 1u) : 1u;
                const uint32_t levelDepth = ls->level_depth_el[absLevel] ? ls->level_depth_el[absLevel] : 1u;
                const uint32_t srcPitch = ls->level_row_pitch[absLevel];
                const size_t copyRowBytes = static_cast<size_t>(ew) * ls->bpp;
                const size_t dstPitch = bytesPerRow ? bytesPerRow : copyRowBytes;
                const size_t dstSlicePitch = bytesPerImage ? bytesPerImage : (dstPitch * eh);
                const uint64_t srcSliceStride = ls->level_slice_stride_bytes[absLevel];
                const uint8_t *lvlBase =
                    static_cast<const uint8_t *>(root.mappedCpuBase) +
                    (ls->is_3d ? 0ull : (static_cast<uint64_t>(absSlice) * ls->slice_stride_bytes)) +
                    ls->level_offset_bytes[absLevel];
                uint8_t *dstBase = static_cast<uint8_t *>(pixelBytes);
                for (uint32_t z = 0u; z < rzCount; ++z) {
                    const uint32_t absZ = rzStart + z;
                    if (ls->is_3d && absZ >= levelDepth) {
                        break;
                    }
                    const uint8_t *src = lvlBase +
                                         (ls->is_3d ? (static_cast<uint64_t>(absZ) * srcSliceStride) : 0ull) +
                                         static_cast<uint64_t>(ey) * srcPitch +
                                         static_cast<uint64_t>(ex) * ls->bpp;
                    uint8_t *dst = dstBase + static_cast<size_t>(z) * dstSlicePitch;
                    if (srcPitch == dstPitch && copyRowBytes == srcPitch) {
                        memcpy(dst, src, static_cast<size_t>(srcPitch) * eh);
                    } else {
                        for (uint32_t y = 0u; y < eh; ++y) {
                            memcpy(dst + static_cast<size_t>(y) * dstPitch,
                                   src + static_cast<size_t>(y) * srcPitch,
                                   copyRowBytes);
                        }
                    }
                }
            }
            return;
        }
        nvmtl_texture_cpu_download(&_layout,
                                   _cpuBase,
                                   absLevel,
                                   absSlice,
                                   static_cast<uint32_t>(region.origin.x),
                                   static_cast<uint32_t>(region.origin.y),
                                   static_cast<uint32_t>(region.origin.z),
                                   static_cast<uint32_t>(region.size.width),
                                   static_cast<uint32_t>(region.size.height),
                                   static_cast<uint32_t>(region.size.depth),
                                   pixelBytes,
                                   bytesPerRow,
                                   bytesPerImage);
    }
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0u fromRegion:region mipmapLevel:level slice:0u];
}

- (nullable id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor *)descriptor
    API_AVAILABLE(macos(26.0)) {
    if (!descriptor)
        return nil;
    return [self newTextureViewWithPixelFormat:descriptor.pixelFormat
                                   textureType:descriptor.textureType
                                        levels:descriptor.levelRange
                                        slices:descriptor.sliceRange
                                       swizzle:descriptor.swizzle];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:[self textureType]
                                        levels:NSMakeRange(0u, _ticNumLevels)
                                        slices:NSMakeRange(0u, _ticSliceCount)
                                       swizzle:MTLTextureSwizzleChannelsDefault];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange {
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:MTLTextureSwizzleChannelsDefault];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle {
    // A rejected view must not release an uninitialized MTLIOAccelTexture.
    if (!textureRangeFits(levelRange, _ticNumLevels))
        return nil;
    if (swizzle.red > MTLTextureSwizzleAlpha ||
        swizzle.green > MTLTextureSwizzleAlpha ||
        swizzle.blue > MTLTextureSwizzleAlpha ||
        swizzle.alpha > MTLTextureSwizzleAlpha) {
#ifdef DEBUG
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSLog(@"NVMTLDriver rejected an invalid texture view swizzle");
        });
#endif
        return nil;
    }
    const auto parentType = _ticTextureType;
    const bool sliced =
        parentType == MTLTextureType3D && (textureType == MTLTextureType2D || textureType == MTLTextureType2DArray);
    if ((!sliced && !textureRangeFits(sliceRange, _ticSliceCount)) ||
        (textureType == MTLTextureType3D && parentType != MTLTextureType3D) ||
        ((textureType == MTLTextureTypeTextureBuffer) != (parentType == MTLTextureTypeTextureBuffer)))
        return nil;
    const NSRange levels = NSMakeRange(_ticBaseLevel + levelRange.location, levelRange.length);
    if (sliced && !textureRangeFits(sliceRange, _layout.depth))
        return nil;
    const NSRange slices = NSMakeRange(_ticBaseSlice + sliceRange.location, sliceRange.length);
    if (!validTextureViewGeometry(_layout, textureType, levels, slices) ||
        !supportsTextureFormat(static_cast<NVMTLDevice *>(self.device), pixelFormat) ||
        ![MTLIOAccelTexture instancesRespondToSelector:@selector(initWithTexture:
                                                                     pixelFormat:textureType:levels:slices:swizzle:)])
        return nil;
    return static_cast<id<MTLTexture>>([[NVMTLTexture alloc] initWithParentTexture:self
                                                                       pixelFormat:pixelFormat
                                                                       textureType:textureType
                                                                            levels:levelRange
                                                                            slices:sliceRange
                                                                           swizzle:swizzle]);
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                           resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                           resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat textureType:textureType levels:levelRange slices:sliceRange];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle
                                           resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:swizzle];
}

- (NSUInteger)sparseSurfaceDefaultValue {
    return 0u;
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {self.shaderTextureHandle};
    return rid;
}

@end

@implementation NVMTLSamplerState {
    __weak NVMTLDevice *_nvDevice;
    uint32_t _tscSlot;
    NVMTLTscDesc _tscDesc;
    NVMTLSamplerDesc _samplerDesc;
}

- (uint32_t)tscSlot {
    return _tscSlot;
}
- (NVMTLTscDesc)tscDesc {
    return _tscDesc;
}
- (NVMTLSamplerDesc)samplerDesc {
    return _samplerDesc;
}
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {static_cast<uint64_t>(nvmtlSamplerHandle(_tscSlot))};
    return rid;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLSamplerDescriptor *)descriptor {
    if (!device || !descriptor) {
        return nil;
    }
    NVMTLSamplerDesc sd {};
    if (@available(macOS 26.0, *)) {
        constexpr float kLodBiasMin = -16.0f;
        constexpr float kLodBiasMax = 15.999f;
        constexpr float kLodBiasScale = 1 << 6;
        const float bias = descriptor.lodBias;
        const MTLSamplerReductionMode reduction = descriptor.reductionMode;
        if (!(bias >= kLodBiasMin && bias <= kLodBiasMax) || reduction > MTLSamplerReductionModeMaximum) {
#ifdef DEBUG
            static dispatch_once_t once;
            dispatch_once(&once, ^{
                NSLog(@"NVMTLDriver rejected sampler reduction mode %lu or LOD bias %g", reduction, bias);
            });
#endif
            return nil;
        }
        // Metal specifies S4.6, while the TSC stores eight fractional bits.
        constexpr float kMaxEncodedBias = -kLodBiasMin - 1.0f / kLodBiasScale;
        sd.lod_bias = std::min(std::round(bias * kLodBiasScale) / kLodBiasScale, kMaxEncodedBias);
        static_assert(MTLSamplerReductionModeWeightedAverage == NVB197_TEXSAMP1_REDUCTION_FILTER_RED_NONE);
        static_assert(MTLSamplerReductionModeMinimum == NVB197_TEXSAMP1_REDUCTION_FILTER_RED_MINIMUM);
        static_assert(MTLSamplerReductionModeMaximum == NVB197_TEXSAMP1_REDUCTION_FILTER_RED_MAXIMUM);
        sd.reduction_filter = static_cast<uint32_t>(reduction);
    }
    self = [super initWithDevice:device samplerDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;

    sd.addr_u = toHwAddressMode(descriptor.sAddressMode);
    sd.addr_v = toHwAddressMode(descriptor.tAddressMode);
    sd.addr_w = toHwAddressMode(descriptor.rAddressMode);
    sd.mag_filter = (descriptor.magFilter == MTLSamplerMinMagFilterLinear) ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.min_filter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear) ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    if (descriptor.mipFilter == MTLSamplerMipFilterLinear) {
        sd.mip_filter = NVMTL_MIP_FILTER_LINEAR;
    } else if (descriptor.mipFilter == MTLSamplerMipFilterNearest) {
        sd.mip_filter = NVMTL_MIP_FILTER_NEAREST;
    } else {
        sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    }
    sd.max_anisotropy = static_cast<uint32_t>(descriptor.maxAnisotropy ? descriptor.maxAnisotropy : 1u);
    sd.lod_min_clamp = descriptor.lodMinClamp;
    sd.lod_max_clamp = descriptor.lodMaxClamp;
    sd.normalized_coords = descriptor.normalizedCoordinates ? true : false;
    sd.compare_enable = (descriptor.compareFunction != MTLCompareFunctionNever);
    sd.compare_func = toHwCompareFunc(descriptor.compareFunction);
    SEL border = sel_registerName("borderColorSPI");
    if ([descriptor respondsToSelector:border] &&
        reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, border) == NVMTL_BORDER_CUSTOM) {
        SEL format = sel_registerName("pixelFormat");
        if (![descriptor respondsToSelector:format])
            return nil;
        const NSUInteger pixelFormat = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(descriptor, format);
        NVMTLFormatInfo info {};
        sd.integer_border = nvmtl_format_lookup_for_device(device.hwInfo, pixelFormat, &info) && info.is_integer;
        sd.border_color = NVMTL_BORDER_CUSTOM;
        const SEL components[] {sel_registerName("customBorderColorValue_0"),
                                sel_registerName("customBorderColorValue_1"),
                                sel_registerName("customBorderColorValue_2"),
                                sel_registerName("customBorderColorValue_3")};
        for (unsigned i = 0; i < std::size(components); ++i) {
            if (![descriptor respondsToSelector:components[i]])
                return nil;
            sd.border_components[i] = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(descriptor, components[i]);
        }
    } else if (descriptor.borderColor == MTLSamplerBorderColorOpaqueWhite) {
        sd.border_color = NVMTL_BORDER_OPAQUE_WHITE;
    } else if (descriptor.borderColor == MTLSamplerBorderColorOpaqueBlack) {
        sd.border_color = NVMTL_BORDER_OPAQUE_BLACK;
    } else {
        sd.border_color = NVMTL_BORDER_TRANSPARENT_BLACK;
    }
    SEL seamsSel = sel_registerName("forceSeamsOnCubemapFiltering");
    if ([descriptor respondsToSelector:seamsSel]) {
        sd.force_seams_on_cubemaps =
            reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, seamsSel) ? true : false;
    }

    _samplerDesc = sd;
    nvmtl_sampler_pack_tsc(device.hwInfo, &sd, &_tscDesc);
    _tscSlot = [device allocTscSlotWithDescriptor:&_tscDesc];
    return _tscSlot ? self : nil;
}

- (void)dealloc {
    NVMTLDevice *dev = _nvDevice;
    if (dev && _tscSlot != 0u) {
        [dev freeTscSlot:_tscSlot];
        _tscSlot = 0u;
    }
}

@end

@implementation NVMTLDepthStencilState {
    NVMTLDepthStencilStateHW _hwState;
}

- (MTLResourceID)gpuResourceID {
    // The render encoder emits registers directly. There is no GPU-addressable depth/stencil record.
    return {};
}

- (NVMTLDepthStencilStateHW)hwState {
    return _hwState;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLDepthStencilDescriptor *)descriptor {
    if (!device || !descriptor) {
        return nil;
    }
    self = [super initWithDevice:device depthStencilDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    memset(&_hwState, 0, sizeof(_hwState));
    _hwState.depth_compare = toHwCompareFunc(descriptor.depthCompareFunction);
    _hwState.depth_write_enable = descriptor.depthWriteEnabled ? true : false;
    _hwState.depth_test_enable =
        (descriptor.depthCompareFunction != MTLCompareFunctionAlways) || descriptor.depthWriteEnabled;

    MTLStencilDescriptor *f = descriptor.frontFaceStencil;
    MTLStencilDescriptor *b = descriptor.backFaceStencil;
    _hwState.stencil_enable = (f != nil || b != nil);

    if (f) {
        _hwState.front.compare = toHwCompareFunc(f.stencilCompareFunction);
        _hwState.front.stencil_fail = toHwStencilOp(f.stencilFailureOperation);
        _hwState.front.depth_fail = toHwStencilOp(f.depthFailureOperation);
        _hwState.front.depth_pass = toHwStencilOp(f.depthStencilPassOperation);
        _hwState.front.read_mask = static_cast<uint8_t>(f.readMask & UINT8_MAX);
        _hwState.front.write_mask = static_cast<uint8_t>(f.writeMask & UINT8_MAX);
    } else {
        _hwState.front.compare = NVMTL_CMP_ALWAYS;
        _hwState.front.read_mask = UINT8_MAX;
        _hwState.front.write_mask = UINT8_MAX;
    }

    if (b) {
        _hwState.back.compare = toHwCompareFunc(b.stencilCompareFunction);
        _hwState.back.stencil_fail = toHwStencilOp(b.stencilFailureOperation);
        _hwState.back.depth_fail = toHwStencilOp(b.depthFailureOperation);
        _hwState.back.depth_pass = toHwStencilOp(b.depthStencilPassOperation);
        _hwState.back.read_mask = static_cast<uint8_t>(b.readMask & UINT8_MAX);
        _hwState.back.write_mask = static_cast<uint8_t>(b.writeMask & UINT8_MAX);
    } else {
        _hwState.back = _hwState.front;
    }
    return self;
}

@end

@implementation NVMTLHeap {
    NVMTLDevice *_nvDevice;
    __unsafe_unretained MTLIOAccelResource *_backingResource;
    void *_backingCpuBase;
    BOOL _isVramBacked;
    BOOL _isDualBackedManaged;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (nullable MTLIOAccelResource *)backingResource {
    return _backingResource;
}
- (nullable void *)backingCpuBase {
    return _backingCpuBase;
}
- (BOOL)isVramBacked {
    return _isVramBacked;
}
- (BOOL)isDualBackedManaged {
    return _isDualBackedManaged;
}

- (uint64_t)gpuAddress {
    return [super gpuAddress];
}

- (void)markDirtyRangeStart:(uint64_t)start length:(uint64_t)length {
    if (!_isDualBackedManaged || length == 0u || !_backingResource || !_nvDevice) {
        return;
    }
    const uint64_t total = static_cast<uint64_t>([self size]);
    if (start >= total) {
        return;
    }
    if (length > total - start) {
        length = total - start;
    }
    [_nvDevice notifyDirtyBufferRangeForResource:_backingResource offset:start length:length];
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return [super setPurgeableState:state];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLHeapDescriptor *)descriptor {
    if (!device || !descriptor || descriptor.size == 0u || descriptor.storageMode == MTLStorageModeMemoryless) {
        return nil;
    }

    const MTLStorageMode sm = descriptor.storageMode;
    const BOOL isPrivate = (sm == MTLStorageModePrivate);
    const BOOL isManaged = (sm == MTLStorageModeManaged);
    const BOOL useVidMem = (isPrivate || isManaged);
    const NSUInteger alignedSize = static_cast<NSUInteger>(pageAlign4K(static_cast<uint64_t>(descriptor.size)));

    IOAccelNewResourceArgs args {};
    args.data.type = useVidMem ? kVideoMemory : kSystemMemory;
    args.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    if ([MTLIOAccelHeap instancesRespondToSelector:@selector(initWithDevice:size:options:args:argsSize:desc:)]) {
        self = [super initWithDevice:device
                                size:alignedSize
                             options:descriptor.resourceOptions
                                args:&args
                            argsSize:sizeof(args)
                                desc:descriptor];
    } else {
        self = [super initWithDevice:device
                                size:alignedSize
                             options:descriptor.resourceOptions
                                args:&args
                            argsSize:sizeof(args)];
    }
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _isVramBacked = useVidMem;
    _isDualBackedManaged = (isManaged && useVidMem);
    if (_isDualBackedManaged) {
        (void)[device ensureDirtyRingReady];
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarHeapResource >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)self);
        _backingResource =
            *reinterpret_cast<__unsafe_unretained MTLIOAccelResource *const *>(raw + abi->ivarHeapResource);
    }
    if (!isPrivate && _backingResource)
        _backingCpuBase = [_backingResource virtualAddress];
    return self;
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (length == 0u || !_nvDevice || (options & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    MTLResourceOptions effOpts = (options & ~MTLResourceStorageModeMask) |
                                 (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift);
    MTLSizeAndAlign sa = [_nvDevice heapBufferSizeAndAlignWithLength:length options:effOpts];
    NSUInteger offset = 0u;
    MTLIOAccelResource *subRes = [self newSubResourceWithLength:sa.size
                                                      alignment:sa.align
                                                        options:effOpts
                                                         offset:&offset];
    if (!subRes) {
        return nil;
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithHeap:self
                                                               resource:subRes
                                                                 offset:offset
                                                                 length:length
                                                           isVramBacked:_isVramBacked]);
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
                                       offset:(NSUInteger)offset {
    if (length == 0u || !_nvDevice || (options & MTLResourceStorageModeMask) == MTLResourceStorageModeMemoryless) {
        return nil;
    }
    MTLResourceOptions effOpts = (options & ~MTLResourceStorageModeMask) |
                                 (static_cast<MTLResourceOptions>([self storageMode]) << MTLResourceStorageModeShift);
    MTLSizeAndAlign sa = [_nvDevice heapBufferSizeAndAlignWithLength:length options:effOpts];
    MTLIOAccelResource *subRes = [self newSubResourceAtOffset:offset
                                                   withLength:sa.size
                                                    alignment:sa.align
                                                      options:effOpts];
    if (!subRes) {
        return nil;
    }
    return static_cast<id<MTLBuffer>>([[NVMTLBuffer alloc] initWithHeap:self
                                                               resource:subRes
                                                                 offset:offset
                                                                 length:length
                                                           isVramBacked:_isVramBacked]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!descriptor ||
        descriptor.storageMode == MTLStorageModeMemoryless ||
        !supportsTextureFormat(_nvDevice, descriptor.pixelFormat)) {
        return nil;
    }
    MTLTextureDescriptor *effDesc = descriptor;
    if (descriptor.storageMode != [self storageMode]) {
        effDesc = [descriptor copy];
        effDesc.storageMode = [self storageMode];
    }
    if (!validateTextureDescriptorForDevice(effDesc, _nvDevice)) {
        return nil;
    }
    MTLSizeAndAlign sa = [_nvDevice heapTextureSizeAndAlignWithDescriptor:effDesc];
    NSUInteger offset = 0u;
    MTLIOAccelResource *subRes = [self newSubResourceWithLength:sa.size
                                                      alignment:sa.align
                                                        options:effDesc.resourceOptions
                                                         offset:&offset];
    if (!subRes) {
        return nil;
    }
    NVMTLTexture *tex = [[NVMTLTexture alloc] initWithHeap:self
                                                  resource:subRes
                                                    offset:offset
                                                    length:sa.size
                                                    device:_nvDevice
                                                descriptor:effDesc
                                              isVramBacked:_isVramBacked];
    return static_cast<id<MTLTexture>>(tex);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset {
    if (!descriptor ||
        descriptor.storageMode == MTLStorageModeMemoryless ||
        !supportsTextureFormat(_nvDevice, descriptor.pixelFormat)) {
        return nil;
    }
    MTLTextureDescriptor *effDesc = descriptor;
    if (descriptor.storageMode != [self storageMode]) {
        effDesc = [descriptor copy];
        effDesc.storageMode = [self storageMode];
    }
    if (!validateTextureDescriptorForDevice(effDesc, _nvDevice)) {
        return nil;
    }
    MTLSizeAndAlign sa = [_nvDevice heapTextureSizeAndAlignWithDescriptor:effDesc];
    MTLIOAccelResource *subRes = [self newSubResourceAtOffset:offset
                                                   withLength:sa.size
                                                    alignment:sa.align
                                                      options:effDesc.resourceOptions];
    if (!subRes) {
        return nil;
    }
    NVMTLTexture *tex = [[NVMTLTexture alloc] initWithHeap:self
                                                  resource:subRes
                                                    offset:offset
                                                    length:sa.size
                                                    device:_nvDevice
                                                descriptor:effDesc
                                              isVramBacked:_isVramBacked];
    return static_cast<id<MTLTexture>>(tex);
}

- (NSArray<id<MTLResource>> *)trackedResources {
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:1];
    if (_backingResource) {
        [arr addObject:_backingResource];
    }
    return arr;
}

@end

uint64_t NVMTLAllocationSize(NSArray *allocations) {
    uint64_t total = 0;
    __block NSMutableSet<NVMTLBuffer *> *slabs = nil;
    for (id allocation in allocations) {
        // The resident unit is a slab, shared across stages and pipelines.
        if (NVMTLVisitPipelineBuffers(allocation, ^(NVMTLBuffer *buffer) {
                if (!slabs)
                    slabs = [[NSMutableSet alloc] init];
                [slabs addObject:buffer];
            }))
            continue;
        if ([allocation respondsToSelector:@selector(allocatedSize)])
            total += [allocation allocatedSize];
        else if ([allocation respondsToSelector:@selector(currentAllocatedSize)])
            total += [allocation currentAllocatedSize];
    }
    for (NVMTLBuffer *buffer in slabs)
        total += buffer.allocatedSize;
    return total;
}

@implementation NVMTLResidencySet {
    __weak NVMTLDevice *_nvDevice;
    NSString *_label;
    std::mutex _lock;
    NSMutableSet<id> *_pendingSet;
    NSArray<id> *_committedArray;
    uint64_t _committedAllocatedSize;
    BOOL _resident;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLResidencySetDescriptor *)descriptor API_AVAILABLE(macos(15.0)) {
    if (!device || !descriptor) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _label = [descriptor.label copy];
    NSUInteger cap = descriptor.initialCapacity ? descriptor.initialCapacity : 16u;
    _pendingSet = [[NSMutableSet alloc] initWithCapacity:cap];
    _committedArray = @[];
    _committedAllocatedSize = 0u;
    _resident = NO;
    return self;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}

- (uint64_t)allocatedSize {
    std::lock_guard<std::mutex> lock(_lock);
    return _committedAllocatedSize;
}

- (NSUInteger)allocationCount {
    std::lock_guard<std::mutex> lock(_lock);
    return _pendingSet.count;
}

- (void)requestResidency {
    std::lock_guard<std::mutex> lock(_lock);
    _resident = YES;
}

- (void)endResidency {
    std::lock_guard<std::mutex> lock(_lock);
    _resident = NO;
}

- (void)addAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0)) {
    if (!allocation) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    [_pendingSet addObject:allocation];
}

- (void)addAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                 count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!allocations || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (allocations[i]) {
            [_pendingSet addObject:allocations[i]];
        }
    }
}

- (void)removeAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0)) {
    if (!allocation) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    [_pendingSet removeObject:allocation];
}

- (void)removeAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                    count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    if (!allocations || count == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(_lock);
    for (NSUInteger i = 0u; i < count; ++i) {
        if (allocations[i]) {
            [_pendingSet removeObject:allocations[i]];
        }
    }
}

- (void)removeAllAllocations {
    std::lock_guard<std::mutex> lock(_lock);
    [_pendingSet removeAllObjects];
}

- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation API_AVAILABLE(macos(15.0)) {
    if (!anAllocation) {
        return NO;
    }
    std::lock_guard<std::mutex> lock(_lock);
    return [_pendingSet containsObject:anAllocation];
}

- (NSArray<id<MTLAllocation>> *)allAllocations API_AVAILABLE(macos(15.0)) {
    std::lock_guard<std::mutex> lock(_lock);
    return [_pendingSet allObjects];
}

- (void)commit {
    std::lock_guard<std::mutex> lock(_lock);
    NSArray<id> *snap = [_pendingSet allObjects];
    _committedArray = snap;
    _committedAllocatedSize = NVMTLAllocationSize(snap);
}

- (NSArray *)committedAllocationsSnapshot NS_RETURNS_RETAINED {
    std::lock_guard<std::mutex> lock(_lock);
    return _committedArray ? _committedArray : @[];
}

@end

@implementation NVMTLFence {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    uint64_t _nextProducerOrder;
    std::vector<std::shared_ptr<NVMTLFenceProducer>> _pendingProducers;
    std::vector<std::shared_ptr<NVMTLFenceProducer>> _pendingWaits;
    __weak NVMTLCommandQueue *_lastQueue;
    uint32_t _issued;
    std::atomic<uint32_t> _retired;
    std::atomic<NVMTLFenceState> _committed;
    uint32_t _semSlot;
    uint64_t _semGpuVa;
    NVMTLBuffer *_semBackingBuf;
    BOOL _hasSemSlot;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _retired.store(0, std::memory_order_relaxed);
    _committed.store(NVMTLFenceState {}, std::memory_order_relaxed);
    _semSlot = 0u;
    _semGpuVa = 0u;
    _semBackingBuf = nil;
    NVMTLBuffer *backingBuf = nil;
    _hasSemSlot = [device allocFenceSemSlot:&_semSlot gpuVa:&_semGpuVa backingBuffer:&backingBuf];
    _semBackingBuf = backingBuf;
    if (!_hasSemSlot || !_semGpuVa || !_semBackingBuf.contents)
        return nil;
    return self;
}

- (void)dealloc {
    if (_hasSemSlot && _nvDevice) {
        [_nvDevice freeFenceSemSlot:_semSlot];
        _hasSemSlot = NO;
    }
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (void)setLabel:(nullable NSString *)label {
    _label = [label copy];
}
- (uint64_t)semGpuVa {
    return _semGpuVa;
}
- (nullable NVMTLBuffer *)semBackingBuffer {
    return _semBackingBuf;
}

// The device commit lock orders registration, cancellation and publication across all queues.
- (void)commitUse:(NVMTLFenceUse &)use queue:(NVMTLCommandQueue *)queue {
    if (!use.update) {
        use.prior = std::make_shared<NVMTLFenceProducer>();
        use.prior->generation = _nextProducerOrder;
        use.prior->value = self.currentSignalValue;
        if (!_pendingProducers.empty())
            _pendingWaits.push_back(use.prior);
        return;
    }
    use.update->generation = ++_nextProducerOrder;
    use.update->pendingQueue = queue;
    _pendingProducers.push_back(use.update);
}

- (BOOL)hasPendingProducerForUse:(const NVMTLFenceUse &)use queue:(NVMTLCommandQueue *)queue {
    const uint64_t waitOrder = use.prior->generation;
    for (const auto &producer : _pendingProducers) {
        if (producer->generation > waitOrder)
            break;
        // The native FIFO has already forwarded every earlier buffer on this queue.
        if (producer->pendingQueue != queue)
            return YES;
    }
    return NO;
}

- (void)removePendingUse:(const NVMTLFenceUse &)use {
    if (use.prior)
        std::erase(_pendingWaits, use.prior);
    if (use.update)
        std::erase(_pendingProducers, use.update);
}

- (void)rejectUse:(const NVMTLFenceUse &)use {
    [self removePendingUse:use];
    if (use.update)
        use.update->pendingQueue = nil;
}

- (uint32_t)reserveSignal {
    _issued = _issued == UINT32_MAX ? 1u : _issued + 1u;
    return _issued;
}

- (uint32_t)waitValueForUse:(const NVMTLFenceUse &)use queue:(NVMTLCommandQueue *)queue {
    return _lastQueue == queue ? self.currentSignalValue : use.prior->value;
}

- (void)publishUse:(const NVMTLFenceUse &)use {
    [self removePendingUse:use];
    if (!use.update)
        return;
    // A later producer can reach the kernel first. Only advance waits that included this update.
    for (const auto &wait : _pendingWaits) {
        if (wait->generation >= use.update->generation)
            wait->value = use.signal.value;
    }
    _lastQueue = use.update->pendingQueue;
    use.update->pendingQueue = nil;
    _committed.store(use.signal, std::memory_order_release);
}

- (void)retireSignal:(uint32_t)value {
    // A rejected release must satisfy forwarded waits. An older GPU store may race that repair,
    // so each retirement restores the retired floor without releasing newer in-flight work.
    auto floor = _retired.load(std::memory_order_acquire);
    while (!floor || static_cast<int32_t>(value - floor) > 0) {
        if (_retired.compare_exchange_weak(floor, value, std::memory_order_acq_rel, std::memory_order_acquire)) {
            floor = value;
            break;
        }
    }
    auto *slot = static_cast<uint32_t *>(_semBackingBuf.contents) + _semSlot;
    uint32_t current = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    while (!current || static_cast<int32_t>(floor - current) > 0) {
        if (__atomic_compare_exchange_n(slot, &current, floor, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
            break;
    }
}

- (uint32_t)currentSignalValue {
    return _committed.load(std::memory_order_acquire).value;
}

- (uint32_t)lastUpdatedStages {
    return _committed.load(std::memory_order_acquire).stages;
}

@end

@implementation NVMTLCounter {
    NSString *_name;
}

- (instancetype)initWithName:(NSString *)name {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = [name copy];
    return self;
}

- (NSString *)name {
    return _name;
}

- (BOOL)isEqual:(id)object {
    if (self == object) {
        return YES;
    }
    if (!object || ![object respondsToSelector:@selector(name)]) {
        return NO;
    }
    return [_name isEqualToString:[object name]];
}

- (NSUInteger)hash {
    return [_name hash];
}

@end

@implementation NVMTLCounterSet {
    NSString *_name;
    NSArray<id<MTLCounter>> *_counters;
}

- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters {
    self = [super init];
    if (!self) {
        return nil;
    }
    _name = [name copy];
    _counters = [counters copy];
    return self;
}

- (NSString *)name {
    return _name;
}
- (NSArray<id<MTLCounter>> *)counters {
    return _counters;
}

- (BOOL)isEqual:(id)object {
    if (self == object) {
        return YES;
    }
    if (!object || ![object respondsToSelector:@selector(name)]) {
        return NO;
    }
    return [_name isEqualToString:[object name]];
}

- (NSUInteger)hash {
    return [_name hash];
}

@end

@implementation NVMTLCounterSampleBuffer {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _sampleCount;
    MTLStorageMode _storageMode;
    NVMTLBuffer *_backingBuffer;
    uint64_t _backingGpuVa;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (NSString *)label {
    return _label ? _label : @"";
}
- (NSUInteger)sampleCount {
    return _sampleCount;
}
- (MTLStorageMode)storageMode {
    return _storageMode;
}
- (NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (uint64_t)backingGpuVa {
    return _backingGpuVa;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLCounterSampleBufferDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device ||
        !descriptor ||
        descriptor.sampleCount == 0u ||
        !descriptor.counterSet ||
        ![descriptor.counterSet.name isEqualToString:MTLCommonCounterSetTimestamp]) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLCounterErrorDomain
                                    code:MTLCounterSampleBufferErrorInvalid
                                userInfo:@{NSLocalizedDescriptionKey : @"Invalid counter sample buffer descriptor"}];
        }
        return nil;
    }

    if (descriptor.storageMode != MTLStorageModeShared && descriptor.storageMode != MTLStorageModePrivate) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLCounterErrorDomain
                           code:MTLCounterSampleBufferErrorInvalid
                       userInfo:@{NSLocalizedDescriptionKey : @"Unsupported storage mode for counter sample buffer"}];
        }
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }

    const NSUInteger totalBytes = descriptor.sampleCount * 16u;
    const MTLResourceOptions resOpts = (descriptor.storageMode == MTLStorageModePrivate) ? MTLResourceStorageModePrivate
                                                                                         : MTLResourceStorageModeShared;
    NVMTLBuffer *buf = [[NVMTLBuffer alloc] initWithDevice:device
                                                    length:totalBytes
                                                   options:resOpts
                                                     bytes:nullptr
                                                    noCopy:NO
                                               deallocator:nil];
    if (!buf || [buf gpuAddress] == 0u) {
        if (error) {
            *error =
                [NSError errorWithDomain:MTLCounterErrorDomain
                                    code:MTLCounterSampleBufferErrorOutOfMemory
                                userInfo:@{NSLocalizedDescriptionKey : @"Failed to allocate counter sample buffer"}];
        }
        return nil;
    }

    // Unsampled entries resolve to MTLCounterErrorValue on both CPU and GPU paths.
    if (descriptor.storageMode == MTLStorageModeShared && [buf contents]) {
        memset([buf contents], UINT8_MAX, totalBytes);
    } else if (descriptor.storageMode != MTLStorageModePrivate || ![device fillPrivateBuffer:buf
                                                                                       value:UINT8_MAX
                                                                                      header:nil]) {
        if (error) {
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorInternal
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to initialize counter samples"}];
        }
        return nil;
    }

    _nvDevice = device;
    _label = descriptor.label ? [descriptor.label copy] : @"";
    _sampleCount = descriptor.sampleCount;
    _storageMode = descriptor.storageMode;
    _backingBuffer = buf;
    _backingGpuVa = [buf gpuAddress];
    return self;
}

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (_storageMode == MTLStorageModePrivate || !_backingBuffer || ![_backingBuffer contents]) {
        return nil;
    }
    if (range.location > _sampleCount || range.length > _sampleCount - range.location) {
        return nil;
    }
    NSMutableData *out = [NSMutableData dataWithLength:range.length * sizeof(uint64_t)];
    if (!out) {
        return nil;
    }
    uint64_t *dst = static_cast<uint64_t *>(out.mutableBytes);
    const uint8_t *base = static_cast<const uint8_t *>([_backingBuffer contents]);
    for (NSUInteger i = 0u; i < range.length; ++i) {
        const uint8_t *rec = base + (range.location + i) * 16u;
        uint32_t payload = 0u;
        uint64_t ts = MTLCounterErrorValue;
        memcpy(&payload, rec, sizeof(payload));
        memcpy(&ts, rec + 8u, sizeof(ts));
        dst[i] = (payload == 1u) ? ts : MTLCounterErrorValue;
    }
    return out;
}

@end

static void mtlDataTypeSizeAndAlign(MTLDataType dt, NSUInteger *outSize, NSUInteger *outAlign) {
    NSUInteger sz = 4u;
    NSUInteger al = 4u;
    switch (dt) {
    case MTLDataTypeBool:
    case MTLDataTypeChar:
    case MTLDataTypeUChar:
        sz = 1u;
        al = 1u;
        break;
    case MTLDataTypeBool2:
    case MTLDataTypeChar2:
    case MTLDataTypeUChar2:
        sz = 2u;
        al = 2u;
        break;
    case MTLDataTypeBool3:
    case MTLDataTypeChar3:
    case MTLDataTypeUChar3:
    case MTLDataTypeBool4:
    case MTLDataTypeChar4:
    case MTLDataTypeUChar4:
        sz = 4u;
        al = 4u;
        break;
    case MTLDataTypeShort:
    case MTLDataTypeUShort:
    case MTLDataTypeHalf:
        sz = 2u;
        al = 2u;
        break;
    case MTLDataTypeShort2:
    case MTLDataTypeUShort2:
    case MTLDataTypeHalf2:
        sz = 4u;
        al = 4u;
        break;
    case MTLDataTypeShort3:
    case MTLDataTypeUShort3:
    case MTLDataTypeHalf3:
    case MTLDataTypeShort4:
    case MTLDataTypeUShort4:
    case MTLDataTypeHalf4:
        sz = 8u;
        al = 8u;
        break;
    case MTLDataTypeInt:
    case MTLDataTypeUInt:
    case MTLDataTypeFloat:
        sz = 4u;
        al = 4u;
        break;
    case MTLDataTypeInt2:
    case MTLDataTypeUInt2:
    case MTLDataTypeFloat2:
    case MTLDataTypeLong:
    case MTLDataTypeULong:
    case MTLDataTypePointer:
    case MTLDataTypeTexture:
    case MTLDataTypeSampler:
    case MTLDataTypeRenderPipeline:
    case MTLDataTypeComputePipeline:
    case MTLDataTypeIndirectCommandBuffer:
    case MTLDataTypeVisibleFunctionTable:
    case MTLDataTypeIntersectionFunctionTable:
    case MTLDataTypePrimitiveAccelerationStructure:
    case MTLDataTypeInstanceAccelerationStructure:
        sz = 8u;
        al = 8u;
        break;
    case MTLDataTypeInt3:
    case MTLDataTypeUInt3:
    case MTLDataTypeFloat3:
    case MTLDataTypeInt4:
    case MTLDataTypeUInt4:
    case MTLDataTypeFloat4:
    case MTLDataTypeLong2:
    case MTLDataTypeULong2:
        sz = 16u;
        al = 16u;
        break;
    case MTLDataTypeLong3:
    case MTLDataTypeULong3:
    case MTLDataTypeLong4:
    case MTLDataTypeULong4:
        sz = 32u;
        al = 32u;
        break;
    // Metal pads three-component matrix columns to the same stride as four.
    case MTLDataTypeFloat2x2:
        al = 2 * sizeof(float);
        sz = 2 * al;
        break;
    case MTLDataTypeFloat2x3:
    case MTLDataTypeFloat2x4:
        al = 4 * sizeof(float);
        sz = 2 * al;
        break;
    case MTLDataTypeFloat3x2:
        al = 2 * sizeof(float);
        sz = 3 * al;
        break;
    case MTLDataTypeFloat3x3:
    case MTLDataTypeFloat3x4:
        al = 4 * sizeof(float);
        sz = 3 * al;
        break;
    case MTLDataTypeFloat4x2:
        al = 2 * sizeof(float);
        sz = 4 * al;
        break;
    case MTLDataTypeFloat4x3:
    case MTLDataTypeFloat4x4:
        al = 4 * sizeof(float);
        sz = 4 * al;
        break;
    case MTLDataTypeHalf2x2:
        al = 2 * sizeof(uint16_t);
        sz = 2 * al;
        break;
    case MTLDataTypeHalf2x3:
    case MTLDataTypeHalf2x4:
        al = 4 * sizeof(uint16_t);
        sz = 2 * al;
        break;
    case MTLDataTypeHalf3x2:
        al = 2 * sizeof(uint16_t);
        sz = 3 * al;
        break;
    case MTLDataTypeHalf3x3:
    case MTLDataTypeHalf3x4:
        al = 4 * sizeof(uint16_t);
        sz = 3 * al;
        break;
    case MTLDataTypeHalf4x2:
        al = 2 * sizeof(uint16_t);
        sz = 4 * al;
        break;
    case MTLDataTypeHalf4x3:
    case MTLDataTypeHalf4x4:
        al = 4 * sizeof(uint16_t);
        sz = 4 * al;
        break;
    default:
        sz = 8u;
        al = 8u;
        break;
    }
    if (outSize)
        *outSize = sz;
    if (outAlign)
        *outAlign = al;
}

struct NVMTLArgSlot {
    NSUInteger offset;
    NSUInteger size;
    MTLDataType dataType;
};

static NSUInteger countStructArgSlots(MTLStructType *structType, int depth);
static void structByteSizeAndAlign(MTLStructType *structType, NSUInteger *outSize, NSUInteger *outAlign, int depth);
static void arrayByteSizeAndAlign(MTLArrayType *arr, NSUInteger *outSize, NSUInteger *outAlign, int depth);

static NSUInteger arrayArgStride(MTLArrayType *arr, int depth) {
    if (!arr || depth > 16)
        return 0;
    // Nested arrays report the leaf stride. Each outer element spans the entire inner array.
    if (arr.elementType == MTLDataTypeArray) {
        MTLArrayType *inner = arr.elementArrayType;
        return inner.arrayLength * arrayArgStride(inner, depth + 1);
    }
    if (arr.argumentIndexStride)
        return arr.argumentIndexStride;
    if (arr.elementType == MTLDataTypeStruct)
        return countStructArgSlots(arr.elementStructType, depth + 1);
    return 1;
}

static NSUInteger countStructArgSlots(MTLStructType *structType, int depth) {
    if (!structType || depth > 16) {
        return 0u;
    }
    NSUInteger maxSlotEnd = 0u;
    NSUInteger sum = 0u;
    for (MTLStructMember *member in structType.members) {
        NSUInteger span = 1u;
        if (member.dataType == MTLDataTypeArray) {
            MTLArrayType *array = member.arrayType;
            span = array.arrayLength * arrayArgStride(array, depth + 1);
        } else if (member.dataType == MTLDataTypeStruct) {
            span = countStructArgSlots([member structType], depth + 1);
        }
        if (span == 0u) {
            span = 1u;
        }
        if (member.argumentIndex != NSNotFound) {
            NSUInteger end = member.argumentIndex + span;
            if (end > maxSlotEnd) {
                maxSlotEnd = end;
            }
        }
        sum += span;
    }
    return maxSlotEnd ? maxSlotEnd : sum;
}

static void arrayByteSizeAndAlign(MTLArrayType *arr, NSUInteger *outSize, NSUInteger *outAlign, int depth) {
    NSUInteger sz = 8u;
    NSUInteger al = 8u;
    if (arr && depth <= 16) {
        NSUInteger elemSz = 8u;
        NSUInteger elemAl = 8u;
        if (arr.elementType == MTLDataTypeStruct) {
            structByteSizeAndAlign([arr elementStructType], &elemSz, &elemAl, depth + 1);
        } else if (arr.elementType == MTLDataTypeArray) {
            arrayByteSizeAndAlign([arr elementArrayType], &elemSz, &elemAl, depth + 1);
        } else {
            mtlDataTypeSizeAndAlign(arr.elementType, &elemSz, &elemAl);
        }
        NSUInteger stride = arr.stride ? arr.stride : ((elemSz + elemAl - 1u) & ~(elemAl - 1u));
        if (stride == 0u) {
            stride = 8u;
        }
        sz = arr.arrayLength * stride;
        al = elemAl;
    }
    if (outSize)
        *outSize = sz;
    if (outAlign)
        *outAlign = al;
}

static void structByteSizeAndAlign(MTLStructType *structType, NSUInteger *outSize, NSUInteger *outAlign, int depth) {
    NSUInteger endOff = 0u;
    NSUInteger maxAl = 1u;
    if (structType && depth <= 16) {
        for (MTLStructMember *member in structType.members) {
            NSUInteger mSz = 8u;
            NSUInteger mAl = 8u;
            if (member.dataType == MTLDataTypeArray) {
                arrayByteSizeAndAlign([member arrayType], &mSz, &mAl, depth + 1);
            } else if (member.dataType == MTLDataTypeStruct) {
                structByteSizeAndAlign([member structType], &mSz, &mAl, depth + 1);
            } else {
                mtlDataTypeSizeAndAlign(member.dataType, &mSz, &mAl);
            }
            if (mAl > maxAl) {
                maxAl = mAl;
            }
            if (member.offset + mSz > endOff) {
                endOff = member.offset + mSz;
            }
        }
    }
    NSUInteger sz = endOff ? ((endOff + maxAl - 1u) & ~(maxAl - 1u)) : maxAl;
    if (outSize)
        *outSize = sz;
    if (outAlign)
        *outAlign = maxAl;
}

static void populateSlotsFromStruct(MTLStructType *structType,
                                    NVMTLDevice *device,
                                    NSUInteger baseOffset,
                                    NSUInteger baseArgIndex,
                                    std::unordered_map<NSUInteger, NVMTLArgSlot> &slots,
                                    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *nestedLayouts,
                                    NSUInteger *ioEndOffset,
                                    NSUInteger *ioMaxAlign,
                                    int depth);

static void populateSlotsFromArray(MTLArrayType *arr,
                                   NVMTLDevice *device,
                                   NSUInteger baseOffset,
                                   NSUInteger baseArgIndex,
                                   BOOL hasArgIndex,
                                   std::unordered_map<NSUInteger, NVMTLArgSlot> &slots,
                                   NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *nestedLayouts,
                                   NSUInteger *ioEndOffset,
                                   NSUInteger *ioMaxAlign,
                                   int depth) {
    if (!arr || depth > 16) {
        return;
    }
    const NSUInteger count = arr.arrayLength;
    const MTLDataType elemType = arr.elementType;
    NSUInteger elemSz = 8u;
    NSUInteger elemAl = 8u;
    if (elemType == MTLDataTypeStruct) {
        structByteSizeAndAlign([arr elementStructType], &elemSz, &elemAl, depth + 1);
    } else if (elemType == MTLDataTypeArray) {
        arrayByteSizeAndAlign([arr elementArrayType], &elemSz, &elemAl, depth + 1);
    } else {
        mtlDataTypeSizeAndAlign(elemType, &elemSz, &elemAl);
    }
    if (elemAl > *ioMaxAlign) {
        *ioMaxAlign = elemAl;
    }

    NSUInteger stride = arr.stride ? arr.stride : ((elemSz + elemAl - 1u) & ~(elemAl - 1u));
    if (stride == 0u) {
        stride = 8u;
    }

    const NSUInteger argStride = arrayArgStride(arr, depth);

    NVMTLIndirectArgumentBufferLayout *sharedNestedLayout = nil;
    if (elemType == MTLDataTypePointer && nestedLayouts && hasArgIndex) {
        MTLPointerType *pt = [arr elementPointerType];
        if (pt && pt.elementType == MTLDataTypeStruct && [pt elementStructType]) {
            sharedNestedLayout = [[NVMTLIndirectArgumentBufferLayout alloc] initWithStructType:[pt elementStructType]
                                                                                        device:device];
        }
    }

    for (NSUInteger k = 0u; k < count; ++k) {
        const NSUInteger elemOff = baseOffset + k * stride;
        const NSUInteger elemArg = baseArgIndex + k * argStride;
        if (elemType == MTLDataTypeStruct) {
            populateSlotsFromStruct([arr elementStructType],
                                    device,
                                    elemOff,
                                    elemArg,
                                    slots,
                                    nestedLayouts,
                                    ioEndOffset,
                                    ioMaxAlign,
                                    depth + 1);
        } else if (elemType == MTLDataTypeArray) {
            populateSlotsFromArray([arr elementArrayType],
                                   device,
                                   elemOff,
                                   elemArg,
                                   hasArgIndex,
                                   slots,
                                   nestedLayouts,
                                   ioEndOffset,
                                   ioMaxAlign,
                                   depth + 1);
        } else {
            if (hasArgIndex) {
                slots[elemArg] = NVMTLArgSlot {elemOff, elemSz, elemType};
                if (sharedNestedLayout) {
                    nestedLayouts[@(elemArg)] = sharedNestedLayout;
                }
            }
            if (elemOff + elemSz > *ioEndOffset) {
                *ioEndOffset = elemOff + elemSz;
            }
        }
    }
    if (baseOffset + count * stride > *ioEndOffset) {
        *ioEndOffset = baseOffset + count * stride;
    }
}

static void populateSlotsFromStruct(MTLStructType *structType,
                                    NVMTLDevice *device,
                                    NSUInteger baseOffset,
                                    NSUInteger baseArgIndex,
                                    std::unordered_map<NSUInteger, NVMTLArgSlot> &slots,
                                    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *nestedLayouts,
                                    NSUInteger *ioEndOffset,
                                    NSUInteger *ioMaxAlign,
                                    int depth) {
    if (!structType || depth > 16) {
        return;
    }
    for (MTLStructMember *member in structType.members) {
        const NSUInteger off = baseOffset + member.offset;
        const BOOL hasArgIdx = (member.argumentIndex != NSNotFound);
        const NSUInteger argIdx = hasArgIdx ? (baseArgIndex + member.argumentIndex) : baseArgIndex;
        const MTLDataType dt = member.dataType;

        if (dt == MTLDataTypeArray) {
            populateSlotsFromArray([member arrayType],
                                   device,
                                   off,
                                   argIdx,
                                   hasArgIdx,
                                   slots,
                                   nestedLayouts,
                                   ioEndOffset,
                                   ioMaxAlign,
                                   depth + 1);
        } else if (dt == MTLDataTypeStruct) {
            populateSlotsFromStruct(
                [member structType], device, off, argIdx, slots, nestedLayouts, ioEndOffset, ioMaxAlign, depth + 1);
        } else {
            NSUInteger sz = 8u;
            NSUInteger al = 8u;
            mtlDataTypeSizeAndAlign(dt, &sz, &al);
            if (al > *ioMaxAlign) {
                *ioMaxAlign = al;
            }
            if (hasArgIdx) {
                slots[argIdx] = NVMTLArgSlot {off, sz, dt};
                if (dt == MTLDataTypePointer && nestedLayouts) {
                    MTLPointerType *pt = [member pointerType];
                    if (pt && pt.elementType == MTLDataTypeStruct && [pt elementStructType]) {
                        NVMTLIndirectArgumentBufferLayout *subLayout =
                            [[NVMTLIndirectArgumentBufferLayout alloc] initWithStructType:[pt elementStructType]
                                                                                   device:device];
                        if (subLayout) {
                            nestedLayouts[@(argIdx)] = subLayout;
                        }
                    }
                }
            }
            if (off + sz > *ioEndOffset) {
                *ioEndOffset = off + sz;
            }
        }
    }
}

static MTLDataType airSlotKindToMtlDataType(NVAirArgSlotKind kind) {
    switch (kind) {
    case NVAIR_ARG_SLOT_BUFFER:
    case NVAIR_ARG_SLOT_INDIRECT_BUFFER:
        return MTLDataTypePointer;
    case NVAIR_ARG_SLOT_TEXTURE:
        return MTLDataTypeTexture;
    case NVAIR_ARG_SLOT_SAMPLER:
        return MTLDataTypeSampler;
    case NVAIR_ARG_SLOT_ICB:
        return MTLDataTypeIndirectCommandBuffer;
    case NVAIR_ARG_SLOT_RENDER_PIPELINE:
        return MTLDataTypeRenderPipeline;
    case NVAIR_ARG_SLOT_COMPUTE_PIPELINE:
        return MTLDataTypeComputePipeline;
    case NVAIR_ARG_SLOT_VISIBLE_FUNC_TABLE:
        return MTLDataTypeVisibleFunctionTable;
    case NVAIR_ARG_SLOT_INTERSECTION_FUNC_TABLE:
        return MTLDataTypeIntersectionFunctionTable;
    case NVAIR_ARG_SLOT_PRIMITIVE_ACCELERATION_STRUCTURE:
        return MTLDataTypePrimitiveAccelerationStructure;
    case NVAIR_ARG_SLOT_INSTANCE_ACCELERATION_STRUCTURE:
        return MTLDataTypeInstanceAccelerationStructure;
    case NVAIR_ARG_SLOT_CONSTANT:
    default:
        return MTLDataTypeUInt;
    }
}

@implementation NVMTLIndirectArgumentBufferLayout {
    NVMTLDevice *_nvDevice;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::unordered_map<NSUInteger, NVMTLArgSlot> _slots;
    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *_nestedLayouts;
}

- (const std::unordered_map<NSUInteger, NVMTLArgSlot> &)slots {
    return _slots;
}
- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (BOOL)bufferLayoutMatchesFrontEndLayout {
    return YES;
}
- (NSUInteger)encodedLength {
    return _encodedLength;
}
- (NSUInteger)alignment {
    return _alignment;
}
- (uint32_t)hashValue {
    return 0u;
}
- (uint32_t)hashOffset {
    return 0u;
}
- (uint32_t)hashMask {
    return 0u;
}
- (uint32_t)hashSignature {
    return 0u;
}

- (nullable instancetype)initWithStructType:(MTLStructType *)structType device:(NVMTLDevice *)device {
    if (!structType || !device)
        return nil;
    self = [super init];
    [self setStructType:structType withDevice:static_cast<id<MTLDevice>>(device)];
    if (@available(macOS 26.0, *)) {
        // The direct encoder programs depth registers. There is no indirect state handle to encode.
        for (const auto &slot : _slots)
            if (slot.second.dataType == MTLDataTypeDepthStencilState)
                return nil;
    }
    return self;
}

- (void)setStructType:(nullable MTLStructType *)structType withDevice:(nullable id<MTLDevice>)device {
    // Metal repeats this call after the factory returns. The layout is immutable once populated.
    if (_nvDevice || !structType || !device)
        return;
    _nvDevice = static_cast<NVMTLDevice *>(device);
    _alignment = 8u;
    _nestedLayouts = [[NSMutableDictionary alloc] init];

    // Metal's resource enumerator treats nested arrays as pointers. Walk the reflected types once here.
    NSUInteger endOff = 0u;
    populateSlotsFromStruct(structType, _nvDevice, 0u, 0u, _slots, _nestedLayouts, &endOff, &_alignment, 0);
    _encodedLength = endOff ? ((endOff + _alignment - 1u) & ~(_alignment - 1u)) : _alignment;
}

- (nullable instancetype)initWithAirReflection:(const NVAirArgBufferReflection *)reflection
                                   layoutIndex:(uint32_t)layoutIndex
                                        device:(NVMTLDevice *)device {
    if (!reflection || !device || layoutIndex >= reflection->num_layouts) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _nestedLayouts = [[NSMutableDictionary alloc] init];

    const NVAirArgBufferLayout &lay = reflection->layouts[layoutIndex];
    _alignment = lay.alignment ? lay.alignment : 8u;
    _encodedLength = lay.encoded_length ? lay.encoded_length : _alignment;

    NSMutableDictionary<NSNumber *, NVMTLIndirectArgumentBufferLayout *> *subCache = [NSMutableDictionary dictionary];
    for (uint32_t i = 0u; i < lay.num_slots; ++i) {
        const uint32_t si = lay.first_slot + i;
        if (si >= reflection->num_slots) {
            break;
        }
        const NVAirArgBufferSlot &s = reflection->slots[si];
        _slots[s.arg_index] = NVMTLArgSlot {s.byte_offset, s.byte_size, airSlotKindToMtlDataType(s.kind)};
        if (s.nested_layout_index >= 0 &&
            static_cast<uint32_t>(s.nested_layout_index) < reflection->num_layouts &&
            static_cast<uint32_t>(s.nested_layout_index) != layoutIndex) {
            NSNumber *key = @(s.nested_layout_index);
            NVMTLIndirectArgumentBufferLayout *sub = subCache[key];
            if (!sub) {
                sub = [[NVMTLIndirectArgumentBufferLayout alloc]
                    initWithAirReflection:reflection
                              layoutIndex:static_cast<uint32_t>(s.nested_layout_index)
                                   device:device];
                if (sub) {
                    subCache[key] = sub;
                }
            }
            if (sub) {
                _nestedLayouts[@(s.arg_index)] = sub;
            }
        }
    }
    return self;
}

- (nullable id)bufferLayoutForResourceAtIndex:(NSUInteger)index {
    return _nestedLayouts[@(index)];
}

- (NSUInteger)constantOffsetAtIndex:(NSUInteger)index {
    auto it = _slots.find(index);
    return (it != _slots.end()) ? it->second.offset : NSNotFound;
}

- (uint64_t)readU64AtIndex:(NSUInteger)index inBuffer:(id<MTLBuffer>)buffer atOffset:(NSUInteger)offset {
    if (!buffer) {
        return 0ull;
    }
    auto it = _slots.find(index);
    if (it == _slots.end() || it->second.size < sizeof(uint64_t)) {
        return 0ull;
    }
    const NSUInteger length = buffer.length;
    if (offset > length ||
        it->second.offset > length - offset ||
        sizeof(uint64_t) > length - offset - it->second.offset)
        return 0ull;
    const uint8_t *base = static_cast<const uint8_t *>([buffer contents]);
    if (!base) {
        return 0ull;
    }
    uint64_t val = 0ull;
    memcpy(&val, base + offset + it->second.offset, sizeof(val));
    return val;
}

- (void *)virtualAddressForBufferAtIndex:(NSUInteger)index
                inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                atOffset:(NSUInteger)offset {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self readU64AtIndex:index
                                                                       inBuffer:buffer
                                                                       atOffset:offset]));
}

- (uint64_t)uniqueIdentifierForTextureAtIndex:(NSUInteger)index
                     inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                     atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForSamplerAtIndex:(NSUInteger)index
                     inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                     atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForComputePipelineAtIndex:(NSUInteger)index
                             inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                             atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForRenderPipelineAtIndex:(NSUInteger)index
                            inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                            atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForIndirectCommandBufferAtIndex:(NSUInteger)index
                                   inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                   atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForVisibleFunctionTableAtIndex:(NSUInteger)index
                                  inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                  atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForIntersectionFunctionTableAtIndex:(NSUInteger)index
                                       inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                       atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForDepthStencilStateAtIndex:(NSUInteger)index
                               inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                               atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForPrimitiveAccelerationStructureAtIndex:(NSUInteger)index
                                            inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                            atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

- (uint64_t)uniqueIdentifierForInstanceAccelerationStructureAtIndex:(NSUInteger)index
                                           inIndirectArgumentBuffer:(id<MTLBuffer>)buffer
                                                           atOffset:(NSUInteger)offset {
    return [self readU64AtIndex:index inBuffer:buffer atOffset:offset];
}

@end

static uint64_t bufferAddress(id<MTLBuffer> buffer, NSUInteger offset, id<MTLDevice> device) {
    if (![buffer isKindOfClass:[NVMTLBuffer class]] || buffer.device != device || offset >= buffer.length)
        return 0;
    return addressAtOffset(buffer.gpuAddress, offset);
}

@implementation NVMTLArgumentEncoder {
    NVMTLDevice *_nvDevice;
    NVMTLIndirectArgumentBufferLayout *_nvLayout;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
    std::unordered_map<NSUInteger, NVMTLArgSlot> _slots;
    id<MTLBuffer> _argBuffer;
    NSUInteger _argOffset;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (NSUInteger)encodedLength {
    return _encodedLength;
}
- (NSUInteger)alignment {
    return _alignment;
}
- (nullable NVMTLIndirectArgumentBufferLayout *)layout {
    return _nvLayout;
}

- (nullable instancetype)initWithLayout:(NVMTLIndirectArgumentBufferLayout *)layout device:(NVMTLDevice *)device {
    return [self initWithDevice:device layout:layout];
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device layout:(NVMTLIndirectArgumentBufferLayout *)layout {
    if (!device || !layout) {
        return nil;
    }
    self = [super initWithLayout:layout device:static_cast<id<MTLDevice>>(device)];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _nvLayout = layout;
    _encodedLength = layout.encodedLength;
    _alignment = layout.alignment;
    _slots = [layout slots];
    return self;
}

- (void)setArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    _argBuffer = [argumentBuffer isKindOfClass:[NVMTLBuffer class]] && argumentBuffer.device == self.device
                     ? argumentBuffer
                     : nil;
    _argOffset = offset;
}

- (void)setIndirectArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    [self setArgumentBuffer:argumentBuffer offset:offset];
}

- (void)setArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement {
    if (!_encodedLength || arrayElement > (NSUIntegerMax - startOffset) / _encodedLength) {
        _argBuffer = nil;
        return;
    }
    [self setArgumentBuffer:argumentBuffer offset:startOffset + arrayElement * _encodedLength];
}

- (nullable uint8_t *)slotPtrForIndex:(NSUInteger)index outSlot:(const NVMTLArgSlot **)outSlot {
    auto it = _slots.find(index);
    if (it == _slots.end() || !_argBuffer)
        return nullptr;
    const auto &slot = it->second;
    const NSUInteger length = _argBuffer.length;
    if (_argOffset > length)
        return nullptr;
    const NSUInteger available = std::min(_encodedLength, length - _argOffset);
    if (slot.offset > available || slot.size > available - slot.offset)
        return nullptr;
    auto *base = static_cast<uint8_t *>(_argBuffer.contents);
    if (!base)
        return nullptr;
    if (outSlot)
        *outSlot = &slot;
    return base + _argOffset + slot.offset;
}

- (void)writeU64:(uint64_t)val atIndex:(NSUInteger)index {
    const NVMTLArgSlot *slot = nullptr;
    uint8_t *dst = [self slotPtrForIndex:index outSlot:&slot];
    if (!dst || slot->size < sizeof(val))
        return;
    memcpy(dst, &val, sizeof(val));
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    const uint64_t va = bufferAddress(buffer, offset, self.device);
    [self writeU64:va atIndex:index];
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    if (!buffers || !offsets) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    uint64_t handle = 0ull;
    if ([texture isKindOfClass:[NVMTLTexture class]] && texture.device == self.device) {
        handle = static_cast<uint64_t>(static_cast<NVMTLTexture *>(texture).shaderTextureHandle);
    }
    [self writeU64:handle atIndex:index];
}

- (void)setTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    if (!textures) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    uint64_t handle = 0ull;
    if ([sampler isKindOfClass:[NVMTLSamplerState class]] && sampler.device == self.device) {
        handle = static_cast<uint64_t>(nvmtlSamplerHandle(static_cast<NVMTLSamplerState *>(sampler).tscSlot));
    }
    [self writeU64:handle atIndex:index];
}

- (void)setSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    if (!samplers) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setRenderPipelineState:(nullable id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index {
    const bool valid = [pipeline isKindOfClass:[NVMTLRenderPipelineState class]] && pipeline.device == self.device;
    [self writeU64:valid ? pipeline.gpuResourceID._impl : 0 atIndex:index];
}

- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> _Nullable *_Nonnull)pipelines
                      withRange:(NSRange)range {
    if (!pipelines) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setRenderPipelineState:pipelines[i] atIndex:range.location + i];
    }
}

- (void)setComputePipelineState:(nullable id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index {
    const bool valid = [pipeline isKindOfClass:[NVMTLComputePipelineState class]] && pipeline.device == self.device;
    [self writeU64:valid ? pipeline.gpuResourceID._impl : 0 atIndex:index];
}

- (void)setComputePipelineStates:(const id<MTLComputePipelineState> _Nullable *_Nonnull)pipelines
                       withRange:(NSRange)range {
    if (!pipelines) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setComputePipelineState:pipelines[i] atIndex:range.location + i];
    }
}

- (void)setIndirectCommandBuffer:(nullable id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                         atIndex:(NSUInteger)index {
    const bool valid = [indirectCommandBuffer isKindOfClass:[NVMTLIndirectCommandBuffer class]] &&
                       indirectCommandBuffer.device == self.device;
    [self writeU64:valid ? indirectCommandBuffer.gpuResourceID._impl : 0 atIndex:index];
}

- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> _Nullable *_Nonnull)buffers
                        withRange:(NSRange)range {
    if (!buffers) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setIndirectCommandBuffer:buffers[i] atIndex:range.location + i];
    }
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable atIndex:(NSUInteger)index {
    [self setVisibleFunctionTables:&visibleFunctionTable withRange:NSMakeRange(index, 1)];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                       withRange:(NSRange)range {
    if (!visibleFunctionTables || range.length > _slots.size() || !functionTableRangeFits(range, NSUIntegerMax))
        return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(visibleFunctionTables[i]);
        const NVMTLArgSlot *slot = nullptr;
        if (![self slotPtrForIndex:range.location + i outSlot:&slot] ||
            slot->dataType != MTLDataTypeVisibleFunctionTable ||
            slot->size != sizeof(MTLResourceID) ||
            (table && (![table isKindOfClass:[NVMTLVisibleFunctionTable class]] || table.nvDevice != _nvDevice)))
            return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self writeU64:visibleFunctionTables[i].gpuResourceID._impl atIndex:range.location + i];
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)index {
    [self setVisibleFunctionTable:visibleFunctionTable atIndex:index];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                 withBufferRange:(NSRange)range {
    [self setVisibleFunctionTables:visibleFunctionTables withRange:range];
}

- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atIndex:(NSUInteger)index {
    [self setIntersectionFunctionTables:&intersectionFunctionTable withRange:NSMakeRange(index, 1)];
}

- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> _Nullable *_Nonnull)intersectionFunctionTables
                            withRange:(NSRange)range {
    if (!intersectionFunctionTables || range.length > _slots.size() || !functionTableRangeFits(range, NSUIntegerMax))
        return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        const NVMTLArgSlot *slot = nullptr;
        auto table = intersectionFunctionTables[i];
        if (![self slotPtrForIndex:range.location + i outSlot:&slot] ||
            slot->dataType != MTLDataTypeIntersectionFunctionTable ||
            slot->size != sizeof(MTLResourceID) ||
            (table &&
             (![table conformsToProtocol:@protocol(MTLIntersectionFunctionTable)] || table.device != self.device)))
            return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self writeU64:intersectionFunctionTables[i].gpuResourceID._impl atIndex:range.location + i];
}

- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                       atBufferIndex:(NSUInteger)index {
    [self setIntersectionFunctionTable:intersectionFunctionTable atIndex:index];
}

- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> _Nullable *_Nonnull)intersectionFunctionTables
                      withBufferRange:(NSRange)range {
    [self setIntersectionFunctionTables:intersectionFunctionTables withRange:range];
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState atIndex:(NSUInteger)index {
    (void)depthStencilState;
    [self writeU64:0 atIndex:index];
}

- (void)setDepthStencilStates:(const id<MTLDepthStencilState> _Nullable *_Nonnull)depthStencilStates
                    withRange:(NSRange)range {
    if (!depthStencilStates) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setDepthStencilState:depthStencilStates[i] atIndex:range.location + i];
    }
}

- (void)setAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                         atIndex:(NSUInteger)index {
    const NVMTLArgSlot *slot = nullptr;
    auto *dst = [self slotPtrForIndex:index outSlot:&slot];
    if (!dst ||
        (slot->dataType != MTLDataTypePrimitiveAccelerationStructure &&
         slot->dataType != MTLDataTypeInstanceAccelerationStructure) ||
        slot->size != sizeof(MTLResourceID) ||
        (accelerationStructure && (![accelerationStructure conformsToProtocol:@protocol(MTLAccelerationStructure)] ||
                                   accelerationStructure.device != self.device)))
        return;
    const MTLResourceID resource = accelerationStructure.gpuResourceID;
    memcpy(dst, &resource, sizeof(resource));
}

- (nullable void *)constantDataAtIndex:(NSUInteger)index {
    return [self slotPtrForIndex:index outSlot:nullptr];
}

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index {
    if (_nvLayout) {
        id subLayout = [_nvLayout bufferLayoutForResourceAtIndex:index];
        if (subLayout && [subLayout isKindOfClass:[NVMTLIndirectArgumentBufferLayout class]]) {
            return static_cast<id<MTLArgumentEncoder>>([[NVMTLArgumentEncoder alloc]
                initWithDevice:_nvDevice
                        layout:static_cast<NVMTLIndirectArgumentBufferLayout *>(subLayout)]);
        }
    }
    return nil;
}

@end

static inline uint8_t *icbSlotCpuPtr(NVMTLBuffer *buf, NSUInteger index) {
    auto *base = static_cast<uint8_t *>([buf contents]);
    const NSUInteger length = buf.length;
    if (!base || length < NV_ICB_HEADER_BYTES || index >= (length - NV_ICB_HEADER_BYTES) / NV_ICB_SLOT_BYTES) {
        return nullptr;
    }
    return base + NV_ICB_HEADER_BYTES + index * NV_ICB_SLOT_BYTES;
}

static inline uint8_t *icbSlotCpuPtrMut(NVMTLBuffer *buf, NSUInteger index) {
    uint8_t *slot = icbSlotCpuPtr(buf, index);
    if (slot)
        [buf didModifyRange:NSMakeRange(NV_ICB_HEADER_BYTES + index * NV_ICB_SLOT_BYTES, NV_ICB_SLOT_BYTES)];
    return slot;
}

static inline void icbWriteU32(uint8_t *slot, uint32_t off, uint32_t val) { memcpy(slot + off, &val, sizeof(val)); }

static inline uint32_t icbReadU32(const uint8_t *slot, uint32_t off) {
    uint32_t val = 0u;
    memcpy(&val, slot + off, sizeof(val));
    return val;
}

// The device's buffer-only command constructors have no descriptor object.
static NVAirIcbHeader icbBackingHeader(NVMTLBuffer *backing) {
    NVAirIcbHeader header {};
    const void *base = backing.contents;
    if (base && backing.length >= sizeof(header))
        memcpy(&header, base, sizeof(header));
    return header;
}

static void icbRejectCommand(NVMTLBuffer *buf, NSUInteger index, [[maybe_unused]] SEL selector) {
    if (uint8_t *slot = icbSlotCpuPtrMut(buf, index))
        icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, NV_ICB_CMD_REJECTED);
#ifdef DEBUG
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSLog(@"NVMTLDriver rejected ICB command at %@", NSStringFromSelector(selector));
    });
#endif
}

static uint8_t *icbSlotForCommand(NVMTLBuffer *buf, NSUInteger index, uint32_t type, SEL selector) {
    if (!(icbBackingHeader(buf).command_types & type)) {
        icbRejectCommand(buf, index, selector);
        return nullptr;
    }
    uint8_t *slot = icbSlotCpuPtrMut(buf, index);
    return slot && icbReadU32(slot, NV_ICB_OFF_CMD_TYPE) != NV_ICB_CMD_REJECTED ? slot : nullptr;
}

static inline void icbWriteU64(uint8_t *slot, uint32_t off, uint64_t val) { memcpy(slot + off, &val, sizeof(val)); }

static inline uint64_t icbReadU64(const uint8_t *slot, uint32_t off) {
    uint64_t val = 0ull;
    memcpy(&val, slot + off, sizeof(val));
    return val;
}

static void icbSetInputBuffer(NVMTLBuffer *backing,
                              NSUInteger command,
                              id<MTLBuffer> buffer,
                              NSUInteger offset,
                              NSUInteger stride,
                              NSUInteger index,
                              uint32_t sizes) {
    uint32_t stride32;
    if (!nvmtlAttributeStride(stride, stride32))
        return;
    uint8_t *slot = icbSlotCpuPtrMut(backing, command);
    if (!slot)
        return;
    const uint64_t address = bufferAddress(buffer, offset, backing.device);
    const NSUInteger remaining = address ? buffer.length - offset : 0;
    const uint32_t i = static_cast<uint32_t>(index);
    icbWriteU64(slot, NV_ICB_OFF_BUFS_A + i * sizeof(uint64_t), address);
    icbWriteU32(slot, sizes + i * sizeof(uint32_t), static_cast<uint32_t>(std::min<NSUInteger>(remaining, UINT32_MAX)));
    icbWriteU32(slot, NV_ICB_OFF_VTX_STRIDES + i * sizeof(uint32_t), stride32);
    icbWriteU32(slot, NV_ICB_OFF_BUF_MASK_A, icbReadU32(slot, NV_ICB_OFF_BUF_MASK_A) | (1u << i));
}

@implementation NVMTLIndirectComputeCommand {
    NVMTLBuffer *_backing;
    NSUInteger _index;
}

- (instancetype)initWithBuffer:(NVMTLBuffer *)backingBuffer commandIndex:(NSUInteger)index {
    self = [super init];
    if (self) {
        _backing = backingBuffer;
        _index = index;
    }
    return self;
}

- (void)reset {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        memset(slot, 0, NV_ICB_SLOT_BYTES);
    }
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    if (icbBackingHeader(_backing).inherit_pipeline)
        return icbRejectCommand(_backing, _index, _cmd);
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    uint64_t pid =
        [pipelineState isKindOfClass:[NVMTLComputePipelineState class]] && pipelineState.device == _backing.device
            ? static_cast<NVMTLComputePipelineState *>(pipelineState).icbTemplateGpuVa
            : 0ull;
    icbWriteU64(slot, NV_ICB_OFF_PIPELINE_ID, pid);
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_HAS_PIPELINE);
}

- (void)setKernelBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setKernelBuffer:buffer offset:offset attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setKernelBuffer:(nullable id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    const auto header = icbBackingHeader(_backing);
    if (header.inherit_buffers || index >= header.max_kernel_bindings || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return icbRejectCommand(_backing, _index, _cmd);
    icbSetInputBuffer(_backing, _index, buffer, offset, stride, index, NV_ICB_OFF_KERNEL_SIZES);
}

- (void)setKernelArgument:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setKernelBuffer:buffer offset:offset atIndex:index];
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= icbBackingHeader(_backing).max_tg_bindings || index >= NV_ROOT_CBUF_MAX_TG_BUFFERS)
        return icbRejectCommand(_backing, _index, _cmd);
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    icbWriteU32(slot,
                NV_ICB_OFF_TG_MEM_LENS + static_cast<uint32_t>(index) * 4u,
                length <= UINT32_MAX ? static_cast<uint32_t>(length) : 0u);
    icbWriteU32(slot, NV_ICB_OFF_TG_MEM_MASK, icbReadU32(slot, NV_ICB_OFF_TG_MEM_MASK) | (1u << index));
}

- (void)setStageInRegion:(MTLRegion)region {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(region.origin.x));
    icbWriteU32(slot, NV_ICB_OFF_P7, static_cast<uint32_t>(region.origin.y));
    icbWriteU32(slot, NV_ICB_OFF_P8, static_cast<uint32_t>(region.origin.z));
    icbWriteU32(slot, NV_ICB_OFF_P9, static_cast<uint32_t>(region.size.width));
    icbWriteU32(slot, NV_ICB_OFF_P10, static_cast<uint32_t>(region.size.height));
    icbWriteU32(slot, NV_ICB_OFF_P11, static_cast<uint32_t>(region.size.depth));
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_HAS_STAGE_IN);
}

- (void)setBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_BARRIER);
    }
}

- (void)clearBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) & ~NV_ICB_FLAG_BARRIER);
    }
}

- (void)encodeDispatch:(uint32_t)kind grid:(MTLSize)grid group:(MTLSize)group {
    const auto type =
        kind == NV_ICB_CMD_DISPATCH_THREADS ? NV_ICB_ALLOW_DISPATCH_THREADS : NV_ICB_ALLOW_DISPATCH_GROUPS;
    uint8_t *slot = icbSlotForCommand(_backing, _index, type, _cmd);
    if (!slot) {
        return;
    }
    const NSUInteger dims[] {grid.width, grid.height, grid.depth, group.width, group.height, group.depth};
    for (unsigned i = 0; i < 6; ++i) {
        if (dims[i] > UINT32_MAX) {
            icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, 0u);
            return;
        }
        icbWriteU32(slot, NV_ICB_OFF_P0 + i * 4u, static_cast<uint32_t>(dims[i]));
    }
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, kind);
}

- (void)concurrentDispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    [self encodeDispatch:NV_ICB_CMD_DISPATCH_GROUPS grid:groups group:threads];
}

- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)threads {
    [self encodeDispatch:NV_ICB_CMD_DISPATCH_THREADS grid:grid group:threads];
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width;
    (void)height;
}

- (NSUInteger)getCommandType {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot)
        return 0u;
    uint32_t ct = icbReadU32(slot, NV_ICB_OFF_CMD_TYPE);
    if (ct == NV_ICB_CMD_DISPATCH_GROUPS)
        return MTLIndirectCommandTypeConcurrentDispatch;
    if (ct == NV_ICB_CMD_DISPATCH_THREADS)
        return MTLIndirectCommandTypeConcurrentDispatchThreads;
    return 0u;
}

- (BOOL)hasBarrier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return (slot && (icbReadU32(slot, NV_ICB_OFF_FLAGS) & NV_ICB_FLAG_BARRIER)) ? YES : NO;
}

- (uint64_t)getPipelineStateUniqueIdentifier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return slot ? icbReadU64(slot, NV_ICB_OFF_PIPELINE_ID) : 0ull;
}

- (uint64_t)getKernelBufferAddressAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return 0ull;
    return icbReadU64(slot, NV_ICB_OFF_BUFS_A + static_cast<uint32_t>(index) * 8u);
}

- (void *)getKernelBufferAtIndex:(NSUInteger)index {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self getKernelBufferAddressAtIndex:index]));
}

- (NSUInteger)getThreadgroupMemoryLengthAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_TG_BUFFERS)
        return 0u;
    return icbReadU32(slot, NV_ICB_OFF_TG_MEM_LENS + static_cast<uint32_t>(index) * 4u);
}

- (MTLRegion)getStageInRegion {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot)
        return MTLRegionMake3D(0, 0, 0, 0, 0, 0);
    return MTLRegionMake3D(icbReadU32(slot, NV_ICB_OFF_P6),
                           icbReadU32(slot, NV_ICB_OFF_P7),
                           icbReadU32(slot, NV_ICB_OFF_P8),
                           icbReadU32(slot, NV_ICB_OFF_P9),
                           icbReadU32(slot, NV_ICB_OFF_P10),
                           icbReadU32(slot, NV_ICB_OFF_P11));
}

- (NSUInteger)getKernelAttributeStrideAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return kNVMTLAttributeStrideStatic;
    uint32_t s = icbReadU32(slot, NV_ICB_OFF_VTX_STRIDES + static_cast<uint32_t>(index) * 4u);
    return s ? static_cast<NSUInteger>(s) : kNVMTLAttributeStrideStatic;
}

- (NSUInteger)getOptimizedStatus {
    return 0u;
}

@end

@implementation NVMTLIndirectRenderCommand {
    NVMTLBuffer *_backing;
    __weak NVMTLIndirectCommandBuffer *_icb;
    NSUInteger _index;
}

- (instancetype)initWithBuffer:(NVMTLBuffer *)backingBuffer commandIndex:(NSUInteger)index {
    self = [super init];
    if (self) {
        _backing = backingBuffer;
        _index = index;
    }
    return self;
}

- (instancetype)initWithIndirectCommandBuffer:(NVMTLIndirectCommandBuffer *)icb commandIndex:(NSUInteger)index {
    self = [self initWithBuffer:icb.backingBuffer commandIndex:index];
    if (self) {
        _icb = icb;
    }
    return self;
}

- (void)reset {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        memset(slot, 0, NV_ICB_SLOT_BYTES);
    }
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (icbBackingHeader(_backing).inherit_pipeline)
        return icbRejectCommand(_backing, _index, _cmd);
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot) {
        return;
    }
    uint64_t pid = 0ull;
    if ([pipelineState isKindOfClass:[NVMTLRenderPipelineState class]] && pipelineState.device == _backing.device) {
        NVMTLRenderPipelineState *pso = static_cast<NVMTLRenderPipelineState *>(pipelineState);
        pid = pso.icbTemplateGpuVa;
        if (_icb) {
            [_icb recordRequiredSlmBytesPerLane:pso.maxSlmBytesPerLane crsBytesPerWarp:pso.maxCrsBytesPerWarp];
        }
    }
    icbWriteU64(slot, NV_ICB_OFF_PIPELINE_ID, pid);
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_HAS_PIPELINE);
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setCullMode:(MTLCullMode)cullMode {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setFrontFacingWinding:(MTLWinding)winding {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    const auto header = icbBackingHeader(_backing);
    if (header.inherit_buffers || index >= header.max_vertex_bindings || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return icbRejectCommand(_backing, _index, _cmd);
    icbSetInputBuffer(_backing, _index, buffer, offset, stride, index, NV_ICB_OFF_VTX_SIZES);
}

- (void)setFragmentBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    const auto header = icbBackingHeader(_backing);
    if (header.inherit_buffers || index >= header.max_fragment_bindings || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return icbRejectCommand(_backing, _index, _cmd);
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (!slot)
        return;
    icbWriteU64(
        slot, NV_ICB_OFF_BUFS_B + static_cast<uint32_t>(index) * 8u, bufferAddress(buffer, offset, _backing.device));
    icbWriteU32(slot, NV_ICB_OFF_BUF_MASK_B, icbReadU32(slot, NV_ICB_OFF_BUF_MASK_B) | (1u << index));
}

- (void)setObjectBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setMeshBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    icbRejectCommand(_backing, _index, _cmd);
}

- (void)setBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) | NV_ICB_FLAG_BARRIER);
    }
}

- (void)clearBarrier {
    uint8_t *slot = icbSlotCpuPtrMut(_backing, _index);
    if (slot) {
        icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) & ~NV_ICB_FLAG_BARRIER);
    }
}

- (void)recordPatches:(NSUInteger)points
                start:(NSUInteger)start
                count:(NSUInteger)count
              patches:(nullable id<MTLBuffer>)patches
          patchOffset:(NSUInteger)patchOffset
              indexed:(bool)indexed
              indices:(nullable id<MTLBuffer>)indices
          indexOffset:(NSUInteger)indexOffset
            instances:(NSUInteger)instances
                 base:(NSUInteger)base
              factors:(id<MTLBuffer>)factors
               offset:(NSUInteger)offset
               stride:(NSUInteger)stride {
    const auto type = indexed ? NV_ICB_ALLOW_PATCH_INDEXED : NV_ICB_ALLOW_PATCH;
    uint8_t *slot = icbSlotForCommand(_backing, _index, type, _cmd);
    if (!slot)
        return;
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, NV_ICB_CMD_NONE);
    if (points > NVAIR_MAX_PATCH_POINTS ||
        !count ||
        !instances ||
        start > UINT32_MAX ||
        count > UINT32_MAX ||
        instances > UINT32_MAX ||
        base > UINT32_MAX ||
        start + count - 1 > UINT32_MAX ||
        base + instances - 1 > UINT32_MAX ||
        stride > UINT32_MAX ||
        stride % sizeof(uint32_t))
        return;
    NVAirPatchDraw draw {};
    draw.factors = bufferAddress(factors, offset, _backing.device);
    if (!draw.factors || draw.factors % alignof(uint32_t) || factors.length - offset > UINT32_MAX)
        return;
    draw.factor_bytes = static_cast<uint32_t>(factors.length - offset);
    draw.instance_stride = static_cast<uint32_t>(stride);
    if (patches) {
        draw.patches = bufferAddress(patches, patchOffset, _backing.device);
        if (!draw.patches || draw.patches % alignof(uint32_t))
            return;
        draw.patch_count =
            static_cast<uint32_t>(std::min<NSUInteger>(UINT32_MAX, (patches.length - patchOffset) / sizeof(uint32_t)));
        if (start + count > draw.patch_count)
            return;
    }
    if (indexed) {
        draw.points = bufferAddress(indices, indexOffset, _backing.device);
        if (!draw.points || draw.points % alignof(uint16_t))
            return;
        // The executing pipeline selects the index width, so the slot carries bytes.
        draw.point_count = static_cast<uint32_t>(std::min<NSUInteger>(UINT32_MAX, indices.length - indexOffset));
    }
    memcpy(slot + NV_ICB_OFF_PATCH, &draw, sizeof(draw));
    icbWriteU32(slot, NV_ICB_OFF_FLAGS, icbReadU32(slot, NV_ICB_OFF_FLAGS) & ~NV_ICB_FLAG_HAS_PATCH_SCALE);
    icbWriteU32(slot, NV_ICB_OFF_P1, static_cast<uint32_t>(points));
    icbWriteU32(slot, NV_ICB_OFF_P2, static_cast<uint32_t>(start));
    icbWriteU32(slot, NV_ICB_OFF_P3, static_cast<uint32_t>(count));
    icbWriteU32(slot, NV_ICB_OFF_P4, static_cast<uint32_t>(instances));
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(base));
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, indexed ? NV_ICB_CMD_PATCH_INDEXED : NV_ICB_CMD_PATCH);
}

- (void)drawPatches:(NSUInteger)points
                                patchStart:(NSUInteger)start
                                patchCount:(NSUInteger)count
                          patchIndexBuffer:(nullable id<MTLBuffer>)patches
                    patchIndexBufferOffset:(NSUInteger)patchOffset
                             instanceCount:(NSUInteger)instances
                              baseInstance:(NSUInteger)base
                  tessellationFactorBuffer:(id<MTLBuffer>)factors
            tessellationFactorBufferOffset:(NSUInteger)offset
    tessellationFactorBufferInstanceStride:(NSUInteger)stride {
    [self recordPatches:points
                  start:start
                  count:count
                patches:patches
            patchOffset:patchOffset
                indexed:false
                indices:nil
            indexOffset:0
              instances:instances
                   base:base
                factors:factors
                 offset:offset
                 stride:stride];
}

- (void)drawIndexedPatches:(NSUInteger)points
                                patchStart:(NSUInteger)start
                                patchCount:(NSUInteger)count
                          patchIndexBuffer:(nullable id<MTLBuffer>)patches
                    patchIndexBufferOffset:(NSUInteger)patchOffset
                   controlPointIndexBuffer:(id<MTLBuffer>)indices
             controlPointIndexBufferOffset:(NSUInteger)indexOffset
                             instanceCount:(NSUInteger)instances
                              baseInstance:(NSUInteger)base
                  tessellationFactorBuffer:(id<MTLBuffer>)factors
            tessellationFactorBufferOffset:(NSUInteger)offset
    tessellationFactorBufferInstanceStride:(NSUInteger)stride {
    [self recordPatches:points
                  start:start
                  count:count
                patches:patches
            patchOffset:patchOffset
                indexed:true
                indices:indices
            indexOffset:indexOffset
              instances:instances
                   base:base
                factors:factors
                 offset:offset
                 stride:stride];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    uint8_t *slot = icbSlotForCommand(_backing, _index, NV_ICB_ALLOW_DRAW, _cmd);
    if (!slot) {
        return;
    }
    icbWriteU32(slot, NV_ICB_OFF_P0, static_cast<uint32_t>(primitiveType));
    icbWriteU32(slot, NV_ICB_OFF_P1, 0u);
    icbWriteU32(slot, NV_ICB_OFF_P2, static_cast<uint32_t>(vertexStart));
    icbWriteU32(slot, NV_ICB_OFF_P3, static_cast<uint32_t>(vertexCount));
    icbWriteU32(slot, NV_ICB_OFF_P4, static_cast<uint32_t>(instanceCount));
    icbWriteU32(slot, NV_ICB_OFF_P5, 0u);
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(baseInstance));
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, NV_ICB_CMD_DRAW);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    uint8_t *slot = icbSlotForCommand(_backing, _index, NV_ICB_ALLOW_DRAW_INDEXED, _cmd);
    if (!slot) {
        return;
    }
    uint64_t idxVa = bufferAddress(indexBuffer, indexBufferOffset, _backing.device);
    uint64_t idxSz = idxVa ? indexBuffer.length - indexBufferOffset : 0;
    icbWriteU32(slot, NV_ICB_OFF_P0, static_cast<uint32_t>(primitiveType));
    icbWriteU32(slot, NV_ICB_OFF_P1, (indexType == MTLIndexTypeUInt16) ? 0u : 1u);
    icbWriteU32(slot, NV_ICB_OFF_P2, static_cast<uint32_t>(indexCount));
    icbWriteU32(slot, NV_ICB_OFF_P3, 0u);
    icbWriteU32(slot, NV_ICB_OFF_P4, static_cast<uint32_t>(instanceCount));
    icbWriteU32(slot, NV_ICB_OFF_P5, static_cast<uint32_t>(static_cast<int32_t>(baseVertex)));
    icbWriteU32(slot, NV_ICB_OFF_P6, static_cast<uint32_t>(baseInstance));
    icbWriteU64(slot, NV_ICB_OFF_INDEX_VA, idxVa);
    icbWriteU64(slot, NV_ICB_OFF_INDEX_SIZE, idxSz);
    icbWriteU32(slot, NV_ICB_OFF_CMD_TYPE, NV_ICB_CMD_DRAW_INDEXED);
}

- (NSUInteger)getCommandType {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot)
        return 0u;
    uint32_t ct = icbReadU32(slot, NV_ICB_OFF_CMD_TYPE);
    if (ct == NV_ICB_CMD_DRAW)
        return MTLIndirectCommandTypeDraw;
    if (ct == NV_ICB_CMD_DRAW_INDEXED)
        return MTLIndirectCommandTypeDrawIndexed;
    if (ct == NV_ICB_CMD_PATCH)
        return MTLIndirectCommandTypeDrawPatches;
    if (ct == NV_ICB_CMD_PATCH_INDEXED)
        return MTLIndirectCommandTypeDrawIndexedPatches;
    return 0u;
}

- (BOOL)hasBarrier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return (slot && (icbReadU32(slot, NV_ICB_OFF_FLAGS) & NV_ICB_FLAG_BARRIER)) ? YES : NO;
}

- (uint64_t)getPipelineStateUniqueIdentifier {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    return slot ? icbReadU64(slot, NV_ICB_OFF_PIPELINE_ID) : 0ull;
}

- (uint64_t)getVertexBufferAddressAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return 0ull;
    return icbReadU64(slot, NV_ICB_OFF_BUFS_A + static_cast<uint32_t>(index) * 8u);
}

- (void *)getVertexBufferAtIndex:(NSUInteger)index {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self getVertexBufferAddressAtIndex:index]));
}

- (uint64_t)getFragmentBufferAddressAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return 0ull;
    return icbReadU64(slot, NV_ICB_OFF_BUFS_B + static_cast<uint32_t>(index) * 8u);
}

- (void *)getFragmentBufferAtIndex:(NSUInteger)index {
    return reinterpret_cast<void *>(static_cast<uintptr_t>([self getFragmentBufferAddressAtIndex:index]));
}

- (NSUInteger)getVertexAttributeStrideAtIndex:(NSUInteger)index {
    const uint8_t *slot = icbSlotCpuPtr(_backing, _index);
    if (!slot || index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return kNVMTLAttributeStrideStatic;
    uint32_t s = icbReadU32(slot, NV_ICB_OFF_VTX_STRIDES + static_cast<uint32_t>(index) * 4u);
    return s ? static_cast<NSUInteger>(s) : kNVMTLAttributeStrideStatic;
}

- (NSUInteger)getOptimizedStatus {
    return 0u;
}

@end

@implementation NVMTLIndirectCommandBuffer {
    NVMTLDevice *_nvDevice;
    NVMTLBuffer *_backingBuffer;
    uint64_t _backingGpuVa;
    NSUInteger _maxCommandCount;
    MTLIndirectCommandBufferDescriptor *_icbDescriptor;
    std::atomic<uint32_t> _maxSlmBytesPerLane;
    std::atomic<uint32_t> _maxCrsBytesPerWarp;
}

- (NVMTLDevice *)nvDevice {
    return _nvDevice;
}
- (NVMTLBuffer *)backingBuffer {
    return _backingBuffer;
}
- (uint64_t)backingGpuVa {
    return _backingGpuVa;
}
- (NSUInteger)maxCommandCount {
    return _maxCommandCount;
}
- (MTLIndirectCommandBufferDescriptor *)icbDescriptor {
    return _icbDescriptor;
}
- (uint32_t)maxSlmBytesPerLane {
    return _maxSlmBytesPerLane.load(std::memory_order_acquire);
}
- (uint32_t)maxCrsBytesPerWarp {
    return _maxCrsBytesPerWarp.load(std::memory_order_acquire);
}

- (void)recordRequiredSlmBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp {
    uint32_t curSlm = _maxSlmBytesPerLane.load(std::memory_order_relaxed);
    while (slmBytesPerLane > curSlm &&
           !_maxSlmBytesPerLane.compare_exchange_weak(
               curSlm, slmBytesPerLane, std::memory_order_release, std::memory_order_relaxed)) {
    }
    uint32_t curCrs = _maxCrsBytesPerWarp.load(std::memory_order_relaxed);
    while (crsBytesPerWarp > curCrs &&
           !_maxCrsBytesPerWarp.compare_exchange_weak(
               curCrs, crsBytesPerWarp, std::memory_order_release, std::memory_order_relaxed)) {
    }
}
- (NSUInteger)size {
    return _maxCommandCount;
}
- (MTLIndirectCommandBufferDescriptor *)descriptor {
    return _icbDescriptor;
}
- (MTLIOAccelBuffer *)privateICBuffer {
    return _backingBuffer;
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_backingGpuVa};
    return rid;
}

- (uint64_t)gpuHandle {
    return _backingGpuVa;
}
- (uint64_t)uniqueIdentifier {
    return _backingGpuVa;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                        maxCommandCount:(NSUInteger)maxCount
                                options:(MTLResourceOptions)options {
    if (!device || !descriptor || maxCount == 0u || maxCount > UINT32_MAX) {
        return nil;
    }

    const size_t totalBytes = NV_ICB_HEADER_BYTES + static_cast<size_t>(maxCount) * NV_ICB_SLOT_BYTES;
    NVMTLBuffer *backing = [[NVMTLBuffer alloc] initWithDevice:device
                                                        length:totalBytes
                                                       options:options
                                                         bytes:nullptr
                                                        noCopy:NO
                                                   deallocator:nil];
    if (!backing || [backing gpuAddress] == 0u) {
        return nil;
    }

    static_assert(sizeof(NVAirIcbHeader) <= NV_ICB_HEADER_BYTES);
    static_assert(MTLIndirectCommandTypeDraw == NV_ICB_ALLOW_DRAW);
    static_assert(MTLIndirectCommandTypeDrawIndexed == NV_ICB_ALLOW_DRAW_INDEXED);
    static_assert(MTLIndirectCommandTypeConcurrentDispatch == NV_ICB_ALLOW_DISPATCH_GROUPS);
    static_assert(MTLIndirectCommandTypeConcurrentDispatchThreads == NV_ICB_ALLOW_DISPATCH_THREADS);
    static_assert(MTLIndirectCommandTypeDrawPatches == NV_ICB_ALLOW_PATCH);
    static_assert(MTLIndirectCommandTypeDrawIndexedPatches == NV_ICB_ALLOW_PATCH_INDEXED);
    uint32_t maxTgBindings = NV_ROOT_CBUF_MAX_TG_BUFFERS;
    if (@available(macOS 14.0, *))
        maxTgBindings = static_cast<uint32_t>(descriptor.maxKernelThreadgroupMemoryBindCount);
    const NVAirIcbHeader hdr {NV_ICB_HEADER_MAGIC,
                              static_cast<uint32_t>(descriptor.commandTypes),
                              static_cast<uint32_t>(maxCount),
                              NV_ICB_SLOT_BYTES,
                              maxTgBindings,
                              static_cast<uint32_t>(descriptor.inheritPipelineState),
                              static_cast<uint32_t>(descriptor.inheritBuffers),
                              static_cast<uint32_t>(descriptor.maxKernelBufferBindCount),
                              static_cast<uint32_t>(descriptor.maxVertexBufferBindCount),
                              static_cast<uint32_t>(descriptor.maxFragmentBufferBindCount)};
    if (backing.storageMode == MTLStorageModePrivate) {
        id<MTLBuffer> header = [device newBufferWithBytes:&hdr length:sizeof(hdr) options:MTLResourceStorageModeShared];
        if (!header ||
            !header.contents ||
            !header.gpuAddress ||
            ![device fillPrivateBuffer:backing value:0 header:header])
            return nil;
    } else {
        auto *base = backing.contents;
        if (!base)
            return nil;
        memset(base, 0, totalBytes);
        memcpy(base, &hdr, sizeof(hdr));
        [backing didModifyRange:NSMakeRange(0u, totalBytes)];
    }

    self = [super initWithBuffer:backing descriptor:descriptor maxCommandCount:maxCount];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _backingBuffer = backing;
    _backingGpuVa = [backing gpuAddress];
    _maxCommandCount = maxCount;
    _icbDescriptor = [descriptor copy];
    return self;
}

- (void)resetWithRange:(NSRange)range {
    if (!_backingBuffer || ![_backingBuffer contents] || range.location >= _maxCommandCount) {
        return;
    }
    const NSUInteger count = MIN(range.length, _maxCommandCount - range.location);
    if (count == 0u) {
        return;
    }
    uint8_t *base = static_cast<uint8_t *>([_backingBuffer contents]);
    const size_t off = NV_ICB_HEADER_BYTES + range.location * NV_ICB_SLOT_BYTES;
    const size_t len = count * NV_ICB_SLOT_BYTES;
    memset(base + off, 0, len);
    [_backingBuffer didModifyRange:NSMakeRange(off, len)];
}

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex {
    return static_cast<id<MTLIndirectRenderCommand>>(
        [[NVMTLIndirectRenderCommand alloc] initWithIndirectCommandBuffer:self commandIndex:commandIndex]);
}

- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex {
    return static_cast<id<MTLIndirectComputeCommand>>(
        [[NVMTLIndirectComputeCommand alloc] initWithBuffer:_backingBuffer commandIndex:commandIndex]);
}

@end

@implementation NVMTLFunctionHandle {
    uint64_t _functionId;
}

- (uint64_t)functionId {
    return _functionId;
}
- (NSUInteger)resourceIndex {
    return static_cast<NSUInteger>(_functionId);
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_functionId};
    return rid;
}

- (nullable instancetype)initWithName:(NSString *)name
                         functionType:(MTLFunctionType)type
                               device:(NVMTLDevice *)device
                             pipeline:(id)pipeline
                                stage:(NVAirStage)stage
                           functionId:(uint64_t)functionId {
    if (!device || !name.length || !pipeline || !functionId)
        return nil;
    self = [super initWithFunctionType:type name:name device:static_cast<id<MTLDevice>>(device)];
    if (self) {
        _functionId = functionId;
        _pipeline = pipeline;
        _stage = stage;
    }
    return self;
}

@end

@implementation NVMTLVisibleFunctionTable {
    uint64_t *_slots;
    MTLFunctionType _functionType;
}

- (uint64_t)uniqueIdentifier {
    return _backingGpuVa;
}

- (uint64_t)gpuAddress {
    return _backingGpuVa;
}
- (uint64_t)gpuHandle {
    return _backingGpuVa;
}

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_backingGpuVa};
    return rid;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                          functionCount:(NSUInteger)count
                           functionType:(MTLFunctionType)type
                               pipeline:(nullable id)pipeline
                                  stage:(NVAirStage)stage {
    const NSUInteger limit = device.maxBufferLength;
    if (!count || limit < kNVMTLFunctionTableOffset || count > (limit - kNVMTLFunctionTableOffset) / sizeof(uint64_t))
        return nil;
    const NSUInteger totalBytes = kNVMTLFunctionTableOffset + count * sizeof(uint64_t);
    if (pageAlign4K(totalBytes) < totalBytes)
        return nil;
    NVMTLBuffer *backing = [[NVMTLBuffer alloc] initWithDevice:device
                                                        length:totalBytes
                                                       options:MTLResourceStorageModeShared
                                                         bytes:nullptr
                                                        noCopy:NO
                                                   deallocator:nil];
    auto *slots = static_cast<uint64_t *>(backing.contents);
    const uint64_t base = backing.gpuAddress;
    if (!slots || !base || base > UINT64_MAX - totalBytes || backing.length < totalBytes)
        return nil;
    memset(slots, 0, totalBytes);

    self = [super initWithResource:backing];
    if (!self)
        return nil;
    _nvDevice = device;
    _backingBuffer = backing;
    _backingGpuVa = base + kNVMTLFunctionTableOffset;
    _functionCount = count;
    _functionType = type;
    _slots = slots;
    _pipeline = pipeline;
    _stage = stage;
    return self;
}

- (void)setValue:(uint64_t)value atIndex:(NSUInteger)index {
    if (index < _functionCount)
        _slots[NV_ROOT_CBUF_MAX_BUFFERS + index] = value;
}

- (void)setValue:(uint64_t)value withRange:(NSRange)range {
    if (functionTableRangeFits(range, _functionCount))
        std::fill_n(_slots + NV_ROOT_CBUF_MAX_BUFFERS + range.location, range.length, value);
}

- (BOOL)acceptsHandle:(nullable id<MTLFunctionHandle>)function {
    if (!function)
        return YES;
    if (![function isKindOfClass:[NVMTLFunctionHandle class]])
        return NO;
    auto *handle = static_cast<NVMTLFunctionHandle *>(function);
    return handle.functionType == _functionType &&
           handle.pipeline == _pipeline &&
           handle.stage == _stage &&
           handle.device == static_cast<id<MTLDevice>>(_nvDevice);
}

- (void)setFunction:(nullable id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if ([self acceptsHandle:function])
        [self setValue:static_cast<NVMTLFunctionHandle *>(function).functionId atIndex:index];
}

- (void)setFunctions:(const id<MTLFunctionHandle> _Nullable *_Nonnull)functions withRange:(NSRange)range {
    if (!functions || !functionTableRangeFits(range, _functionCount))
        return;
    for (NSUInteger i = 0; i < range.length; ++i)
        if (![self acceptsHandle:functions[i]])
            return;
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setValue:static_cast<NVMTLFunctionHandle *>(functions[i]).functionId atIndex:range.location + i];
}

- (uint64_t)bufferAddressAtIndex:(NSUInteger)index {
    return index < NV_ROOT_CBUF_MAX_BUFFERS ? _slots[index] : 0;
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setBuffers:&buffer offsets:&offset withRange:NSMakeRange(index, 1)];
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    if (!buffers || !offsets || !functionTableRangeFits(range, NV_ROOT_CBUF_MAX_BUFFERS))
        return;
    uint64_t values[NV_ROOT_CBUF_MAX_BUFFERS] {};
    for (NSUInteger i = 0; i < range.length; ++i) {
        id<MTLBuffer> buffer = buffers[i];
        if (!buffer)
            continue;
        values[i] = bufferAddress(buffer, offsets[i], static_cast<id<MTLDevice>>(_nvDevice));
        if (!values[i])
            return;
    }
    memcpy(_slots + range.location, values, range.length * sizeof(uint64_t));
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                  atBufferIndex:(NSUInteger)bufferIndex {
    [self setVisibleFunctionTables:&functionTable withBufferRange:NSMakeRange(bufferIndex, 1)];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                 withBufferRange:(NSRange)range {
    if (!functionTables || !functionTableRangeFits(range, NV_ROOT_CBUF_MAX_BUFFERS))
        return;
    uint64_t values[NV_ROOT_CBUF_MAX_BUFFERS] {};
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(functionTables[i]);
        if (!table)
            continue;
        if (![table isKindOfClass:[NVMTLVisibleFunctionTable class]] ||
            table.nvDevice != _nvDevice ||
            table.pipeline != _pipeline ||
            table.stage != _stage)
            return;
        values[i] = table.gpuResourceID._impl;
    }
    memcpy(_slots + range.location, values, range.length * sizeof(uint64_t));
}

@end

@implementation NVMTLDynamicLibrary {
    NSData *_nvMetallibData;
}

- (nullable NSData *)nvMetallibData {
    if (_nvMetallibData) {
        return _nvMetallibData;
    }
    if ([self respondsToSelector:@selector(binaryData)]) {
        NSData *bin = [self binaryData];
        if (bin) {
            return bin;
        }
    }
    if ([self respondsToSelector:@selector(airData)]) {
        return [self airData];
    }
    return nil;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                library:(id<MTLLibrary>)library
                           metallibData:(NSData *)metallibData
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !library || !metallibData || metallibData.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid dynamic library payload"}];
        }
        return nil;
    }
    self = [super initWithLibrary:library
                       binaryData:metallibData
                           device:static_cast<id<MTLDevice>>(device)
                            error:error];
    if (!self) {
        return nil;
    }
    _nvMetallibData = [metallibData copy];
    return self;
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [self serializeToURL:url options:0u error:error];
}

- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error {
    (void)options;
    NSData *payload = [self nvMetallibData];
    if (!url || !payload || payload.length == 0u) {
        if (error) {
            *error = [NSError
                errorWithDomain:MTLDynamicLibraryDomain
                           code:MTLDynamicLibraryErrorInvalidFile
                       userInfo:@{NSLocalizedDescriptionKey : @"No dynamic library payload available to serialize"}];
        }
        return NO;
    }
    return [payload writeToURL:url options:NSDataWritingAtomic error:error];
}

@end
