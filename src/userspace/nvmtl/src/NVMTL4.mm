//
// NVMTL4.mm
// NVMTLDriver
//
// Metal 4 (MTLGPUFamilyMetal4) & MTLTensor native implementation backed by NVMTL hardware engine.
//

#import "nvmtl_internal.hpp"

#include <objc/message.h>
#include <os/lock.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__MAC_26_0)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

@interface NVMTLDevice (NVMTL4ProtocolBridge) <MTLDevice>
@end
@interface NVMTLCommandQueue (NVMTL4ProtocolBridge) <MTLCommandQueue>
@end
@interface NVMTLCommandBuffer (NVMTL4ProtocolBridge) <MTLCommandBuffer>
@end
@interface NVMTLRenderCommandEncoder (NVMTL4ProtocolBridge) <MTLRenderCommandEncoder>
@end
@interface NVMTLComputeCommandEncoder (NVMTL4ProtocolBridge) <MTLComputeCommandEncoder>
@end
@interface NVMTLBlitCommandEncoder (NVMTL4ProtocolBridge) <MTLBlitCommandEncoder>
@end
@interface NVMTLBuffer (NVMTL4ProtocolBridge) <MTLBuffer>
@end

// ============================================================================
// MARK: - MTLTensor Helpers & NVMTLTensor
// ============================================================================

static NSErrorDomain nvmtlTensorErrorDomain(void) {
    return (&MTLTensorDomain != nullptr && MTLTensorDomain) ? MTLTensorDomain : @"NVMTLDriver";
}

static NSErrorDomain nvmtl4CommandQueueErrorDomain(void) {
    return (&MTL4CommandQueueErrorDomain != nullptr && MTL4CommandQueueErrorDomain) ? MTL4CommandQueueErrorDomain
                                                                                    : @"NVMTLDriver";
}

static NSError *nvmtlMacOS26RequiredError(void) {
    return [NSError errorWithDomain:@"NVMTLDriver"
                               code:45
                           userInfo:@{NSLocalizedDescriptionKey : @"Requires macOS 26.0 or later"}];
}

static size_t tensorElementBits(MTLTensorDataType dt) {
    switch (dt) {
    case MTLTensorDataTypeFloat32:
    case MTLTensorDataTypeInt32:
    case MTLTensorDataTypeUInt32:
        return 32u;
    case MTLTensorDataTypeFloat16:
    case MTLTensorDataTypeBFloat16:
    case MTLTensorDataTypeInt16:
    case MTLTensorDataTypeUInt16:
        return 16u;
    case MTLTensorDataTypeInt8:
    case MTLTensorDataTypeUInt8:
        return 8u;
    default:
        // Int4 / UInt4 (macOS 26.4+)
        if (static_cast<NSInteger>(dt) == 143 || static_cast<NSInteger>(dt) == 144) {
            return 4u;
        }
        return 0u;
    }
}

static bool computeTensorLayout(MTLTensorDescriptor *desc,
                                NSUInteger &outRank,
                                NSInteger outDims[MTL_TENSOR_MAX_RANK],
                                NSInteger outStrides[MTL_TENSOR_MAX_RANK],
                                uint64_t &outTotalBytes,
                                size_t &outElemBits) {
    outRank = 0u;
    outTotalBytes = 0u;
    outElemBits = 0u;
    if (!desc) {
        return false;
    }
    const size_t bits = tensorElementBits(desc.dataType);
    if (bits == 0u) {
        return false;
    }
    outElemBits = bits;

    MTLTensorExtents *dims = desc.dimensions;
    const NSUInteger rank = dims ? dims.rank : 0u;
    if (rank > MTL_TENSOR_MAX_RANK) {
        return false;
    }
    outRank = rank;
    if (rank == 0u) {
        outTotalBytes = (bits + 7u) / 8u;
        return true;
    }

    for (NSUInteger d = 0u; d < rank; ++d) {
        NSInteger ext = [dims extentAtDimensionIndex:d];
        if (ext <= 0) {
            return false;
        }
        outDims[d] = ext;
    }

    MTLTensorExtents *inStrides = desc.strides;
    if (inStrides && inStrides.rank == rank) {
        for (NSUInteger d = 0u; d < rank; ++d) {
            NSInteger st = [inStrides extentAtDimensionIndex:d];
            if (st <= 0) {
                return false;
            }
            outStrides[d] = st;
        }
    } else {
        NSInteger cur = 1;
        for (NSUInteger d = 0u; d < rank; ++d) {
            outStrides[d] = cur;
            cur *= outDims[d];
        }
    }

    uint64_t maxElem = 0u;
    for (NSUInteger d = 0u; d < rank; ++d) {
        maxElem += static_cast<uint64_t>(outDims[d] - 1) * static_cast<uint64_t>(outStrides[d]);
    }
    const uint64_t totalElems = maxElem + 1u;
    outTotalBytes = (totalElems * bits + 7u) / 8u;
    return true;
}

static void copyTensorSliceCPU(uint8_t *dstBase,
                               const uint8_t *srcBase,
                               size_t elemBytes,
                               NSUInteger rank,
                               NSUInteger dimIdx,
                               const NSInteger *sliceDims,
                               const NSInteger *dstStrides,
                               const NSInteger *srcStrides,
                               uint64_t dstElemOff,
                               uint64_t srcElemOff) {
    if (rank == 0u) {
        memcpy(dstBase + dstElemOff * elemBytes, srcBase + srcElemOff * elemBytes, elemBytes);
        return;
    }
    if (dimIdx == 0u) {
        if (dstStrides[0] == 1 && srcStrides[0] == 1) {
            memcpy(dstBase + dstElemOff * elemBytes,
                   srcBase + srcElemOff * elemBytes,
                   static_cast<size_t>(sliceDims[0]) * elemBytes);
        } else {
            for (NSInteger i = 0; i < sliceDims[0]; ++i) {
                memcpy(dstBase + (dstElemOff + static_cast<uint64_t>(i * dstStrides[0])) * elemBytes,
                       srcBase + (srcElemOff + static_cast<uint64_t>(i * srcStrides[0])) * elemBytes,
                       elemBytes);
            }
        }
        return;
    }
    const NSInteger count = sliceDims[dimIdx];
    const uint64_t dStep = static_cast<uint64_t>(dstStrides[dimIdx]);
    const uint64_t sStep = static_cast<uint64_t>(srcStrides[dimIdx]);
    for (NSInteger i = 0; i < count; ++i) {
        copyTensorSliceCPU(dstBase,
                           srcBase,
                           elemBytes,
                           rank,
                           dimIdx - 1u,
                           sliceDims,
                           dstStrides,
                           srcStrides,
                           dstElemOff + static_cast<uint64_t>(i) * dStep,
                           srcElemOff + static_cast<uint64_t>(i) * sStep);
    }
}

API_AVAILABLE(macos(26.0))
@interface NVMTLTensor : NSObject <MTLTensor>
@property(nonatomic, readonly) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly) NSUInteger byteOffset;
@property(nonatomic, readonly) NSUInteger rankValue;
@property(nonatomic, readonly) size_t elemBits;
- (const NSInteger *)dimsArray;
- (const NSInteger *)stridesArray;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                          backingBuffer:(NVMTLBuffer *)buffer
                           bufferOffset:(NSUInteger)offset
                             descriptor:(MTLTensorDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTLTensor {
    NVMTLDevice *_nvDevice;
    NVMTLBuffer *_backingBuffer;
    NSUInteger _bufferOffset;
    MTLTensorExtents *_dimensions;
    MTLTensorExtents *_strides;
    MTLTensorDataType _dataType;
    MTLTensorUsage _usage;
    NSUInteger _rank;
    NSInteger _dimsArr[MTL_TENSOR_MAX_RANK];
    NSInteger _stridesArr[MTL_TENSOR_MAX_RANK];
    size_t _elemBits;
    uint64_t _totalBytes;
    NSString *_label;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                          backingBuffer:(NVMTLBuffer *)buffer
                           bufferOffset:(NSUInteger)offset
                             descriptor:(MTLTensorDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !buffer || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInvalidDescriptor
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid tensor arguments"}];
        }
        return nil;
    }
    NSUInteger rank = 0u;
    NSInteger dims[MTL_TENSOR_MAX_RANK] {};
    NSInteger strides[MTL_TENSOR_MAX_RANK] {};
    uint64_t totalBytes = 0u;
    size_t elemBits = 0u;
    if (!computeTensorLayout(descriptor, rank, dims, strides, totalBytes, elemBits)) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInvalidDescriptor
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid MTLTensorDescriptor layout"}];
        }
        return nil;
    }
    if (offset > buffer.length || totalBytes > (buffer.length - offset)) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInvalidDescriptor
                                     userInfo:@{NSLocalizedDescriptionKey : @"Tensor exceeds backing buffer length"}];
        }
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _backingBuffer = buffer;
    _bufferOffset = offset;
    _dataType = descriptor.dataType;
    _usage = descriptor.usage;
    _rank = rank;
    _elemBits = elemBits;
    _totalBytes = totalBytes;
    memcpy(_dimsArr, dims, sizeof(_dimsArr));
    memcpy(_stridesArr, strides, sizeof(_stridesArr));
    _dimensions = [[MTLTensorExtents alloc] initWithRank:rank values:(rank ? dims : nullptr)];
    _strides = [[MTLTensorExtents alloc] initWithRank:rank values:(rank ? strides : nullptr)];
    return self;
}

- (NVMTLBuffer *)backingBuffer { return _backingBuffer; }
- (NSUInteger)byteOffset { return _bufferOffset; }
- (NSUInteger)rankValue { return _rank; }
- (size_t)elemBits { return _elemBits; }
- (const NSInteger *)dimsArray { return _dimsArr; }
- (const NSInteger *)stridesArray { return _stridesArr; }

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_backingBuffer.gpuAddress + _bufferOffset};
    return rid;
}
- (nullable id<MTLBuffer>)buffer { return static_cast<id<MTLBuffer>>(_backingBuffer); }
- (NSUInteger)bufferOffset { return _bufferOffset; }
- (nullable MTLTensorExtents *)strides { return _strides; }
- (MTLTensorExtents *)dimensions { return _dimensions; }
- (MTLTensorDataType)dataType { return _dataType; }
- (MTLTensorUsage)usage { return _usage; }

// MTLResource & MTLAllocation forwarding
- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (MTLCPUCacheMode)cpuCacheMode { return _backingBuffer.cpuCacheMode; }
- (MTLStorageMode)storageMode { return _backingBuffer.storageMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _backingBuffer.hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _backingBuffer.resourceOptions; }
- (nullable id<MTLHeap>)heap { return _backingBuffer.heap; }
- (NSUInteger)heapOffset { return _backingBuffer.heap ? (_backingBuffer.heapOffset + _bufferOffset) : 0u; }
- (NSUInteger)allocatedSize { return static_cast<NSUInteger>((_totalBytes + 255u) & ~255ull); }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return [_backingBuffer setPurgeableState:state]; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource {
    if (resource == static_cast<id<MTLResource>>(_backingBuffer)) {
        return YES;
    }
    if ([resource isKindOfClass:[NVMTLTensor class]]) {
        return static_cast<NVMTLTensor *>(resource).backingBuffer == _backingBuffer;
    }
    return NO;
}
- (BOOL)doesAliasAnyResources:(const id<MTLResource> _Nonnull[])resources count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count; ++i) {
        if ([self doesAliasResource:resources[i]]) {
            return YES;
        }
    }
    return NO;
}
- (BOOL)doesAliasAllResources:(const id<MTLResource> _Nonnull[])resources count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count; ++i) {
        if (![self doesAliasResource:resources[i]]) {
            return NO;
        }
    }
    return YES;
}
- (int)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    (void)task_id_token;
    return 0;
}

- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    void *cpu = [_backingBuffer contents];
    if (!cpu || !bytes || _elemBits < 8u || (_elemBits % 8u) != 0u) {
        return;
    }
    const size_t elemBytes = _elemBits / 8u;
    NSInteger sDims[MTL_TENSOR_MAX_RANK] {};
    NSInteger sSrcStrides[MTL_TENSOR_MAX_RANK] {};
    uint64_t dstOff = 0u;
    for (NSUInteger d = 0u; d < _rank; ++d) {
        const NSInteger orig = sliceOrigin ? [sliceOrigin extentAtDimensionIndex:d] : 0;
        const NSInteger ext = sliceDimensions ? [sliceDimensions extentAtDimensionIndex:d] : _dimsArr[d];
        const NSInteger srcSt = strides ? [strides extentAtDimensionIndex:d] : (d == 0u ? 1 : sSrcStrides[d - 1u] * sDims[d - 1u]);
        if (orig < 0 || ext <= 0 || orig + ext > _dimsArr[d] || srcSt <= 0) {
            return;
        }
        sDims[d] = ext;
        sSrcStrides[d] = srcSt;
        dstOff += static_cast<uint64_t>(orig) * static_cast<uint64_t>(_stridesArr[d]);
    }
    copyTensorSliceCPU(static_cast<uint8_t *>(cpu) + _bufferOffset,
                       static_cast<const uint8_t *>(bytes),
                       elemBytes,
                       _rank,
                       _rank ? (_rank - 1u) : 0u,
                       sDims,
                       _stridesArr,
                       sSrcStrides,
                       dstOff,
                       0u);
    if (_backingBuffer.storageMode == MTLStorageModeManaged) {
        [_backingBuffer markDirtyRange:NSMakeRange(_bufferOffset, static_cast<NSUInteger>(_totalBytes))];
    }
}

- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions {
    void *cpu = [_backingBuffer contents];
    if (!cpu || !bytes || _elemBits < 8u || (_elemBits % 8u) != 0u) {
        return;
    }
    const size_t elemBytes = _elemBits / 8u;
    NSInteger sDims[MTL_TENSOR_MAX_RANK] {};
    NSInteger sDstStrides[MTL_TENSOR_MAX_RANK] {};
    uint64_t srcOff = 0u;
    for (NSUInteger d = 0u; d < _rank; ++d) {
        const NSInteger orig = sliceOrigin ? [sliceOrigin extentAtDimensionIndex:d] : 0;
        const NSInteger ext = sliceDimensions ? [sliceDimensions extentAtDimensionIndex:d] : _dimsArr[d];
        const NSInteger dstSt = strides ? [strides extentAtDimensionIndex:d] : (d == 0u ? 1 : sDstStrides[d - 1u] * sDims[d - 1u]);
        if (orig < 0 || ext <= 0 || orig + ext > _dimsArr[d] || dstSt <= 0) {
            return;
        }
        sDims[d] = ext;
        sDstStrides[d] = dstSt;
        srcOff += static_cast<uint64_t>(orig) * static_cast<uint64_t>(_stridesArr[d]);
    }
    copyTensorSliceCPU(static_cast<uint8_t *>(bytes),
                       static_cast<const uint8_t *>(cpu) + _bufferOffset,
                       elemBytes,
                       _rank,
                       _rank ? (_rank - 1u) : 0u,
                       sDims,
                       sDstStrides,
                       _stridesArr,
                       0u,
                       srcOff);
}

@end

// ============================================================================
// MARK: - NVMTL4CounterHeap
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4CounterHeap : NSObject <MTL4CounterHeap>
@property(nonatomic, readonly) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly) uint64_t backingGpuVa;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTL4CounterHeap {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _count;
    MTL4CounterHeapType _type;
    NVMTLBuffer *_backingBuffer;
    uint64_t _backingGpuVa;
}

@synthesize label = _label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor || descriptor.count == 0u || descriptor.type != MTL4CounterHeapTypeTimestamp) {
        if (error) {
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorInvalid
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid MTL4CounterHeapDescriptor"}];
        }
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    const NSUInteger totalBytes = descriptor.count * 16u;
    NVMTLBuffer *buf = [[NVMTLBuffer alloc] initWithDevice:device
                                                    length:totalBytes
                                                   options:MTLResourceStorageModeShared
                                                     bytes:nullptr
                                                    noCopy:NO
                                               deallocator:nil];
    if (!buf || buf.gpuAddress == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorOutOfMemory
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to allocate MTL4CounterHeap"}];
        }
        return nil;
    }
    if (buf.contents) {
        memset(buf.contents, 0xff, totalBytes);
    }
    _nvDevice = device;
    _count = descriptor.count;
    _type = descriptor.type;
    _backingBuffer = buf;
    _backingGpuVa = buf.gpuAddress;
    return self;
}

- (NSUInteger)count { return _count; }
- (MTL4CounterHeapType)type { return _type; }
- (NVMTLBuffer *)backingBuffer { return _backingBuffer; }
- (uint64_t)backingGpuVa { return _backingGpuVa; }

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (!_backingBuffer || !_backingBuffer.contents) {
        return nil;
    }
    if (range.location > _count || range.length > _count - range.location) {
        return nil;
    }
    NSMutableData *out = [NSMutableData dataWithLength:range.length * sizeof(MTL4TimestampHeapEntry)];
    if (!out) {
        return nil;
    }
    auto *dst = static_cast<MTL4TimestampHeapEntry *>(out.mutableBytes);
    const uint8_t *base = static_cast<const uint8_t *>(_backingBuffer.contents);
    for (NSUInteger i = 0u; i < range.length; ++i) {
        const uint8_t *rec = base + (range.location + i) * 16u;
        uint32_t payload = 0u;
        uint64_t ts = MTLCounterErrorValue;
        memcpy(&payload, rec, sizeof(payload));
        memcpy(&ts, rec + 8u, sizeof(ts));
        dst[i].timestamp = (payload == 1u) ? ts : MTLCounterErrorValue;
    }
    return out;
}

- (void)invalidateCounterRange:(NSRange)range {
    if (!_backingBuffer || !_backingBuffer.contents) {
        return;
    }
    if (range.location > _count || range.length > _count - range.location) {
        return;
    }
    uint8_t *base = static_cast<uint8_t *>(_backingBuffer.contents);
    memset(base + range.location * 16u, 0xff, range.length * 16u);
}

@end

// ============================================================================
// MARK: - NVMTL4ArgumentTable
// ============================================================================

struct NVMTL4ArgTableSnapshot {
    uint64_t bufferAddresses[NV_ROOT_CBUF_MAX_BUFFERS] {};
    uint32_t bufferStrides[NV_ROOT_CBUF_MAX_BUFFERS] {};
    __strong id bufferResolvedRes[NV_ROOT_CBUF_MAX_BUFFERS] {};
    uint64_t bufferResolvedOff[NV_ROOT_CBUF_MAX_BUFFERS] {};
    uint64_t bufferResolvedRem[NV_ROOT_CBUF_MAX_BUFFERS] {};
    uint32_t boundBufferMask = 0u;
    uint32_t textureHandles[NV_ROOT_CBUF_MAX_TEXTURES] {};
    __strong NVMTLTexture *textureResolved[NV_ROOT_CBUF_MAX_TEXTURES] {};
    uint64_t boundTextureMask[2] {};
    uint32_t samplerHandles[NV_ROOT_CBUF_MAX_SAMPLERS] {};
    uint32_t boundSamplerMask = 0u;
    bool valid = false;
};

API_AVAILABLE(macos(26.0))
@interface NVMTL4ArgumentTable : NSObject <MTL4ArgumentTable>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
- (std::shared_ptr<const NVMTL4ArgTableSnapshot>)snapshotShared;
- (uint64_t)generation;
@end

@implementation NVMTL4ArgumentTable {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _maxBuffers;
    NSUInteger _maxTextures;
    NSUInteger _maxSamplers;
    BOOL _supportStrides;
    os_unfair_lock _lock;
    uint64_t _generation;
    NVMTL4ArgTableSnapshot _state;
    std::shared_ptr<const NVMTL4ArgTableSnapshot> _cachedSnap;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTL4ErrorDomain"
                                         code:1
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid MTL4ArgumentTableDescriptor"}];
        }
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _label = [descriptor.label copy];
    _maxBuffers = std::min<NSUInteger>(descriptor.maxBufferBindCount, NV_ROOT_CBUF_MAX_BUFFERS);
    _maxTextures = std::min<NSUInteger>(descriptor.maxTextureBindCount, NV_ROOT_CBUF_MAX_TEXTURES);
    _maxSamplers = std::min<NSUInteger>(descriptor.maxSamplerStateBindCount, NV_ROOT_CBUF_MAX_SAMPLERS);
    _supportStrides = descriptor.supportAttributeStrides;
    _lock = OS_UNFAIR_LOCK_INIT;
    _state = NVMTL4ArgTableSnapshot {};
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        _state.bufferStrides[i] = 0xffffffffu;
    }
    _state.valid = true;
    _generation = 1u;
    _cachedSnap.reset();
    return self;
}

- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (nullable NSString *)label { return _label; }
- (uint64_t)generation {
    os_unfair_lock_lock(&_lock);
    const uint64_t g = _generation;
    os_unfair_lock_unlock(&_lock);
    return g;
}

- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint32_t bit = (1u << bindingIndex);
    id rRes = nil;
    uint64_t rOff = 0u;
    uint64_t rRem = 0u;
    if (gpuAddress != 0u) {
        rRes = [_nvDevice resolveResourceForGpuVa:gpuAddress outOffset:&rOff outRemainingLength:&rRem];
    }

    os_unfair_lock_lock(&_lock);
    const bool wasBound = (_state.boundBufferMask & bit) != 0u;
    if (wasBound && _state.bufferAddresses[bindingIndex] == gpuAddress &&
        _state.bufferResolvedRes[bindingIndex] == rRes &&
        _state.bufferResolvedOff[bindingIndex] == rOff &&
        _state.bufferResolvedRem[bindingIndex] == rRem &&
        _state.bufferStrides[bindingIndex] == 0xffffffffu) {
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _state.bufferAddresses[bindingIndex] = gpuAddress;
    _state.bufferStrides[bindingIndex] = 0xffffffffu;
    _state.bufferResolvedRes[bindingIndex] = rRes;
    _state.bufferResolvedOff[bindingIndex] = rOff;
    _state.bufferResolvedRem[bindingIndex] = rRem;
    _state.boundBufferMask |= bit;
    _cachedSnap.reset();
    ++_generation;
    os_unfair_lock_unlock(&_lock);
}

- (void)setAddress:(MTLGPUAddress)gpuAddress
   attributeStride:(NSUInteger)stride
           atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint32_t s = (stride == MTLAttributeStrideStatic) ? 0xffffffffu : static_cast<uint32_t>(stride);
    const uint32_t bit = (1u << bindingIndex);
    id rRes = nil;
    uint64_t rOff = 0u;
    uint64_t rRem = 0u;
    if (gpuAddress != 0u) {
        rRes = [_nvDevice resolveResourceForGpuVa:gpuAddress outOffset:&rOff outRemainingLength:&rRem];
    }

    os_unfair_lock_lock(&_lock);
    const bool wasBound = (_state.boundBufferMask & bit) != 0u;
    if (wasBound && _state.bufferAddresses[bindingIndex] == gpuAddress &&
        _state.bufferResolvedRes[bindingIndex] == rRes &&
        _state.bufferResolvedOff[bindingIndex] == rOff &&
        _state.bufferResolvedRem[bindingIndex] == rRem &&
        _state.bufferStrides[bindingIndex] == s) {
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _state.bufferAddresses[bindingIndex] = gpuAddress;
    _state.bufferStrides[bindingIndex] = s;
    _state.bufferResolvedRes[bindingIndex] = rRes;
    _state.bufferResolvedOff[bindingIndex] = rOff;
    _state.bufferResolvedRem[bindingIndex] = rRem;
    _state.boundBufferMask |= bit;
    _cachedSnap.reset();
    ++_generation;
    os_unfair_lock_unlock(&_lock);
}

- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    [self setAddress:resourceID._impl atIndex:bindingIndex];
}

- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    const uint32_t h = static_cast<uint32_t>(resourceID._impl & 0xffffffffull);
    const uint64_t bit = (1ull << (bindingIndex & 63u));
    NVMTLTexture *rTex = (h != 0u && _nvDevice) ? [_nvDevice resolveTextureForTicHandle:h] : nil;
    os_unfair_lock_lock(&_lock);
    if ((_state.boundTextureMask[bindingIndex >> 6] & bit) != 0ull &&
        _state.textureHandles[bindingIndex] == h &&
        _state.textureResolved[bindingIndex] == rTex) {
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _state.textureHandles[bindingIndex] = h;
    _state.textureResolved[bindingIndex] = rTex;
    _state.boundTextureMask[bindingIndex >> 6] |= bit;
    _cachedSnap.reset();
    ++_generation;
    os_unfair_lock_unlock(&_lock);
}

- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    const uint32_t h = static_cast<uint32_t>(resourceID._impl & 0xffffffffull);
    const uint32_t bit = (1u << bindingIndex);
    os_unfair_lock_lock(&_lock);
    if ((_state.boundSamplerMask & bit) != 0u && _state.samplerHandles[bindingIndex] == h) {
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _state.samplerHandles[bindingIndex] = h;
    _state.boundSamplerMask |= bit;
    _cachedSnap.reset();
    ++_generation;
    os_unfair_lock_unlock(&_lock);
}

- (std::shared_ptr<const NVMTL4ArgTableSnapshot>)snapshotShared {
    os_unfair_lock_lock(&_lock);
    if (!_cachedSnap) {
        _cachedSnap = std::make_shared<NVMTL4ArgTableSnapshot>(_state);
    }
    auto snap = _cachedSnap;
    os_unfair_lock_unlock(&_lock);
    return snap;
}

@end

// ============================================================================
// MARK: - NVMTL4CommandAllocator
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4CommandAllocator : NSObject <MTL4CommandAllocator>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTL4CommandAllocatorDescriptor *)descriptor;
- (void)recordAllocatedBytes:(uint64_t)bytes;
- (uint64_t)generation;
@end

@implementation NVMTL4CommandAllocator {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    std::atomic<uint64_t> _allocatedBytes;
    std::atomic<uint64_t> _generation;
    id _privateData;
    uint64_t _privateDataOffset;
    id _logState;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTL4CommandAllocatorDescriptor *)descriptor {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _label = descriptor ? [descriptor.label copy] : nil;
    _allocatedBytes.store(4096u, std::memory_order_relaxed);
    _generation.store(1u, std::memory_order_relaxed);
    _privateData = nil;
    _privateDataOffset = 0u;
    _logState = nil;
    return self;
}

- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (nullable NSString *)label { return _label; }

- (uint64_t)allocatedSize {
    return _allocatedBytes.load(std::memory_order_relaxed);
}

- (void)recordAllocatedBytes:(uint64_t)bytes {
    _allocatedBytes.fetch_add(bytes, std::memory_order_relaxed);
}

- (uint64_t)generation {
    return _generation.load(std::memory_order_acquire);
}

- (BOOL)getPrivateDataAndOffset:(id _Nullable *_Nullable)outData privateDataOffset:(uint64_t *_Nullable)outOffset {
    if (outData) *outData = _privateData;
    if (outOffset) *outOffset = _privateDataOffset;
    return _privateData != nil;
}

- (void)setPrivateData:(nullable id)data privateDataOffset:(uint64_t)offset logState:(nullable id)logState {
    _privateData = data;
    _privateDataOffset = offset;
    _logState = logState;
}

- (void)reset {
    _generation.fetch_add(1u, std::memory_order_acq_rel);
    _allocatedBytes.store(4096u, std::memory_order_relaxed);
    _privateData = nil;
    _privateDataOffset = 0u;
    _logState = nil;
}

@end

// ============================================================================
// MARK: - NVMTL4CommitFeedback
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4CommitFeedback : NSObject <MTL4CommitFeedback>
- (instancetype)initWithGPUStartTime:(CFTimeInterval)start
                          gpuEndTime:(CFTimeInterval)end
                               error:(nullable NSError *)error;
@end

@implementation NVMTL4CommitFeedback {
    NSError *_error;
    CFTimeInterval _startTime;
    CFTimeInterval _endTime;
}

- (instancetype)initWithGPUStartTime:(CFTimeInterval)start
                          gpuEndTime:(CFTimeInterval)end
                               error:(nullable NSError *)error {
    self = [super init];
    if (self) {
        _startTime = start;
        _endTime = end;
        _error = error;
    }
    return self;
}

- (nullable NSError *)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _startTime; }
- (CFTimeInterval)GPUEndTime { return _endTime; }

@end

// ============================================================================
// MARK: - NVMTL4BinaryFunction, CompilerTask, Archive, Serializer, Compiler
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4BinaryFunction : NSObject <MTL4BinaryFunction>
@property(nonatomic, readonly, strong) id<MTLFunction> underlyingFunction;
- (instancetype)initWithName:(NSString *)name function:(id<MTLFunction>)fn;
@end

@implementation NVMTL4BinaryFunction {
    NSString *_name;
    id<MTLFunction> _fn;
}

- (instancetype)initWithName:(NSString *)name function:(id<MTLFunction>)fn {
    self = [super init];
    if (self) {
        _name = [name copy];
        _fn = fn;
    }
    return self;
}

- (nullable NSString *)name { return _name ? _name : _fn.name; }
- (MTLFunctionType)functionType { return _fn ? _fn.functionType : MTLFunctionTypeKernel; }
- (id<MTLFunction>)underlyingFunction { return _fn; }

@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4CompilerTask : NSObject <MTL4CompilerTask>
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler;
- (void)markCompiling;
- (void)markFinished;
@end

@implementation NVMTL4CompilerTask {
    __weak id<MTL4Compiler> _compiler;
    std::atomic<NSInteger> _status;
    dispatch_semaphore_t _doneSem;
    std::atomic<bool> _signaled;
}

- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler {
    self = [super init];
    if (self) {
        _compiler = compiler;
        _status.store(MTL4CompilerTaskStatusScheduled, std::memory_order_release);
        _doneSem = dispatch_semaphore_create(0);
        _signaled.store(false, std::memory_order_release);
    }
    return self;
}

- (id<MTL4Compiler>)compiler { return _compiler; }
- (MTL4CompilerTaskStatus)status {
    return static_cast<MTL4CompilerTaskStatus>(_status.load(std::memory_order_acquire));
}

- (void)markCompiling {
    _status.store(MTL4CompilerTaskStatusCompiling, std::memory_order_release);
}

- (void)markFinished {
    _status.store(MTL4CompilerTaskStatusFinished, std::memory_order_release);
    if (!_signaled.exchange(true, std::memory_order_acq_rel)) {
        dispatch_semaphore_signal(_doneSem);
    }
}

- (void)waitUntilCompleted {
    if (_status.load(std::memory_order_acquire) == MTL4CompilerTaskStatusFinished) {
        return;
    }
    dispatch_semaphore_wait(_doneSem, DISPATCH_TIME_FOREVER);
    // Re-signal so multiple waiters can also wake up cleanly.
    dispatch_semaphore_signal(_doneSem);
}

@end

static id<MTLFunction> _Nullable resolveMTL4FunctionDescriptor(MTL4FunctionDescriptor *desc,
                                                               NSError *_Nullable *_Nullable error) {
    if (!desc) {
        return nil;
    }
    if ([desc isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        auto *lfd = static_cast<MTL4LibraryFunctionDescriptor *>(desc);
        id<MTLLibrary> lib = static_cast<id<MTLLibrary>>(nvmtlUnwrapProxy(lfd.library));
        if (!lib || !lfd.name) {
            if (error) {
                *error = [NSError errorWithDomain:@"NVMTL4ErrorDomain"
                                             code:2
                                         userInfo:@{NSLocalizedDescriptionKey : @"Missing library or function name"}];
            }
            return nil;
        }
        id<MTLFunction> fn = static_cast<id<MTLFunction>>(nvmtlUnwrapProxy([lib newFunctionWithName:lfd.name]));
        if (!fn && error) {
            *error = [NSError errorWithDomain:@"NVMTL4ErrorDomain"
                                         code:3
                                     userInfo:@{NSLocalizedDescriptionKey : [NSString stringWithFormat:@"Function '%@' not found in library", lfd.name]}];
        }
        return fn;
    }
    if ([desc isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        auto *sfd = static_cast<MTL4SpecializedFunctionDescriptor *>(desc);
        MTL4FunctionDescriptor *inner = sfd.functionDescriptor;
        if ([inner isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
            auto *lfd = static_cast<MTL4LibraryFunctionDescriptor *>(inner);
            id<MTLLibrary> lib = static_cast<id<MTLLibrary>>(nvmtlUnwrapProxy(lfd.library));
            if (!lib || !lfd.name) {
                return nil;
            }
            id<MTLFunction> fn = nil;
            if ((sfd.specializedName.length > 0u || sfd.constantValues) &&
                [lib respondsToSelector:@selector(newFunctionWithDescriptor:error:)]) {
                MTLFunctionDescriptor *fd = [MTLFunctionDescriptor functionDescriptor];
                fd.name = lfd.name;
                fd.specializedName = sfd.specializedName;
                fd.constantValues = sfd.constantValues;
                fn = [lib newFunctionWithDescriptor:fd error:error];
            } else {
                fn = sfd.constantValues
                         ? [lib newFunctionWithName:lfd.name constantValues:sfd.constantValues error:error]
                         : [lib newFunctionWithName:lfd.name];
            }
            return static_cast<id<MTLFunction>>(nvmtlUnwrapProxy(fn));
        }
        return resolveMTL4FunctionDescriptor(inner, error);
    }
    return nil;
}

static MTLLinkedFunctions *_Nullable buildLinkedFunctions(MTL4StaticLinkingDescriptor *staticLink,
                                                          MTL4PipelineStageDynamicLinkingDescriptor *dynLink) {
    NSMutableArray<id<MTLFunction>> *fns = [NSMutableArray array];
    NSMutableArray<id<MTLFunction>> *privFns = [NSMutableArray array];
    NSMutableArray<id<MTLFunction>> *binFns = [NSMutableArray array];
    if (staticLink) {
        for (MTL4FunctionDescriptor *fd in staticLink.functionDescriptors) {
            id<MTLFunction> f = resolveMTL4FunctionDescriptor(fd, nullptr);
            if (f) [fns addObject:f];
        }
        for (MTL4FunctionDescriptor *fd in staticLink.privateFunctionDescriptors) {
            id<MTLFunction> f = resolveMTL4FunctionDescriptor(fd, nullptr);
            if (f) [privFns addObject:f];
        }
    }
    if (dynLink) {
        for (id<MTL4BinaryFunction> bf in dynLink.binaryLinkedFunctions) {
            if ([bf isKindOfClass:[NVMTL4BinaryFunction class]]) {
                id<MTLFunction> f = static_cast<NVMTL4BinaryFunction *>(bf).underlyingFunction;
                if (f) [binFns addObject:f];
            }
        }
    }
    if (fns.count == 0u && privFns.count == 0u && binFns.count == 0u) {
        return nil;
    }
    MTLLinkedFunctions *lf = [[MTLLinkedFunctions alloc] init];
    if (fns.count) lf.functions = fns;
    if (privFns.count) lf.privateFunctions = privFns;
    if (binFns.count) lf.binaryFunctions = binFns;
    return lf;
}

static MTLBlendFactor sanitizeBlendFactor(MTLBlendFactor f, MTLBlendFactor fallback) {
    return (static_cast<NSUInteger>(f) == static_cast<NSUInteger>(MTLBlendFactorUnspecialized)) ? fallback : f;
}

static MTLBlendOperation sanitizeBlendOp(MTLBlendOperation op) {
    return (static_cast<NSUInteger>(op) == static_cast<NSUInteger>(MTLBlendOperationUnspecialized)) ? MTLBlendOperationAdd : op;
}

static MTLColorWriteMask sanitizeWriteMask(MTLColorWriteMask mask) {
    return (static_cast<NSUInteger>(mask) == static_cast<NSUInteger>(MTLColorWriteMaskUnspecialized)) ? MTLColorWriteMaskAll : mask;
}

static MTLPipelineOption pipelineOptionFromMTL4(MTL4PipelineOptions *opts) {
    if (!opts || opts.shaderReflection == MTL4ShaderReflectionNone) {
        return MTLPipelineOptionNone;
    }
    MTLPipelineOption out = MTLPipelineOptionNone;
    if (opts.shaderReflection & MTL4ShaderReflectionBindingInfo) {
        out |= MTLPipelineOptionBindingInfo;
    }
    if (opts.shaderReflection & MTL4ShaderReflectionBufferTypeInfo) {
        out |= MTLPipelineOptionBufferTypeInfo;
    }
    return out;
}

static id<MTLComputePipelineState> _Nullable compileMTL4ComputePipeline(
    NVMTLDevice *device,
    MTL4ComputePipelineDescriptor *descriptor,
    MTL4PipelineStageDynamicLinkingDescriptor *dynLink,
    NSError *_Nullable *_Nullable error) {
    if (!device || !descriptor) {
        return nil;
    }
    id<MTLFunction> fn = resolveMTL4FunctionDescriptor(descriptor.computeFunctionDescriptor, error);
    if (!fn) {
        return nil;
    }
    MTLComputePipelineDescriptor *desc3 = [[MTLComputePipelineDescriptor alloc] init];
    if (descriptor.label) {
        desc3.label = descriptor.label;
    }
    desc3.computeFunction = fn;
    desc3.threadGroupSizeIsMultipleOfThreadExecutionWidth = descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    if (descriptor.maxTotalThreadsPerThreadgroup > 0u) {
        desc3.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    }
    desc3.supportIndirectCommandBuffers =
        (descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    MTLLinkedFunctions *lf = buildLinkedFunctions(descriptor.staticLinkingDescriptor, dynLink);
    if (lf) {
        desc3.linkedFunctions = lf;
    }
    if (dynLink && dynLink.preloadedLibraries.count > 0u) {
        desc3.preloadedLibraries = dynLink.preloadedLibraries;
    }

    const MTLPipelineOption pOpt = pipelineOptionFromMTL4(descriptor.options);
    MTLComputePipelineReflection *refl = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc3
                                                                            options:pOpt
                                                                         reflection:(pOpt != MTLPipelineOptionNone ? &refl : nullptr)
                                                                              error:error];
    if (pso && [pso isKindOfClass:[NVMTLComputePipelineState class]]) {
        auto *nvPso = static_cast<NVMTLComputePipelineState *>(pso);
        nvPso.storedReflection = refl;
        nvPso.requiredThreadsPerThreadgroupValue = descriptor.requiredThreadsPerThreadgroup;
    }
    return pso;
}

static id<MTLRenderPipelineState> _Nullable compileMTL4RenderPipeline(
    NVMTLDevice *device,
    MTL4PipelineDescriptor *descriptor,
    MTL4RenderPipelineDynamicLinkingDescriptor *dynLink,
    NSError *_Nullable *_Nullable error) {
    if (!device || !descriptor) {
        return nil;
    }
    const MTLPipelineOption pOpt = pipelineOptionFromMTL4(descriptor.options);

    if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]]) {
        auto *m4 = static_cast<MTL4MeshRenderPipelineDescriptor *>(descriptor);
        MTLMeshRenderPipelineDescriptor *m3 = [[MTLMeshRenderPipelineDescriptor alloc] init];
        if (m4.label) {
            m3.label = m4.label;
        }
        if (m4.objectFunctionDescriptor) {
            m3.objectFunction = resolveMTL4FunctionDescriptor(m4.objectFunctionDescriptor, error);
            if (!m3.objectFunction) return nil;
        }
        if (m4.meshFunctionDescriptor) {
            m3.meshFunction = resolveMTL4FunctionDescriptor(m4.meshFunctionDescriptor, error);
            if (!m3.meshFunction) return nil;
        }
        if (m4.fragmentFunctionDescriptor) {
            m3.fragmentFunction = resolveMTL4FunctionDescriptor(m4.fragmentFunctionDescriptor, error);
            if (!m3.fragmentFunction) return nil;
        }
        if (m4.maxTotalThreadsPerObjectThreadgroup > 0u) {
            m3.maxTotalThreadsPerObjectThreadgroup = m4.maxTotalThreadsPerObjectThreadgroup;
        }
        if (m4.maxTotalThreadsPerMeshThreadgroup > 0u) {
            m3.maxTotalThreadsPerMeshThreadgroup = m4.maxTotalThreadsPerMeshThreadgroup;
        }
        m3.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = m4.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth;
        m3.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = m4.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth;
        m3.payloadMemoryLength = m4.payloadMemoryLength;
        if (m4.maxTotalThreadgroupsPerMeshGrid > 0u) {
            m3.maxTotalThreadgroupsPerMeshGrid = m4.maxTotalThreadgroupsPerMeshGrid;
        }
        m3.rasterSampleCount = m4.rasterSampleCount ? m4.rasterSampleCount : 1u;
        m3.alphaToCoverageEnabled = (m4.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
        m3.alphaToOneEnabled = (m4.alphaToOneState == MTL4AlphaToOneStateEnabled);
        m3.rasterizationEnabled = m4.isRasterizationEnabled;
        if (m4.maxVertexAmplificationCount > 0u) {
            m3.maxVertexAmplificationCount = m4.maxVertexAmplificationCount;
        }
        for (NSUInteger i = 0u; i < 8u; ++i) {
            MTL4RenderPipelineColorAttachmentDescriptor *src = m4.colorAttachments[i];
            if (!src || src.pixelFormat == MTLPixelFormatInvalid) continue;
            MTLRenderPipelineColorAttachmentDescriptor *dst = m3.colorAttachments[i];
            dst.pixelFormat = src.pixelFormat;
            dst.blendingEnabled = (src.blendingState == MTL4BlendStateEnabled);
            dst.sourceRGBBlendFactor = sanitizeBlendFactor(src.sourceRGBBlendFactor, MTLBlendFactorOne);
            dst.destinationRGBBlendFactor = sanitizeBlendFactor(src.destinationRGBBlendFactor, MTLBlendFactorZero);
            dst.rgbBlendOperation = sanitizeBlendOp(src.rgbBlendOperation);
            dst.sourceAlphaBlendFactor = sanitizeBlendFactor(src.sourceAlphaBlendFactor, MTLBlendFactorOne);
            dst.destinationAlphaBlendFactor = sanitizeBlendFactor(src.destinationAlphaBlendFactor, MTLBlendFactorZero);
            dst.alphaBlendOperation = sanitizeBlendOp(src.alphaBlendOperation);
            dst.writeMask = sanitizeWriteMask(src.writeMask);
        }
        MTLRenderPipelineReflection *refl = nil;
        id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithMeshDescriptor:m3
                                                                                  options:pOpt
                                                                               reflection:(pOpt != MTLPipelineOptionNone ? &refl : nullptr)
                                                                                    error:error];
        if (pso && [pso isKindOfClass:[NVMTLRenderPipelineState class]]) {
            static_cast<NVMTLRenderPipelineState *>(pso).originatingMTL4Descriptor = [m4 copy];
        }
        return pso;
    }

    if ([descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        auto *r4 = static_cast<MTL4RenderPipelineDescriptor *>(descriptor);
        MTLRenderPipelineDescriptor *r3 = [[MTLRenderPipelineDescriptor alloc] init];
        if (r4.label) {
            r3.label = r4.label;
        }
        if (r4.vertexFunctionDescriptor) {
            r3.vertexFunction = resolveMTL4FunctionDescriptor(r4.vertexFunctionDescriptor, error);
            if (!r3.vertexFunction) return nil;
        }
        if (r4.fragmentFunctionDescriptor) {
            r3.fragmentFunction = resolveMTL4FunctionDescriptor(r4.fragmentFunctionDescriptor, error);
            if (!r3.fragmentFunction) return nil;
        }
        if (r4.vertexDescriptor) {
            r3.vertexDescriptor = r4.vertexDescriptor;
        }
        r3.rasterSampleCount = r4.rasterSampleCount ? r4.rasterSampleCount : 1u;
        r3.alphaToCoverageEnabled = (r4.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
        r3.alphaToOneEnabled = (r4.alphaToOneState == MTL4AlphaToOneStateEnabled);
        r3.rasterizationEnabled = r4.isRasterizationEnabled;
        if (r4.maxVertexAmplificationCount > 0u) {
            r3.maxVertexAmplificationCount = r4.maxVertexAmplificationCount;
        }
        r3.inputPrimitiveTopology = r4.inputPrimitiveTopology;
        r3.supportIndirectCommandBuffers =
            (r4.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);

        MTLLinkedFunctions *vlf = buildLinkedFunctions(r4.vertexStaticLinkingDescriptor,
                                                       dynLink ? dynLink.vertexLinkingDescriptor : nil);
        if (vlf) r3.vertexLinkedFunctions = vlf;
        MTLLinkedFunctions *flf = buildLinkedFunctions(r4.fragmentStaticLinkingDescriptor,
                                                       dynLink ? dynLink.fragmentLinkingDescriptor : nil);
        if (flf) r3.fragmentLinkedFunctions = flf;

        for (NSUInteger i = 0u; i < 8u; ++i) {
            MTL4RenderPipelineColorAttachmentDescriptor *src = r4.colorAttachments[i];
            if (!src || src.pixelFormat == MTLPixelFormatInvalid) continue;
            MTLRenderPipelineColorAttachmentDescriptor *dst = r3.colorAttachments[i];
            dst.pixelFormat = src.pixelFormat;
            dst.blendingEnabled = (src.blendingState == MTL4BlendStateEnabled);
            dst.sourceRGBBlendFactor = sanitizeBlendFactor(src.sourceRGBBlendFactor, MTLBlendFactorOne);
            dst.destinationRGBBlendFactor = sanitizeBlendFactor(src.destinationRGBBlendFactor, MTLBlendFactorZero);
            dst.rgbBlendOperation = sanitizeBlendOp(src.rgbBlendOperation);
            dst.sourceAlphaBlendFactor = sanitizeBlendFactor(src.sourceAlphaBlendFactor, MTLBlendFactorOne);
            dst.destinationAlphaBlendFactor = sanitizeBlendFactor(src.destinationAlphaBlendFactor, MTLBlendFactorZero);
            dst.alphaBlendOperation = sanitizeBlendOp(src.alphaBlendOperation);
            dst.writeMask = sanitizeWriteMask(src.writeMask);
        }

        MTLRenderPipelineReflection *refl = nil;
        id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:r3
                                                                              options:pOpt
                                                                           reflection:(pOpt != MTLPipelineOptionNone ? &refl : nullptr)
                                                                                error:error];
        if (pso && [pso isKindOfClass:[NVMTLRenderPipelineState class]]) {
            static_cast<NVMTLRenderPipelineState *>(pso).originatingMTL4Descriptor = [r4 copy];
        }
        return pso;
    }

    if (error) {
        *error = [NSError errorWithDomain:@"NVMTL4ErrorDomain"
                                     code:4
                                 userInfo:@{NSLocalizedDescriptionKey : @"Unsupported MTL4PipelineDescriptor subclass"}];
    }
    return nil;
}

API_AVAILABLE(macos(26.0))
@interface NVMTL4Archive : NSObject <MTL4Archive>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                    url:(NSURL *)url
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTL4Archive {
    NVMTLDevice *_nvDevice;
    id<MTLBinaryArchive> _binaryArchive;
    NSString *_label;
}
@synthesize label = _label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                    url:(NSURL *)url
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    if (url) {
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = url;
        _binaryArchive = [device newBinaryArchiveWithDescriptor:bd error:error];
    }
    return self;
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                                        error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4ComputePipeline(_nvDevice, descriptor, nil, error);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                     dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                                        error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4ComputePipeline(_nvDevice, descriptor, dynamicLinkingDescriptor, error);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4RenderPipeline(_nvDevice, descriptor, nil, error);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                   dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                                      error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4RenderPipeline(_nvDevice, descriptor, dynamicLinkingDescriptor, error);
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                                             error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor) return nil;
    id<MTLFunction> fn = resolveMTL4FunctionDescriptor(descriptor.functionDescriptor, error);
    if (!fn) return nil;
    return [[NVMTL4BinaryFunction alloc] initWithName:(descriptor.name ?: fn.name) function:fn];
}

@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4PipelineDataSetSerializer : NSObject <MTL4PipelineDataSetSerializer>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTL4PipelineDataSetSerializerDescriptor *)desc;
@end

@implementation NVMTL4PipelineDataSetSerializer {
    NVMTLDevice *_nvDevice;
    id<MTLBinaryArchive> _archive;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTL4PipelineDataSetSerializerDescriptor *)desc {
    (void)desc;
    self = [super init];
    if (self) {
        _nvDevice = device;
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        _archive = [device newBinaryArchiveWithDescriptor:bd error:nil];
    }
    return self;
}

- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    if (!_archive || !url) {
        return NO;
    }
    return [_archive serializeToURL:url error:error];
}

- (nullable NSData *)serializeAsPipelinesScriptWithError:(NSError *_Nullable *_Nullable)error {
    (void)error;
    return [NSData data];
}

@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4Compiler : NSObject <MTL4Compiler>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4CompilerDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTL4Compiler {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    id<MTL4PipelineDataSetSerializer> _serializer;
    dispatch_queue_t _compileQueue;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4CompilerDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    (void)error;
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _label = descriptor ? [descriptor.label copy] : nil;
    _serializer = descriptor ? descriptor.pipelineDataSetSerializer : nil;
    _compileQueue = dispatch_queue_create("com.lzhoang2801.nvmtl4.compiler", DISPATCH_QUEUE_CONCURRENT);
    return self;
}

- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (nullable NSString *)label { return _label; }
- (nullable id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer { return _serializer; }
- (void)cancel {}

- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                                              error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor || !descriptor.source) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTL4ErrorDomain"
                                         code:5
                                     userInfo:@{NSLocalizedDescriptionKey : @"MTL4LibraryDescriptor missing source"}];
        }
        return nil;
    }
    id<MTLLibrary> lib = [_nvDevice newLibraryWithSource:descriptor.source options:descriptor.options error:error];
    if (lib && descriptor.name) {
        lib.label = descriptor.name;
    }
    return lib;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library
                                              error:(NSError *_Nullable *_Nullable)error {
    return [_nvDevice newDynamicLibrary:library error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url
                                                     error:(NSError *_Nullable *_Nullable)error {
    return [_nvDevice newDynamicLibraryWithURL:url error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError *_Nullable *_Nullable)error {
    (void)compilerTaskOptions;
    return compileMTL4ComputePipeline(_nvDevice, descriptor, nil, error);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError *_Nullable *_Nullable)error {
    (void)compilerTaskOptions;
    return compileMTL4ComputePipeline(_nvDevice, descriptor, dynamicLinkingDescriptor, error);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError *_Nullable *_Nullable)error {
    (void)compilerTaskOptions;
    return compileMTL4RenderPipeline(_nvDevice, descriptor, nil, error);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                   dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError *_Nullable *_Nullable)error {
    (void)compilerTaskOptions;
    return compileMTL4RenderPipeline(_nvDevice, descriptor, dynamicLinkingDescriptor, error);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                                   pipeline:(id<MTLRenderPipelineState>)pipeline
                                                                                      error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor && pipeline && [pipeline isKindOfClass:[NVMTLRenderPipelineState class]]) {
        id orig = static_cast<NVMTLRenderPipelineState *>(pipeline).originatingMTL4Descriptor;
        if ([orig isKindOfClass:[MTL4PipelineDescriptor class]]) {
            return compileMTL4RenderPipeline(_nvDevice, static_cast<MTL4PipelineDescriptor *>(orig), nil, error);
        }
    }
    return compileMTL4RenderPipeline(_nvDevice, descriptor, nil, error);
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                               compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                             error:(NSError *_Nullable *_Nullable)error {
    (void)compilerTaskOptions;
    if (!descriptor) return nil;
    id<MTLFunction> fn = resolveMTL4FunctionDescriptor(descriptor.functionDescriptor, error);
    if (!fn) return nil;
    return [[NVMTL4BinaryFunction alloc] initWithName:(descriptor.name ?: fn.name) function:fn];
}

- (nullable id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                                                         error:(NSError *_Nullable *_Nullable)error {
    (void)descriptor;
    if (error) {
        *error = [NSError errorWithDomain:@"NVMTL4ErrorDomain"
                                     code:6
                                 userInfo:@{NSLocalizedDescriptionKey : @"MTL4 ML pipeline graph compilation is not supported on NVIDIA discrete GPUs"}];
    }
    return nil;
}

// Async compiler task methods
- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    MTL4LibraryDescriptor *copyDesc = [descriptor copy];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTLLibrary> lib = [self newLibraryWithDescriptor:copyDesc error:&err];
            if (completionHandler) completionHandler(lib, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library
                        completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTLDynamicLibrary> dylib = [self newDynamicLibrary:library error:&err];
            if (completionHandler) completionHandler(dylib, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL *)url
                               completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTLDynamicLibrary> dylib = [self newDynamicLibraryWithURL:url error:&err];
            if (completionHandler) completionHandler(dylib, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    return [self newComputePipelineStateWithDescriptor:descriptor
                              dynamicLinkingDescriptor:nil
                                   compilerTaskOptions:compilerTaskOptions
                                     completionHandler:completionHandler];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    MTL4ComputePipelineDescriptor *dCopy = [descriptor copy];
    MTL4PipelineStageDynamicLinkingDescriptor *dlCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optCopy = [compilerTaskOptions copy];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:dCopy
                                                                 dynamicLinkingDescriptor:dlCopy
                                                                      compilerTaskOptions:optCopy
                                                                                    error:&err];
            if (completionHandler) completionHandler(pso, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    return [self newRenderPipelineStateWithDescriptor:descriptor
                             dynamicLinkingDescriptor:nil
                                  compilerTaskOptions:compilerTaskOptions
                                    completionHandler:completionHandler];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                    dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    MTL4PipelineDescriptor *dCopy = [descriptor copy];
    MTL4RenderPipelineDynamicLinkingDescriptor *dlCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optCopy = [compilerTaskOptions copy];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:dCopy
                                                               dynamicLinkingDescriptor:dlCopy
                                                                    compilerTaskOptions:optCopy
                                                                                  error:&err];
            if (completionHandler) completionHandler(pso, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                    pipeline:(id<MTLRenderPipelineState>)pipeline
                                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    MTL4PipelineDescriptor *dCopy = [descriptor copy];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTLRenderPipelineState> pso = [self newRenderPipelineStateBySpecializationWithDescriptor:dCopy
                                                                                               pipeline:pipeline
                                                                                                  error:&err];
            if (completionHandler) completionHandler(pso, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                    compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    MTL4BinaryFunctionDescriptor *dCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optCopy = [compilerTaskOptions copy];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTL4BinaryFunction> bf = [self newBinaryFunctionWithDescriptor:dCopy
                                                          compilerTaskOptions:optCopy
                                                                        error:&err];
            if (completionHandler) completionHandler(bf, err);
            [task markFinished];
        }
    });
    return task;
}

- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                    completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)completionHandler {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            NSError *err = nil;
            id<MTL4MachineLearningPipelineState> pso = [self newMachineLearningPipelineStateWithDescriptor:descriptor error:&err];
            if (completionHandler) completionHandler(pso, err);
            [task markFinished];
        }
    });
    return task;
}

@end

// ============================================================================
// MARK: - Recorded Command Ops & Encoders (Render + Unified Compute/Blit)
// ============================================================================

typedef void (^NVMTL4RenderOpBlock)(NVMTLRenderCommandEncoder *enc);
typedef void (^NVMTL4ComputeOpBlock)(NVMTLComputeCommandEncoder *enc);
typedef void (^NVMTL4BlitOpBlock)(NVMTLBlitCommandEncoder *enc);
typedef void (^NVMTL4CmdBufPassBlock)(NVMTLCommandBuffer *cb);

struct NVMTL4AppliedSlotMasks {
    uint32_t bufMask = 0u;
    uint64_t texMask[2] {};
    uint32_t samMask = 0u;
};

static void applyArgTableToRenderEncoder(NVMTLRenderCommandEncoder *enc,
                                         const NVMTL4ArgTableSnapshot &snap,
                                         MTLRenderStages stages,
                                         NVMTL4AppliedSlotMasks *prevMasks) {
    if (!snap.valid || stages == 0u) {
        return;
    }
    if (prevMasks) {
        uint32_t clearBm = prevMasks->bufMask & ~snap.boundBufferMask;
        while (clearBm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(clearBm));
            clearBm &= clearBm - 1u;
            [enc nvApplyResolvedBufferVa:0u
                        resolvedResource:nil
                          resolvedOffset:0u
                       resolvedRemaining:0u
                                  length:0u
                         attributeStride:MTLAttributeStrideStatic
                                 atIndex:i
                                   stage:stages];
        }
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t clearTm = prevMasks->texMask[w] & ~snap.boundTextureMask[w];
            while (clearTm != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(clearTm));
                clearTm &= clearTm - 1ull;
                const uint32_t i = (w << 6) | bit;
                [enc nvApplyRawTextureHandle:0u atIndex:i stage:stages];
            }
        }
        uint32_t clearSm = prevMasks->samMask & ~snap.boundSamplerMask;
        while (clearSm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(clearSm));
            clearSm &= clearSm - 1u;
            [enc nvApplyRawSamplerHandle:0u atIndex:i stage:stages];
        }
        prevMasks->bufMask = snap.boundBufferMask;
        prevMasks->texMask[0] = snap.boundTextureMask[0];
        prevMasks->texMask[1] = snap.boundTextureMask[1];
        prevMasks->samMask = snap.boundSamplerMask;
    }
    uint32_t bm = snap.boundBufferMask;
    while (bm != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
        bm &= bm - 1u;
        const NSUInteger st = (snap.bufferStrides[i] == 0xffffffffu) ? MTLAttributeStrideStatic : snap.bufferStrides[i];
        const uint64_t va = snap.bufferAddresses[i];
        if (va == 0u || snap.bufferResolvedRes[i] != nil) {
            [enc nvApplyResolvedBufferVa:va
                        resolvedResource:snap.bufferResolvedRes[i]
                          resolvedOffset:snap.bufferResolvedOff[i]
                       resolvedRemaining:snap.bufferResolvedRem[i]
                                  length:0u
                         attributeStride:st
                                 atIndex:i
                                   stage:stages];
        } else {
            [enc nvApplyRawBufferVa:va length:0u attributeStride:st atIndex:i stage:stages];
        }
    }
    for (uint32_t w = 0u; w < 2u; ++w) {
        uint64_t tm = snap.boundTextureMask[w];
        while (tm != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(tm));
            tm &= tm - 1ull;
            const uint32_t i = (w << 6) | bit;
            NVMTLTexture *rTex = snap.textureResolved[i];
            if (rTex != nil) {
                id<MTLTexture> texObj = static_cast<id<MTLTexture>>(rTex);
                if (stages & MTLRenderStageVertex) {
                    [enc setVertexTexture:texObj atIndex:i];
                }
                if (stages & MTLRenderStageFragment) {
                    [enc setFragmentTexture:texObj atIndex:i];
                }
                if (stages & MTLRenderStageObject) {
                    [enc setObjectTexture:texObj atIndex:i];
                }
                if (stages & MTLRenderStageMesh) {
                    [enc setMeshTexture:texObj atIndex:i];
                }
            } else {
                [enc nvApplyRawTextureHandle:snap.textureHandles[i] atIndex:i stage:stages];
            }
        }
    }
    uint32_t sm = snap.boundSamplerMask;
    while (sm != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(sm));
        sm &= sm - 1u;
        [enc nvApplyRawSamplerHandle:snap.samplerHandles[i] atIndex:i stage:stages];
    }
}

static void applyArgTableToComputeEncoder(NVMTLComputeCommandEncoder *enc,
                                          const NVMTL4ArgTableSnapshot &snap,
                                          NVMTL4AppliedSlotMasks *prevMasks) {
    if (!snap.valid) {
        return;
    }
    if (prevMasks) {
        uint32_t clearBm = prevMasks->bufMask & ~snap.boundBufferMask;
        while (clearBm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(clearBm));
            clearBm &= clearBm - 1u;
            [enc nvApplyResolvedBufferVa:0u
                        resolvedResource:nil
                          resolvedOffset:0u
                       resolvedRemaining:0u
                                  length:0u
                                 atIndex:i];
        }
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t clearTm = prevMasks->texMask[w] & ~snap.boundTextureMask[w];
            while (clearTm != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(clearTm));
                clearTm &= clearTm - 1ull;
                const uint32_t i = (w << 6) | bit;
                [enc nvApplyRawTextureHandle:0u atIndex:i];
            }
        }
        uint32_t clearSm = prevMasks->samMask & ~snap.boundSamplerMask;
        while (clearSm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(clearSm));
            clearSm &= clearSm - 1u;
            [enc nvApplyRawSamplerHandle:0u atIndex:i];
        }
        prevMasks->bufMask = snap.boundBufferMask;
        prevMasks->texMask[0] = snap.boundTextureMask[0];
        prevMasks->texMask[1] = snap.boundTextureMask[1];
        prevMasks->samMask = snap.boundSamplerMask;
    }
    uint32_t bm = snap.boundBufferMask;
    while (bm != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
        bm &= bm - 1u;
        const uint64_t va = snap.bufferAddresses[i];
        if (va == 0u || snap.bufferResolvedRes[i] != nil) {
            [enc nvApplyResolvedBufferVa:va
                        resolvedResource:snap.bufferResolvedRes[i]
                          resolvedOffset:snap.bufferResolvedOff[i]
                       resolvedRemaining:snap.bufferResolvedRem[i]
                                  length:0u
                                 atIndex:i];
        } else {
            [enc nvApplyRawBufferVa:va length:0u atIndex:i];
        }
    }
    for (uint32_t w = 0u; w < 2u; ++w) {
        uint64_t tm = snap.boundTextureMask[w];
        while (tm != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(tm));
            tm &= tm - 1ull;
            const uint32_t i = (w << 6) | bit;
            NVMTLTexture *rTex = snap.textureResolved[i];
            if (rTex != nil) {
                [enc setTexture:static_cast<id<MTLTexture>>(rTex) atIndex:i];
            } else {
                [enc nvApplyRawTextureHandle:snap.textureHandles[i] atIndex:i];
            }
        }
    }
    uint32_t sm = snap.boundSamplerMask;
    while (sm != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(sm));
        sm &= sm - 1u;
        [enc nvApplyRawSamplerHandle:snap.samplerHandles[i] atIndex:i];
    }
}

static MTLRenderPassDescriptor *convertMTL4RenderPassDescriptor(MTL4RenderPassDescriptor *desc,
                                                                MTL4RenderEncoderOptions options) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    if (!desc) {
        return rp;
    }
    const BOOL resuming = (options & MTL4RenderEncoderOptionResuming) != 0u;
    const BOOL suspending = (options & MTL4RenderEncoderOptionSuspending) != 0u;

    for (NSUInteger i = 0u; i < 8u; ++i) {
        MTLRenderPassColorAttachmentDescriptor *src = desc.colorAttachments[i];
        if (!src || !src.texture) continue;
        MTLRenderPassColorAttachmentDescriptor *dst = rp.colorAttachments[i];
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.loadAction = resuming ? MTLLoadActionLoad : src.loadAction;
        dst.storeAction = suspending ? MTLStoreActionStore : src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
        dst.clearColor = src.clearColor;
    }
    if (desc.depthAttachment && desc.depthAttachment.texture) {
        MTLRenderPassDepthAttachmentDescriptor *src = desc.depthAttachment;
        MTLRenderPassDepthAttachmentDescriptor *dst = rp.depthAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.depthResolveFilter = src.depthResolveFilter;
        dst.loadAction = resuming ? MTLLoadActionLoad : src.loadAction;
        dst.storeAction = suspending ? MTLStoreActionStore : src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
        dst.clearDepth = src.clearDepth;
    }
    if (desc.stencilAttachment && desc.stencilAttachment.texture) {
        MTLRenderPassStencilAttachmentDescriptor *src = desc.stencilAttachment;
        MTLRenderPassStencilAttachmentDescriptor *dst = rp.stencilAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.stencilResolveFilter = src.stencilResolveFilter;
        dst.loadAction = resuming ? MTLLoadActionLoad : src.loadAction;
        dst.storeAction = suspending ? MTLStoreActionStore : src.storeAction;
        dst.storeActionOptions = src.storeActionOptions;
        dst.clearStencil = src.clearStencil;
    }
    rp.visibilityResultBuffer = desc.visibilityResultBuffer;
    rp.renderTargetArrayLength = desc.renderTargetArrayLength;
    rp.renderTargetWidth = desc.renderTargetWidth;
    rp.renderTargetHeight = desc.renderTargetHeight;
    rp.defaultRasterSampleCount = desc.defaultRasterSampleCount;
    rp.tileWidth = desc.tileWidth;
    rp.tileHeight = desc.tileHeight;
    rp.imageblockSampleLength = desc.imageblockSampleLength;
    rp.threadgroupMemoryLength = desc.threadgroupMemoryLength;

    NSUInteger nPos = [desc getSamplePositions:nil count:0u];
    if (nPos > 0u && nPos <= 8u) {
        MTLSamplePosition pos[8] {};
        [desc getSamplePositions:pos count:nPos];
        [rp setSamplePositions:pos count:nPos];
    }
    return rp;
}

@class NVMTL4CommandBuffer;

API_AVAILABLE(macos(26.0))
@interface NVMTL4CommandBuffer : NSObject <MTL4CommandBuffer>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device;
- (void)appendPassBlock:(NVMTL4CmdBufPassBlock)block estBytes:(uint64_t)bytes;
- (void)recordError:(NSString *)message;
- (void)replayOntoCommandBuffer:(NVMTLCommandBuffer *)backingCb;
- (uint64_t)currentGeneration;
- (nullable id<MTL4CommandAllocator>)commandAllocator;
@end

// ============================================================================
// MARK: - NVMTL4RenderCommandEncoder
// ============================================================================

enum class NVMTL4RenderOpKind : uint8_t {
    Block = 0,
    SetPipeline,
    ApplyArgTable,
    Draw,
    DrawIndexed,
    DrawIndirect,
    DrawIndexedIndirect,
};

struct NVMTL4RenderOp {
    NVMTL4RenderOpKind kind;
    NVMTL4RenderOpBlock block;
    id<MTLRenderPipelineState> pso;
    uint32_t snapIdx;
    MTLRenderStages stages;
    MTLPrimitiveType prim;
    MTLIndexType idxType;
    uint64_t addr0;
    uint64_t addr1;
    NSUInteger p0;
    NSUInteger p1;
    NSUInteger p2;
    NSUInteger p3;
    NSInteger s0;
};

API_AVAILABLE(macos(26.0))
@interface NVMTL4RenderCommandEncoder : NSObject <MTL4RenderCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTL4CommandBuffer *)cmdBuf
                           descriptor:(MTL4RenderPassDescriptor *)desc
                              options:(MTL4RenderEncoderOptions)options;
@end

@implementation NVMTL4RenderCommandEncoder {
    __weak NVMTL4CommandBuffer *_cmdBuf;
    MTLRenderPassDescriptor *_rpDesc;
    NSString *_label;
    NSUInteger _tileWidth;
    NSUInteger _tileHeight;
    std::vector<NVMTL4RenderOp> _ops;
    std::vector<std::shared_ptr<const NVMTL4ArgTableSnapshot>> _snaps;
    __strong NVMTL4ArgumentTable *_vsTable;
    __strong NVMTL4ArgumentTable *_fsTable;
    __strong NVMTL4ArgumentTable *_objTable;
    __strong NVMTL4ArgumentTable *_meshTable;
    __strong NVMTL4ArgumentTable *_snapVsTable;
    __strong NVMTL4ArgumentTable *_snapFsTable;
    __strong NVMTL4ArgumentTable *_snapObjTable;
    __strong NVMTL4ArgumentTable *_snapMeshTable;
    uint64_t _snapVsGen;
    uint64_t _snapFsGen;
    uint64_t _snapObjGen;
    uint64_t _snapMeshGen;
    BOOL _ended;
}

@synthesize label = _label;

- (instancetype)initWithCommandBuffer:(NVMTL4CommandBuffer *)cmdBuf
                           descriptor:(MTL4RenderPassDescriptor *)desc
                              options:(MTL4RenderEncoderOptions)options {
    self = [super init];
    if (self) {
        _cmdBuf = cmdBuf;
        _rpDesc = convertMTL4RenderPassDescriptor(desc, options);
        _tileWidth = desc ? desc.tileWidth : 0u;
        _tileHeight = desc ? desc.tileHeight : 0u;
        _ops.reserve(64);
        _snaps.reserve(8);
        _snapVsTable = nil;
        _snapFsTable = nil;
        _snapObjTable = nil;
        _snapMeshTable = nil;
        _snapVsGen = 0u;
        _snapFsGen = 0u;
        _snapObjGen = 0u;
        _snapMeshGen = 0u;
        _ended = NO;
    }
    return self;
}

- (void)pushRenderBlock:(NVMTL4RenderOpBlock)blk {
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::Block;
    op.block = blk;
    _ops.push_back(std::move(op));
}

- (nullable id<MTL4CommandBuffer>)commandBuffer { return _cmdBuf; }
- (nullable id<MTL4CommandAllocator>)commandAllocator { return _cmdBuf ? [_cmdBuf commandAllocator] : nil; }
- (NSUInteger)tileWidth { return _tileWidth; }
- (NSUInteger)tileHeight { return _tileHeight; }

- (void)setToolsDispatchBufferSPI:(uint64_t)gpuAddress atIndex:(NSUInteger)index stages:(MTLRenderStages)stages {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc nvApplyRawBufferVa:gpuAddress length:0u attributeStride:MTLAttributeStrideStatic atIndex:index stage:stages];
    }];
}
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode { (void)mode; }
- (void)setDepthClipModeSPI:(NSUInteger)mode { (void)mode; }

- (void)snapshotArgTablesBeforeDraw {
    auto maybeSnap = [&](NVMTL4ArgumentTable *tbl,
                         __strong NVMTL4ArgumentTable *&lastTbl,
                         uint64_t &lastGen,
                         MTLRenderStages stage) {
        if (!tbl) {
            if (lastTbl != nil) {
                lastTbl = nil;
                lastGen = 0u;
                auto emptySnap = std::make_shared<NVMTL4ArgTableSnapshot>();
                emptySnap->valid = true;
                const uint32_t idx = static_cast<uint32_t>(_snaps.size());
                _snaps.push_back(std::move(emptySnap));
                NVMTL4RenderOp op {};
                op.kind = NVMTL4RenderOpKind::ApplyArgTable;
                op.snapIdx = idx;
                op.stages = stage;
                _ops.push_back(op);
            }
            return;
        }
        const uint64_t gen = [tbl generation];
        if (tbl == lastTbl && gen == lastGen) return;
        lastTbl = tbl;
        lastGen = gen;
        const uint32_t idx = static_cast<uint32_t>(_snaps.size());
        _snaps.push_back([tbl snapshotShared]);
        NVMTL4RenderOp op {};
        op.kind = NVMTL4RenderOpKind::ApplyArgTable;
        op.snapIdx = idx;
        op.stages = stage;
        _ops.push_back(op);
    };
    maybeSnap(_vsTable, _snapVsTable, _snapVsGen, MTLRenderStageVertex);
    maybeSnap(_fsTable, _snapFsTable, _snapFsGen, MTLRenderStageFragment);
    maybeSnap(_objTable, _snapObjTable, _snapObjGen, MTLRenderStageObject);
    maybeSnap(_meshTable, _snapMeshTable, _snapMeshGen, MTLRenderStageMesh);
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable atStages:(MTLRenderStages)stages {
    id unwrapped = nvmtlUnwrapProxy(argumentTable);
    NVMTL4ArgumentTable *tbl =
        (unwrapped && [unwrapped isKindOfClass:[NVMTL4ArgumentTable class]])
            ? static_cast<NVMTL4ArgumentTable *>(unwrapped)
            : nil;
    if (argumentTable && !tbl) {
        [_cmdBuf recordError:@"Invalid MTL4ArgumentTable bound to render encoder"];
    }
    if (stages & MTLRenderStageVertex) _vsTable = tbl;
    if (stages & MTLRenderStageFragment) _fsTable = tbl;
    if (stages & MTLRenderStageObject) _objTable = tbl;
    if (stages & MTLRenderStageMesh) _meshTable = tbl;
}

- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping { (void)mapping; }

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::SetPipeline;
    op.pso = static_cast<id<MTLRenderPipelineState>>(nvmtlUnwrapProxy(pipelineState));
    _ops.push_back(std::move(op));
}
- (void)setViewport:(MTLViewport)viewport {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setViewport:viewport]; }];
}
- (void)setViewports:(const MTLViewport[])viewports count:(NSUInteger)count {
    if (!viewports || count == 0u) return;
    std::vector<MTLViewport> copy(viewports, viewports + count);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setViewports:copy.data() count:copy.size()]; }];
}
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(nullable const MTLVertexAmplificationViewMapping *)viewMappings {
    std::vector<MTLVertexAmplificationViewMapping> vm;
    const bool hasVm = (viewMappings != nullptr && count > 0u);
    if (hasVm) vm.assign(viewMappings, viewMappings + count);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc setVertexAmplificationCount:count viewMappings:(hasVm ? vm.data() : nullptr)];
    }];
}
- (void)setCullMode:(MTLCullMode)cullMode {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setCullMode:cullMode]; }];
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setFrontFacingWinding:frontFacingWinding]; }];
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setDepthClipMode:depthClipMode]; }];
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setDepthBias:depthBias slopeScale:slopeScale clamp:clamp]; }];
}
- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setDepthTestMinBound:minBound maxBound:maxBound]; }];
}
- (void)setScissorRect:(MTLScissorRect)rect {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setScissorRect:rect]; }];
}
- (void)setScissorRects:(const MTLScissorRect[])scissorRects count:(NSUInteger)count {
    if (!scissorRects || count == 0u) return;
    std::vector<MTLScissorRect> copy(scissorRects, scissorRects + count);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setScissorRects:copy.data() count:copy.size()]; }];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setTriangleFillMode:fillMode]; }];
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setBlendColorRed:red green:green blue:blue alpha:alpha]; }];
}
- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setDepthStencilState:depthStencilState]; }];
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setStencilReferenceValue:referenceValue]; }];
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc setStencilFrontReferenceValue:frontReferenceValue backReferenceValue:backReferenceValue];
    }];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setVisibilityResultMode:mode offset:offset]; }];
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setColorStoreAction:storeAction atIndex:colorAttachmentIndex]; }];
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setDepthStoreAction:storeAction]; }];
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setStencilStoreAction:storeAction]; }];
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setObjectThreadgroupMemoryLength:length atIndex:index]; }];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setThreadgroupMemoryLength:length offset:offset atIndex:index]; }];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:1u baseInstance:0u];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount baseInstance:0u];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    [self snapshotArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::Draw;
    op.prim = primitiveType;
    op.p0 = vertexStart;
    op.p1 = vertexCount;
    op.p2 = instanceCount;
    op.p3 = baseInstance;
    _ops.push_back(op);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferLength:indexBufferLength
                  instanceCount:1u
                     baseVertex:0
                   baseInstance:0u];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferLength:indexBufferLength
                  instanceCount:instanceCount
                     baseVertex:0
                   baseInstance:0u];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    [self snapshotArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::DrawIndexed;
    op.prim = primitiveType;
    op.idxType = indexType;
    op.addr0 = indexBuffer;
    op.p0 = indexCount;
    op.p1 = indexBufferLength;
    op.p2 = instanceCount;
    op.p3 = baseInstance;
    op.s0 = baseVertex;
    _ops.push_back(op);
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(MTLGPUAddress)indirectBuffer {
    [self snapshotArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::DrawIndirect;
    op.prim = primitiveType;
    op.addr0 = indirectBuffer;
    _ops.push_back(op);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
               indirectBuffer:(MTLGPUAddress)indirectBuffer {
    [self snapshotArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::DrawIndexedIndirect;
    op.prim = primitiveType;
    op.idxType = indexType;
    op.addr0 = indexBuffer;
    op.addr1 = indirectBuffer;
    op.p1 = indexBufferLength;
    _ops.push_back(op);
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange {
    [self snapshotArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
    }];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    (void)indirectCommandBuffer;
    (void)indirectRangeBuffer;
}
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self snapshotArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc drawMeshThreadgroups:threadgroupsPerGrid
      threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
        threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
    }];
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
  threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self snapshotArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc drawMeshThreads:threadsPerGrid
 threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
    }];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self snapshotArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc nvDrawMeshThreadgroupsWithIndirectBufferVa:indirectBuffer
                            threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
                              threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
    }];
}
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile { (void)threadsPerTile; }

static MTLRenderStages mapMTL4StagesToRenderStages(MTLStages stages, MTLRenderStages fallback) {
    MTLRenderStages out = 0u;
    if (stages & MTLStageVertex) {
        out |= MTLRenderStageVertex;
    }
    if (stages & MTLStageFragment) {
        out |= MTLRenderStageFragment;
    }
    if (stages & MTLStageObject) {
        out |= MTLRenderStageObject;
    }
    if (stages & MTLStageMesh) {
        out |= MTLRenderStageMesh;
    }
    if (stages & MTLStageTile) {
        out |= MTLRenderStageTile;
    }
    return out ? out : fallback;
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    const MTLRenderStages afterSt = mapMTL4StagesToRenderStages(afterQueueStages, MTLRenderStageFragment);
    const MTLRenderStages beforeSt = mapMTL4StagesToRenderStages(beforeStages, MTLRenderStageVertex);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc memoryBarrierWithScope:(MTLBarrierScopeBuffers | MTLBarrierScopeTextures | MTLBarrierScopeRenderTargets)
                        afterStages:afterSt
                       beforeStages:beforeSt];
    }];
}
- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self barrierAfterQueueStages:afterStages beforeStages:beforeQueueStages visibilityOptions:visibilityOptions];
}
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self barrierAfterQueueStages:afterEncoderStages beforeStages:beforeEncoderStages visibilityOptions:visibilityOptions];
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages {
    MTLRenderStages st = (afterEncoderStages & MTLStageFragment) ? MTLRenderStageFragment : MTLRenderStageVertex;
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc updateFence:fence afterStages:st]; }];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages {
    MTLRenderStages st = (beforeEncoderStages & MTLStageVertex) ? MTLRenderStageVertex : MTLRenderStageFragment;
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc waitForFence:fence beforeStages:st]; }];
}
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                           afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    (void)stage;
    id unwrappedHeap = nvmtlUnwrapProxy(counterHeap);
    if (!unwrappedHeap || ![unwrappedHeap isKindOfClass:[NVMTL4CounterHeap class]]) return;
    auto *heap = static_cast<NVMTL4CounterHeap *>(unwrappedHeap);
    if (index >= heap.count || heap.backingGpuVa == 0u) return;
    const uint64_t va = heap.backingGpuVa + static_cast<uint64_t>(index) * 16ull;
    NVMTLBuffer *backing = heap.backingBuffer;
    const BOOL barrier = (granularity == MTL4TimestampGranularityPrecise);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc nvSampleTimestampAtVa:va backingRes:backing barrier:barrier];
    }];
}
- (void)insertDebugSignpost:(NSString *)string {
    NSString *s = [string copy];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc insertDebugSignpost:s]; }];
}
- (void)pushDebugGroup:(NSString *)string {
    NSString *s = [string copy];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc pushDebugGroup:s]; }];
}
- (void)popDebugGroup {
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc popDebugGroup]; }];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    _snapVsTable = nil;
    _snapFsTable = nil;
    _snapObjTable = nil;
    _snapMeshTable = nil;
    NVMTL4CommandBuffer *cb = _cmdBuf;
    MTLRenderPassDescriptor *rp = _rpDesc;
    std::vector<NVMTL4RenderOp> ops = std::move(_ops);
    std::vector<std::shared_ptr<const NVMTL4ArgTableSnapshot>> snaps = std::move(_snaps);
    NSString *lbl = [_label copy];
    const uint64_t est = 256u + ops.size() * 64u;
    if (cb) {
        [cb appendPassBlock:^(NVMTLCommandBuffer *backingCb) {
            id<MTLRenderCommandEncoder> raw = [backingCb renderCommandEncoderWithDescriptor:rp];
            id unwrappedEnc = nvmtlUnwrapProxy(raw);
            if (!unwrappedEnc || ![unwrappedEnc isKindOfClass:[NVMTLRenderCommandEncoder class]]) {
                [backingCb markReplayError:@"Failed to create backing NVMTLRenderCommandEncoder during Metal 4 replay"];
                return;
            }
            NVMTLRenderCommandEncoder *enc = static_cast<NVMTLRenderCommandEncoder *>(unwrappedEnc);
            if (lbl) enc.label = lbl;
            NVMTL4AppliedSlotMasks stageMasks[4] {};
            for (const NVMTL4RenderOp &op : ops) {
                switch (op.kind) {
                case NVMTL4RenderOpKind::SetPipeline:
                    [enc setRenderPipelineState:op.pso];
                    break;
                case NVMTL4RenderOpKind::ApplyArgTable:
                    if (snaps[op.snapIdx]) {
                        NVMTL4AppliedSlotMasks *pm = nullptr;
                        if (op.stages == MTLRenderStageVertex) pm = &stageMasks[0];
                        else if (op.stages == MTLRenderStageFragment) pm = &stageMasks[1];
                        else if (op.stages == MTLRenderStageObject) pm = &stageMasks[2];
                        else if (op.stages == MTLRenderStageMesh) pm = &stageMasks[3];
                        applyArgTableToRenderEncoder(enc, *snaps[op.snapIdx], op.stages, pm);
                    }
                    break;
                case NVMTL4RenderOpKind::Draw:
                    [enc drawPrimitives:op.prim
                            vertexStart:op.p0
                            vertexCount:op.p1
                          instanceCount:op.p2
                           baseInstance:op.p3];
                    break;
                case NVMTL4RenderOpKind::DrawIndexed:
                    [enc nvDrawIndexedPrimitives:op.prim
                                      indexCount:op.p0
                                       indexType:op.idxType
                                   indexBufferVa:op.addr0
                               indexBufferLength:op.p1
                                   instanceCount:op.p2
                                      baseVertex:op.s0
                                    baseInstance:op.p3];
                    break;
                case NVMTL4RenderOpKind::DrawIndirect:
                    [enc nvDrawPrimitives:op.prim indirectBufferVa:op.addr0];
                    break;
                case NVMTL4RenderOpKind::DrawIndexedIndirect:
                    [enc nvDrawIndexedPrimitives:op.prim
                                       indexType:op.idxType
                                   indexBufferVa:op.addr0
                               indexBufferLength:op.p1
                                indirectBufferVa:op.addr1];
                    break;
                case NVMTL4RenderOpKind::Block:
                    if (op.block) op.block(enc);
                    break;
                }
            }
            [enc endEncoding];
        } estBytes:est];
    }
    _vsTable = nil;
    _fsTable = nil;
    _objTable = nil;
    _meshTable = nil;
    _snapVsTable = nil;
    _snapFsTable = nil;
    _snapObjTable = nil;
    _snapMeshTable = nil;
}

@end

// ============================================================================
// MARK: - NVMTL4ComputeCommandEncoder (Unified Compute + Blit + Tensor Copy)
// ============================================================================

enum class NVMTL4UnifiedSubKind : uint8_t {
    ComputeBlock = 0,
    BlitBlock = 1,
    ComputeSetPipeline,
    ComputeApplyArgTable,
    ComputeSetToolsBuf,
    ComputeSetTgMem,
    ComputeDispatchGroups,
    ComputeDispatchThreads,
    ComputeDispatchIndirect,
    ComputeBarrier,
};

struct NVMTL4UnifiedOp {
    NVMTL4UnifiedSubKind kind;
    NVMTL4ComputeOpBlock compOp;
    NVMTL4BlitOpBlock blitOp;
    id<MTLComputePipelineState> pso;
    uint32_t snapIdx;
    uint32_t tgIndex;
    uint32_t tgLength;
    uint64_t addr0;
    MTLSize size0;
    MTLSize size1;
};

static void emitTensorCopyBlitRecursive(NVMTLBlitCommandEncoder *blit,
                                        NVMTLBuffer *srcBuf,
                                        uint64_t srcBaseOff,
                                        NVMTLBuffer *dstBuf,
                                        uint64_t dstBaseOff,
                                        size_t elemBytes,
                                        NSUInteger rank,
                                        NSUInteger dimIdx,
                                        const NSInteger *dims,
                                        const NSInteger *srcStrides,
                                        const NSInteger *dstStrides,
                                        uint64_t srcElemOff,
                                        uint64_t dstElemOff) {
    if (rank == 0u) {
        [blit copyFromBuffer:static_cast<id<MTLBuffer>>(srcBuf)
                sourceOffset:static_cast<NSUInteger>(srcBaseOff + srcElemOff * elemBytes)
                    toBuffer:static_cast<id<MTLBuffer>>(dstBuf)
           destinationOffset:static_cast<NSUInteger>(dstBaseOff + dstElemOff * elemBytes)
                        size:elemBytes];
        return;
    }
    if (dimIdx == 0u) {
        if (srcStrides[0] == 1 && dstStrides[0] == 1) {
            [blit copyFromBuffer:static_cast<id<MTLBuffer>>(srcBuf)
                    sourceOffset:static_cast<NSUInteger>(srcBaseOff + srcElemOff * elemBytes)
                        toBuffer:static_cast<id<MTLBuffer>>(dstBuf)
               destinationOffset:static_cast<NSUInteger>(dstBaseOff + dstElemOff * elemBytes)
                            size:static_cast<NSUInteger>(dims[0]) * elemBytes];
        } else {
            for (NSInteger i = 0; i < dims[0]; ++i) {
                [blit copyFromBuffer:static_cast<id<MTLBuffer>>(srcBuf)
                        sourceOffset:static_cast<NSUInteger>(srcBaseOff + (srcElemOff + static_cast<uint64_t>(i * srcStrides[0])) * elemBytes)
                            toBuffer:static_cast<id<MTLBuffer>>(dstBuf)
                   destinationOffset:static_cast<NSUInteger>(dstBaseOff + (dstElemOff + static_cast<uint64_t>(i * dstStrides[0])) * elemBytes)
                                size:elemBytes];
            }
        }
        return;
    }
    for (NSInteger i = 0; i < dims[dimIdx]; ++i) {
        emitTensorCopyBlitRecursive(blit,
                                    srcBuf,
                                    srcBaseOff,
                                    dstBuf,
                                    dstBaseOff,
                                    elemBytes,
                                    rank,
                                    dimIdx - 1u,
                                    dims,
                                    srcStrides,
                                    dstStrides,
                                    srcElemOff + static_cast<uint64_t>(i * srcStrides[dimIdx]),
                                    dstElemOff + static_cast<uint64_t>(i * dstStrides[dimIdx]));
    }
}

API_AVAILABLE(macos(26.0))
@interface NVMTL4ComputeCommandEncoder : NSObject <MTL4ComputeCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTL4CommandBuffer *)cmdBuf;
@end

@implementation NVMTL4ComputeCommandEncoder {
    __weak NVMTL4CommandBuffer *_cmdBuf;
    NSString *_label;
    std::vector<NVMTL4UnifiedOp> _ops;
    std::vector<std::shared_ptr<const NVMTL4ArgTableSnapshot>> _snaps;
    __strong id<MTLComputePipelineState> _currentPipeline;
    __strong NVMTL4ArgumentTable *_currentArgTable;
    __strong id<MTLComputePipelineState> _snapPipeline;
    __strong NVMTL4ArgumentTable *_snapArgTable;
    uint64_t _snapArgGen;
    uint32_t _tgMemLengths[NV_ROOT_CBUF_MAX_TG_BUFFERS];
    uint32_t _tgMemMask;
    uint64_t _tgGen;
    uint64_t _snapTgGen;
    uint64_t _toolsBufAddresses[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t _toolsBufMask;
    uint64_t _toolsGen;
    uint64_t _snapToolsGen;
    BOOL _ended;
}

@synthesize label = _label;

- (instancetype)initWithCommandBuffer:(NVMTL4CommandBuffer *)cmdBuf {
    self = [super init];
    if (self) {
        _cmdBuf = cmdBuf;
        _ops.reserve(64);
        _snaps.reserve(8);
        _snapPipeline = nil;
        _snapArgTable = nil;
        _snapArgGen = 0u;
        memset(_tgMemLengths, 0, sizeof(_tgMemLengths));
        _tgMemMask = 0u;
        _tgGen = 0u;
        _snapTgGen = 0u;
        memset(_toolsBufAddresses, 0, sizeof(_toolsBufAddresses));
        _toolsBufMask = 0u;
        _toolsGen = 0u;
        _snapToolsGen = 0u;
        _ended = NO;
    }
    return self;
}

- (nullable id<MTL4CommandBuffer>)commandBuffer { return _cmdBuf; }
- (nullable id<MTL4CommandAllocator>)commandAllocator { return _cmdBuf ? [_cmdBuf commandAllocator] : nil; }
- (MTLStages)stages { return MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure; }

- (void)pushCompute:(NVMTL4ComputeOpBlock)blk {
    NVMTL4UnifiedOp op {};
    op.kind = NVMTL4UnifiedSubKind::ComputeBlock;
    op.compOp = blk;
    _ops.push_back(std::move(op));
}

- (void)pushBlit:(NVMTL4BlitOpBlock)blk {
    // Switching to blit closes any active backing compute encoder; force full state re-apply on next dispatch.
    _snapPipeline = nil;
    _snapArgTable = nil;
    _snapArgGen = 0u;
    _snapTgGen = 0u;
    _snapToolsGen = 0u;
    NVMTL4UnifiedOp op {};
    op.kind = NVMTL4UnifiedSubKind::BlitBlock;
    op.blitOp = blk;
    _ops.push_back(std::move(op));
}

- (void)snapshotComputeStateBeforeDispatch {
    if (_currentPipeline && _currentPipeline != _snapPipeline) {
        _snapPipeline = _currentPipeline;
        NVMTL4UnifiedOp op {};
        op.kind = NVMTL4UnifiedSubKind::ComputeSetPipeline;
        op.pso = _currentPipeline;
        _ops.push_back(std::move(op));
    }
    BOOL appliedArgTable = NO;
    if (_currentArgTable) {
        const uint64_t gen = [_currentArgTable generation];
        if (_currentArgTable != _snapArgTable || gen != _snapArgGen) {
            _snapArgTable = _currentArgTable;
            _snapArgGen = gen;
            const uint32_t idx = static_cast<uint32_t>(_snaps.size());
            _snaps.push_back([_currentArgTable snapshotShared]);
            NVMTL4UnifiedOp op {};
            op.kind = NVMTL4UnifiedSubKind::ComputeApplyArgTable;
            op.snapIdx = idx;
            _ops.push_back(op);
            appliedArgTable = YES;
        }
    } else if (_snapArgTable != nil) {
        _snapArgTable = nil;
        _snapArgGen = 0u;
        auto emptySnap = std::make_shared<NVMTL4ArgTableSnapshot>();
        emptySnap->valid = true;
        const uint32_t idx = static_cast<uint32_t>(_snaps.size());
        _snaps.push_back(std::move(emptySnap));
        NVMTL4UnifiedOp op {};
        op.kind = NVMTL4UnifiedSubKind::ComputeApplyArgTable;
        op.snapIdx = idx;
        _ops.push_back(op);
        appliedArgTable = YES;
    }
    if (_toolsBufMask != 0u && (_snapToolsGen != _toolsGen || appliedArgTable)) {
        _snapToolsGen = _toolsGen;
        uint32_t tm = _toolsBufMask;
        while (tm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(tm));
            tm &= tm - 1u;
            NVMTL4UnifiedOp op {};
            op.kind = NVMTL4UnifiedSubKind::ComputeSetToolsBuf;
            op.tgIndex = i;
            op.addr0 = _toolsBufAddresses[i];
            _ops.push_back(op);
        }
    }
    if (_tgMemMask != 0u && _snapTgGen != _tgGen) {
        _snapTgGen = _tgGen;
        uint32_t m = _tgMemMask;
        while (m != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(m));
            m &= m - 1u;
            NVMTL4UnifiedOp op {};
            op.kind = NVMTL4UnifiedSubKind::ComputeSetTgMem;
            op.tgIndex = i;
            op.tgLength = _tgMemLengths[i];
            _ops.push_back(op);
        }
    }
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    _currentPipeline = static_cast<id<MTLComputePipelineState>>(nvmtlUnwrapProxy(state));
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable {
    id unwrapped = nvmtlUnwrapProxy(argumentTable);
    _currentArgTable =
        (unwrapped && [unwrapped isKindOfClass:[NVMTL4ArgumentTable class]])
            ? static_cast<NVMTL4ArgumentTable *>(unwrapped)
            : nil;
    if (argumentTable && !_currentArgTable) {
        [_cmdBuf recordError:@"Invalid MTL4ArgumentTable bound to compute encoder"];
    }
}

- (void)setToolsDispatchBufferSPI:(uint64_t)gpuAddress atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint32_t bit = (1u << index);
    if ((_toolsBufMask & bit) == 0u || _toolsBufAddresses[index] != gpuAddress) {
        _toolsBufAddresses[index] = gpuAddress;
        _toolsBufMask |= bit;
        ++_toolsGen;
    }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index < NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        const uint32_t l32 = static_cast<uint32_t>(length);
        const uint32_t bit = (1u << index);
        if ((_tgMemMask & bit) == 0u || _tgMemLengths[index] != l32) {
            _tgMemLengths[index] = l32;
            _tgMemMask |= bit;
            ++_tgGen;
        }
    }
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width;
    (void)height;
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [self snapshotComputeStateBeforeDispatch];
    NVMTL4UnifiedOp op {};
    op.kind = NVMTL4UnifiedSubKind::ComputeDispatchThreads;
    op.size0 = threadsPerGrid;
    op.size1 = threadsPerThreadgroup;
    _ops.push_back(op);
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [self snapshotComputeStateBeforeDispatch];
    NVMTL4UnifiedOp op {};
    op.kind = NVMTL4UnifiedSubKind::ComputeDispatchGroups;
    op.size0 = threadgroupsPerGrid;
    op.size1 = threadsPerThreadgroup;
    _ops.push_back(op);
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [self snapshotComputeStateBeforeDispatch];
    NVMTL4UnifiedOp op {};
    op.kind = NVMTL4UnifiedSubKind::ComputeDispatchIndirect;
    op.addr0 = indirectBuffer;
    op.size1 = threadsPerThreadgroup;
    _ops.push_back(op);
}

- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer {
    [self dispatchThreadgroupsWithIndirectBuffer:indirectBuffer threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange {
    [self snapshotComputeStateBeforeDispatch];
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) {
        [enc executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    (void)indirectCommandbuffer;
    (void)indirectRangeBuffer;
}

// Unified Blit operations
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl copyFromTexture:sourceTexture toTexture:destinationTexture]; }];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        [bl copyFromTexture:sourceTexture
                sourceSlice:sourceSlice
                sourceLevel:sourceLevel
                  toTexture:destinationTexture
           destinationSlice:destinationSlice
           destinationLevel:destinationLevel
                 sliceCount:sliceCount
                 levelCount:levelCount];
    }];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        [bl copyFromTexture:sourceTexture
                sourceSlice:sourceSlice
                sourceLevel:sourceLevel
               sourceOrigin:sourceOrigin
                 sourceSize:sourceSize
                  toTexture:destinationTexture
           destinationSlice:destinationSlice
           destinationLevel:destinationLevel
          destinationOrigin:destinationOrigin];
    }];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [self copyFromTexture:sourceTexture
              sourceSlice:sourceSlice
              sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin
               sourceSize:sourceSize
                 toBuffer:destinationBuffer
        destinationOffset:destinationOffset
   destinationBytesPerRow:destinationBytesPerRow
 destinationBytesPerImage:destinationBytesPerImage
                  options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        [bl copyFromTexture:sourceTexture
                sourceSlice:sourceSlice
                sourceLevel:sourceLevel
               sourceOrigin:sourceOrigin
                 sourceSize:sourceSize
                   toBuffer:destinationBuffer
          destinationOffset:destinationOffset
     destinationBytesPerRow:destinationBytesPerRow
   destinationBytesPerImage:destinationBytesPerImage
                    options:options];
    }];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        [bl copyFromBuffer:sourceBuffer
              sourceOffset:sourceOffset
                  toBuffer:destinationBuffer
         destinationOffset:destinationOffset
                      size:size];
    }];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    [self copyFromBuffer:sourceBuffer
            sourceOffset:sourceOffset
       sourceBytesPerRow:sourceBytesPerRow
     sourceBytesPerImage:sourceBytesPerImage
              sourceSize:sourceSize
               toTexture:destinationTexture
        destinationSlice:destinationSlice
        destinationLevel:destinationLevel
       destinationOrigin:destinationOrigin
                 options:MTLBlitOptionNone];
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        [bl copyFromBuffer:sourceBuffer
              sourceOffset:sourceOffset
         sourceBytesPerRow:sourceBytesPerRow
       sourceBytesPerImage:sourceBytesPerImage
                sourceSize:sourceSize
                 toTexture:destinationTexture
          destinationSlice:destinationSlice
          destinationLevel:destinationLevel
         destinationOrigin:destinationOrigin
                   options:options];
    }];
}

- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions {
    (void)destinationDimensions;
    id srcUnwrapped = nvmtlUnwrapProxy(sourceTensor);
    id dstUnwrapped = nvmtlUnwrapProxy(destinationTensor);
    if (![srcUnwrapped isKindOfClass:[NVMTLTensor class]] || ![dstUnwrapped isKindOfClass:[NVMTLTensor class]]) {
        return;
    }
    auto *srcT = static_cast<NVMTLTensor *>(srcUnwrapped);
    auto *dstT = static_cast<NVMTLTensor *>(dstUnwrapped);
    if (srcT.rankValue != dstT.rankValue || srcT.elemBits != dstT.elemBits || srcT.elemBits < 8u) {
        return;
    }
    const NSUInteger rank = srcT.rankValue;
    const size_t elemBytes = srcT.elemBits / 8u;
    NSInteger sDims[MTL_TENSOR_MAX_RANK] {};
    NSInteger sSrcStrides[MTL_TENSOR_MAX_RANK] {};
    NSInteger sDstStrides[MTL_TENSOR_MAX_RANK] {};
    uint64_t srcOff = 0u;
    uint64_t dstOff = 0u;
    for (NSUInteger d = 0u; d < rank; ++d) {
        const NSInteger so = sourceOrigin ? [sourceOrigin extentAtDimensionIndex:d] : 0;
        const NSInteger dOrig = destinationOrigin ? [destinationOrigin extentAtDimensionIndex:d] : 0;
        const NSInteger ext = sourceDimensions ? [sourceDimensions extentAtDimensionIndex:d] : srcT.dimsArray[d];
        if (so < 0 || dOrig < 0 || ext <= 0 || so + ext > srcT.dimsArray[d] || dOrig + ext > dstT.dimsArray[d]) {
            return;
        }
        sDims[d] = ext;
        sSrcStrides[d] = srcT.stridesArray[d];
        sDstStrides[d] = dstT.stridesArray[d];
        srcOff += static_cast<uint64_t>(so) * static_cast<uint64_t>(sSrcStrides[d]);
        dstOff += static_cast<uint64_t>(dOrig) * static_cast<uint64_t>(sDstStrides[d]);
    }
    NVMTLBuffer *sBuf = srcT.backingBuffer;
    NVMTLBuffer *dBuf = dstT.backingBuffer;
    const uint64_t sBase = srcT.byteOffset;
    const uint64_t dBase = dstT.byteOffset;
    std::vector<NSInteger> vDims(sDims, sDims + rank);
    std::vector<NSInteger> vSrcSt(sSrcStrides, sSrcStrides + rank);
    std::vector<NSInteger> vDstSt(sDstStrides, sDstStrides + rank);
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        emitTensorCopyBlitRecursive(bl,
                                    sBuf,
                                    sBase,
                                    dBuf,
                                    dBase,
                                    elemBytes,
                                    rank,
                                    rank ? (rank - 1u) : 0u,
                                    vDims.data(),
                                    vSrcSt.data(),
                                    vDstSt.data(),
                                    srcOff,
                                    dstOff);
    }];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl generateMipmapsForTexture:texture]; }];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    id<MTLBuffer> unwrapped = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl fillBuffer:unwrapped range:range value:value]; }];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern4 {
    id<MTLBuffer> unwrapped = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        SEL p4Sel = sel_registerName("fillBuffer:range:pattern4:");
        if ([bl respondsToSelector:p4Sel]) {
            reinterpret_cast<void (*)(id, SEL, id, NSRange, uint32_t)>(objc_msgSend)(bl, p4Sel, unwrapped, range, pattern4);
        } else {
            [bl fillBuffer:unwrapped range:range value:static_cast<uint8_t>(pattern4 & 0xffu)];
        }
    }];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl optimizeContentsForGPUAccess:texture]; }];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl optimizeContentsForGPUAccess:texture slice:slice level:level]; }];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl optimizeContentsForCPUAccess:texture]; }];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl optimizeContentsForCPUAccess:texture slice:slice level:level]; }];
}
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl resetCommandsInBuffer:buffer withRange:range]; }];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) {
        [bl copyIndirectCommandBuffer:source sourceRange:sourceRange destination:destination destinationIndex:destinationIndex];
    }];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range {
    [self pushBlit:^(NVMTLBlitCommandEncoder *bl) { [bl optimizeIndirectCommandBuffer:indirectCommandBuffer withRange:range]; }];
}

// Acceleration structure stubs (RT not enabled on device)
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    (void)accelerationStructure; (void)descriptor; (void)scratchBuffer;
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer;
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; (void)options;
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(MTL4BufferRange)buffer {
    (void)accelerationStructure; (void)buffer;
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
}

// Barriers, Fences, Timestamps, Debug
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)afterQueueStages;
    (void)beforeStages;
    (void)visibilityOptions;
    NVMTL4UnifiedOp op {};
    op.kind = NVMTL4UnifiedSubKind::ComputeBarrier;
    _ops.push_back(op);
}
- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self barrierAfterQueueStages:afterStages beforeStages:beforeQueueStages visibilityOptions:visibilityOptions];
}
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self barrierAfterQueueStages:afterEncoderStages beforeStages:beforeEncoderStages visibilityOptions:visibilityOptions];
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages {
    (void)afterEncoderStages;
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) { [enc updateFence:fence]; }];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages {
    (void)beforeEncoderStages;
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) { [enc waitForFence:fence]; }];
}
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    id unwrappedHeap = nvmtlUnwrapProxy(counterHeap);
    if (!unwrappedHeap || ![unwrappedHeap isKindOfClass:[NVMTL4CounterHeap class]]) return;
    auto *heap = static_cast<NVMTL4CounterHeap *>(unwrappedHeap);
    if (index >= heap.count || heap.backingGpuVa == 0u) return;
    const uint64_t va = heap.backingGpuVa + static_cast<uint64_t>(index) * 16ull;
    NVMTLBuffer *backing = heap.backingBuffer;
    const BOOL barrier = (granularity == MTL4TimestampGranularityPrecise);
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) {
        [enc nvSampleTimestampAtVa:va backingRes:backing barrier:barrier];
    }];
}
- (void)insertDebugSignpost:(NSString *)string {
    NSString *s = [string copy];
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) { [enc insertDebugSignpost:s]; }];
}
- (void)pushDebugGroup:(NSString *)string {
    NSString *s = [string copy];
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) { [enc pushDebugGroup:s]; }];
}
- (void)popDebugGroup {
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) { [enc popDebugGroup]; }];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    _snapPipeline = nil;
    _snapArgTable = nil;
    NVMTL4CommandBuffer *cb = _cmdBuf;
    std::vector<NVMTL4UnifiedOp> ops = std::move(_ops);
    std::vector<std::shared_ptr<const NVMTL4ArgTableSnapshot>> snaps = std::move(_snaps);
    NSString *lbl = [_label copy];
    const uint64_t est = 256u + ops.size() * 64u;
    if (cb) {
        [cb appendPassBlock:^(NVMTLCommandBuffer *backingCb) {
            NVMTLComputeCommandEncoder *compEnc = nil;
            NVMTLBlitCommandEncoder *blitEnc = nil;
            NVMTL4AppliedSlotMasks compMasks {};
            auto closeActive = [&]() {
                if (compEnc) {
                    [compEnc endEncoding];
                    compEnc = nil;
                    compMasks = {};
                }
                if (blitEnc) {
                    [blitEnc endEncoding];
                    blitEnc = nil;
                }
            };
            for (const NVMTL4UnifiedOp &op : ops) {
                if (op.kind != NVMTL4UnifiedSubKind::BlitBlock) {
                    if (blitEnc) {
                        [blitEnc endEncoding];
                        blitEnc = nil;
                    }
                    if (!compEnc) {
                        id<MTLComputeCommandEncoder> raw =
                            [backingCb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        id unwrappedEnc = nvmtlUnwrapProxy(raw);
                        if (unwrappedEnc && [unwrappedEnc isKindOfClass:[NVMTLComputeCommandEncoder class]]) {
                            compEnc = static_cast<NVMTLComputeCommandEncoder *>(unwrappedEnc);
                            if (lbl) compEnc.label = lbl;
                        } else {
                            [backingCb markReplayError:@"Failed to create backing NVMTLComputeCommandEncoder during Metal 4 replay"];
                            break;
                        }
                    }
                    switch (op.kind) {
                    case NVMTL4UnifiedSubKind::ComputeSetPipeline:
                        [compEnc setComputePipelineState:op.pso];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeApplyArgTable:
                        if (snaps[op.snapIdx]) {
                            applyArgTableToComputeEncoder(compEnc, *snaps[op.snapIdx], &compMasks);
                        }
                        break;
                    case NVMTL4UnifiedSubKind::ComputeSetToolsBuf:
                        [compEnc nvApplyRawBufferVa:op.addr0 length:0u atIndex:op.tgIndex];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeSetTgMem:
                        [compEnc setThreadgroupMemoryLength:op.tgLength atIndex:op.tgIndex];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeDispatchGroups:
                        [compEnc dispatchThreadgroups:op.size0 threadsPerThreadgroup:op.size1];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeDispatchThreads:
                        [compEnc dispatchThreads:op.size0 threadsPerThreadgroup:op.size1];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeDispatchIndirect:
                        [compEnc nvDispatchThreadgroupsWithIndirectBufferVa:op.addr0 threadsPerThreadgroup:op.size1];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeBarrier:
                        [compEnc nvBarrierWithFullFlush];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeBlock:
                        if (op.compOp) op.compOp(compEnc);
                        break;
                    default:
                        break;
                    }
                } else {
                    if (compEnc) {
                        [compEnc endEncoding];
                        compEnc = nil;
                    }
                    if (!blitEnc) {
                        id<MTLBlitCommandEncoder> raw = [backingCb blitCommandEncoder];
                        id unwrappedBlit = nvmtlUnwrapProxy(raw);
                        if (unwrappedBlit && [unwrappedBlit isKindOfClass:[NVMTLBlitCommandEncoder class]]) {
                            blitEnc = static_cast<NVMTLBlitCommandEncoder *>(unwrappedBlit);
                            if (lbl) blitEnc.label = lbl;
                        } else {
                            [backingCb markReplayError:@"Failed to create backing NVMTLBlitCommandEncoder during Metal 4 replay"];
                            break;
                        }
                    }
                    if (blitEnc && op.blitOp) {
                        op.blitOp(blitEnc);
                    }
                }
            }
            closeActive();
        } estBytes:est];
    }
    _currentPipeline = nil;
    _currentArgTable = nil;
    _snapPipeline = nil;
    _snapArgTable = nil;
}

@end

// ============================================================================
// MARK: - NVMTL4CommandBuffer
// ============================================================================

@implementation NVMTL4CommandBuffer {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    __weak NVMTL4CommandAllocator *_allocator;
    NSMutableArray<NVMTL4CmdBufPassBlock> *_passes;
    NSMutableArray<id<MTLResidencySet>> *_residencySets;
    NSString *_recordError;
    id _privateData;
    uint64_t _privateDataOffset;
    uint64_t _generation;
    BOOL _recording;
}

@synthesize label = _label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (self) {
        _nvDevice = device;
        _passes = [[NSMutableArray alloc] initWithCapacity:16];
        _residencySets = [[NSMutableArray alloc] initWithCapacity:8];
        _recordError = nil;
        _privateData = nil;
        _privateDataOffset = 0u;
        _generation = 0u;
        _recording = NO;
    }
    return self;
}

- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (uint64_t)currentGeneration { return _generation; }
- (nullable id<MTL4CommandAllocator>)commandAllocator { return _allocator; }
- (nullable id)privateData { return _privateData; }
- (void)setPrivateData:(nullable id)data { _privateData = data; }
- (uint64_t)privateDataOffset { return _privateDataOffset; }
- (void)setPrivateDataOffset:(uint64_t)offset { _privateDataOffset = offset; }
- (void)setUpPrivateData:(nullable id)data { _privateData = data; }
- (void)setupShaderLoggingWithLogState:(nullable id)logState allocator:(nullable id)allocator {
    (void)logState;
    (void)allocator;
}
- (void)resetCommandBuffer {
    [_passes removeAllObjects];
    [_residencySets removeAllObjects];
    _recordError = nil;
    _privateData = nil;
    _privateDataOffset = 0u;
    _recording = NO;
}

- (void)recordError:(NSString *)message {
    if (!_recordError) {
        _recordError = message ? [message copy] : @"Metal 4 command buffer recording error";
    }
}

- (void)beginInternalWithAllocator:(id<MTL4CommandAllocator>)allocator
                           options:(nullable MTL4CommandBufferOptions *)options {
    (void)options;
    [_passes removeAllObjects];
    [_residencySets removeAllObjects];
    _recordError = nil;
    ++_generation;
    id unwrappedAlloc = nvmtlUnwrapProxy(allocator);
    _allocator = [unwrappedAlloc isKindOfClass:[NVMTL4CommandAllocator class]]
                     ? static_cast<NVMTL4CommandAllocator *>(unwrappedAlloc)
                     : nil;
    _recording = YES;
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    [self beginInternalWithAllocator:allocator options:nil];
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator
                                options:(MTL4CommandBufferOptions *)options {
    [self beginInternalWithAllocator:allocator options:options];
}

- (void)endCommandBuffer {
    _recording = NO;
}

- (void)appendPassBlock:(NVMTL4CmdBufPassBlock)block estBytes:(uint64_t)bytes {
    if (block) {
        [_passes addObject:block];
    }
    NVMTL4CommandAllocator *al = _allocator;
    if (al && bytes > 0u) {
        [al recordAllocatedBytes:bytes];
    }
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor {
    return [self renderCommandEncoderWithDescriptor:descriptor options:MTL4RenderEncoderOptionNone];
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor
                                                                    options:(MTL4RenderEncoderOptions)options {
    if (!descriptor) {
        return nil;
    }
    return [[NVMTL4RenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:descriptor options:options];
}

- (nullable id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    return [[NVMTL4ComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (nullable id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    return nil;
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (unwrapped) {
        [_residencySets addObject:unwrapped];
    }
}

- (void)useResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count {
    if (!residencySets) return;
    for (NSUInteger i = 0u; i < count; ++i) {
        id unwrapped = nvmtlUnwrapProxy(residencySets[i]);
        if (unwrapped) {
            [_residencySets addObject:unwrapped];
        }
    }
}

- (void)useInternalResidencySet:(id<MTLResidencySet>)residencySet {
    [self useResidencySet:residencySet];
}

- (void)useInternalResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count {
    [self useResidencySets:residencySets count:count];
}

- (void)pushDebugGroup:(NSString *)string {
    NSString *s = [string copy];
    [self appendPassBlock:^(NVMTLCommandBuffer *cb) { [cb pushDebugGroup:s]; } estBytes:32u];
}

- (void)popDebugGroup {
    [self appendPassBlock:^(NVMTLCommandBuffer *cb) { [cb popDebugGroup]; } estBytes:16u];
}

- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index {
    id unwrappedHeap = nvmtlUnwrapProxy(counterHeap);
    if (!unwrappedHeap || ![unwrappedHeap isKindOfClass:[NVMTL4CounterHeap class]]) return;
    auto *heap = static_cast<NVMTL4CounterHeap *>(unwrappedHeap);
    if (index >= heap.count || heap.backingGpuVa == 0u) return;
    const uint64_t va = heap.backingGpuVa + static_cast<uint64_t>(index) * 16ull;
    NVMTLBuffer *backing = heap.backingBuffer;
    [self appendPassBlock:^(NVMTLCommandBuffer *cb) {
        [cb nvEncodeTimestampAtVa:va backingRes:backing barrier:YES];
    } estBytes:64u];
}

- (void)resolveCounterHeap:(id<MTL4CounterHeap>)counterHeap
                 withRange:(NSRange)range
                intoBuffer:(MTL4BufferRange)bufferRange
                 waitFence:(nullable id<MTLFence>)fenceToWait
               updateFence:(nullable id<MTLFence>)fenceToUpdate {
    id unwrappedHeap = nvmtlUnwrapProxy(counterHeap);
    if (!unwrappedHeap || ![unwrappedHeap isKindOfClass:[NVMTL4CounterHeap class]]) return;
    auto *heap = static_cast<NVMTL4CounterHeap *>(unwrappedHeap);
    if (range.length == 0u || range.location > heap.count || range.length > heap.count - range.location) return;
    if (heap.backingGpuVa == 0u || bufferRange.bufferAddress == 0u) return;
    const uint64_t srcVa = heap.backingGpuVa + static_cast<uint64_t>(range.location) * 16ull;
    const uint64_t dstVa = bufferRange.bufferAddress;
    const uint32_t count = static_cast<uint32_t>(range.length);
    NVMTLBuffer *backing = heap.backingBuffer;
    [self appendPassBlock:^(NVMTLCommandBuffer *cb) {
        if (fenceToWait) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl waitForFence:fenceToWait];
            [bl endEncoding];
        }
        [cb nvEncodeResolveTimestampsFromVa:srcVa toVa:dstVa count:count backingRes:backing];
        if (fenceToUpdate) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl updateFence:fenceToUpdate];
            [bl endEncoding];
        }
    } estBytes:96u];
}

- (void)replayOntoCommandBuffer:(NVMTLCommandBuffer *)backingCb {
    if (!backingCb) return;
    if (_recordError) {
        [backingCb markReplayError:_recordError];
    }
    for (id<MTLResidencySet> rs in _residencySets) {
        [backingCb useResidencySet:rs];
    }
    for (NVMTL4CmdBufPassBlock pass in _passes) {
        pass(backingCb);
    }
}

@end

// ============================================================================
// MARK: - NVMTL4CommandQueue
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4CommandQueue : NSObject <MTL4CommandQueue>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTL4CommandQueue {
    NVMTLDevice *_nvDevice;
    NVMTLCommandQueue *_backingQueue;
    NSString *_label;
    dispatch_queue_t _feedbackQueue;
    std::mutex _queueLock;
    NSMutableArray<id<MTLResidencySet>> *_residencySets;
    __weak id<MTL4CommandBuffer> _lastCommittedCb4;
    uint64_t _lastCommittedGen;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }
    id<MTLCommandQueue> q = [device newCommandQueueWithMaxCommandBufferCount:64u];
    id unwrappedQ = nvmtlUnwrapProxy(q);
    if (!unwrappedQ || ![unwrappedQ isKindOfClass:[NVMTLCommandQueue class]]) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtl4CommandQueueErrorDomain()
                                         code:MTL4CommandQueueErrorInternal
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to create backing NVMTLCommandQueue"}];
        }
        return nil;
    }
    _nvDevice = device;
    _backingQueue = static_cast<NVMTLCommandQueue *>(unwrappedQ);
    _label = descriptor ? [descriptor.label copy] : nil;
    if (_label) {
        _backingQueue.label = _label;
    }
    _feedbackQueue = (descriptor && descriptor.feedbackQueue)
                         ? descriptor.feedbackQueue
                         : dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    _residencySets = [[NSMutableArray alloc] initWithCapacity:8];
    _lastCommittedCb4 = nil;
    _lastCommittedGen = 0u;
    return self;
}

- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (nullable NSString *)label { return _label; }
- (nullable id<MTL4CommandBuffer>)lastCommittedCommandBuffer {
    std::lock_guard<std::mutex> lock(_queueLock);
    return _lastCommittedCb4;
}
- (uint64_t)lastCommittedCommandBufferGeneration {
    std::lock_guard<std::mutex> lock(_queueLock);
    return _lastCommittedGen;
}

- (void)commit:(const id<MTL4CommandBuffer>[])commandBuffers count:(NSUInteger)count {
    [self commitInternal:commandBuffers count:count options:nil];
}

- (void)commit:(const id<MTL4CommandBuffer>[])commandBuffers
         count:(NSUInteger)count
       options:(MTL4CommitOptions *)options {
    [self commitInternal:commandBuffers count:count options:options];
}

- (void)commit:(const id<MTL4CommandBuffer>[])commandBuffers
         count:(NSUInteger)count
       options:(nullable MTL4CommitOptions *)options
preprocessHandler:(nullable void (^)(void))preprocessHandler {
    if (preprocessHandler) {
        preprocessHandler();
    }
    [self commitInternal:commandBuffers count:count options:options];
}

- (void)commitInternal:(const id<MTL4CommandBuffer>[])commandBuffers
                 count:(NSUInteger)count
               options:(nullable MTL4CommitOptions *)options {
    if (!commandBuffers || count == 0u) {
        return;
    }
    id feedbackDispatch = nil;
    if (options) {
        SEL dSel = sel_registerName("commitFeedbackDispatch");
        if ([options respondsToSelector:dSel]) {
            feedbackDispatch = ((id(*)(id, SEL))objc_msgSend)(options, dSel);
        }
    }

    std::lock_guard<std::mutex> lock(_queueLock);
    id<MTLCommandBuffer> rawCb = [_backingQueue commandBuffer];
    id unwrappedCb = nvmtlUnwrapProxy(rawCb);
    if (!unwrappedCb || ![unwrappedCb isKindOfClass:[NVMTLCommandBuffer class]]) {
        if (feedbackDispatch) {
            dispatch_queue_t fq = _feedbackQueue;
            NSError *allocErr = [NSError errorWithDomain:nvmtl4CommandQueueErrorDomain()
                                                    code:MTL4CommandQueueErrorInternal
                                                userInfo:@{NSLocalizedDescriptionKey : @"Failed to allocate backing NVMTLCommandBuffer"}];
            NVMTL4CommitFeedback *fb = [[NVMTL4CommitFeedback alloc] initWithGPUStartTime:0.0 gpuEndTime:0.0 error:allocErr];
            dispatch_async(fq, ^{
                SEL execSel = sel_registerName("executeBlocksWithCommitFeedback:");
                if ([feedbackDispatch respondsToSelector:execSel]) {
                    ((void (*)(id, SEL, id))objc_msgSend)(feedbackDispatch, execSel, fb);
                }
            });
        }
        return;
    }
    NVMTLCommandBuffer *backingCb = static_cast<NVMTLCommandBuffer *>(unwrappedCb);
    for (id<MTLResidencySet> rs in _residencySets) {
        [backingCb useResidencySet:rs];
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        id<MTL4CommandBuffer> cb4 = commandBuffers[i];
        if (!cb4) {
            continue;
        }
        id unwrappedCb4 = nvmtlUnwrapProxy(cb4);
        if (unwrappedCb4 && [unwrappedCb4 isKindOfClass:[NVMTL4CommandBuffer class]]) {
            NVMTL4CommandBuffer *nvCb4 = static_cast<NVMTL4CommandBuffer *>(unwrappedCb4);
            [nvCb4 replayOntoCommandBuffer:backingCb];
            _lastCommittedCb4 = cb4;
            _lastCommittedGen = [nvCb4 currentGeneration];
        } else {
            [backingCb markReplayError:@"Unsupported MTL4CommandBuffer object during Metal 4 commit"];
        }
    }
    if (feedbackDispatch) {
        dispatch_queue_t fq = _feedbackQueue;
        [backingCb addCompletedHandler:^(id<MTLCommandBuffer> completedCb) {
            CFTimeInterval st = completedCb.GPUStartTime;
            CFTimeInterval et = completedCb.GPUEndTime;
            NSError *err = completedCb.error;
            NVMTL4CommitFeedback *fb = [[NVMTL4CommitFeedback alloc] initWithGPUStartTime:st gpuEndTime:et error:err];
            dispatch_async(fq, ^{
                SEL execSel = sel_registerName("executeBlocksWithCommitFeedback:");
                if ([feedbackDispatch respondsToSelector:execSel]) {
                    ((void (*)(id, SEL, id))objc_msgSend)(feedbackDispatch, execSel, fb);
                }
            });
        }];
    }
    [backingCb commit];
}

- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    id unwrappedEv = nvmtlUnwrapProxy(event);
    if (!unwrappedEv) return;
    std::lock_guard<std::mutex> lock(_queueLock);
    id<MTLCommandBuffer> cb = [_backingQueue commandBuffer];
    [cb encodeSignalEvent:unwrappedEv value:value];
    [cb commit];
}

- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    id unwrappedEv = nvmtlUnwrapProxy(event);
    if (!unwrappedEv) return;
    std::lock_guard<std::mutex> lock(_queueLock);
    id<MTLCommandBuffer> cb = [_backingQueue commandBuffer];
    [cb encodeWaitForEvent:unwrappedEv value:value];
    [cb commit];
}

- (void)signalDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    SEL sigSel = sel_registerName("signalOnCommandQueue:");
    if ([drawable respondsToSelector:sigSel]) {
        ((void (*)(id, SEL, id))objc_msgSend)(drawable, sigSel, _backingQueue);
        return;
    }
    std::lock_guard<std::mutex> lock(_queueLock);
    id<MTLCommandBuffer> cb = [_backingQueue commandBuffer];
    [cb presentDrawable:drawable];
    [cb commit];
}

- (void)waitForDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    SEL waitSel = sel_registerName("waitOnCommandQueue:");
    if ([drawable respondsToSelector:waitSel]) {
        ((void (*)(id, SEL, id))objc_msgSend)(drawable, waitSel, _backingQueue);
    }
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped) return;
    std::lock_guard<std::mutex> lock(_queueLock);
    if (![_residencySets containsObject:unwrapped]) {
        [_residencySets addObject:unwrapped];
    }
    [_backingQueue addResidencySet:unwrapped];
}

- (void)addResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count {
    if (!residencySets) return;
    for (NSUInteger i = 0u; i < count; ++i) {
        [self addResidencySet:residencySets[i]];
    }
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped) return;
    std::lock_guard<std::mutex> lock(_queueLock);
    [_residencySets removeObject:unwrapped];
    [_backingQueue removeResidencySet:unwrapped];
}

- (void)removeResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count {
    if (!residencySets) return;
    for (NSUInteger i = 0u; i < count; ++i) {
        [self removeResidencySet:residencySets[i]];
    }
}

- (void)addInternalResidencySet:(id<MTLResidencySet>)residencySet {
    [self addResidencySet:residencySet];
}
- (void)addInternalResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count {
    [self addResidencySets:residencySets count:count];
}
- (void)removeInternalResidencySet:(id<MTLResidencySet>)residencySet {
    [self removeResidencySet:residencySet];
}
- (void)removeInternalResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count {
    [self removeResidencySets:residencySets count:count];
}

- (void)updateTextureMappings:(id<MTLTexture>)texture
                         heap:(nullable id<MTLHeap>)heap
                   operations:(const MTL4UpdateSparseTextureMappingOperation[])operations
                        count:(NSUInteger)count {
    (void)texture; (void)heap; (void)operations; (void)count;
}
- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture
                             toTexture:(id<MTLTexture>)destinationTexture
                            operations:(const MTL4CopySparseTextureMappingOperation[])operations
                                 count:(NSUInteger)count {
    (void)sourceTexture; (void)destinationTexture; (void)operations; (void)count;
}
- (void)updateBufferMappings:(id<MTLBuffer>)buffer
                        heap:(nullable id<MTLHeap>)heap
                  operations:(const MTL4UpdateSparseBufferMappingOperation[])operations
                       count:(NSUInteger)count {
    (void)buffer; (void)heap; (void)operations; (void)count;
}
- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)sourceBuffer
                            toBuffer:(id<MTLBuffer>)destinationBuffer
                          operations:(const MTL4CopySparseBufferMappingOperation[])operations
                               count:(NSUInteger)count {
    (void)sourceBuffer; (void)destinationBuffer; (void)operations; (void)count;
}

@end

// ============================================================================
// MARK: - Factory Entry Points Called from NVMTLDevice & NVMTLBuffer
// ============================================================================

MTLSizeAndAlign NVMTLTensorSizeAndAlign(NVMTLDevice *device, MTLTensorDescriptor *descriptor) {
    if (@available(macOS 26.0, *)) {
    } else {
        return MTLSizeAndAlign {0u, 256u};
    }
    (void)device;
    NSUInteger rank = 0u;
    NSInteger dims[MTL_TENSOR_MAX_RANK] {};
    NSInteger strides[MTL_TENSOR_MAX_RANK] {};
    uint64_t totalBytes = 0u;
    size_t elemBits = 0u;
    if (!computeTensorLayout(descriptor, rank, dims, strides, totalBytes, elemBits)) {
        return MTLSizeAndAlign {0u, 256u};
    }
    const NSUInteger aligned = static_cast<NSUInteger>((totalBytes + 255u) & ~255ull);
    return MTLSizeAndAlign {aligned ? aligned : 256u, 256u};
}

id<MTLTensor> _Nullable NVMTLCreateTensorFromDevice(NVMTLDevice *device,
                                                    MTLTensorDescriptor *descriptor,
                                                    NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    if (!device || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInvalidDescriptor
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid tensor descriptor"}];
        }
        return nil;
    }
    MTLSizeAndAlign sa = NVMTLTensorSizeAndAlign(device, descriptor);
    if (sa.size == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInvalidDescriptor
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid tensor dimensions or dataType"}];
        }
        return nil;
    }
    id<MTLBuffer> buf = [device newBufferWithLength:sa.size options:descriptor.resourceOptions];
    if (!buf || ![buf isKindOfClass:[NVMTLBuffer class]]) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInternalError
                                     userInfo:@{NSLocalizedDescriptionKey : @"Failed to allocate tensor backing buffer"}];
        }
        return nil;
    }
    return [[NVMTLTensor alloc] initWithDevice:device
                                 backingBuffer:static_cast<NVMTLBuffer *>(buf)
                                  bufferOffset:0u
                                    descriptor:descriptor
                                         error:error];
}

id<MTLTensor> _Nullable NVMTLCreateTensorFromBuffer(NVMTLBuffer *buffer,
                                                    MTLTensorDescriptor *descriptor,
                                                    NSUInteger offset,
                                                    NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    if (!buffer || !descriptor) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInvalidDescriptor
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid buffer or tensor descriptor"}];
        }
        return nil;
    }
    NVMTLDevice *dev = static_cast<NVMTLDevice *>(buffer.device);
    return [[NVMTLTensor alloc] initWithDevice:dev
                                 backingBuffer:buffer
                                  bufferOffset:offset
                                    descriptor:descriptor
                                         error:error];
}

id<MTL4CommandQueue> _Nullable NVMTL4CreateCommandQueue(NVMTLDevice *device,
                                                        MTL4CommandQueueDescriptor *_Nullable descriptor,
                                                        NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    return [[NVMTL4CommandQueue alloc] initWithDevice:device descriptor:descriptor error:error];
}

id<MTL4CommandAllocator> _Nullable NVMTL4CreateCommandAllocator(NVMTLDevice *device,
                                                                MTL4CommandAllocatorDescriptor *_Nullable descriptor,
                                                                NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    (void)error;
    return [[NVMTL4CommandAllocator alloc] initWithDevice:device descriptor:descriptor];
}

id<MTL4CommandBuffer> _Nullable NVMTL4CreateCommandBuffer(NVMTLDevice *device) {
    if (@available(macOS 26.0, *)) {
    } else {
        return nil;
    }
    return [[NVMTL4CommandBuffer alloc] initWithDevice:device];
}

id<MTL4ArgumentTable> _Nullable NVMTL4CreateArgumentTable(NVMTLDevice *device,
                                                          MTL4ArgumentTableDescriptor *descriptor,
                                                          NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    return [[NVMTL4ArgumentTable alloc] initWithDevice:device descriptor:descriptor error:error];
}

id<MTL4Compiler> _Nullable NVMTL4CreateCompiler(NVMTLDevice *device,
                                                MTL4CompilerDescriptor *descriptor,
                                                NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    return [[NVMTL4Compiler alloc] initWithDevice:device descriptor:descriptor error:error];
}

id<MTL4CounterHeap> _Nullable NVMTL4CreateCounterHeap(NVMTLDevice *device,
                                                      MTL4CounterHeapDescriptor *descriptor,
                                                      NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    return [[NVMTL4CounterHeap alloc] initWithDevice:device descriptor:descriptor error:error];
}

NSUInteger NVMTL4SizeOfCounterHeapEntry(MTL4CounterHeapType type) {
    if (@available(macOS 26.0, *)) {
    } else {
        return 0u;
    }
    return (type == MTL4CounterHeapTypeTimestamp) ? sizeof(MTL4TimestampHeapEntry) : 0u;
}

id<MTL4Archive> _Nullable NVMTL4CreateArchive(NVMTLDevice *device, NSURL *url, NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    return [[NVMTL4Archive alloc] initWithDevice:device url:url error:error];
}

id<MTL4PipelineDataSetSerializer> _Nullable NVMTL4CreatePipelineDataSetSerializer(
    NVMTLDevice *device, MTL4PipelineDataSetSerializerDescriptor *descriptor) {
    if (@available(macOS 26.0, *)) {
    } else {
        return nil;
    }
    return [[NVMTL4PipelineDataSetSerializer alloc] initWithDevice:device descriptor:descriptor];
}

id<MTLFunctionHandle> _Nullable NVMTL4FunctionHandleForBinaryFunction(NVMTLDevice *device,
                                                                      id<MTL4BinaryFunction> function) {
    if (@available(macOS 26.0, *)) {
    } else {
        return nil;
    }
    if (!device || !function || !function.name) {
        return nil;
    }
    const uint64_t fid = nvair_visible_function_id(function.name.UTF8String, nullptr, 0u, nullptr, 0u);
    return static_cast<id<MTLFunctionHandle>>([[NVMTLFunctionHandle alloc] initWithFunctionType:function.functionType
                                                                                           name:function.name
                                                                                         device:device
                                                                                     functionId:fid]);
}

#pragma clang diagnostic pop

#endif
