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

// Validation and capture layers wrap driver objects and expose the original through baseObject.
static id nvmtlUnwrapProxy(id object) {
    const SEL base = sel_registerName("baseObject");
    for (unsigned depth = 0u; object && depth < 8u && [object respondsToSelector:base]; ++depth) {
        id next = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(object, base);
        if (!next || next == object)
            break;
        object = next;
    }
    return object;
}

static NSError *nvmtl4Error(NSInteger code, NSString *message) {
    return [NSError errorWithDomain:@"NVMTL4ErrorDomain" code:code userInfo:@{NSLocalizedDescriptionKey : message}];
}

static NSErrorDomain nvmtlTensorErrorDomain(void) {
    return (&MTLTensorDomain != nullptr && MTLTensorDomain) ? MTLTensorDomain : @"NVMTLDriver";
}

static NSErrorDomain nvmtl4CommandQueueErrorDomain(void) {
    return (&MTL4CommandQueueErrorDomain != nullptr && MTL4CommandQueueErrorDomain) ? MTL4CommandQueueErrorDomain
                                                                                    : @"NVMTLDriver";
}

// Metal 4 reports its own error domain. The underlying error keeps what the backing command buffer said.
API_AVAILABLE(macos(26.0))
static NSError *_Nullable nvmtl4CommitError(NSError *_Nullable error) {
    if (!error)
        return nil;
    MTL4CommandQueueError code = MTL4CommandQueueErrorInternal;
    if ([error.domain isEqualToString:MTLCommandBufferErrorDomain]) {
        switch (error.code) {
        case MTLCommandBufferErrorTimeout:
            code = MTL4CommandQueueErrorTimeout;
            break;
        case MTLCommandBufferErrorAccessRevoked:
            code = MTL4CommandQueueErrorAccessRevoked;
            break;
        case MTLCommandBufferErrorNotPermitted:
            code = MTL4CommandQueueErrorNotPermitted;
            break;
        case MTLCommandBufferErrorOutOfMemory:
            code = MTL4CommandQueueErrorOutOfMemory;
            break;
        case MTLCommandBufferErrorDeviceRemoved:
            code = MTL4CommandQueueErrorDeviceRemoved;
            break;
        default:
            break;
        }
    }
    return [NSError errorWithDomain:nvmtl4CommandQueueErrorDomain()
                               code:code
                           userInfo:@{
                               NSLocalizedDescriptionKey : error.localizedDescription ?: @"Metal 4 commit failed",
                               NSUnderlyingErrorKey : error
                           }];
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
    NVMTLBuffer *_descriptorBuffer;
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

    // Shaders read the layout from memory, in the form that nvair2nir.h documents.
    static_assert(MTL_TENSOR_MAX_RANK <= NV_TENSOR_MAX_RANK);
    _descriptorBuffer = [[NVMTLBuffer alloc] initWithDevice:device
                                                     length:NV_TENSOR_MAX_BYTES
                                                    options:MTLResourceStorageModeShared
                                                      bytes:nullptr
                                                     noCopy:NO
                                                deallocator:nil];
    auto *words = static_cast<uint8_t *>(_descriptorBuffer.contents);
    if (!words) {
        if (error) {
            *error = [NSError errorWithDomain:nvmtlTensorErrorDomain()
                                         code:MTLTensorErrorInternalError
                                     userInfo:@{NSLocalizedDescriptionKey : @"Out of memory for the tensor descriptor"}];
        }
        return nil;
    }
    const uint64_t address = buffer.gpuAddress + offset;
    const uint32_t bits = static_cast<uint32_t>(elemBits);
    memset(words, 0, NV_TENSOR_MAX_BYTES);
    memcpy(words + NV_TENSOR_DATA_OFFSET, &address, sizeof(address));
    memcpy(words + NV_TENSOR_BITS_OFFSET, &bits, sizeof(bits));
    for (NSUInteger d = 0u; d < rank; ++d) {
        uint8_t *dimension = words + NV_TENSOR_DIMS_OFFSET + d * NV_TENSOR_DIM_BYTES;
        const int64_t extent = dims[d];
        const int64_t stride = strides[d];
        memcpy(dimension + NV_TENSOR_DIM_EXTENT, &extent, sizeof(extent));
        memcpy(dimension + NV_TENSOR_DIM_STRIDE, &stride, sizeof(stride));
    }
    return self;
}

- (NVMTLBuffer *)backingBuffer { return _backingBuffer; }
- (NVMTLBuffer *)descriptorBuffer { return _descriptorBuffer; }
- (NSUInteger)byteOffset { return _bufferOffset; }
- (NSUInteger)rankValue { return _rank; }
- (size_t)elemBits { return _elemBits; }
- (const NSInteger *)dimsArray { return _dimsArr; }
- (const NSInteger *)stridesArray { return _stridesArr; }

- (MTLResourceID)gpuResourceID {
    MTLResourceID rid {_descriptorBuffer.gpuAddress};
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
@property(nonatomic, readonly) id<MTLCounterSampleBuffer> samples;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTL4CounterHeap {
    NVMTLCounterSampleBuffer *_samples;
    NSUInteger _count;
}

@synthesize label = _label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4CounterHeapDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!device || !descriptor.count || descriptor.type != MTL4CounterHeapTypeTimestamp) {
        if (error)
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorInvalid
                                     userInfo:@{NSLocalizedDescriptionKey : @"Invalid counter heap descriptor"}];
        return nil;
    }
    self = [super init];
    if (!self)
        return nil;
    MTLCounterSampleBufferDescriptor *samples = [[MTLCounterSampleBufferDescriptor alloc] init];
    samples.counterSet = static_cast<id<MTLDevice>>(device).counterSets.firstObject;
    samples.sampleCount = descriptor.count;
    samples.storageMode = MTLStorageModeShared;
    _samples = [[NVMTLCounterSampleBuffer alloc] initWithDevice:device descriptor:samples error:error];
    if (!_samples)
        return nil;
    _count = descriptor.count;
    [self invalidateCounterRange:NSMakeRange(0u, _count)];
    return self;
}

- (NSUInteger)count {
    return _count;
}
- (MTL4CounterHeapType)type {
    return MTL4CounterHeapTypeTimestamp;
}
- (id<MTLCounterSampleBuffer>)samples {
    return static_cast<id<MTLCounterSampleBuffer>>(_samples);
}

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location)
        return nil;
    return [_samples resolveCounterRange:range];
}

- (void)invalidateCounterRange:(NSRange)range {
    auto *entries = static_cast<uint8_t *>(_samples.backingBuffer.contents);
    if (entries && range.location <= _count && range.length <= _count - range.location)
        memset(entries + range.location * 16u, 0xff, range.length * 16u);
}

@end

// ============================================================================
// MARK: - NVMTL4ArgumentTable
// ============================================================================

struct NVMTL4ArgTableState {
    // Holds NVMTLBuffer or NVMTLVisibleFunctionTable objects. Unresolved addresses stay null.
    __strong id buffers[NV_ROOT_CBUF_MAX_BUFFERS] {};
    NSUInteger offsets[NV_ROOT_CBUF_MAX_BUFFERS] {};
    NSUInteger strides[NV_ROOT_CBUF_MAX_BUFFERS] {};
    uint32_t bufferMask = 0u;
    __strong id<MTLTexture> textures[NV_ROOT_CBUF_MAX_TEXTURES] {};
    uint64_t textureMask[2] {};
    __strong id<MTLSamplerState> samplers[NV_ROOT_CBUF_MAX_SAMPLERS] {};
    uint32_t samplerMask = 0u;
};

// What an encoder has recorded so far for one stage. The recorded commands keep the objects alive.
struct NVMTL4RecordedSlots {
    __unsafe_unretained id buffers[NV_ROOT_CBUF_MAX_BUFFERS];
    NSUInteger offsets[NV_ROOT_CBUF_MAX_BUFFERS];
    NSUInteger strides[NV_ROOT_CBUF_MAX_BUFFERS];
    __unsafe_unretained id textures[NV_ROOT_CBUF_MAX_TEXTURES];
    __unsafe_unretained id samplers[NV_ROOT_CBUF_MAX_SAMPLERS];
    uint32_t bufferMask = 0u;
    uint64_t textureMask[2] {};
    uint32_t samplerMask = 0u;
    uint64_t generation = 0u;
    __strong id table = nil;

    void reset() {
        bufferMask = samplerMask = 0u;
        textureMask[0] = textureMask[1] = 0u;
        generation = 0u;
        table = nil;
    }
};

enum class NVMTL4Slot : uint8_t { Buffer, Texture, Sampler };

template <typename Apply>
static void forEachBit(uint64_t mask, uint32_t base, Apply apply) {
    for (; mask; mask &= mask - 1u)
        apply(base + static_cast<uint32_t>(__builtin_ctzll(mask)));
}

// Records the slots that differ from what the encoder already bound. Slots that the previous table bound and this one
// leaves empty are cleared.
template <typename Record>
static void recordSlotChanges(const NVMTL4ArgTableState &state, NVMTL4RecordedSlots &last, Record record) {
    forEachBit(state.bufferMask | last.bufferMask, 0u, [&](uint32_t i) {
        __unsafe_unretained id object = state.buffers[i];
        if ((last.bufferMask >> i & 1u) && last.buffers[i] == object && last.offsets[i] == state.offsets[i] &&
            last.strides[i] == state.strides[i])
            return;
        last.buffers[i] = object;
        last.offsets[i] = state.offsets[i];
        last.strides[i] = state.strides[i];
        record(NVMTL4Slot::Buffer, i, object, state.offsets[i], state.strides[i]);
    });
    for (uint32_t w = 0u; w < 2u; ++w) {
        forEachBit(state.textureMask[w] | last.textureMask[w], w * 64u, [&](uint32_t i) {
            __unsafe_unretained id object = state.textures[i];
            if ((last.textureMask[w] >> (i & 63u) & 1u) && last.textures[i] == object)
                return;
            last.textures[i] = object;
            record(NVMTL4Slot::Texture, i, object, 0u, 0u);
        });
        last.textureMask[w] |= state.textureMask[w];
    }
    forEachBit(state.samplerMask | last.samplerMask, 0u, [&](uint32_t i) {
        __unsafe_unretained id object = state.samplers[i];
        if ((last.samplerMask >> i & 1u) && last.samplers[i] == object)
            return;
        last.samplers[i] = object;
        record(NVMTL4Slot::Sampler, i, object, 0u, 0u);
    });
    last.bufferMask |= state.bufferMask;
    last.samplerMask |= state.samplerMask;
}

API_AVAILABLE(macos(26.0))
@interface NVMTL4ArgumentTable : NSObject <MTL4ArgumentTable>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
// The state stays valid until unlockState.
- (const NVMTL4ArgTableState &)lockState:(uint64_t &)generation;
- (void)unlockState;
@end

// Returns whether the table changed since the last call.
template <typename Record>
API_AVAILABLE(macos(26.0))
static bool recordArgTable(NVMTL4ArgumentTable *table, NVMTL4RecordedSlots &last, Record record) {
    if (!table) {
        if (!last.table)
            return false;
        static const NVMTL4ArgTableState empty = [] {
            NVMTL4ArgTableState state;
            for (NSUInteger &stride : state.strides)
                stride = NSUIntegerMax;
            return state;
        }();
        last.table = nil;
        last.generation = 0u;
        recordSlotChanges(empty, last, record);
        return true;
    }
    uint64_t generation = 0u;
    const NVMTL4ArgTableState &state = [table lockState:generation];
    const bool changed = table != last.table || generation != last.generation;
    if (changed) {
        last.generation = generation;
        recordSlotChanges(state, last, record);
    }
    [table unlockState];
    if (table != last.table)
        last.table = table;
    return changed;
}

@implementation NVMTL4ArgumentTable {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    NSUInteger _maxBuffers;
    NSUInteger _maxTextures;
    NSUInteger _maxSamplers;
    BOOL _supportStrides;
    os_unfair_lock _lock;
    uint64_t _generation;
    NVMTL4ArgTableState _state;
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
    for (NSUInteger &stride : _state.strides)
        stride = MTLAttributeStrideStatic;
    _generation = 1u;
    return self;
}

- (id<MTLDevice>)device { return static_cast<id<MTLDevice>>(_nvDevice); }
- (nullable NSString *)label { return _label; }
- (const NVMTL4ArgTableState &)lockState:(uint64_t &)generation {
    os_unfair_lock_lock(&_lock);
    generation = _generation;
    return _state;
}
- (void)unlockState {
    os_unfair_lock_unlock(&_lock);
}

- (void)bindBuffer:(nullable id)object offset:(NSUInteger)offset stride:(NSUInteger)stride atIndex:(NSUInteger)index {
    const uint32_t bit = 1u << index;
    id previous = nil;
    os_unfair_lock_lock(&_lock);
    if (!(_state.bufferMask & bit) || _state.buffers[index] != object || _state.offsets[index] != offset ||
        _state.strides[index] != stride) {
        previous = _state.buffers[index];
        _state.buffers[index] = object;
        _state.offsets[index] = offset;
        _state.strides[index] = stride;
        _state.bufferMask |= bit;
        ++_generation;
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    [self setAddress:gpuAddress attributeStride:MTLAttributeStrideStatic atIndex:bindingIndex];
}

- (void)setAddress:(MTLGPUAddress)gpuAddress
    attributeStride:(NSUInteger)stride
            atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_BUFFERS)
        return;
    NSUInteger offset = 0u;
    NVMTLBuffer *buffer = gpuAddress ? [_nvDevice bufferForGpuAddress:gpuAddress offset:&offset] : nil;
    [self bindBuffer:buffer offset:buffer ? offset : 0u stride:stride atIndex:bindingIndex];
}

- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_BUFFERS)
        return;
    NSUInteger offset = 0u;
    id object = resourceID._impl ? [_nvDevice bufferForGpuAddress:resourceID._impl offset:&offset] : nil;
    // Binding the table itself lets the encoder check that its functions belong to the pipeline.
    if (NVMTLVisibleFunctionTable *table = static_cast<NVMTLBuffer *>(object).functionTable;
        table && offset == kNVMTLFunctionTableOffset) {
        object = table;
        offset = 0u;
    }
    [self bindBuffer:object offset:object ? offset : 0u stride:MTLAttributeStrideStatic atIndex:bindingIndex];
}

- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_TEXTURES)
        return;
    id object = [_nvDevice descriptorObjectForHandle:static_cast<uint32_t>(resourceID._impl)];
    id<MTLTexture> texture = [object isKindOfClass:[NVMTLTexture class]] ? static_cast<id<MTLTexture>>(object) : nil;
    const uint64_t bit = 1ull << (bindingIndex & 63u);
    id previous = nil;
    os_unfair_lock_lock(&_lock);
    if (!(_state.textureMask[bindingIndex >> 6] & bit) || _state.textures[bindingIndex] != texture) {
        previous = _state.textures[bindingIndex];
        _state.textures[bindingIndex] = texture;
        _state.textureMask[bindingIndex >> 6] |= bit;
        ++_generation;
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= NV_ROOT_CBUF_MAX_SAMPLERS)
        return;
    id object = [_nvDevice descriptorObjectForHandle:static_cast<uint32_t>(resourceID._impl)];
    id<MTLSamplerState> sampler =
        [object isKindOfClass:[NVMTLSamplerState class]] ? static_cast<id<MTLSamplerState>>(object) : nil;
    const uint32_t bit = 1u << bindingIndex;
    id previous = nil;
    os_unfair_lock_lock(&_lock);
    if (!(_state.samplerMask & bit) || _state.samplers[bindingIndex] != sampler) {
        previous = _state.samplers[bindingIndex];
        _state.samplers[bindingIndex] = sampler;
        _state.samplerMask |= bit;
        ++_generation;
    }
    os_unfair_lock_unlock(&_lock);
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

id<MTLFunction> _Nullable NVMTL4UnderlyingFunction(id _Nullable function) {
    id object = nvmtlUnwrapProxy(function);
    return [object isKindOfClass:[NVMTL4BinaryFunction class]]
               ? static_cast<NVMTL4BinaryFunction *>(object).underlyingFunction
               : nil;
}

API_AVAILABLE(macos(26.0))
@interface NVMTL4PipelineDataSetSerializer : NSObject <MTL4PipelineDataSetSerializer>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor;
- (void)capturePipeline:(MTL4PipelineDescriptor *)source compiled:(id)compiled;
- (void)captureFunction:(MTL4BinaryFunctionDescriptor *)source;
@end

struct NVMTL4CompileContext {
    NVMTLDevice *device;
    NSArray<id<MTLBinaryArchive>> *archives;
    bool archiveOnly;
    NVMTL4PipelineDataSetSerializer *serializer;
};

static void assignError(NSError *_Nullable *_Nullable error, NSInteger code, NSString *message) {
    if (error && !*error)
        *error = nvmtl4Error(code, message);
}

static bool resolveMTL4Functions(NVMTLDevice *device,
                                 NSArray<MTL4FunctionDescriptor *> *_Nullable descriptors,
                                 NSMutableArray<id<MTLFunction>> *functions,
                                 NSError *_Nullable *_Nullable error);

static id<MTLFunction> _Nullable resolveMTL4Function(NVMTLDevice *device,
                                                     MTL4FunctionDescriptor *_Nullable descriptor,
                                                     NSString *_Nullable name,
                                                     NSError *_Nullable *_Nullable error) {
    MTLFunctionConstantValues *constants = nil;
    while ([descriptor isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        auto *specialized = static_cast<MTL4SpecializedFunctionDescriptor *>(descriptor);
        constants = constants ?: specialized.constantValues;
        name = name.length ? name : specialized.specializedName;
        descriptor = specialized.functionDescriptor;
    }

    id<MTLFunction> function = nil;
    if ([descriptor isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        auto *source = static_cast<MTL4LibraryFunctionDescriptor *>(descriptor);
        id<MTLLibrary> library = nvmtlUnwrapProxy(source.library);
        if (!library || !source.name.length) {
            assignError(error, 2, @"The function descriptor needs a library and a name");
            return nil;
        }
        if (constants || (name.length && ![name isEqualToString:source.name])) {
            MTLFunctionDescriptor *request = [MTLFunctionDescriptor functionDescriptor];
            request.name = source.name;
            request.specializedName = name;
            request.constantValues = constants;
            function = [library newFunctionWithDescriptor:request error:error];
        } else {
            function = [library newFunctionWithName:source.name];
        }
        if (!function)
            assignError(error, 3, [NSString stringWithFormat:@"Function '%@' is not in the library", source.name]);
    } else if ([descriptor isKindOfClass:[MTL4StitchedFunctionDescriptor class]]) {
        auto *source = static_cast<MTL4StitchedFunctionDescriptor *>(descriptor);
        NSMutableArray<id<MTLFunction>> *nodes = [NSMutableArray array];
        if (!source.functionGraph) {
            assignError(error, 2, @"The stitched function descriptor needs a graph");
            return nil;
        }
        if (!resolveMTL4Functions(device, source.functionDescriptors, nodes, error))
            return nil;
        MTLStitchedLibraryDescriptor *request = [[MTLStitchedLibraryDescriptor alloc] init];
        request.functionGraphs = @[ source.functionGraph ];
        request.functions = nodes;
        id<MTLLibrary> library = [device newLibraryWithStitchedDescriptor:request error:error];
        function = [library newFunctionWithName:source.functionGraph.functionName];
        if (!function)
            assignError(error, 3, @"The stitched function could not be created");
    } else {
        assignError(error, 2, descriptor ? @"Unknown function descriptor class" : @"Missing function descriptor");
    }
    return nvmtlUnwrapProxy(function);
}

static bool resolveMTL4Functions(NVMTLDevice *device,
                                 NSArray<MTL4FunctionDescriptor *> *descriptors,
                                 NSMutableArray<id<MTLFunction>> *functions,
                                 NSError *_Nullable *_Nullable error) {
    for (MTL4FunctionDescriptor *descriptor in descriptors) {
        id<MTLFunction> function = resolveMTL4Function(device, descriptor, nil, error);
        if (!function)
            return false;
        [functions addObject:function];
    }
    return true;
}

static bool resolveMTL4BinaryFunctions(NSArray<id<MTL4BinaryFunction>> *_Nullable binaries,
                                       NSMutableArray<id<MTLFunction>> *functions,
                                       NSError *_Nullable *_Nullable error) {
    for (id<MTL4BinaryFunction> binary in binaries) {
        id<MTLFunction> function = NVMTL4UnderlyingFunction(binary);
        if (!function) {
            assignError(error, 3, @"A binary function belongs to another device");
            return false;
        }
        [functions addObject:function];
    }
    return true;
}

// Returns false on failure. The result stays nil when the stage links nothing.
static bool buildLinkedFunctions(NVMTLDevice *device,
                                 MTL4StaticLinkingDescriptor *_Nullable staticLink,
                                 MTL4PipelineStageDynamicLinkingDescriptor *_Nullable dynamicLink,
                                 MTLLinkedFunctions *_Nullable __strong *_Nonnull result,
                                 NSError *_Nullable *_Nullable error) {
    NSMutableArray<id<MTLFunction>> *functions = [NSMutableArray array];
    NSMutableArray<id<MTLFunction>> *privateFunctions = [NSMutableArray array];
    NSMutableArray<id<MTLFunction>> *binaries = [NSMutableArray array];
    NSMutableDictionary<NSString *, NSArray<id<MTLFunction>> *> *groups = [NSMutableDictionary dictionary];
    if (!resolveMTL4Functions(device, staticLink.functionDescriptors, functions, error) ||
        !resolveMTL4Functions(device, staticLink.privateFunctionDescriptors, privateFunctions, error) ||
        !resolveMTL4BinaryFunctions(dynamicLink.binaryLinkedFunctions, binaries, error))
        return false;
    for (NSString *name in staticLink.groups) {
        NSMutableArray<id<MTLFunction>> *members = [NSMutableArray array];
        if (!resolveMTL4Functions(device, staticLink.groups[name], members, error))
            return false;
        groups[name] = members;
    }
    if (!functions.count && !privateFunctions.count && !binaries.count && !groups.count)
        return true;
    MTLLinkedFunctions *linked = [[MTLLinkedFunctions alloc] init];
    linked.functions = functions;
    linked.privateFunctions = privateFunctions;
    linked.binaryFunctions = binaries;
    linked.groups = groups.count ? groups : nil;
    *result = linked;
    return true;
}

static MTLPipelineOption pipelineOptions(const NVMTL4CompileContext &context, MTL4PipelineOptions *_Nullable options) {
    MTLPipelineOption out = context.archiveOnly ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
    if (options.shaderReflection & MTL4ShaderReflectionBindingInfo)
        out |= MTLPipelineOptionBindingInfo;
    if (options.shaderReflection & MTL4ShaderReflectionBufferTypeInfo)
        out |= MTLPipelineOptionBufferTypeInfo;
    return out;
}

template <typename Value>
static Value specializedOr(Value value, Value unspecialized, Value fallback) {
    return value == unspecialized ? fallback : value;
}

// An unspecialized pipeline only serves as a source for specialization, so any valid value will do.
static void convertColorAttachments(MTL4RenderPipelineColorAttachmentDescriptorArray *source,
                                    MTLRenderPipelineColorAttachmentDescriptorArray *target) {
    for (NSUInteger i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTL4RenderPipelineColorAttachmentDescriptor *src = source[i];
        MTLRenderPipelineColorAttachmentDescriptor *dst = target[i];
        dst.pixelFormat = specializedOr(src.pixelFormat, MTLPixelFormatUnspecialized, MTLPixelFormatInvalid);
        dst.blendingEnabled = src.blendingState == MTL4BlendStateEnabled;
        dst.sourceRGBBlendFactor =
            specializedOr(src.sourceRGBBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorOne);
        dst.destinationRGBBlendFactor =
            specializedOr(src.destinationRGBBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorZero);
        dst.rgbBlendOperation =
            specializedOr(src.rgbBlendOperation, MTLBlendOperationUnspecialized, MTLBlendOperationAdd);
        dst.sourceAlphaBlendFactor =
            specializedOr(src.sourceAlphaBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorOne);
        dst.destinationAlphaBlendFactor =
            specializedOr(src.destinationAlphaBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorZero);
        dst.alphaBlendOperation =
            specializedOr(src.alphaBlendOperation, MTLBlendOperationUnspecialized, MTLBlendOperationAdd);
        dst.writeMask = specializedOr<MTLColorWriteMask>(
            src.writeMask, MTLColorWriteMaskUnspecialized, MTLColorWriteMaskAll);
    }
}

// Fills only the properties that the source pipeline left unspecialized.
static void specializeColorAttachments(MTL4RenderPipelineColorAttachmentDescriptorArray *target,
                                       MTL4RenderPipelineColorAttachmentDescriptorArray *values) {
    for (NSUInteger i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTL4RenderPipelineColorAttachmentDescriptor *dst = target[i], *src = values[i];
        dst.pixelFormat = specializedOr(dst.pixelFormat, MTLPixelFormatUnspecialized, src.pixelFormat);
        dst.blendingState = specializedOr(dst.blendingState, MTL4BlendStateUnspecialized, src.blendingState);
        dst.sourceRGBBlendFactor =
            specializedOr(dst.sourceRGBBlendFactor, MTLBlendFactorUnspecialized, src.sourceRGBBlendFactor);
        dst.destinationRGBBlendFactor =
            specializedOr(dst.destinationRGBBlendFactor, MTLBlendFactorUnspecialized, src.destinationRGBBlendFactor);
        dst.rgbBlendOperation =
            specializedOr(dst.rgbBlendOperation, MTLBlendOperationUnspecialized, src.rgbBlendOperation);
        dst.sourceAlphaBlendFactor =
            specializedOr(dst.sourceAlphaBlendFactor, MTLBlendFactorUnspecialized, src.sourceAlphaBlendFactor);
        dst.destinationAlphaBlendFactor = specializedOr(
            dst.destinationAlphaBlendFactor, MTLBlendFactorUnspecialized, src.destinationAlphaBlendFactor);
        dst.alphaBlendOperation =
            specializedOr(dst.alphaBlendOperation, MTLBlendOperationUnspecialized, src.alphaBlendOperation);
        dst.writeMask =
            specializedOr<MTLColorWriteMask>(dst.writeMask, MTLColorWriteMaskUnspecialized, src.writeMask);
    }
}

// The Metal 3 descriptors keep these properties private.
static void setPrivateProperty(id descriptor, const char *setter, NSInteger value) {
    const SEL selector = sel_registerName(setter);
    if ([descriptor respondsToSelector:selector])
        reinterpret_cast<void (*)(id, SEL, NSInteger)>(objc_msgSend)(descriptor, selector, value);
}

static void setPreloadedLibraries(id descriptor,
                                  const char *setter,
                                  MTL4PipelineStageDynamicLinkingDescriptor *_Nullable link) {
    const SEL selector = sel_registerName(setter);
    if (link.preloadedLibraries.count && [descriptor respondsToSelector:selector])
        reinterpret_cast<void (*)(id, SEL, id)>(objc_msgSend)(descriptor, selector, link.preloadedLibraries);
}

static id<MTLComputePipelineState> _Nullable compileMTL4ComputePipeline(
    const NVMTL4CompileContext &context,
    MTL4ComputePipelineDescriptor *descriptor,
    MTL4PipelineStageDynamicLinkingDescriptor *_Nullable link,
    NSError *_Nullable *_Nullable error) {
    MTLComputePipelineDescriptor *target = [[MTLComputePipelineDescriptor alloc] init];
    MTLLinkedFunctions *linked = nil;
    target.computeFunction = resolveMTL4Function(context.device, descriptor.computeFunctionDescriptor, nil, error);
    if (!target.computeFunction ||
        !buildLinkedFunctions(context.device, descriptor.staticLinkingDescriptor, link, &linked, error))
        return nil;
    if (descriptor.label)
        target.label = descriptor.label;
    target.linkedFunctions = linked;
    target.threadGroupSizeIsMultipleOfThreadExecutionWidth = descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    target.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    target.requiredThreadsPerThreadgroup = descriptor.requiredThreadsPerThreadgroup;
    target.supportAddingBinaryFunctions = descriptor.supportBinaryLinking;
    target.supportIndirectCommandBuffers =
        descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled;
    target.binaryArchives = context.archives;
    if (link) {
        target.preloadedLibraries = link.preloadedLibraries;
        target.maxCallStackDepth = link.maxCallStackDepth;
    }
    id<MTLComputePipelineState> pipeline =
        [context.device newComputePipelineStateWithDescriptor:target
                                                      options:pipelineOptions(context, descriptor.options)
                                                   reflection:nil
                                                        error:error];
    if (pipeline)
        [context.serializer capturePipeline:descriptor compiled:target];
    return pipeline;
}

static id<MTLRenderPipelineState> _Nullable compileMTL4MeshPipeline(
    const NVMTL4CompileContext &context,
    MTL4MeshRenderPipelineDescriptor *descriptor,
    MTL4RenderPipelineDynamicLinkingDescriptor *_Nullable link,
    NSError *_Nullable *_Nullable error) {
    MTLMeshRenderPipelineDescriptor *target = [[MTLMeshRenderPipelineDescriptor alloc] init];
    NVMTLDevice *device = context.device;
    MTLLinkedFunctions *object = nil, *mesh = nil, *fragment = nil;
    if (descriptor.objectFunctionDescriptor &&
        !(target.objectFunction = resolveMTL4Function(device, descriptor.objectFunctionDescriptor, nil, error)))
        return nil;
    if (!(target.meshFunction = resolveMTL4Function(device, descriptor.meshFunctionDescriptor, nil, error)))
        return nil;
    if (descriptor.fragmentFunctionDescriptor &&
        !(target.fragmentFunction = resolveMTL4Function(device, descriptor.fragmentFunctionDescriptor, nil, error)))
        return nil;
    if (!buildLinkedFunctions(
            device, descriptor.objectStaticLinkingDescriptor, link.objectLinkingDescriptor, &object, error) ||
        !buildLinkedFunctions(
            device, descriptor.meshStaticLinkingDescriptor, link.meshLinkingDescriptor, &mesh, error) ||
        !buildLinkedFunctions(
            device, descriptor.fragmentStaticLinkingDescriptor, link.fragmentLinkingDescriptor, &fragment, error))
        return nil;
    target.objectLinkedFunctions = object;
    target.meshLinkedFunctions = mesh;
    target.fragmentLinkedFunctions = fragment;
    setPreloadedLibraries(target, "setObjectPreloadedLibraries:", link.objectLinkingDescriptor);
    setPreloadedLibraries(target, "setMeshPreloadedLibraries:", link.meshLinkingDescriptor);
    setPreloadedLibraries(target, "setFragmentPreloadedLibraries:", link.fragmentLinkingDescriptor);
    if (descriptor.label)
        target.label = descriptor.label;
    target.maxTotalThreadsPerObjectThreadgroup = descriptor.maxTotalThreadsPerObjectThreadgroup;
    target.maxTotalThreadsPerMeshThreadgroup = descriptor.maxTotalThreadsPerMeshThreadgroup;
    target.requiredThreadsPerObjectThreadgroup = descriptor.requiredThreadsPerObjectThreadgroup;
    target.requiredThreadsPerMeshThreadgroup = descriptor.requiredThreadsPerMeshThreadgroup;
    target.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth =
        descriptor.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth;
    target.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth =
        descriptor.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth;
    target.payloadMemoryLength = descriptor.payloadMemoryLength;
    target.maxTotalThreadgroupsPerMeshGrid = descriptor.maxTotalThreadgroupsPerMeshGrid;
    target.rasterSampleCount = MAX(descriptor.rasterSampleCount, 1u);
    target.alphaToCoverageEnabled = descriptor.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled;
    target.alphaToOneEnabled = descriptor.alphaToOneState == MTL4AlphaToOneStateEnabled;
    target.rasterizationEnabled = descriptor.isRasterizationEnabled;
    target.maxVertexAmplificationCount = MAX(descriptor.maxVertexAmplificationCount, 1u);
    target.supportIndirectCommandBuffers =
        descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled;
    target.binaryArchives = context.archives;
    setPrivateProperty(target, "setColorAttachmentMappingState:", descriptor.colorAttachmentMappingState);
    convertColorAttachments(descriptor.colorAttachments, target.colorAttachments);
    id<MTLRenderPipelineState> pipeline =
        [context.device newRenderPipelineStateWithMeshDescriptor:target
                                                         options:pipelineOptions(context, descriptor.options)
                                                      reflection:nil
                                                           error:error];
    if (pipeline)
        [context.serializer capturePipeline:descriptor compiled:target];
    return pipeline;
}

static id<MTLRenderPipelineState> _Nullable compileMTL4VertexPipeline(
    const NVMTL4CompileContext &context,
    MTL4RenderPipelineDescriptor *descriptor,
    MTL4RenderPipelineDynamicLinkingDescriptor *_Nullable link,
    NSError *_Nullable *_Nullable error) {
    MTLRenderPipelineDescriptor *target = [[MTLRenderPipelineDescriptor alloc] init];
    NVMTLDevice *device = context.device;
    MTLLinkedFunctions *vertex = nil, *fragment = nil;
    if (!(target.vertexFunction = resolveMTL4Function(device, descriptor.vertexFunctionDescriptor, nil, error)))
        return nil;
    if (descriptor.fragmentFunctionDescriptor &&
        !(target.fragmentFunction = resolveMTL4Function(device, descriptor.fragmentFunctionDescriptor, nil, error)))
        return nil;
    if (!buildLinkedFunctions(
            device, descriptor.vertexStaticLinkingDescriptor, link.vertexLinkingDescriptor, &vertex, error) ||
        !buildLinkedFunctions(
            device, descriptor.fragmentStaticLinkingDescriptor, link.fragmentLinkingDescriptor, &fragment, error))
        return nil;
    target.vertexLinkedFunctions = vertex;
    target.fragmentLinkedFunctions = fragment;
    if (link) {
        target.vertexPreloadedLibraries = link.vertexLinkingDescriptor.preloadedLibraries;
        target.fragmentPreloadedLibraries = link.fragmentLinkingDescriptor.preloadedLibraries;
        target.maxVertexCallStackDepth = link.vertexLinkingDescriptor.maxCallStackDepth;
        target.maxFragmentCallStackDepth = link.fragmentLinkingDescriptor.maxCallStackDepth;
    }
    if (descriptor.label)
        target.label = descriptor.label;
    target.vertexDescriptor = descriptor.vertexDescriptor;
    target.rasterSampleCount = MAX(descriptor.rasterSampleCount, 1u);
    target.alphaToCoverageEnabled = descriptor.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled;
    target.alphaToOneEnabled = descriptor.alphaToOneState == MTL4AlphaToOneStateEnabled;
    target.rasterizationEnabled = descriptor.isRasterizationEnabled;
    target.maxVertexAmplificationCount = MAX(descriptor.maxVertexAmplificationCount, 1u);
    target.inputPrimitiveTopology = descriptor.inputPrimitiveTopology;
    target.supportAddingVertexBinaryFunctions = descriptor.supportVertexBinaryLinking;
    target.supportAddingFragmentBinaryFunctions = descriptor.supportFragmentBinaryLinking;
    target.supportIndirectCommandBuffers =
        descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled;
    target.binaryArchives = context.archives;
    setPrivateProperty(target, "setColorAttachmentMappingState:", descriptor.colorAttachmentMappingState);
    convertColorAttachments(descriptor.colorAttachments, target.colorAttachments);
    id<MTLRenderPipelineState> pipeline =
        [context.device newRenderPipelineStateWithDescriptor:target
                                                     options:pipelineOptions(context, descriptor.options)
                                                  reflection:nil
                                                       error:error];
    if (pipeline)
        [context.serializer capturePipeline:descriptor compiled:target];
    return pipeline;
}

static id<MTLRenderPipelineState> _Nullable compileMTL4RenderPipeline(
    const NVMTL4CompileContext &context,
    MTL4PipelineDescriptor *descriptor,
    MTL4RenderPipelineDynamicLinkingDescriptor *_Nullable link,
    NSError *_Nullable *_Nullable error) {
    id<MTLRenderPipelineState> pipeline = nil;
    if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]])
        pipeline = compileMTL4MeshPipeline(
            context, static_cast<MTL4MeshRenderPipelineDescriptor *>(descriptor), link, error);
    else if ([descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]])
        pipeline = compileMTL4VertexPipeline(
            context, static_cast<MTL4RenderPipelineDescriptor *>(descriptor), link, error);
    else
        assignError(error, 4, @"This device supports vertex and mesh render pipeline descriptors only");
    if ([pipeline isKindOfClass:[NVMTLRenderPipelineState class]]) {
        auto *state = static_cast<NVMTLRenderPipelineState *>(pipeline);
        state.mtl4Descriptor = descriptor;
        state.mtl4Linking = link;
    }
    return pipeline;
}

id<MTLRenderPipelineState> _Nullable NVMTL4AddBinaryFunctions(NVMTLRenderPipelineState *pipeline,
                                                             MTL4RenderPipelineBinaryFunctionsDescriptor *functions,
                                                             NSError *_Nullable *_Nullable error) {
    if (!pipeline.mtl4Descriptor) {
        assignError(error, 4, @"The pipeline was not created by a Metal 4 compiler");
        return nil;
    }
    MTL4RenderPipelineDynamicLinkingDescriptor *link =
        [pipeline.mtl4Linking copy] ?: [[MTL4RenderPipelineDynamicLinkingDescriptor alloc] init];
    auto append = [](MTL4PipelineStageDynamicLinkingDescriptor *stage, NSArray<id<MTL4BinaryFunction>> *added) {
        if (added.count)
            stage.binaryLinkedFunctions = [stage.binaryLinkedFunctions ?: @[] arrayByAddingObjectsFromArray:added];
    };
    append(link.vertexLinkingDescriptor, functions.vertexAdditionalBinaryFunctions);
    append(link.fragmentLinkingDescriptor, functions.fragmentAdditionalBinaryFunctions);
    append(link.objectLinkingDescriptor, functions.objectAdditionalBinaryFunctions);
    append(link.meshLinkingDescriptor, functions.meshAdditionalBinaryFunctions);
    return compileMTL4RenderPipeline({pipeline.nvDevice, nil, false, nil}, pipeline.mtl4Descriptor, link, error);
}

static id<MTL4BinaryFunction> _Nullable compileMTL4BinaryFunction(const NVMTL4CompileContext &context,
                                                                  MTL4BinaryFunctionDescriptor *descriptor,
                                                                  NSError *_Nullable *_Nullable error) {
    id<MTLFunction> function =
        resolveMTL4Function(context.device, descriptor.functionDescriptor, descriptor.name, error);
    if (!function)
        return nil;
    [context.serializer captureFunction:descriptor];
    return [[NVMTL4BinaryFunction alloc] initWithName:descriptor.name ?: function.name function:function];
}

API_AVAILABLE(macos(26.0))
@interface NVMTL4Archive : NSObject <MTL4Archive>
@property(nonatomic, readonly) id<MTLBinaryArchive> binaryArchive;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                    url:(NSURL *)url
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@implementation NVMTL4Archive {
    NVMTL4CompileContext _context;
}
@synthesize label = _label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                    url:(NSURL *)url
                                  error:(NSError *_Nullable *_Nullable)error {
    if (!url) {
        assignError(error, 7, @"An archive needs a URL");
        return nil;
    }
    self = [super init];
    if (!self)
        return nil;
    MTLBinaryArchiveDescriptor *descriptor = [[MTLBinaryArchiveDescriptor alloc] init];
    descriptor.url = url;
    _binaryArchive = [device newBinaryArchiveWithDescriptor:descriptor error:error];
    if (!_binaryArchive)
        return nil;
    _context = {device, @[ _binaryArchive ], true, nil};
    return self;
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                                        error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4ComputePipeline(_context, descriptor, nil, error);
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                 dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)link
                                    error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4ComputePipeline(_context, descriptor, link, error);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4RenderPipeline(_context, descriptor, nil, error);
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)link
                                   error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4RenderPipeline(_context, descriptor, link, error);
}

// Visible functions compile with the pipeline that links them, so the archive has no separate entry to look up.
- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                                             error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4BinaryFunction(_context, descriptor, error);
}

@end

@implementation NVMTL4PipelineDataSetSerializer {
    NVMTLDevice *_nvDevice;
    MTL4PipelineDataSetSerializerConfiguration _configuration;
    id<MTLBinaryArchive> _archive;
    id _script;
    NSError *_captureError;
    std::mutex _lock;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor {
    self = [super init];
    if (!self)
        return nil;
    _nvDevice = device;
    _configuration = descriptor.configuration ?: MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
    if (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries)
        _archive = [device newBinaryArchiveWithDescriptor:[[MTLBinaryArchiveDescriptor alloc] init] error:nil];
    if (_configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) {
        // Metal writes the script itself. It only needs the descriptors.
        MTL4PipelineDataSetSerializerDescriptor *capture = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        capture.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
        id script = [objc_lookUpClass("_MTL4PipelineDataSetSerializer") alloc];
        const SEL initialize = sel_registerName("initWithDevice:descriptor:");
        if ([script respondsToSelector:initialize] &&
            [script respondsToSelector:sel_registerName("addPipelineWithDescriptor:")])
            _script = reinterpret_cast<id (*)(id, SEL, id, id)>(objc_msgSend)(script, initialize, device, capture);
    }
    return self;
}

- (void)capture:(id)source with:(const char *)selector {
    if (_script)
        reinterpret_cast<void (*)(id, SEL, id)>(objc_msgSend)(_script, sel_registerName(selector), source);
}

- (void)capturePipeline:(MTL4PipelineDescriptor *)source compiled:(id)compiled {
    std::lock_guard<std::mutex> lock(_lock);
    [self capture:source with:"addPipelineWithDescriptor:"];
    if (!_archive)
        return;
    NSError *error = nil;
    BOOL added = NO;
    if ([compiled isKindOfClass:[MTLComputePipelineDescriptor class]])
        added = [_archive addComputePipelineFunctionsWithDescriptor:compiled error:&error];
    else if ([compiled isKindOfClass:[MTLMeshRenderPipelineDescriptor class]])
        added = [_archive addMeshRenderPipelineFunctionsWithDescriptor:compiled error:&error];
    else
        added = [_archive addRenderPipelineFunctionsWithDescriptor:compiled error:&error];
    if (!added && !_captureError)
        _captureError = error ?: nvmtl4Error(8, @"A pipeline could not be added to the archive");
}

- (void)captureFunction:(MTL4BinaryFunctionDescriptor *)source {
    std::lock_guard<std::mutex> lock(_lock);
    if ([_script respondsToSelector:sel_registerName("addBinaryFunctionWithDescriptor:")])
        [self capture:source with:"addBinaryFunctionWithDescriptor:"];
}

- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    std::lock_guard<std::mutex> lock(_lock);
    if (!_archive || !url || _captureError) {
        if (error)
            *error = _captureError ?: nvmtl4Error(8, @"The serializer does not capture binaries");
        return NO;
    }
    if (![_archive serializeToURL:url error:error])
        return NO;
    _archive = [_nvDevice newBinaryArchiveWithDescriptor:[[MTLBinaryArchiveDescriptor alloc] init] error:nil];
    return YES;
}

- (nullable NSData *)serializeAsPipelinesScriptWithError:(NSError *_Nullable *_Nullable)error {
    std::lock_guard<std::mutex> lock(_lock);
    if (!_script) {
        assignError(error, 8, @"The serializer does not capture descriptors");
        return nil;
    }
    return [_script serializeAsPipelinesScriptWithError:error];
}

@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4Compiler : NSObject <MTL4Compiler>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTL4CompilerDescriptor *)descriptor;
@end

@implementation NVMTL4Compiler {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    id<MTL4PipelineDataSetSerializer> _serializer;
    dispatch_queue_t _compileQueue;
    std::atomic<uint64_t> _cancelled;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTL4CompilerDescriptor *)descriptor {
    self = [super init];
    if (!self || !device)
        return nil;
    _nvDevice = device;
    _label = [descriptor.label copy];
    _serializer = descriptor.pipelineDataSetSerializer;
    _compileQueue = dispatch_queue_create("com.lzhoang2801.nvmtl4.compiler", DISPATCH_QUEUE_CONCURRENT);
    return self;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (nullable id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer {
    return _serializer;
}

// Work that already runs finishes normally. Tasks still waiting report the cancellation.
- (void)cancel {
    ++_cancelled;
}

- (NVMTL4CompileContext)contextWithOptions:(nullable MTL4CompilerTaskOptions *)options {
    NSMutableArray<id<MTLBinaryArchive>> *archives = nil;
    for (id<MTL4Archive> archive in options.lookupArchives) {
        id object = nvmtlUnwrapProxy(archive);
        if (![object isKindOfClass:[NVMTL4Archive class]])
            continue;
        archives = archives ?: [NSMutableArray array];
        [archives addObject:static_cast<NVMTL4Archive *>(object).binaryArchive];
    }
    id serializer = nvmtlUnwrapProxy(_serializer);
    return {_nvDevice,
            archives,
            false,
            [serializer isKindOfClass:[NVMTL4PipelineDataSetSerializer class]] ? serializer : nil};
}

- (id<MTL4CompilerTask>)runTask:(void (^)(NSError *_Nullable cancelled))work {
    NVMTL4CompilerTask *task = [[NVMTL4CompilerTask alloc] initWithCompiler:self];
    const uint64_t cancelled = _cancelled;
    dispatch_async(_compileQueue, ^{
        @autoreleasepool {
            [task markCompiling];
            work(cancelled != self->_cancelled ? nvmtl4Error(9, @"The compiler cancelled this task") : nil);
            [task markFinished];
        }
    });
    return task;
}

- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                                              error:(NSError *_Nullable *_Nullable)error {
    if (!descriptor.source) {
        assignError(error, 5, @"The library descriptor has no source");
        return nil;
    }
    id<MTLLibrary> library = [_nvDevice newLibraryWithSource:descriptor.source options:descriptor.options error:error];
    if (descriptor.name)
        library.label = descriptor.name;
    return library;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library
                                              error:(NSError *_Nullable *_Nullable)error {
    return [_nvDevice newDynamicLibrary:library error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error {
    return [_nvDevice newDynamicLibraryWithURL:url error:error];
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                      compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                                    error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4ComputePipeline([self contextWithOptions:options], descriptor, nil, error);
}

- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                 dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)link
                      compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                                    error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4ComputePipeline([self contextWithOptions:options], descriptor, link, error);
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                     compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                                   error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4RenderPipeline([self contextWithOptions:options], [descriptor copy], nil, error);
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)link
                     compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                                   error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4RenderPipeline([self contextWithOptions:options], [descriptor copy], [link copy], error);
}

- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                pipeline:(id<MTLRenderPipelineState>)pipeline
                                                   error:(NSError *_Nullable *_Nullable)error {
    id source = nvmtlUnwrapProxy(pipeline);
    auto *state = [source isKindOfClass:[NVMTLRenderPipelineState class]]
                      ? static_cast<NVMTLRenderPipelineState *>(source)
                      : nil;
    MTL4PipelineDescriptor *merged = [state.mtl4Descriptor copy];
    if (!merged || [merged class] != [descriptor class]) {
        assignError(error, 4, @"Specialization needs a Metal 4 pipeline and a descriptor of the same class");
        return nil;
    }
    specializeColorAttachments(static_cast<MTL4RenderPipelineDescriptor *>(merged).colorAttachments,
                               static_cast<MTL4RenderPipelineDescriptor *>(descriptor).colorAttachments);
    return compileMTL4RenderPipeline([self contextWithOptions:nil], merged, state.mtl4Linking, error);
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                               compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                                                             error:(NSError *_Nullable *_Nullable)error {
    return compileMTL4BinaryFunction([self contextWithOptions:options], descriptor, error);
}

- (nullable id<MTL4MachineLearningPipelineState>)
    newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                            error:(NSError *_Nullable *_Nullable)error {
    (void)descriptor;
    assignError(error, 6, @"This device does not support machine learning pipelines");
    return nil;
}

#define NVMTL4_TASK(Handler, Result, Call)                                                                             \
    return [self runTask:^(NSError *cancelled) {                                                                       \
        NSError *error = cancelled;                                                                                    \
        Result result = cancelled ? nil : Call;                                                                        \
        if (Handler)                                                                                                   \
            Handler(result, result ? nil : error);                                                                     \
    }]

- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    MTL4LibraryDescriptor *source = [descriptor copy];
    NVMTL4_TASK(completionHandler, id<MTLLibrary>, [self newLibraryWithDescriptor:source error:&error]);
}

- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library
                        completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NVMTL4_TASK(completionHandler, id<MTLDynamicLibrary>, [self newDynamicLibrary:library error:&error]);
}

- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL *)url
                               completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NVMTL4_TASK(completionHandler, id<MTLDynamicLibrary>, [self newDynamicLibraryWithURL:url error:&error]);
}

- (id<MTL4CompilerTask>)
    newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                      compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                        completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    return [self newComputePipelineStateWithDescriptor:descriptor
                              dynamicLinkingDescriptor:nil
                                   compilerTaskOptions:options
                                     completionHandler:completionHandler];
}

- (id<MTL4CompilerTask>)
    newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                 dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)link
                      compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                        completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTL4ComputePipelineDescriptor *source = [descriptor copy];
    MTL4PipelineStageDynamicLinkingDescriptor *linking = [link copy];
    MTL4CompilerTaskOptions *lookup = [options copy];
    NVMTL4_TASK(completionHandler,
                id<MTLComputePipelineState>,
                [self newComputePipelineStateWithDescriptor:source
                                   dynamicLinkingDescriptor:linking
                                        compilerTaskOptions:lookup
                                                      error:&error]);
}

- (id<MTL4CompilerTask>)
    newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                     compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                       completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    return [self newRenderPipelineStateWithDescriptor:descriptor
                             dynamicLinkingDescriptor:nil
                                  compilerTaskOptions:options
                                    completionHandler:completionHandler];
}

- (id<MTL4CompilerTask>)
    newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)link
                     compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                       completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *source = [descriptor copy];
    MTL4RenderPipelineDynamicLinkingDescriptor *linking = [link copy];
    MTL4CompilerTaskOptions *lookup = [options copy];
    NVMTL4_TASK(completionHandler,
                id<MTLRenderPipelineState>,
                [self newRenderPipelineStateWithDescriptor:source
                                  dynamicLinkingDescriptor:linking
                                       compilerTaskOptions:lookup
                                                     error:&error]);
}

- (id<MTL4CompilerTask>)
    newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                pipeline:(id<MTLRenderPipelineState>)pipeline
                                       completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *source = [descriptor copy];
    NVMTL4_TASK(completionHandler,
                id<MTLRenderPipelineState>,
                [self newRenderPipelineStateBySpecializationWithDescriptor:source pipeline:pipeline error:&error]);
}

- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                    compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)options
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)completionHandler {
    MTL4BinaryFunctionDescriptor *source = [descriptor copy];
    MTL4CompilerTaskOptions *lookup = [options copy];
    NVMTL4_TASK(completionHandler,
                id<MTL4BinaryFunction>,
                [self newBinaryFunctionWithDescriptor:source compilerTaskOptions:lookup error:&error]);
}

- (id<MTL4CompilerTask>)
    newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                completionHandler:
                                    (MTL4NewMachineLearningPipelineStateCompletionHandler)completionHandler {
    NVMTL4_TASK(completionHandler,
                id<MTL4MachineLearningPipelineState>,
                [self newMachineLearningPipelineStateWithDescriptor:descriptor error:&error]);
}

#undef NVMTL4_TASK

@end

// ============================================================================
// MARK: - Recorded Command Ops & Encoders (Render + Unified Compute/Blit)
// ============================================================================

typedef void (^NVMTL4RenderOpBlock)(NVMTLRenderCommandEncoder *enc);
typedef void (^NVMTL4ComputeOpBlock)(NVMTLComputeCommandEncoder *enc);
typedef void (^NVMTL4BlitOpBlock)(NVMTLBlitCommandEncoder *enc);
typedef void (^NVMTL4CmdBufPassBlock)(NVMTLCommandBuffer *cb);

static void bindRenderSlot(NVMTLRenderCommandEncoder *enc,
                           MTLRenderStages stage,
                           NVMTL4Slot slot,
                           uint32_t index,
                           id object,
                           NSUInteger offset,
                           NSUInteger stride) {
#define NVMTL4_BIND(Stage)                                                                                             \
    if (slot == NVMTL4Slot::Texture)                                                                                   \
        [enc set##Stage##Texture:object atIndex:index];                                                                \
    else if (slot == NVMTL4Slot::Sampler)                                                                              \
        [enc set##Stage##SamplerState:object atIndex:index];                                                           \
    else if ([object isKindOfClass:[NVMTLVisibleFunctionTable class]])                                                 \
        [enc set##Stage##VisibleFunctionTable:object atBufferIndex:index];                                             \
    else                                                                                                               \
        [enc set##Stage##Buffer:object offset:offset atIndex:index]
    switch (stage) {
    case MTLRenderStageVertex:
        NVMTL4_BIND(Vertex);
        if (slot == NVMTL4Slot::Buffer)
            [enc setVertexStride:stride atIndex:index];
        break;
    case MTLRenderStageFragment:
        NVMTL4_BIND(Fragment);
        break;
    case MTLRenderStageObject:
        NVMTL4_BIND(Object);
        break;
    case MTLRenderStageMesh:
        NVMTL4_BIND(Mesh);
        break;
    default:
        break;
    }
#undef NVMTL4_BIND
}

static void bindComputeSlot(
    NVMTLComputeCommandEncoder *enc, NVMTL4Slot slot, uint32_t index, id object, NSUInteger offset) {
    if (slot == NVMTL4Slot::Texture)
        [enc setTexture:object atIndex:index];
    else if (slot == NVMTL4Slot::Sampler)
        [enc setSamplerState:object atIndex:index];
    else if ([object isKindOfClass:[NVMTLVisibleFunctionTable class]])
        [enc setVisibleFunctionTable:object atBufferIndex:index];
    else
        [enc setBuffer:object offset:offset atIndex:index];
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
        MTLRenderPassColorAttachmentDescriptor *src = nvmtl_existing_attachment(desc.colorAttachments, i);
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
    rp.rasterizationRateMap = desc.rasterizationRateMap;
    rp.visibilityResultType = desc.visibilityResultType;
    rp.supportColorAttachmentMapping = desc.supportColorAttachmentMapping;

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
- (nullable NVMTLBuffer *)bufferForAddress:(uint64_t)address offset:(NSUInteger *)offset purpose:(NSString *)purpose;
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
    BindSlot,
    Draw,
    DrawIndexed,
    DrawIndirect,
    DrawIndexedIndirect,
};

struct NVMTL4RenderOp {
    NVMTL4RenderOpKind kind;
    NVMTL4Slot slot;
    uint32_t slotIndex;
    MTLRenderStages stages;
    MTLPrimitiveType prim;
    MTLIndexType idxType;
    // The block, pipeline, bound object or index buffer, as the kind says.
    id object;
    NVMTLBuffer *indirect;
    NSUInteger indexOffset;
    NSUInteger indirectOffset;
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
    NVMTL4CommandBuffer *_cmdBuf;
    MTLRenderPassDescriptor *_rpDesc;
    NSString *_label;
    NSUInteger _tileWidth;
    NSUInteger _tileHeight;
    std::vector<NVMTL4RenderOp> _ops;
    NVMTL4RecordedSlots _recorded[4];
    __strong NVMTL4ArgumentTable *_vsTable;
    __strong NVMTL4ArgumentTable *_fsTable;
    __strong NVMTL4ArgumentTable *_objTable;
    __strong NVMTL4ArgumentTable *_meshTable;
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
        _ended = NO;
    }
    return self;
}

- (void)pushRenderBlock:(NVMTL4RenderOpBlock)blk {
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::Block;
    op.object = [blk copy];
    _ops.push_back(std::move(op));
}

- (nullable id<MTL4CommandBuffer>)commandBuffer { return _cmdBuf; }
- (nullable id<MTL4CommandAllocator>)commandAllocator { return _cmdBuf ? [_cmdBuf commandAllocator] : nil; }
- (NSUInteger)tileWidth { return _tileWidth; }
- (NSUInteger)tileHeight { return _tileHeight; }

- (void)setToolsDispatchBufferSPI:(uint64_t)gpuAddress atIndex:(NSUInteger)index stages:(MTLRenderStages)stages {
    NSUInteger offset = 0u;
    NVMTLBuffer *buffer = [_cmdBuf bufferForAddress:gpuAddress offset:&offset purpose:@"tools buffer"];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        if (stages & MTLRenderStageVertex)
            [enc setVertexBuffer:buffer offset:offset atIndex:index];
        if (stages & MTLRenderStageFragment)
            [enc setFragmentBuffer:buffer offset:offset atIndex:index];
        if (stages & MTLRenderStageObject)
            [enc setObjectBuffer:buffer offset:offset atIndex:index];
        if (stages & MTLRenderStageMesh)
            [enc setMeshBuffer:buffer offset:offset atIndex:index];
    }];
}
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode { (void)mode; }
- (void)setDepthClipModeSPI:(NSUInteger)mode { (void)mode; }

- (void)recordArgTablesBeforeDraw {
    auto record = [&](NVMTL4ArgumentTable *table, NVMTL4RecordedSlots &last, MTLRenderStages stage) {
        recordArgTable(
            table, last, [&](NVMTL4Slot slot, uint32_t index, id object, NSUInteger offset, NSUInteger stride) {
                NVMTL4RenderOp &op = _ops.emplace_back();
                op.kind = NVMTL4RenderOpKind::BindSlot;
                op.slot = slot;
                op.slotIndex = index;
                op.stages = stage;
                op.object = object;
                op.p0 = offset;
                op.p1 = stride;
            });
    };
    record(_vsTable, _recorded[0], MTLRenderStageVertex);
    record(_fsTable, _recorded[1], MTLRenderStageFragment);
    record(_objTable, _recorded[2], MTLRenderStageObject);
    record(_meshTable, _recorded[3], MTLRenderStageMesh);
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

- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping {
    if (!_rpDesc.supportColorAttachmentMapping) {
        [_cmdBuf recordError:@"The render pass does not support color attachment mapping"];
        return;
    }
    MTLLogicalToPhysicalColorAttachmentMap *map = [mapping copy];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) { [enc setColorAttachmentMap:map]; }];
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::SetPipeline;
    op.object = static_cast<id<MTLRenderPipelineState>>(nvmtlUnwrapProxy(pipelineState));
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
    [self recordArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::Draw;
    op.prim = primitiveType;
    op.p0 = vertexStart;
    op.p1 = vertexCount;
    op.p2 = instanceCount;
    op.p3 = baseInstance;
    _ops.push_back(std::move(op));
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
    [self recordArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::DrawIndexed;
    op.prim = primitiveType;
    op.idxType = indexType;
    op.object = [_cmdBuf bufferForAddress:indexBuffer offset:&op.indexOffset purpose:@"index buffer"];
    if (!op.object)
        return;
    op.p0 = indexCount;
    op.p1 = indexBufferLength;
    op.p2 = instanceCount;
    op.p3 = baseInstance;
    op.s0 = baseVertex;
    _ops.push_back(std::move(op));
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(MTLGPUAddress)indirectBuffer {
    [self recordArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::DrawIndirect;
    op.prim = primitiveType;
    op.indirect = [_cmdBuf bufferForAddress:indirectBuffer offset:&op.indirectOffset purpose:@"indirect draw buffer"];
    if (op.indirect)
        _ops.push_back(std::move(op));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
               indirectBuffer:(MTLGPUAddress)indirectBuffer {
    [self recordArgTablesBeforeDraw];
    NVMTL4RenderOp op {};
    op.kind = NVMTL4RenderOpKind::DrawIndexedIndirect;
    op.prim = primitiveType;
    op.idxType = indexType;
    op.object = [_cmdBuf bufferForAddress:indexBuffer offset:&op.indexOffset purpose:@"index buffer"];
    op.indirect = [_cmdBuf bufferForAddress:indirectBuffer offset:&op.indirectOffset purpose:@"indirect draw buffer"];
    op.p1 = indexBufferLength;
    if (op.object && op.indirect)
        _ops.push_back(std::move(op));
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange {
    [self recordArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
    }];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    NSUInteger offset = 0u;
    NVMTLBuffer *range = [_cmdBuf bufferForAddress:indirectRangeBuffer offset:&offset purpose:@"indirect range buffer"];
    if (!range)
        return;
    [self recordArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc executeCommandsInBuffer:indirectCommandBuffer indirectBuffer:range indirectBufferOffset:offset];
    }];
}
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self recordArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc drawMeshThreadgroups:threadgroupsPerGrid
      threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
        threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
    }];
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
  threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self recordArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc drawMeshThreads:threadsPerGrid
 threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
    }];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    NSUInteger offset = 0u;
    NVMTLBuffer *arguments = [_cmdBuf bufferForAddress:indirectBuffer offset:&offset purpose:@"indirect mesh buffer"];
    if (!arguments)
        return;
    [self recordArgTablesBeforeDraw];
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc drawMeshThreadgroupsWithIndirectBuffer:arguments
                               indirectBufferOffset:offset
                        threadsPerObjectThreadgroup:threadsPerObjectThreadgroup
                          threadsPerMeshThreadgroup:threadsPerMeshThreadgroup];
    }];
}
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile {
    (void)threadsPerTile;
    [_cmdBuf recordError:@"This GPU family has no tile shaders"];
}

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

- (void)pushBarrierWithScope:(MTLBarrierScope)scope after:(MTLStages)after before:(MTLStages)before {
    const MTLRenderStages afterSt = mapMTL4StagesToRenderStages(after, MTLRenderStageFragment);
    const MTLRenderStages beforeSt = mapMTL4StagesToRenderStages(before, MTLRenderStageVertex);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc memoryBarrierWithScope:scope afterStages:afterSt beforeStages:beforeSt];
    }];
}
// Queue barriers order this pass against other encoders. Their targets are complete once a pass ends, so publishing
// this one's in the middle would only copy contents that nothing may read yet.
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    [self pushBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                         after:afterQueueStages
                        before:beforeStages];
}
- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    [self pushBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                         after:afterStages
                        before:beforeQueueStages];
}
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    [self pushBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures | MTLBarrierScopeRenderTargets
                         after:afterEncoderStages
                        before:beforeEncoderStages];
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
    if (index >= heap.count) return;
    id<MTLCounterSampleBuffer> samples = heap.samples;
    const BOOL barrier = (granularity == MTL4TimestampGranularityPrecise);
    [self pushRenderBlock:^(NVMTLRenderCommandEncoder *enc) {
        [enc sampleCountersInBuffer:samples atSampleIndex:index withBarrier:barrier];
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
    NVMTL4CommandBuffer *cb = _cmdBuf;
    MTLRenderPassDescriptor *rp = _rpDesc;
    // Shared, so that copying the block does not copy the commands.
    const auto recording = std::make_shared<const std::vector<NVMTL4RenderOp>>(std::move(_ops));
    NSString *lbl = [_label copy];
    const uint64_t est = 256u + recording->size() * 64u;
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
            for (const NVMTL4RenderOp &op : *recording) {
                switch (op.kind) {
                case NVMTL4RenderOpKind::SetPipeline:
                    [enc setRenderPipelineState:op.object];
                    break;
                case NVMTL4RenderOpKind::BindSlot:
                    bindRenderSlot(enc, op.stages, op.slot, op.slotIndex, op.object, op.p0, op.p1);
                    break;
                case NVMTL4RenderOpKind::Draw:
                    [enc drawPrimitives:op.prim
                            vertexStart:op.p0
                            vertexCount:op.p1
                          instanceCount:op.p2
                           baseInstance:op.p3];
                    break;
                case NVMTL4RenderOpKind::DrawIndexed:
                    [enc drawIndexedPrimitives:op.prim
                                    indexCount:op.p0
                                     indexType:op.idxType
                                   indexBuffer:op.object
                             indexBufferOffset:op.indexOffset
                                 instanceCount:op.p2
                                    baseVertex:op.s0
                                  baseInstance:op.p3];
                    break;
                case NVMTL4RenderOpKind::DrawIndirect:
                    [enc drawPrimitives:op.prim indirectBuffer:op.indirect indirectBufferOffset:op.indirectOffset];
                    break;
                case NVMTL4RenderOpKind::DrawIndexedIndirect:
                    [enc drawIndexedPrimitives:op.prim
                                     indexType:op.idxType
                                   indexBuffer:op.object
                             indexBufferOffset:op.indexOffset
                                indirectBuffer:op.indirect
                          indirectBufferOffset:op.indirectOffset];
                    break;
                case NVMTL4RenderOpKind::Block:
                    if (op.object) static_cast<NVMTL4RenderOpBlock>(op.object)(enc);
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
}

@end

// ============================================================================
// MARK: - NVMTL4ComputeCommandEncoder (Unified Compute + Blit + Tensor Copy)
// ============================================================================

enum class NVMTL4UnifiedSubKind : uint8_t {
    ComputeBlock = 0,
    BlitBlock = 1,
    ComputeSetPipeline,
    ComputeBindSlot,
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
    NVMTL4Slot slot;
    id object;
    uint32_t tgIndex;
    uint32_t tgLength;
    NVMTLBuffer *buffer;
    NSUInteger offset;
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
    NVMTL4CommandBuffer *_cmdBuf;
    NSString *_label;
    std::vector<NVMTL4UnifiedOp> _ops;
    NVMTL4RecordedSlots _recorded;
    __strong id<MTLComputePipelineState> _currentPipeline;
    __strong NVMTL4ArgumentTable *_currentArgTable;
    __strong id<MTLComputePipelineState> _snapPipeline;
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
        _snapPipeline = nil;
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
    _recorded.reset();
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
    const bool appliedArgTable = recordArgTable(
        _currentArgTable, _recorded, [&](NVMTL4Slot slot, uint32_t index, id object, NSUInteger offset, NSUInteger) {
            NVMTL4UnifiedOp &op = _ops.emplace_back();
            op.kind = NVMTL4UnifiedSubKind::ComputeBindSlot;
            op.slot = slot;
            op.tgIndex = index;
            op.object = object;
            op.offset = offset;
        });
    if (_toolsBufMask != 0u && (_snapToolsGen != _toolsGen || appliedArgTable)) {
        _snapToolsGen = _toolsGen;
        uint32_t tm = _toolsBufMask;
        while (tm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(tm));
            tm &= tm - 1u;
            NVMTL4UnifiedOp op {};
            op.kind = NVMTL4UnifiedSubKind::ComputeSetToolsBuf;
            op.tgIndex = i;
            op.buffer = [_cmdBuf bufferForAddress:_toolsBufAddresses[i] offset:&op.offset purpose:@"tools buffer"];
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
    op.buffer = [_cmdBuf bufferForAddress:indirectBuffer offset:&op.offset purpose:@"indirect dispatch buffer"];
    op.size1 = threadsPerThreadgroup;
    if (op.buffer)
        _ops.push_back(op);
}

- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer {
    NSUInteger offset = 0u;
    NVMTLBuffer *buffer = [_cmdBuf bufferForAddress:indirectBuffer offset:&offset purpose:@"indirect dispatch buffer"];
    if (!buffer)
        return;
    [self snapshotComputeStateBeforeDispatch];
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) {
        [enc dispatchThreadsWithIndirectBuffer:buffer indirectBufferOffset:offset];
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange {
    [self snapshotComputeStateBeforeDispatch];
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) {
        [enc executeCommandsInBuffer:indirectCommandBuffer withRange:executionRange];
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(MTLGPUAddress)indirectRangeBuffer {
    NSUInteger offset = 0u;
    NVMTLBuffer *range = [_cmdBuf bufferForAddress:indirectRangeBuffer offset:&offset purpose:@"indirect range buffer"];
    if (!range)
        return;
    [self snapshotComputeStateBeforeDispatch];
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) {
        [enc executeCommandsInBuffer:indirectCommandbuffer indirectBuffer:range indirectBufferOffset:offset];
    }];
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
    id srcUnwrapped = nvmtlUnwrapProxy(sourceTensor);
    id dstUnwrapped = nvmtlUnwrapProxy(destinationTensor);
    if (![srcUnwrapped isKindOfClass:[NVMTLTensor class]] || ![dstUnwrapped isKindOfClass:[NVMTLTensor class]]) {
        [_cmdBuf recordError:@"Tensor copy needs two tensors of this device"];
        return;
    }
    auto *srcT = static_cast<NVMTLTensor *>(srcUnwrapped);
    auto *dstT = static_cast<NVMTLTensor *>(dstUnwrapped);
    if (srcT.rankValue != dstT.rankValue || srcT.elemBits != dstT.elemBits || srcT.elemBits < 8u) {
        [_cmdBuf recordError:@"Tensor copy needs matching ranks and byte-sized elements of equal size"];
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
        if (destinationDimensions && [destinationDimensions extentAtDimensionIndex:d] != ext) {
            [_cmdBuf recordError:@"Tensor copy cannot reshape between slices of different dimensions"];
            return;
        }
        if (so < 0 || dOrig < 0 || ext <= 0 || so + ext > srcT.dimsArray[d] || dOrig + ext > dstT.dimsArray[d]) {
            [_cmdBuf recordError:@"Tensor copy exceeds the source or destination extents"];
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
        [bl fillBuffer:unwrapped range:range pattern4:pattern4];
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

// The device reports supportsRaytracing = NO.
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    [_cmdBuf recordError:@"This device does not support ray tracing"];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    [_cmdBuf recordError:@"This device does not support ray tracing"];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer
                           options:(MTLAccelerationStructureRefitOptions)options {
    [_cmdBuf recordError:@"This device does not support ray tracing"];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    [_cmdBuf recordError:@"This device does not support ray tracing"];
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(MTL4BufferRange)buffer {
    [_cmdBuf recordError:@"This device does not support ray tracing"];
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    [_cmdBuf recordError:@"This device does not support ray tracing"];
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
    if (index >= heap.count) return;
    id<MTLCounterSampleBuffer> samples = heap.samples;
    const BOOL barrier = (granularity == MTL4TimestampGranularityPrecise);
    [self pushCompute:^(NVMTLComputeCommandEncoder *enc) {
        [enc sampleCountersInBuffer:samples atSampleIndex:index withBarrier:barrier];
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
    NVMTL4CommandBuffer *cb = _cmdBuf;
    // Shared, so that copying the block does not copy the commands.
    const auto recording = std::make_shared<const std::vector<NVMTL4UnifiedOp>>(std::move(_ops));
    NSString *lbl = [_label copy];
    const uint64_t est = 256u + recording->size() * 64u;
    if (cb) {
        [cb appendPassBlock:^(NVMTLCommandBuffer *backingCb) {
            NVMTLComputeCommandEncoder *compEnc = nil;
            NVMTLBlitCommandEncoder *blitEnc = nil;
            auto closeActive = [&]() {
                if (compEnc) {
                    [compEnc endEncoding];
                    compEnc = nil;
                }
                if (blitEnc) {
                    [blitEnc endEncoding];
                    blitEnc = nil;
                }
            };
            for (const NVMTL4UnifiedOp &op : *recording) {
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
                    case NVMTL4UnifiedSubKind::ComputeBindSlot:
                        bindComputeSlot(compEnc, op.slot, static_cast<uint32_t>(op.tgIndex), op.object, op.offset);
                        break;
                    case NVMTL4UnifiedSubKind::ComputeSetToolsBuf:
                        [compEnc setBuffer:op.buffer offset:op.offset atIndex:op.tgIndex];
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
                        [compEnc dispatchThreadgroupsWithIndirectBuffer:op.buffer
                                                   indirectBufferOffset:op.offset
                                                  threadsPerThreadgroup:op.size1];
                        break;
                    case NVMTL4UnifiedSubKind::ComputeBarrier:
                        [compEnc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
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

- (nullable NVMTLBuffer *)bufferForAddress:(uint64_t)address offset:(NSUInteger *)offset purpose:(NSString *)purpose {
    NVMTLBuffer *buffer = address ? [_nvDevice bufferForGpuAddress:address offset:offset] : nil;
    if (!buffer)
        [self recordError:[NSString stringWithFormat:@"No buffer contains the %@ address 0x%llx", purpose, address]];
    return buffer;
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
    [self recordError:@"This device does not support machine learning encoders"];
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
    if (index >= heap.count) return;
    id<MTLCounterSampleBuffer> samples = heap.samples;
    [self appendPassBlock:^(NVMTLCommandBuffer *cb) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit sampleCountersInBuffer:samples atSampleIndex:index withBarrier:YES];
        [blit endEncoding];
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
    NSUInteger offset = 0u;
    NVMTLBuffer *destination = [self bufferForAddress:bufferRange.bufferAddress
                                               offset:&offset
                                              purpose:@"counter destination"];
    if (!destination) return;
    id<MTLCounterSampleBuffer> samples = heap.samples;
    [self appendPassBlock:^(NVMTLCommandBuffer *cb) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (fenceToWait) [blit waitForFence:fenceToWait];
        [blit resolveCounters:samples
                      inRange:range
            destinationBuffer:static_cast<id<MTLBuffer>>(destination)
            destinationOffset:offset];
        if (fenceToUpdate) [blit updateFence:fenceToUpdate];
        [blit endEncoding];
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
    // Metal 4 queues have no limit on pending work. With one, a thread that commits past it would block before it can
    // signal the event that the queue waits for.
    id<MTLCommandQueue> q = [device newCommandQueueWithMaxCommandBufferCount:INT32_MAX];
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
            NSError *err = nvmtl4CommitError(completedCb.error);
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
        ((void (*)(id, SEL, id))objc_msgSend)(drawable, sigSel, self);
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
        ((void (*)(id, SEL, id))objc_msgSend)(drawable, waitSel, self);
    }
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet {
    id unwrapped = nvmtlUnwrapProxy(residencySet);
    if (!unwrapped) return;
    std::lock_guard<std::mutex> lock(_queueLock);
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
// MARK: - NVMTL4TextureViewPool
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4TextureViewPool : NSObject <MTLTextureViewPool>
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLResourceViewPoolDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
@end

// Owns consecutive descriptors, so that a shader can index the views from baseResourceID.
@implementation NVMTL4TextureViewPool {
    NVMTLDevice *_nvDevice;
    NSString *_label;
    uint32_t _firstSlot;
    std::vector<NVMTLTexture *> _views;
    std::mutex _lock;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLResourceViewPoolDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error {
    self = [super init];
    if (!self)
        return nil;
    const NSUInteger count = descriptor.resourceViewCount;
    _firstSlot = count <= UINT32_MAX ? [device allocTicSlots:static_cast<uint32_t>(count)] : 0u;
    if (!_firstSlot) {
        assignError(error, 10, @"The device has no room for that many texture views");
        return nil;
    }
    _nvDevice = device;
    _label = [descriptor.label copy];
    _views.resize(count);
    return self;
}

- (void)dealloc {
    for (size_t i = 0u; i < _views.size(); ++i) {
        [self forgetView:i];
        [_nvDevice freeTicSlot:_firstSlot + static_cast<uint32_t>(i)];
    }
}

- (void)forgetView:(size_t)index {
    if (NVMTLTexture *view = _views[index])
        [_nvDevice unregisterDescriptorHandle:[view textureHandleForSlot:_firstSlot + static_cast<uint32_t>(index)]];
    _views[index] = nil;
}

- (id<MTLDevice>)device {
    return static_cast<id<MTLDevice>>(_nvDevice);
}
- (nullable NSString *)label {
    return _label;
}
- (NSUInteger)resourceViewCount {
    return _views.size();
}
- (MTLResourceID)baseResourceID {
    return {_firstSlot};
}

- (MTLResourceID)setTextureView:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    id object = nvmtlUnwrapProxy(texture);
    std::lock_guard<std::mutex> lock(_lock);
    if (index >= _views.size() || ![object isKindOfClass:[NVMTLTexture class]])
        return {};
    NVMTLTexture *view = object;
    const uint32_t slot = _firstSlot + static_cast<uint32_t>(index);
    const uint32_t handle = [view textureHandleForSlot:slot];
    [self forgetView:index];
    _views[index] = view;
    [_nvDevice copyTicSlot:view.shaderTextureHandle & NV_TEXTURE_HANDLE_TIC_MASK toSlot:slot];
    [_nvDevice registerDescriptorObject:view handle:handle];
    return {handle};
}

- (MTLResourceID)setTextureView:(id<MTLTexture>)texture
                     descriptor:(MTLTextureViewDescriptor *)descriptor
                        atIndex:(NSUInteger)index {
    return [self setTextureView:[texture newTextureViewWithDescriptor:descriptor] atIndex:index];
}

- (MTLResourceID)setTextureViewFromBuffer:(id<MTLBuffer>)buffer
                               descriptor:(MTLTextureDescriptor *)descriptor
                                   offset:(NSUInteger)offset
                              bytesPerRow:(NSUInteger)bytesPerRow
                                  atIndex:(NSUInteger)index {
    return [self setTextureView:[buffer newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow]
                        atIndex:index];
}

- (MTLResourceID)copyResourceViewsFromPool:(id<MTLResourceViewPool>)sourcePool
                               sourceRange:(NSRange)sourceRange
                          destinationIndex:(NSUInteger)destinationIndex {
    id object = nvmtlUnwrapProxy(sourcePool);
    if (![object isKindOfClass:[NVMTL4TextureViewPool class]] || !sourceRange.length)
        return {};
    auto *source = static_cast<NVMTL4TextureViewPool *>(object);
    std::vector<NVMTLTexture *> views;
    {
        std::lock_guard<std::mutex> lock(source->_lock);
        if (sourceRange.location > source->_views.size() ||
            sourceRange.length > source->_views.size() - sourceRange.location)
            return {};
        const auto first = source->_views.begin() + static_cast<ptrdiff_t>(sourceRange.location);
        views.assign(first, first + static_cast<ptrdiff_t>(sourceRange.length));
    }
    if (destinationIndex > _views.size() || views.size() > _views.size() - destinationIndex)
        return {};
    MTLResourceID result {};
    for (size_t i = 0u; i < views.size(); ++i) {
        const MTLResourceID identifier =
            [self setTextureView:static_cast<id<MTLTexture>>(views[i]) atIndex:destinationIndex + i];
        if (!i)
            result = identifier;
    }
    return result;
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
    return [[NVMTL4Compiler alloc] initWithDevice:device descriptor:descriptor];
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

id<MTLTextureViewPool> _Nullable NVMTL4CreateTextureViewPool(NVMTLDevice *device,
                                                             MTLResourceViewPoolDescriptor *descriptor,
                                                             NSError *_Nullable *_Nullable error) {
    if (@available(macOS 26.0, *)) {
    } else {
        if (error) {
            *error = nvmtlMacOS26RequiredError();
        }
        return nil;
    }
    return [[NVMTL4TextureViewPool alloc] initWithDevice:device descriptor:descriptor error:error];
}

id<MTLFunctionHandle> _Nullable NVMTL4FunctionHandleForBinaryFunction(NVMTLDevice *device,
                                                                      id<MTL4BinaryFunction> function) {
    if (@available(macOS 26.0, *)) {
    } else {
        return nil;
    }
    return [device functionHandleWithFunction:NVMTL4UnderlyingFunction(function)];
}

#pragma clang diagnostic pop

#endif
