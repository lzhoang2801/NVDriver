//
// nvmtl_internal.hpp
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_INTERNAL_HPP
#define NVMTL_INTERNAL_HPP

#import "nvmtl_private_abi.hpp"
#include "nvmtl/nvmtl_hw.h"
#include "nvair2nir/nvair2nir.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

@class NVMTLDevice;
@class NVMTLBuffer;
@class NVMTLTexture;
@class NVMTLSamplerState;
@class NVMTLDepthStencilState;
@class NVMTLHeap;
@class NVMTLResidencySet;
@class NVMTLFence;
@class NVMTLCounter;
@class NVMTLCounterSet;
@class NVMTLCounterSampleBuffer;
@class NVMTLArgumentEncoder;
@class NVMTLIndirectArgumentBufferLayout;
@class NVMTLIndirectCommandBuffer;
@class NVMTLIndirectComputeCommand;
@class NVMTLIndirectRenderCommand;
@class NVMTLFunctionHandle;
@class NVMTLVisibleFunctionTable;
@class NVMTLDynamicLibrary;
@class NVMTLLibrary;
@class NVMTLFunction;
@class NVMTLRenderPipelineState;
@class NVMTLComputePipelineState;
@class NVMTLBinaryArchive;
@class NVMTLPipelineLibrary;
@class NVMTLCompiler;
@class NVMTLCommandQueue;
@class NVMTLCommandBuffer;
@class NVMTLRenderCommandEncoder;
@class NVMTLParallelRenderCommandEncoder;
@class NVMTLComputeCommandEncoder;
@class NVMTLBlitCommandEncoder;

static inline uint32_t nvmtlSamplerHandle(uint32_t slot) { return slot << NV_TEXTURE_HANDLE_TIC_BITS; }

static inline void nvmtlSampleMasks(uint32_t (&masks)[NV_ROOT_CBUF_SAMPLE_MASK_WORDS], bool perSample) {
    // Each word packs the 16-bit coverage masks for two consecutive samples.
    constexpr uint32_t kFirstPair = 1u | (2u << 16);
    for (unsigned i = 0; i < NV_ROOT_CBUF_SAMPLE_MASK_WORDS; ++i)
        masks[i] = perSample ? kFirstPair << (2u * i) : UINT32_MAX;
}

static constexpr uint32_t kNVMTLPageBytes = 4096;
static constexpr uint32_t kNVMTLSlabAlignment = 256;
static constexpr uint32_t kNVMTLSlabMask = kNVMTLSlabAlignment - 1;
static constexpr size_t kNVMTLCacheKeyBytes = sizeof(NVAirShaderResult::cache_key);

static constexpr uint32_t kNVMTLResAccessWrite = 0x1u;
static constexpr uint32_t kNVMTLResAccessRead = 0x2u;
static constexpr uint32_t kNVMTLResAccessReadWrite = 0x3u;
static constexpr uint32_t kNVMTLDepthAttachment = 1u << 2;

struct NVMTLVaRange {
    uint64_t start;
    uint64_t end;
};

struct NVMTLRangeSet {
    static constexpr uint32_t kCapacity = 64u;
    NVMTLVaRange ranges[kCapacity];
    uint32_t count = 0u;

    bool empty() const { return count == 0u; }
    void clear() { count = 0u; }

    bool appendUnique(const NVMTLVaRange *src, uint32_t n) {
        for (uint32_t i = 0u; i < n; ++i) {
            const uint64_t s = src[i].start;
            const uint64_t e = src[i].end;
            bool dup = false;
            for (uint32_t j = 0u; j < count; ++j) {
                if (ranges[j].start <= s && ranges[j].end >= e) {
                    dup = true;
                    break;
                }
                if (s <= ranges[j].start && e >= ranges[j].end) {
                    ranges[j].start = s;
                    ranges[j].end = e;
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            if (count >= kCapacity) {
                count = 0u;
                return false;
            }
            ranges[count++] = src[i];
        }
        return true;
    }

    bool overlapsSpan(const NVMTLVaRange *b, uint32_t nb) const {
        if (count == 0u || nb == 0u || !b) {
            return false;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t a0 = ranges[i].start;
            const uint64_t a1 = ranges[i].end;
            for (uint32_t j = 0u; j < nb; ++j) {
                if (a0 < b[j].end && b[j].start < a1) {
                    return true;
                }
            }
        }
        return false;
    }

    bool overlapsSet(const NVMTLRangeSet &other) const { return overlapsSpan(other.ranges, other.count); }
};

struct NVMTLComputeBindingSummary {
    uint8_t bufAcc[NV_ROOT_CBUF_MAX_BUFFERS];
    uint8_t texAcc[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t activeBufMask;
    uint64_t activeTexMask[2];
    uint32_t tgBindMask;
    uint32_t numBindings;
    bool hasIndirectArgBuf;
};

struct NVMTLComputeHazardState {
    NVMTLRangeSet writtenBufRanges;
    NVMTLRangeSet readBufRanges;
    NVMTLRangeSet writtenTexRanges;
    NVMTLRangeSet readTexRanges;
    NVMTLRangeSet dirtyConstBufRanges;
    bool hasDispatched = false;
    bool anyUnknownWrite = false;
    bool wroteAnyTex = false;
    bool dirtyConstUnknown = false;
    bool needsVisibility = false;
#ifdef DEBUG
    bool captureBarriers = false;
    uint32_t disjointDispatches = 0;
    uint32_t executionWaits = 0;
    uint32_t visibilityFlushes = 0;
    uint32_t constantInvalidations = 0;
#endif

    void resetAfterBarrier(bool invalidatedConst) {
        writtenBufRanges.clear();
        readBufRanges.clear();
        writtenTexRanges.clear();
        readTexRanges.clear();
        needsVisibility = false;
        hasDispatched = false;
        anyUnknownWrite = false;
        wroteAnyTex = false;
        if (invalidatedConst) {
            dirtyConstBufRanges.clear();
            dirtyConstUnknown = false;
        }
    }

    void resetAll() { resetAfterBarrier(true); }
};

struct NVMTLShaderCodeSlice {
    __unsafe_unretained NVMTLBuffer *backingBuffer;
    uint64_t gpuVa;
    uint64_t gsHdrGpuVa;
    uint64_t rodataGpuVa;
    uint32_t totalSize;
    uint8_t numGprs;
    uint32_t smemSize;
    uint16_t localSize[3];
    bool valid;
};

struct NVMTLGpuSlabAlloc {
    uint64_t gpuVa;
    void *cpuPtr;
    size_t size;
    bool valid;
};

struct NVMTLRenderTemplateRecord {
    uint64_t gpuVa;
    uint32_t slmBytesPerLane;
    uint32_t crsBytesPerWarp;
};

struct NVMTLRenderTemplateSnapshot {
    std::vector<NVMTLRenderTemplateRecord> records;
    NSArray<NVMTLBuffer *> *templates;
    NSArray<NVMTLBuffer *> *shaders;

    // Published templates live for the device lifetime, so the append count is the generation.
    size_t generation() const { return records.size(); }
};

// Native submission can synchronously trigger another commit. Only submitters wait for forwarding.
struct NVMTLFenceOrder {
    std::mutex commits;
    std::mutex submissions;
    std::condition_variable forwarded;
};

@interface NVMTLDevice : MTLIOAccelDevice
- (NVMTLFenceOrder &)fenceOrder;

@property(nonatomic, readonly) const NVMTLDeviceInfo *hwInfo;
@property(nonatomic, readonly) NVAirCompiler *airCompiler;
@property(nonatomic, readonly) uint32_t qmdSizeBytes;
@property(nonatomic, readonly) const char *shaderCacheDir;
- (BOOL)emitChannelInit:(NVMTLPushBuf *)pb computeOnly:(BOOL)computeOnly;
@property(nonatomic, readonly) uint64_t zeroPageGpuVa;
@property(nonatomic, readonly) uint64_t shaderSlabGeneration;
@property(nonatomic, readonly) uint64_t ticPoolGeneration;
@property(nonatomic, readonly) uint64_t tscPoolGeneration;
@property(nonatomic, readonly) uint64_t channelResetGeneration;
@property(nonatomic, readonly) uint64_t liveChannelResetGeneration;
@property(nonatomic, readonly) uint64_t bar1WcRingCap;
- (BOOL)reserveBar1Bytes:(uint64_t)bytes;
- (void)releaseBar1Bytes:(uint64_t)bytes;
@property(nonatomic, readonly) BOOL compressionSupported;
@property(nonatomic, readonly) uint32_t linearClampTscSlot;

- (BOOL)ensureDirtyRingReady;
- (void)notifyDirtyBufferRangeForResource:(MTLIOAccelResource *)resource
                                   offset:(uint64_t)offset
                                   length:(uint64_t)length;
- (void)notifyDirtyFaceLevelsForResource:(MTLIOAccelResource *)resource
                                    face:(uint32_t)face
                               levelMask:(uint32_t)levelMask;
- (void)notifyDirtyVendorCommandForResource:(MTLIOAccelResource *)resource
                                     opcode:(uint32_t)opcode
                                    payload:(uint64_t)payload;
- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic cubeFaces:(const NVMTLTicDesc *_Nullable)faces;
- (void)updateTicSlot:(uint32_t)slot descriptor:(const NVMTLTicDesc *)tic;
- (void)freeTicSlot:(uint32_t)slot;
- (uint32_t)allocTicSlots:(uint32_t)count;
- (void)copyTicSlot:(uint32_t)source toSlot:(uint32_t)target;
- (uint32_t)allocTscSlotWithDescriptor:(const NVMTLTscDesc *)tsc;
- (void)freeTscSlot:(uint32_t)slot;
// Metal 4 binds by GPU address and resource ID, so the device maps them back to live objects.
- (void)registerBuffer:(NVMTLBuffer *)buffer address:(uint64_t)address;
- (void)unregisterBuffer:(const void *)buffer address:(uint64_t)address;
- (nullable NVMTLBuffer *)bufferForGpuAddress:(uint64_t)address offset:(NSUInteger *)offset;
- (void)registerDescriptorObject:(id)object handle:(uint32_t)handle;
- (void)unregisterDescriptorHandle:(uint32_t)handle;
- (nullable id)descriptorObjectForHandle:(uint32_t)handle;
- (uint32_t)allocateInlineSamplerHandle:(const NVAirInlineSampler *)desc;
- (uint32_t)resolveClampedSamplerHandle:(nullable id<MTLSamplerState>)sampler
                            lodMinClamp:(float)lodMin
                            lodMaxClamp:(float)lodMax
                          transientSlot:(uint32_t *)transientSlot;
- (BOOL)allocFenceSemSlot:(uint32_t *)outSlot
                    gpuVa:(uint64_t *)outVa
            backingBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuf;
- (void)freeFenceSemSlot:(uint32_t)slot;
- (BOOL)syncVramIOSurfaceTexture:(NVMTLTexture *)tex toSysmem:(BOOL)toSysmem;
- (void)getDefaultSamplePositions:(MTLSamplePosition *)positions count:(NSUInteger)count;

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result includeSph:(BOOL)includeSph;
- (NVMTLShaderCodeSlice)builtinShaderSlice:(NVAirBuiltinShader)kind;
- (const NVAirShaderResult *_Nullable)builtinIndirectDispatchPrepResult;
- (const NVAirShaderResult *_Nullable)builtinIcbComputePrepResult;
- (const NVAirShaderResult *_Nullable)builtinIcbRenderPrepResult;
- (const NVAirShaderResult *_Nullable)builtinBufferCopyResult;
- (const NVAirShaderResult *_Nullable)builtinBufferFillResult;

- (NVMTLGpuSlabAlloc)allocPersistentGpuBytes:(size_t)size align:(size_t)align;
- (uint64_t)publishComputeTemplate:(const NVAirIcbComputeTemplate *)data shader:(const NVAirShaderResult *)shader;
- (void)trackComputeTemplates:(NVMTLCommandBuffer *)commandBuffer;
- (nullable NVMTLBuffer *)publishRenderTemplate:(NVMTLRenderTemplateRecord)record NS_RETURNS_RETAINED;
- (NVMTLRenderTemplateSnapshot)renderTemplateSnapshot;

- (nullable NVMTLBuffer *)acquireTransientSlabMinBytes:(size_t)minBytes NS_RETURNS_RETAINED;
- (void)recycleTransientSlab:(nullable NVMTLBuffer *)slab;
- (void)recycleTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs;
- (void)commandBufferDidCommit;
- (void)commandBufferDidComplete;
- (nullable NVMTLBuffer *)descriptorBuffer;
- (NVMTLIndirectArgumentBufferCapabilities)indirectArgumentBufferCapabilities;
- (nullable id)indirectArgumentBufferDecodingData;
- (void)setIndirectArgumentBufferDecodingData:(nullable id)data;
- (nullable id)newIndirectArgumentBufferLayoutWithStructType:(MTLStructType *)structType;
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithLayout:(id)layout;
- (nullable id<MTLArgumentEncoder>)newIndirectArgumentEncoderWithLayout:(id)layout;

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (nullable id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                                      length:(NSUInteger)length
                                     options:(MTLResourceOptions)options;
- (nullable id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                            length:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                       deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable id<MTLBuffer>)newBufferWithDescriptor:(MTLBufferDescriptor *)descriptor;
- (nullable id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             buffer:(id<MTLBuffer>)buffer
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow;
- (nullable id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor;
- (nullable id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor;
- (nullable id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor;
- (nullable id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc
                                                        error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(15.0));
- (nullable id<MTLFence>)newFence;
- (nullable id)targetDeviceArchitecture;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLDynamicLibrary>)newDynamicLibraryFromURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url
                                                   options:(NSUInteger)options
                                                     error:(NSError *_Nullable *_Nullable)error;
- (nullable NSArray<id<MTLCounterSet>> *)counterSets;
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint;
- (nullable id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:
                                           (MTLCounterSampleBufferDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error;
- (uint64_t)queryTimestampFrequency;
- (void)sampleTimestamps:(MTLTimestamp *)cpuTimestamp gpuTimestamp:(MTLTimestamp *)gpuTimestamp;
- (BOOL)fillPrivateBuffer:(NVMTLBuffer *)dstBuffer value:(uint8_t)value length:(NSUInteger)length;
- (nullable id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                          error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                                        options:(NSUInteger)options
                                                          error:(NSError *_Nullable *_Nullable)error;
- (nullable id)newPipelineLibraryWithFilePath:(NSString *)filepath error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLCommandQueue>)newCommandQueue;
- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor
    API_AVAILABLE(macos(15.0));

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                      error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                 options:(MTLPipelineOption)options
                              reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                   error:(NSError *_Nullable *_Nullable)error;
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler;
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:
                               (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler;
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:
                                           (MTLMeshRenderPipelineDescriptor *)descriptor
                                                                          error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                                  reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                                       error:(NSError *_Nullable *_Nullable)error;
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler;
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:
                                   (MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler;
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                      error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                options:(MTLPipelineOption)options
                             reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                                        error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                  options:(MTLPipelineOption)options
                               reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                                    error:(NSError *_Nullable *_Nullable)error;
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler;
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:
                              (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler;
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler;
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:
                                (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler;

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily;
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount;
- (NSUInteger)maxThreadgroupMemoryLength;
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc;
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount;
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
                          sparsePageSize:(MTLSparsePageSize)sparsePageSize API_AVAILABLE(macos(13.0));
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet;
#pragma clang diagnostic pop

@end

@interface NVMTLBuffer : MTLIOAccelBuffer
@property(nonatomic, readonly) BOOL hasExternalBacking;
@property(nonatomic, readonly) BOOL isVramBacked;
@property(nonatomic, readonly) BOOL isDualBackedManaged;
@property(nonatomic, readonly) BOOL isBar1Vram;
@property(nonatomic, readonly, nullable) NVMTLHeap *parentHeap;
@property(nonatomic, readonly) NSUInteger heapOffset;
@property(nonatomic, readonly, nullable) const NVSharedStatusPage *statusPagePtr;

- (nullable instancetype)initStatusPageWithDevice:(NVMTLDevice *)device;
- (nullable instancetype)initBar1VramWithDevice:(NVMTLDevice *)device length:(NSUInteger)length;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                  bytes:(nullable const void *)bytes
                                 noCopy:(BOOL)noCopy
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device iosurface:(IOSurfaceRef)iosurface;
- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked;
- (void)markDirtyRange:(NSRange)range;
// Set on the storage of a function table so an address can be traced back to its table.
@property(nonatomic, weak, nullable) NVMTLVisibleFunctionTable *functionTable;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow;
@end

struct NVMTLLinearShadowLayout {
    uint32_t bpp;
    uint32_t mip_levels;
    uint32_t array_len;
    uint8_t block_width;
    uint8_t block_height;
    bool is_3d;
    uint64_t slice_stride_bytes;
    uint64_t total_bytes;
    uint64_t level_offset_bytes[NVMTL_MAX_MIP_LEVELS];
    uint32_t level_row_pitch[NVMTL_MAX_MIP_LEVELS];
    uint32_t level_slice_stride_bytes[NVMTL_MAX_MIP_LEVELS];
    uint16_t level_width_el[NVMTL_MAX_MIP_LEVELS];
    uint16_t level_height_el[NVMTL_MAX_MIP_LEVELS];
    uint16_t level_depth_el[NVMTL_MAX_MIP_LEVELS];
};

@interface NVMTLTexture : MTLIOAccelTexture
@property(nonatomic, readonly) const NVMTLTextureLayout *hwLayout;
@property(nonatomic, readonly) const NVMTLLinearShadowLayout *linearShadowLayout;
@property(nonatomic, readonly) BOOL usesLinearShadow;
@property(nonatomic, readonly) uint32_t shaderTextureHandle;
@property(nonatomic, readonly) uint32_t storageTextureHandle;
@property(nonatomic, readonly) uint32_t ticBaseLevel;
@property(nonatomic, readonly) uint32_t ticBaseSlice;
@property(nonatomic, readonly) uint32_t ticSliceCount;
@property(nonatomic, readonly) MTLTextureSwizzleChannels ticSwizzle;
@property(nonatomic, readonly, nullable) IOSurfaceRef surfaceRef;
@property(nonatomic, readonly) uint64_t textureGpuVa;
@property(nonatomic, readonly) BOOL isVramBacked;
@property(nonatomic, readonly) BOOL isDualBackedManaged;
@property(nonatomic, readonly) BOOL compressionCandidate;
- (BOOL)verifyCompressedKind:(uint32_t)kind;
- (void)invalidateCompressedKind;
- (nullable NVMTLBuffer *)zcullMetadataForLayout:(const NVMTLZcullLayout &)layout;
@property(nonatomic, readonly, nullable) NVMTLHeap *parentHeap;
@property(nonatomic, readonly) NSUInteger heapOffset;
@property(nonatomic, readonly) NVMTLTexture *rootTexture;
@property(nonatomic, readonly, nullable) void *mappedCpuBase;
@property(nonatomic, readonly, nullable) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly, nullable) NVMTLTexture *parentTexture;

+ (nullable instancetype)newTextureWithDevice:(NVMTLDevice *)device descriptor:(MTLTextureDescriptor *)descriptor;
+ (nullable instancetype)newTextureWithDevice:(NVMTLDevice *)device
                                   descriptor:(MTLTextureDescriptor *)descriptor
                                    iosurface:(IOSurfaceRef)iosurface
                                        plane:(NSUInteger)plane;
- (nullable instancetype)initTiledWithBuffer:(NVMTLBuffer *)buffer
                                  descriptor:(MTLTextureDescriptor *)descriptor
                                      offset:(NSUInteger)offset
                                 bytesPerRow:(NSUInteger)bytesPerRow;
- (nullable instancetype)initWithBuffer:(NVMTLBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow;
- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(NVMTLDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor
                         isVramBacked:(BOOL)isVramBacked;
- (nullable instancetype)initWithParentTexture:(NVMTLTexture *)parent
                                   pixelFormat:(MTLPixelFormat)pixelFormat
                                   textureType:(MTLTextureType)textureType
                                        levels:(NSRange)levelRange
                                        slices:(NSRange)sliceRange
                                       swizzle:(MTLTextureSwizzleChannels)swizzle;
- (void)markDirtyByteRangeStart:(uint64_t)start length:(uint64_t)length;
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage;
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow;
- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice;
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level;
- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat;
- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange;
- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle;
- (uint32_t)textureHandleForSlot:(uint32_t)slot;
@end

@interface NVMTLSamplerState : _MTLSamplerState
@property(nonatomic, readonly) uint32_t tscSlot;
@property(nonatomic, readonly) NVMTLTscDesc tscDesc;
@property(nonatomic, readonly) NVMTLSamplerDesc samplerDesc;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLSamplerDescriptor *)descriptor;
@end

@interface NVMTLDepthStencilState : _MTLDepthStencilState
@property(nonatomic, readonly) NVMTLDepthStencilStateHW hwState;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLDepthStencilDescriptor *)descriptor;
@end

@interface NVMTLHeap : MTLIOAccelHeap
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly, nullable) MTLIOAccelResource *backingResource;
@property(nonatomic, readonly, nullable) void *backingCpuBase;
@property(nonatomic, readonly) BOOL isVramBacked;
@property(nonatomic, readonly) BOOL isDualBackedManaged;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLHeapDescriptor *)descriptor;
- (void)markDirtyRangeStart:(uint64_t)start length:(uint64_t)length;
- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
                                       offset:(NSUInteger)offset;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset;
- (NSArray<id<MTLResource>> *)trackedResources;
@end

@interface NVMTLResidencySet : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nonatomic, readonly, nullable) NSString *label;
@property(nonatomic, readonly) uint64_t allocatedSize;
@property(nonatomic, readonly) NSUInteger allocationCount;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLResidencySetDescriptor *)descriptor API_AVAILABLE(macos(15.0));
- (void)requestResidency;
- (void)endResidency;
- (void)addAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0));
- (void)addAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                 count:(NSUInteger)count API_AVAILABLE(macos(15.0));
- (void)removeAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0));
- (void)removeAllocations:(const id<MTLAllocation> _Nonnull[_Nonnull])allocations
                    count:(NSUInteger)count API_AVAILABLE(macos(15.0));
- (void)removeAllAllocations;
- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation API_AVAILABLE(macos(15.0));
- (NSArray<id<MTLAllocation>> *)allAllocations API_AVAILABLE(macos(15.0));
- (void)commit;
- (NSArray *)committedAllocationsSnapshot NS_RETURNS_RETAINED;
@end

static constexpr uint32_t kNVMTLFenceStageRenderVertex = (1u << 0);
static constexpr uint32_t kNVMTLFenceStageRenderFragment = (1u << 1);
static constexpr uint32_t kNVMTLFenceStageCompute = (1u << 2);
static constexpr uint32_t kNVMTLFenceStageBlit = (1u << 3);

struct NVMTLFenceState {
    uint32_t value;
    uint32_t stages;
};

struct NVMTLFenceProducer {
    uint64_t generation;
    NVMTLCommandQueue *pendingQueue;
    uint32_t value;
    std::shared_ptr<NVMTLFenceProducer> rejectedPredecessor;
};

struct NVMTLFenceUse {
    std::shared_ptr<NVMTLFenceProducer> prior, update;
    NVMTLFenceState signal {};
    bool waitsForPrior = false;
};

@interface NVMTLFence : NSObject
- (void)commitUse:(NVMTLFenceUse &)use queue:(NVMTLCommandQueue *)queue;
- (void)rejectUse:(const NVMTLFenceUse &)use;
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nullable, copy) NSString *label;
@property(nonatomic, readonly) uint64_t semGpuVa;
@property(nonatomic, readonly, nullable) NVMTLBuffer *semBackingBuffer;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device;
- (uint32_t)reserveSignal;
- (uint32_t)waitValueForUse:(const NVMTLFenceUse &)use queue:(NVMTLCommandQueue *)queue;
- (void)publishUse:(const NVMTLFenceUse &)use;
- (void)retireSignal:(uint32_t)value;
- (uint32_t)currentSignalValue;
- (uint32_t)lastUpdatedStages;
@end

struct NVMTLFenceOp {
    NVMTLFence *fence;
    uint32_t *payload;
    uint32_t releaseStages; // Zero denotes an acquire. Releases always have a producer stage.
};

@interface NVMTLCounter : NSObject
@property(nonatomic, readonly, copy) NSString *name;
- (instancetype)initWithName:(NSString *)name;
@end

@interface NVMTLCounterSet : NSObject
@property(nonatomic, readonly, copy) NSString *name;
@property(nonatomic, readonly, copy) NSArray<id<MTLCounter>> *counters;
- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters;
@end

@interface NVMTLCounterSampleBuffer : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nonatomic, readonly, copy) NSString *label;
@property(nonatomic, readonly) NSUInteger sampleCount;
@property(nonatomic, readonly) MTLStorageMode storageMode;
@property(nonatomic, readonly) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly) uint64_t backingGpuVa;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLCounterSampleBufferDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable NSData *)resolveCounterRange:(NSRange)range;
@end

@interface NVMTLIndirectArgumentBufferLayout : _MTLIndirectArgumentBufferLayout
- (nullable instancetype)initWithStructType:(MTLStructType *)structType device:(NVMTLDevice *)device;
- (nullable instancetype)initWithAirReflection:(const NVAirArgBufferReflection *)reflection
                                   layoutIndex:(uint32_t)layoutIndex
                                        device:(NVMTLDevice *)device;
@end

@interface NVMTLArgumentEncoder : _MTLIndirectArgumentEncoder
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nonatomic, readonly) NSUInteger encodedLength;
@property(nonatomic, readonly) NSUInteger alignment;
@property(nonatomic, readonly, nullable) NVMTLIndirectArgumentBufferLayout *layout;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device layout:(NVMTLIndirectArgumentBufferLayout *)layout;
- (nullable instancetype)initWithLayout:(NVMTLIndirectArgumentBufferLayout *)layout device:(NVMTLDevice *)device;
- (void)setArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset;
- (void)setIndirectArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset;
- (void)setArgumentBuffer:(nullable id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement;
- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range;
- (void)setTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index;
- (void)setTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range;
- (void)setSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index;
- (void)setSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range;
- (void)setRenderPipelineState:(nullable id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index;
- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> _Nullable *_Nonnull)pipelines
                      withRange:(NSRange)range;
- (void)setComputePipelineState:(nullable id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index;
- (void)setComputePipelineStates:(const id<MTLComputePipelineState> _Nullable *_Nonnull)pipelines
                       withRange:(NSRange)range;
- (void)setIndirectCommandBuffer:(nullable id<MTLIndirectCommandBuffer>)indirectCommandBuffer atIndex:(NSUInteger)index;
- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> _Nullable *_Nonnull)buffers
                        withRange:(NSRange)range;
- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable atIndex:(NSUInteger)index;
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                       withRange:(NSRange)range;
- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)index;
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                 withBufferRange:(NSRange)range;
- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atIndex:(NSUInteger)index;
- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> _Nullable *_Nonnull)intersectionFunctionTables
                            withRange:(NSRange)range;
- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                       atBufferIndex:(NSUInteger)index;
- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> _Nullable *_Nonnull)intersectionFunctionTables
                      withBufferRange:(NSRange)range;
- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState atIndex:(NSUInteger)index;
- (void)setDepthStencilStates:(const id<MTLDepthStencilState> _Nullable *_Nonnull)depthStencilStates
                    withRange:(NSRange)range;
- (void)setAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure atIndex:(NSUInteger)index;
- (nullable void *)constantDataAtIndex:(NSUInteger)index;
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index;
@end

@interface NVMTLIndirectComputeCommand : _MTLIndirectComputeCommand
- (instancetype)initWithBuffer:(NVMTLBuffer *)backingBuffer commandIndex:(NSUInteger)index;
@end

@interface NVMTLIndirectRenderCommand : _MTLIndirectRenderCommand
- (instancetype)initWithBuffer:(NVMTLBuffer *)backingBuffer commandIndex:(NSUInteger)index;
- (instancetype)initWithIndirectCommandBuffer:(NVMTLIndirectCommandBuffer *)icb commandIndex:(NSUInteger)index;
@end

@interface NVMTLIndirectCommandBuffer : MTLIOAccelIndirectCommandBuffer
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly) uint64_t backingGpuVa;
@property(nonatomic, readonly) NSUInteger maxCommandCount;
@property(nonatomic, readonly) MTLIndirectCommandBufferDescriptor *icbDescriptor;
@property(nonatomic, readonly) uint32_t maxSlmBytesPerLane;
@property(nonatomic, readonly) uint32_t maxCrsBytesPerWarp;
- (void)recordRequiredSlmBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                        maxCommandCount:(NSUInteger)maxCount
                                options:(MTLResourceOptions)options;
- (void)resetWithRange:(NSRange)range;
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex;
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex;
- (MTLResourceID)gpuResourceID;
- (uint64_t)gpuHandle;
- (uint64_t)uniqueIdentifier;
@end

@interface NVMTLFunctionHandle : _MTLFunctionHandle
@property(nonatomic, readonly) uint64_t functionId;
@property(nonatomic, readonly) NVAirStage stage;
@property(nonatomic, readonly) id pipeline;
// Set only on handles that are independent of a pipeline.
@property(nonatomic, readonly, nullable) id<MTLFunction> function;
- (nullable instancetype)initWithFunction:(id<MTLFunction>)function
                                   device:(NVMTLDevice *)device
                               functionId:(uint64_t)functionId;
- (nullable instancetype)initWithName:(NSString *)name
                               device:(NVMTLDevice *)device
                             pipeline:(id)pipeline
                                stage:(NVAirStage)stage
                           functionId:(uint64_t)functionId;
@end

// AIR addresses the first function ID directly, after the SPI buffer bindings.
static constexpr NSUInteger kNVMTLFunctionTableOffset = NV_ROOT_CBUF_MAX_BUFFERS * sizeof(uint64_t);

static inline bool functionTableRangeFits(NSRange range, NSUInteger count) {
    return range.location <= count && range.length <= count - range.location;
}

// A tensor: its elements and the layout that shaders read.
@protocol NVMTLBufferBacked <NSObject>
- (nullable NVMTLBuffer *)backingBuffer;
- (nullable NVMTLBuffer *)descriptorBuffer;
@end

@interface NVMTLVisibleFunctionTable : MTLIOAccelVisibleFunctionTable
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly) uint64_t backingGpuVa;
@property(nonatomic, readonly) NSUInteger functionCount;
@property(nonatomic, readonly) NVAirStage stage;
@property(nonatomic, readonly, nullable) id pipeline;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor
                               pipeline:(nullable id)pipeline
                                  stage:(NVAirStage)stage;
- (uint64_t)bufferAddressAtIndex:(NSUInteger)index;
- (void)setFunction:(nullable id<MTLFunctionHandle>)function atIndex:(NSUInteger)index;
- (void)setFunctions:(const id<MTLFunctionHandle> _Nullable *_Nonnull)functions withRange:(NSRange)range;
- (void)setValue:(uint64_t)value atIndex:(NSUInteger)index;
- (void)setValue:(uint64_t)value withRange:(NSRange)range;
- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range;
- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                  atBufferIndex:(NSUInteger)bufferIndex;
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                 withBufferRange:(NSRange)range;
- (uint64_t)gpuAddress;
- (uint64_t)gpuHandle;
- (MTLResourceID)gpuResourceID;
@end

@interface NVMTLDynamicLibrary : _MTLDynamicLibrary
@property(nonatomic, readonly, nullable) NSData *nvMetallibData;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                library:(id<MTLLibrary>)library
                           metallibData:(NSData *)metallibData
                                  error:(NSError *_Nullable *_Nullable)error;
@end

@interface NVMTLFunction : NSObject
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NSString *name;
@property(nonatomic, readonly) MTLFunctionType functionType;
@property(nonatomic, readonly) NSData *bitcodeData;
@property(nonatomic, readonly) BOOL isMetallib;
@property(nonatomic, readonly) BOOL isGLIR;
@property(nonatomic, readonly, nullable) NSData *pluginData;
@property(nonatomic, readonly, nullable) NSData *inputsDescription;
@property(nonatomic, readonly) uint8_t bitcodeType;
@property(nonatomic, readonly) const std::vector<NVAirFunctionConstant> *functionConstants;
@property(nullable, copy) NSString *label;

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants;
- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants;
- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             inputsDescription:(nullable NSData *)inputsDescription
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants;
- (nullable id<MTLFunction>)newFunctionWithPluginData:(nullable NSData *)pluginData bitcodeType:(uint8_t)bitcodeType;
- (nullable id)reflectionWithOptions:(MTLPipelineOption)options;
@end

@interface NVMTLLibrary : NSObject
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NSArray<NSString *> *functionNames;
@property(nonatomic, readonly) NSData *metallibData;
@property(nullable, copy) NSString *label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                           metallibData:(NSData *)data
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)functionName;
- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)name
                                 constantValues:(MTLFunctionConstantValues *)constantValues
                                          error:(NSError *_Nullable *_Nullable)error;
@end

struct NVMTLStageHwCbufs {
    uint8_t num_cbufs;
    uint8_t slots[NV_MAX_HW_CBUFS];
    uint32_t max_bytes[NV_MAX_HW_CBUFS];
};

struct NVMTLMeshStage {
    NVMTLBuffer *buffer;
    NVMTLStageHwCbufs cbufs;
    uint32_t slm;
    uint32_t crs;
};

struct NVMTLMeshBindings {
    NVMTLMeshStage object;
    NVMTLMeshStage mesh;
};

@interface NVMTLRenderPipelineState : _MTLRenderPipelineState
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) const NVMTLRenderPipelineHW *hwPipeline;
@property(nonatomic, readonly, nullable) NVMTLBuffer *vertexShaderBuffer;
@property(nonatomic, readonly, nullable) NVMTLBuffer *patchVertexBuffer;
@property(nonatomic, readonly, nullable) NVMTLBuffer *patchControlBuffer;
@property(nonatomic, readonly, nullable) NVMTLBuffer *fragmentShaderBuffer;
@property(nonatomic, readonly, nullable) NVMTLBuffer *objectShaderBuffer;
@property(nonatomic, readonly, nullable) NVMTLBuffer *meshShaderBuffer;
@property(nonatomic, readonly) const uint32_t *vsInlineSamplers;
@property(nonatomic, readonly) const uint32_t *fsInlineSamplers;
@property(nonatomic, readonly) const uint32_t *objInlineSamplers;
@property(nonatomic, readonly) const uint32_t *meshInlineSamplers;
@property(nonatomic, readonly) const NVMTLStageHwCbufs *vsHwCbufs;
@property(nonatomic, readonly) const NVMTLStageHwCbufs *fsHwCbufs;
@property(nonatomic, readonly) const NVMTLStageHwCbufs *objHwCbufs;
@property(nonatomic, readonly) const NVMTLStageHwCbufs *meshHwCbufs;
@property(nonatomic, readonly) BOOL isMeshPipeline;
@property(nonatomic, readonly) BOOL hasObjectShader;
@property(nonatomic, readonly) uint32_t objectThreadgroupMask;
@property(nonatomic, readonly) uint32_t maxSlmBytesPerLane;
@property(nonatomic, readonly) uint32_t maxCrsBytesPerWarp;
@property(nonatomic, readonly, nullable) NVMTLBuffer *icbTemplateBacking;
@property(nonatomic, readonly) uint64_t icbTemplateGpuVa;
@property(nonatomic, readonly, nullable) MTLRenderPipelineReflection *synthesizedReflection;
@property(nonatomic, readonly) uint64_t reflectionUsageFlags;
@property(nonatomic, strong, nullable) MTL4PipelineDescriptor *mtl4Descriptor API_AVAILABLE(macos(26.0));
@property(nonatomic, strong, nullable)
    MTL4RenderPipelineDynamicLinkingDescriptor *mtl4Linking API_AVAILABLE(macos(26.0));
- (uint64_t)icbNoHwCbufTemplateGpuVa;
- (NVMTLRenderPipelineState *)icbNoHwCbufPipeline;
- (MTLResourceID)gpuResourceID;
- (uint64_t)uniqueIdentifier;
- (const NVMTLRenderPipelineHW *_Nullable)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                         meshThreads:(MTLSize)meshThreads
                                                            bindings:(const NVMTLMeshBindings **)bindings;
- (MTLSize)defaultMeshGroup:(bool)object;
- (const NVMTLRenderPipelineHW *_Nullable)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                         meshThreads:(MTLSize)meshThreads
                                                             partial:(bool)partial
                                                            bindings:(const NVMTLMeshBindings **)bindings;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                         meshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                         meshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function stage:(MTLRenderStages)stage;
- (nullable id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)tileFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
                                            (MTLVisibleFunctionTableDescriptor *)descriptor
                                                                        stage:(MTLRenderStages)stage;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromTileStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromObjectStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromMeshStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
@end

@interface NVMTLComputePipelineState : _MTLComputePipelineState
- (nullable MTLComputePipelineReflection *)reflectionWithOptions:(MTLPipelineOption)options;
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) const NVAirShaderResult *airResult;
@property(nonatomic, readonly) NVMTLShaderCodeSlice codeSlice;
@property(nonatomic, readonly, nullable) NVMTLBuffer *shaderBuffer;
@property(nonatomic, readonly) const uint32_t *inlineSamplers;
@property(nonatomic, readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property(nonatomic, readonly) NSUInteger threadExecutionWidth;
@property(nonatomic, readonly) NSUInteger staticThreadgroupMemoryLength;
@property(nonatomic, readonly) uint64_t icbTemplateGpuVa;
// The same kernel, compiled so that the GPU can prepare its dispatch.
- (nullable NVMTLComputePipelineState *)indirectPipeline;
- (MTLResourceID)gpuResourceID;
- (uint64_t)uniqueIdentifier;

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                disjointBuffers:(BOOL)disjointBuffers
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                options:(MTLPipelineOption)options
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                      precompiledResult:(NVAirShaderResult *)result
                                archive:(NVMTLBinaryArchive *)archive
                             maxThreads:(uint16_t)maxThreads
                                  label:(nullable NSString *)label
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString *)name;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>> *)functions
                                                   error:(NSError *_Nullable *_Nullable)error;
@end

MTLComputePipelineReflection *_Nullable NVMTLBuildComputePipelineReflection(NVMTLDevice *device,
                                                                            id<MTLFunction> computeFunction,
                                                                            MTLPipelineOption options,
                                                                            NVMTLComputePipelineState *pso);

MTLRenderPipelineReflection *_Nullable NVMTLBuildRenderPipelineReflection(NVMTLDevice *device,
                                                                          MTLRenderPipelineDescriptor *descriptor,
                                                                          MTLPipelineOption options,
                                                                          NVMTLRenderPipelineState *_Nullable pso);

@interface NVMTLCommandQueue : MTLIOAccelCommandQueue
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) BOOL isAsyncCopyQueue;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device maxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable instancetype)initAsyncCopyQueueWithDevice:(NVMTLDevice *)device
                                maxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTLCommandQueueDescriptor *)descriptor API_AVAILABLE(macos(15.0));
- (void)addResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0));
- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0));
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0));
- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count API_AVAILABLE(macos(15.0));
- (BOOL)hasResidencySets;
- (NSArray<NVMTLResidencySet *> *)residencySetsSnapshot NS_RETURNS_RETAINED;
- (nullable id<MTLCommandBuffer>)commandBuffer;
- (nullable id<MTLCommandBuffer>)commandBufferWithUnretainedReferences;
- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor;
- (void)submitCommandBuffers:(const id<MTLCommandBuffer> _Nonnull *_Nonnull)commandBuffers count:(NSUInteger)count;
@end

template <class T> static bool appendCommandRecord(std::vector<T> &records, T value) {
    if (records.size() == records.max_size())
        return false;
    try {
        records.push_back(std::move(value));
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

@interface NVMTLCommandBuffer : MTLIOAccelCommandBuffer
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NVMTLCommandQueue *nvQueue;

- (nullable instancetype)initWithQueue:(NVMTLCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode;
- (BOOL)canCreateEncoder;
- (NVMTLPushBuf *)pushBuffer;
- (NVMTLPushBuf *)ensurePushSpaceDwords:(size_t)needDwords;
- (BOOL)trackCompressedAttachment:(NVMTLTexture *)texture;
- (void)trackResource:(nullable id)resource;
- (void)trackInternalResource:(id)resource;
- (void)trackResource:(nullable id)resource access:(uint32_t)access;
- (void)trackRawResource:(nullable id)resource access:(uint32_t)access;
- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access;
- (void)markNeedsSysmemWrite;
- (void)markUsedNonCopyEngine;
- (void)markUsedGraphicsEngine;
- (void)recordRenderTemplateDemand:(NVAirIcbRenderPrepParams *)params;
- (NVMTLComputeHazardState *)computeHazardState;
- (void)resetComputeHazardState;
- (void)addBlitBytes:(uint64_t)bytes;
- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0));
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0));
- (void)adoptTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs;
- (void)deferFreeTicSlot:(uint32_t)slot;
- (void)keepSampler:(nullable id<MTLSamplerState>)sampler;
- (nullable NVMTLFenceOp *)recordFenceOperation:(const NVMTLFenceOp &)op;
- (void)deferFreeTscSlot:(uint32_t)slot;
- (void)markComputePipelineError;
- (void)markPushBufferError;
- (void)markReplayError:(NSString *)message;
- (void)finishVendorEncoder:(id)encoder;
- (void)appendIndirectPushGpuVa:(uint64_t)gpuVa dwordCount:(uint32_t)dwords syncWait:(BOOL)syncWait;
- (void)recordSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp;
- (void)encodeKernelSyncResource:(id)rawResource
                              op:(uint32_t)op
                           flags:(uint32_t)flags
                           slice:(uint32_t)slice
                           level:(uint32_t)level
                          offset:(uint64_t)offset
                          length:(uint64_t)length;
- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align;

- (BOOL)beginRenderEncodingWithDwords:(size_t)dwords directClear:(BOOL)directClear;
- (BOOL)beginComputeEncodingWithDispatchType:(MTLDispatchType)dispatchType dwords:(size_t)dwords;
- (BOOL)beginBlitEncodingWithDwords:(size_t)dwords;
- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor;
- (nullable id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor;
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType;
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor;
- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder;
- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor;
- (void)presentDrawable:(id<MTLDrawable>)drawable;
- (void)commit;
@end

@interface NVMTLRenderCommandEncoder : MTLIOAccelRenderCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor;
// The protocol leaves these two private.
- (void)setObjectVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index;
- (void)setMeshVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)table atBufferIndex:(NSUInteger)index;
- (void)setVertexStride:(NSUInteger)stride atIndex:(NSUInteger)index;
@end

@interface NVMTLParallelRenderCommandEncoder : MTLIOAccelParallelRenderCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                          renderPassDescriptor:(MTLRenderPassDescriptor *)descriptor;
- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoder;
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex;
- (void)setDepthStoreAction:(MTLStoreAction)storeAction;
- (void)setStencilStoreAction:(MTLStoreAction)storeAction;
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex;
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions;
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions;
@end

@interface NVMTLComputeCommandEncoder : MTLIOAccelComputeCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                  dispatchType:(MTLDispatchType)dispatchType
                                    descriptor:(nullable MTLComputePassDescriptor *)descriptor;
// Reads the grid and the threadgroup size from an MTLDispatchThreadsIndirectArguments structure.
- (void)dispatchThreadsWithIndirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset;
@end

@interface NVMTLBinaryArchive : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nullable, copy) NSString *label;
@property(nonatomic, readonly) NSUInteger options;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                options:(NSUInteger)options
                                  error:(NSError *_Nullable *_Nullable)error;
- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error;
- (NSArray<NSString *> *)keys;
- (NSArray<NSString *> *)archiveFunctionIds;
- (NSString *)formattedDescription:(NSUInteger)indent;
- (NVAirShaderResult *_Nullable)copyResultForKey:(const uint8_t[kNVMTLCacheKeyBytes])key;
- (NVAirShaderResult *_Nullable)copyResultForName:(NSString *)name maxThreads:(uint16_t *)maxThreads;
@end

@interface NVMTLBinaryArchive (Compilation)
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                          options:(NSUInteger)options
                                            error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                           error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                         options:(NSUInteger)options
                                           error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                               error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                             options:(NSUInteger)options
                                               error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                               error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                             options:(NSUInteger)options
                                               error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError *_Nullable *_Nullable)error;
- (BOOL)addLibraryWithDescriptor:(id)descriptor error:(NSError *_Nullable *_Nullable)error;
@end

@interface NVMTLPipelineLibrary : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nullable, copy) NSString *label;
@property(nonatomic) BOOL disableRunTimeCompilation;
@property(nonatomic, readonly) NSArray<NSString *> *pipelineNames;
@property(nonatomic, readonly, nullable) NSArray<NSString *> *metallibPaths;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               filePath:(NSString *)filepath
                                  error:(NSError *_Nullable *_Nullable)error;
- (nullable MTLComputePipelineDescriptor *)newComputePipelineDescriptorWithName:(NSString *)name
                                                                          error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLComputePipelineState>)
    newComputePipelineStateWithName:(NSString *)name
                            options:(MTLPipelineOption)options
                         reflection:(MTLAutoreleasedComputePipelineReflection *_Nullable)reflection
                              error:(NSError *_Nullable *_Nullable)error;
- (nullable MTLRenderPipelineDescriptor *)newRenderPipelineDescriptorWithName:(NSString *)name
                                                                        error:(NSError *_Nullable *_Nullable)error;
- (nullable id<MTLRenderPipelineState>)
    newRenderPipelineStateWithName:(NSString *)name
                           options:(MTLPipelineOption)options
                        reflection:(MTLAutoreleasedRenderPipelineReflection *_Nullable)reflection
                             error:(NSError *_Nullable *_Nullable)error;
@end

@interface NVMTLCompiler : NSObject
- (instancetype)initWithDevice:(NVMTLDevice *)device;
@end

@interface NVMTLBlitCommandEncoder : MTLIOAccelBlitCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer;
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(nullable MTLBlitPassDescriptor *)descriptor;
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern;
@end

API_AVAILABLE(macos(26.0))
MTLSizeAndAlign NVMTLTensorSizeAndAlign(NVMTLDevice *device, MTLTensorDescriptor *descriptor);
API_AVAILABLE(macos(26.0))
id<MTLTensor> _Nullable NVMTLCreateTensorFromDevice(NVMTLDevice *device,
                                                    MTLTensorDescriptor *descriptor,
                                                    NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTLTensor> _Nullable NVMTLCreateTensorFromBuffer(NVMTLBuffer *buffer,
                                                    MTLTensorDescriptor *descriptor,
                                                    NSUInteger offset,
                                                    NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTL4CommandQueue> _Nullable NVMTL4CreateCommandQueue(NVMTLDevice *device,
                                                        MTL4CommandQueueDescriptor *_Nullable descriptor,
                                                        NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTL4CommandAllocator> _Nullable NVMTL4CreateCommandAllocator(NVMTLDevice *device,
                                                                MTL4CommandAllocatorDescriptor *_Nullable descriptor,
                                                                NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTL4CommandBuffer> _Nullable NVMTL4CreateCommandBuffer(NVMTLDevice *device);
API_AVAILABLE(macos(26.0))
id<MTL4ArgumentTable> _Nullable NVMTL4CreateArgumentTable(NVMTLDevice *device,
                                                          MTL4ArgumentTableDescriptor *descriptor,
                                                          NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTL4Compiler> _Nullable NVMTL4CreateCompiler(NVMTLDevice *device,
                                                MTL4CompilerDescriptor *descriptor,
                                                NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTL4CounterHeap> _Nullable NVMTL4CreateCounterHeap(NVMTLDevice *device,
                                                      MTL4CounterHeapDescriptor *descriptor,
                                                      NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
NSUInteger NVMTL4SizeOfCounterHeapEntry(MTL4CounterHeapType type);
API_AVAILABLE(macos(26.0))
id<MTL4Archive> _Nullable NVMTL4CreateArchive(NVMTLDevice *device, NSURL *url, NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTL4PipelineDataSetSerializer> _Nullable NVMTL4CreatePipelineDataSetSerializer(
    NVMTLDevice *device, MTL4PipelineDataSetSerializerDescriptor *descriptor);
API_AVAILABLE(macos(26.0))
id<MTLFunctionHandle> _Nullable NVMTL4FunctionHandleForBinaryFunction(NVMTLDevice *device,
                                                                      id<MTL4BinaryFunction> function);
// Returns nil unless the object is a binary function of this driver.
API_AVAILABLE(macos(26.0))
id<MTLFunction> _Nullable NVMTL4UnderlyingFunction(id _Nullable function);
API_AVAILABLE(macos(26.0))
id<MTLRenderPipelineState> _Nullable NVMTL4AddBinaryFunctions(NVMTLRenderPipelineState *pipeline,
                                                             MTL4RenderPipelineBinaryFunctionsDescriptor *functions,
                                                             NSError *_Nullable *_Nullable error);
API_AVAILABLE(macos(26.0))
id<MTLTextureViewPool> _Nullable NVMTL4CreateTextureViewPool(NVMTLDevice *device,
                                                             MTLResourceViewPoolDescriptor *descriptor,
                                                             NSError *_Nullable *_Nullable error);
// The caller has checked that the function is visible.
uint64_t visibleFunctionId(id<MTLFunction> function);

#endif
