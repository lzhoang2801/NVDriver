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
#import <objc/message.h>
#import <objc/runtime.h>

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

@class NVMTLDevice;
@class NVMTLBuffer;
@class NVMTLTexture;
@class NVMTLSamplerState;
@class NVMTLDepthStencilState;
@class NVMTLHeap;
@class NVMTLPrivatePoolSlab;
@class NVMTLPrivTexPoolSlab;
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

static constexpr uint32_t kNVMTLResAccessWrite = 0x1u;
static constexpr uint32_t kNVMTLResAccessRead = 0x2u;
static constexpr uint32_t kNVMTLResAccessReadWrite = 0x3u;

extern "C" void nvmtlSurfaceGpuRefAdd(uint32_t sid);
extern "C" void nvmtlSurfaceGpuRefSub(uint32_t sid);
extern "C" bool nvmtlSurfaceIsGpuIdle(uint32_t sid);
extern "C" void nvmtlSurfaceWriteRefAdd(uint32_t sid);
extern "C" void nvmtlSurfaceWriteRefSub(uint32_t sid);
extern "C" bool nvmtlSurfaceIsWriteIdle(uint32_t sid);
extern "C" void nvmtlNotifyGpuCompletionWaiters(void);
extern "C" void nvmtlWaitGpuCompletionUntil(bool (*pred)(void *), void *ctx);

extern "C" Class _Nullable gNVMTLBufClass;
extern "C" Class _Nullable gNVMTLTexClass;
extern "C" Class _Nullable gNVMTLHeapClass;
extern "C" Class _Nullable gNVMTLCbClass;

static __attribute__((noinline)) const void *_Nullable nvmtlUnwrapProxySlowRaw(__unsafe_unretained id _Nullable obj) {
    static SEL sBaseSel = sel_registerName("baseObject");
    for (int depth = 0; obj && depth < 8 && [obj respondsToSelector:sBaseSel]; ++depth) {
        __unsafe_unretained id inner = reinterpret_cast<id (*)(__unsafe_unretained id, SEL)>(objc_msgSend)(obj, sBaseSel);
        if (!inner || inner == obj) {
            break;
        }
        obj = inner;
    }
    return (__bridge const void *)obj;
}

// Unwrap MetalTools / Metal API Validation / Shader Validation proxy wrappers (MTLToolsObject /
// MTLDebug* / MTLGPUDebug*) to the underlying NVMTL* object without ARC retain/release.
static __attribute__((always_inline)) inline const void *_Nullable nvmtlUnwrapProxyRaw(
    __unsafe_unretained id _Nullable obj) {
    if (!obj) {
        return nullptr;
    }
    Class cls = object_getClass(obj);
    if (__builtin_expect(cls == gNVMTLBufClass || cls == gNVMTLTexClass || cls == gNVMTLHeapClass || cls == gNVMTLCbClass,
                         1)) {
        return (__bridge const void *)obj;
    }
    return nvmtlUnwrapProxySlowRaw(obj);
}

static __attribute__((always_inline)) inline id _Nullable nvmtlUnwrapProxy(__unsafe_unretained id _Nullable obj) {
    return (__bridge id _Nullable)nvmtlUnwrapProxyRaw(obj);
}

#define nvmtlUnwrapProxyUnretained(obj) ((__bridge id _Nullable)nvmtlUnwrapProxyRaw((obj)))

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
    uint32_t hwCbufOnlySlotMask;
    uint32_t unwrittenRoBufMask;
    uint16_t openclWriteImgMask;
    bool usesOpenclDispatch;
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
    // Ampere/Ada QMD v3.00 and Blackwell QMD v5.0 hardware dependent-QMD chaining state.
    void *prevQmdCpuPtr = nullptr;
    uint32_t *prevQmdPushBase = nullptr;
    uint32_t *prevQmdPushCur = nullptr;
    uint32_t prevQmdShadow[128] {};
    uint32_t concurrentDispatches = 0u;
    uint32_t gdqChainLen = 0u;
    uint32_t gdqHeadPcasA = 0u;
    uint32_t gdqHeadPcasB = 0u;
    uint32_t gdqHeadVa = 0u;
    uint32_t gdqResCount = 0u;

    void clearQmdChain() {
        prevQmdCpuPtr = nullptr;
        prevQmdPushBase = nullptr;
        prevQmdPushCur = nullptr;
        concurrentDispatches = 0u;
        gdqChainLen = 0u;
        gdqHeadPcasA = 0u;
        gdqHeadPcasB = 0u;
        gdqHeadVa = 0u;
        gdqResCount = 0u;
    }

    void resetAfterBarrier(bool invalidatedTex, bool invalidatedConst) {
        writtenBufRanges.clear();
        readBufRanges.clear();
        readTexRanges.clear();
        hasDispatched = false;
        anyUnknownWrite = false;
        clearQmdChain();
        if (invalidatedTex) {
            writtenTexRanges.clear();
            wroteAnyTex = false;
        }
        if (invalidatedConst) {
            dirtyConstBufRanges.clear();
            dirtyConstUnknown = false;
        }
    }

    void resetAll() { resetAfterBarrier(true, true); }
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

@interface NVMTLDevice : MTLIOAccelDevice

@property(nonatomic, readonly) const NVMTLDeviceInfo *hwInfo;
@property(nonatomic, readonly) NVAirCompiler *airCompiler;
@property(nonatomic, readonly) uint32_t qmdSizeBytes;
@property(nonatomic, readonly) const char *shaderCacheDir;
@property(nonatomic, readonly) uint64_t ticPoolGpuVa;
@property(nonatomic, readonly) uint32_t ticPoolCapacity;
@property(nonatomic, readonly) uint64_t tscPoolGpuVa;
@property(nonatomic, readonly) uint32_t tscPoolCapacity;
@property(nonatomic, readonly) uint64_t zeroPageGpuVa;
@property(nonatomic, readonly) uint64_t drawCb0GpuVa;
@property(nonatomic, readonly) BOOL hasPrebakedChannelInit;
@property(nonatomic, readonly) uint64_t gfxInitGpuVa;
@property(nonatomic, readonly) uint32_t gfxInitDwords;
@property(nonatomic, readonly) uint64_t compInitGpuVa;
@property(nonatomic, readonly) uint32_t compInitDwords;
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
- (void *)nvConvContextPtr;
- (void)setNvConvContext:(nullable id)ctx;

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
- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic;
- (void)updateTicSlot:(uint32_t)slot descriptor:(const NVMTLTicDesc *)tic;
- (void)freeTicSlot:(uint32_t)slot;
- (void)registerTexture:(NVMTLTexture *)texture forTicSlot:(uint32_t)slot;
- (void)unregisterTexture:(NVMTLTexture *)texture forTicSlot:(uint32_t)slot;
- (nullable NVMTLTexture *)resolveTextureForTicHandle:(uint32_t)ticHandle;
- (uint32_t)allocTscSlotWithDescriptor:(const NVMTLTscDesc *)tsc;
- (void)freeTscSlot:(uint32_t)slot;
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
- (BOOL)syncVramIOSurfaceTexture:(NVMTLTexture *)tex toSysmem:(BOOL)toSysmem region:(MTLRegion)region;
- (void)getDefaultSamplePositions:(MTLSamplePosition *)positions count:(NSUInteger)count;

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result includeSph:(BOOL)includeSph;
- (NVMTLShaderCodeSlice)builtinShaderSlice:(NVAirBuiltinShader)kind;
- (const NVAirShaderResult *_Nullable)builtinIndirectDispatchPrepResult;
- (const NVAirShaderResult *_Nullable)builtinIcbComputePrepResult;
- (const NVAirShaderResult *_Nullable)builtinIcbRenderPrepResult;
- (const NVAirShaderResult *_Nullable)builtinBufferCopyResult;
- (const NVAirShaderResult *_Nullable)builtinBufferFillResult;
- (const NVAirShaderResult *_Nullable)builtinTexCopy2dResultForKind:(NVAirBuiltinShader)kind;

- (NVMTLGpuSlabAlloc)allocPersistentGpuBytes:(size_t)size align:(size_t)align;
- (uint64_t)publishComputeTemplate:(const NVAirIcbComputeTemplate *)data shader:(const NVAirShaderResult *)shader;
- (void)trackComputeTemplates:(NVMTLCommandBuffer *)commandBuffer;
- (NSArray<NVMTLBuffer *> *)persistentTemplateSlabs NS_RETURNS_RETAINED;
- (NSArray<NVMTLBuffer *> *)shaderSlabsSnapshot NS_RETURNS_RETAINED;

- (nullable NVMTLBuffer *)acquireTransientSlabMinBytes:(size_t)minBytes NS_RETURNS_RETAINED;
- (void)recycleTransientSlab:(nullable NVMTLBuffer *)slab;
- (void)recycleTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs;
- (nullable NVMTLTexture *)acquireCopyStagingTextureWithFormat:(MTLPixelFormat)format
                                                         width:(uint32_t)width
                                                        height:(uint32_t)height
                                                   sampleCount:(uint32_t)sampleCount
                                                   textureType:(MTLTextureType)textureType
                                              needRenderTarget:(BOOL)needRenderTarget NS_RETURNS_RETAINED;
- (nullable NVMTLTexture *)acquireExactCopyStagingTextureWithFormat:(MTLPixelFormat)format
                                                              width:(uint32_t)width
                                                             height:(uint32_t)height
                                                        sampleCount:(uint32_t)sampleCount
                                                        textureType:(MTLTextureType)textureType
                                                          mipLevels:(uint32_t)mipLevels
                                                   needStorageWrite:(BOOL)needStorageWrite NS_RETURNS_RETAINED;
- (nullable NVMTLTexture *)acquireExactShadowTextureWithFormat:(MTLPixelFormat)format
                                                         width:(uint32_t)width
                                                        height:(uint32_t)height
                                                   textureType:(MTLTextureType)textureType
                                                     needUsage:(MTLTextureUsage)needUsage NS_RETURNS_RETAINED;
- (void)deferRecycleShadowTexture:(nullable NVMTLTexture *)tex;
- (void)releasePooledPrivateTextureSlab:(NVMTLPrivTexPoolSlab *)slab
                                 offset:(NSUInteger)offset
                                   size:(NSUInteger)size
                             retiredNow:(BOOL)retiredNow;
- (void)recycleCopyStagingTextures:(NSArray<NVMTLTexture *> *)textures;
- (void)commandBufferDidBeginActive;
- (uint64_t)commandBufferAssignCommitSeq;
- (uint64_t)commandBufferDidCommit;
- (void)commandBufferDidComplete;
- (void)commandBufferDidCompleteWithSeq:(uint64_t)seq;
- (nullable NVMTLBuffer *)descriptorBuffer;
- (NVMTLIndirectArgumentBufferCapabilities)indirectArgumentBufferCapabilities;
- (nullable id)indirectArgumentBufferDecodingData;
- (void)setIndirectArgumentBufferDecodingData:(nullable id)data;
- (nullable id)newIndirectArgumentBufferLayoutWithStructType:(MTLStructType *)structType;
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithLayout:(id)layout;
- (nullable id<MTLArgumentEncoder>)newIndirectArgumentEncoderWithLayout:(id)layout;
- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments;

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
- (NSUInteger)linearTextureAlignmentBytes;
- (NSUInteger)deviceLinearTextureAlignmentBytes;
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes;
- (nullable id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor;
- (nullable id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor;
- (nullable id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor;
- (nullable id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor *)desc
                                                        error:(NSError *_Nullable *_Nullable)error
    API_AVAILABLE(macos(15.0));
- (BOOL)supportsResidencySets;
- (void)registerActiveResidencySet:(NVMTLResidencySet *)residencySet;
- (void)unregisterActiveResidencySet:(NVMTLResidencySet *)residencySet;
- (BOOL)hasActiveResidencySets;
- (NSArray<NVMTLResidencySet *> *)activeResidencySetsSnapshot NS_RETURNS_RETAINED;
@property(nonatomic, strong, nullable) id tensorConvContext;
- (uint32_t)createdCommandQueueCount;
- (void)commandQueueDidInit;
- (void)commandQueueDidDealloc;
- (BOOL)hasSharedFallbackChannel;
- (void *_Nullable)registerGpuVa:(uint64_t)gpuVa length:(uint64_t)length resource:(id)resource priority:(uint8_t)priority isHeap:(BOOL)isHeap;
- (void)unregisterGpuVaNode:(void *_Nullable)node isHeap:(BOOL)isHeap;
- (nullable id)resolveResourceForGpuVa:(uint64_t)gpuVa
                             outOffset:(nullable uint64_t *)outOffset
                    outRemainingLength:(nullable uint64_t *)outRemaining;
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
- (BOOL)statisticsCountersEnabled;
- (void)markStatisticsCountersEnabled;
- (BOOL)hasCounterSampleBuffers;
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

- (void)privatePoolSlabDidDrain:(NVMTLPrivatePoolSlab *)slab;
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

@interface NVMTLBuffer : MTLIOAccelBuffer {
  @public
    std::atomic<int32_t> _inFlightGpuRefs;
    std::atomic<uint64_t> _lastBusyCbId;
    std::atomic<int32_t> _inFlightWriteRefs;
    std::atomic<uint64_t> _lastWriteCbId;
}
@property(nonatomic, readonly) BOOL isVramBacked;
@property(nonatomic, readonly) BOOL isDualBackedManaged;
@property(nonatomic, readonly) BOOL isBar1Vram;
@property(nonatomic, readonly) BOOL isPooledBuffer;
@property(nonatomic, readonly, nullable) NVMTLHeap *parentHeap;
@property(nonatomic, readonly) NSUInteger heapOffset;
@property(nonatomic, readonly) NSUInteger internalHeapOffset;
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
- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked
                               pooled:(BOOL)pooled;
- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                         isVramBacked:(BOOL)isVramBacked
                               pooled:(BOOL)pooled
                             privSlab:(nullable NVMTLPrivatePoolSlab *)privSlab;
- (void)markDirtyRange:(NSRange)range;
- (void)addInFlightGpuRef;
- (void)releaseInFlightGpuRef;
- (BOOL)isGpuIdle;
- (BOOL)isGpuWriteIdle;
- (BOOL)isComplete;
- (BOOL)isWriteComplete;
- (void)waitUntilComplete;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow;
#if defined(__MAC_26_0)
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                           offset:(NSUInteger)offset
                                            error:(NSError *_Nullable *_Nullable)error API_AVAILABLE(macos(26.0));
#endif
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

@interface NVMTLTexture : MTLIOAccelTexture {
  @public
    std::atomic<int32_t> _inFlightGpuRefs;
    std::atomic<uint64_t> _lastBusyCbId;
    std::atomic<int32_t> _inFlightWriteRefs;
    std::atomic<uint64_t> _lastWriteCbId;
    std::atomic<bool> _explicitHigherMipWritten;
}
@property(nonatomic, readonly) const NVMTLTextureLayout *hwLayout;
@property(nonatomic, readonly) const NVMTLLinearShadowLayout *linearShadowLayout;
@property(nonatomic, readonly) BOOL usesLinearShadow;
@property(nonatomic, readonly) uint32_t shaderTextureHandle;
@property(nonatomic, readonly) uint32_t storageTextureHandle;
@property(nonatomic, readonly) uint32_t ticBaseLevel;
@property(nonatomic, readonly) uint32_t ticBaseSlice;
@property(nonatomic, readonly) MTLTextureSwizzleChannels ticSwizzle;
@property(nonatomic, readonly, nullable) IOSurfaceRef surfaceRef;
@property(nonatomic, readonly) uint64_t textureGpuVa;
@property(nonatomic, readonly) BOOL isVramBacked;
@property(nonatomic, readonly) BOOL isDualBackedManaged;
@property(nonatomic, readonly) BOOL isCompressedVram;
@property(nonatomic, readonly, nullable) NVMTLHeap *parentHeap;
@property(nonatomic, readonly) BOOL isPooledTexture;
@property(nonatomic, readonly) NSUInteger heapOffset;
@property(nonatomic, readonly) NVMTLTexture *rootTexture;
@property(nonatomic, readonly, nullable) void *mappedCpuBase;
@property(nonatomic, readonly, nullable) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly, nullable) NVMTLTexture *parentTexture;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLTextureDescriptor *)descriptor;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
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
+ (BOOL)isDescriptorEligibleForPrivatePool:(MTLTextureDescriptor *)descriptor
                                    device:(NVMTLDevice *)device
                                   outSize:(NSUInteger *)outSize
                                  outAlign:(NSUInteger *)outAlign;
- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(NVMTLDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor
                         isVramBacked:(BOOL)isVramBacked;
- (nullable instancetype)initWithHeap:(NVMTLHeap *)heap
                             resource:(NS_RELEASES_ARGUMENT MTLIOAccelResource *)resource
                               offset:(NSUInteger)offset
                               length:(NSUInteger)length
                               device:(NVMTLDevice *)device
                           descriptor:(MTLTextureDescriptor *)descriptor
                         isVramBacked:(BOOL)isVramBacked
                               pooled:(BOOL)pooled
                          privTexSlab:(nullable NVMTLPrivTexPoolSlab *)privTexSlab
                           poolOffset:(NSUInteger)poolOffset
                             poolSize:(NSUInteger)poolSize;
- (nullable instancetype)initWithParentTexture:(NVMTLTexture *)parent
                                   pixelFormat:(MTLPixelFormat)pixelFormat
                                   textureType:(MTLTextureType)textureType
                                        levels:(NSRange)levelRange
                                        slices:(NSRange)sliceRange
                                       swizzle:(MTLTextureSwizzleChannels)swizzle;
- (void)markDirtyByteRangeStart:(uint64_t)start length:(uint64_t)length;
- (void)markExplicitHigherMipWritten;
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
- (nullable NVMTLTexture *)ensureAlignedRenderTargetShadowTexture;
- (nullable NVMTLTexture *)ensureXrFloatShadowTexture;
- (void)forceAlphaOneTicSwizzle;
@property(nonatomic, readonly, nullable) NVMTLTexture *xrFloatShadowTex;
@property(nonatomic, assign) BOOL xrShadowValid;
- (void)syncCpuToXrFloatShadowIfNeeded;
@property(nonatomic, readonly, nullable) NVMTLTexture *subRectShadowTex;
@property(nonatomic, readonly) BOOL isPrivTexPooled;
- (void)markPrivTexPoolRetired;
@property(nonatomic, readonly, nullable) NVMTLTexture *depthPteBacking;
@property(nonatomic, readonly) uint64_t subRectBackingGpuVa;
@property(nonatomic, readonly, nullable) const NVMTLTextureLayout *subRectBackingLayout;
@property(nonatomic, assign) BOOL subRectShadowSynced;
@property(nonatomic, assign) uint32_t subRectLastSeed;
- (void)addInFlightGpuRef;
- (void)releaseInFlightGpuRef;
- (BOOL)isGpuIdle;
- (BOOL)isGpuWriteIdle;
- (BOOL)isComplete;
- (BOOL)isWriteComplete;
- (void)waitUntilComplete;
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

@interface NVMTLPrivatePoolSlab : NSObject {
  @public
    NVMTLHeap *heap;
    NSUInteger capacity;
    NSUInteger cursor;
    std::atomic<uint32_t> liveCount;
    bool retired;
    bool zeroing;
    uint64_t idleSinceNs;
}
@end

@interface NVMTLPrivTexPoolSlab : NSObject {
  @public
    NVMTLHeap *heap;
    NSUInteger capacity;
    std::vector<std::pair<NSUInteger, NSUInteger>> freeRanges;
    uint32_t liveCount;
    uint64_t idleSinceNs;
}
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
- (nullable NVMTLBuffer *)newPooledBufferWithLength:(NSUInteger)length
                                            options:(MTLResourceOptions)options
                                          zeroBytes:(nullable NSUInteger *)outZeroBytes;
- (nullable NVMTLBuffer *)newPooledBufferAtOffset:(NSUInteger)offset
                                           length:(NSUInteger)length
                                          options:(MTLResourceOptions)options
                                             slab:(nullable NVMTLPrivatePoolSlab *)slab;
- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
                                       offset:(NSUInteger)offset;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset;
- (nullable NVMTLTexture *)newPooledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                                   offset:(NSUInteger)offset
                                                     size:(NSUInteger)size
                                                    align:(NSUInteger)align
                                                     slab:(NVMTLPrivTexPoolSlab *)slab
                                                 poolSize:(NSUInteger)poolSize;
- (void)registerDepthPteBacking:(NVMTLTexture *)tex;
- (nullable NSArray<NVMTLTexture *> *)depthPteBackingsSnapshot;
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
- (NSArray<id<MTLAllocation>> *)allCommittedAllocations API_AVAILABLE(macos(15.0));
@property(nonatomic, assign) uint64_t currentGeneration;
@property(nonatomic, assign) uint64_t expiredGeneration;
- (uint64_t)generationForAllocation:(id<MTLAllocation>)allocation API_AVAILABLE(macos(15.0));
- (void)commit;
- (NSArray *)committedAllocationsSnapshot NS_RETURNS_RETAINED;
@end

static constexpr uint32_t kNVMTLFenceStageRenderVertex = (1u << 0);
static constexpr uint32_t kNVMTLFenceStageRenderFragment = (1u << 1);
static constexpr uint32_t kNVMTLFenceStageCompute = (1u << 2);
static constexpr uint32_t kNVMTLFenceStageBlit = (1u << 3);

@interface NVMTLFence : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nullable, copy) NSString *label;
@property(nonatomic, readonly) uint64_t semGpuVa;
@property(nonatomic, readonly, nullable) NVMTLBuffer *semBackingBuffer;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device;
- (void)markUpdatedByStages:(uint32_t)stageMask;
- (uint32_t)advanceSignalValueForStages:(uint32_t)stageMask;
- (uint32_t)currentSignalValue;
- (uint32_t)lastUpdatedStages;
@end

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
@property(nonatomic, readonly) BOOL isStatistic;
@property(nonatomic, readonly) NSUInteger recordStride;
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

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device arguments:(NSArray<MTLArgumentDescriptor *> *)arguments;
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
- (nullable instancetype)initWithFunctionType:(MTLFunctionType)type
                                         name:(NSString *)name
                                       device:(NVMTLDevice *)device
                                   functionId:(uint64_t)functionId;
@end

@interface NVMTLVisibleFunctionTable : MTLIOAccelVisibleFunctionTable
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NVMTLBuffer *backingBuffer;
@property(nonatomic, readonly) uint64_t backingGpuVa;
@property(nonatomic, readonly) NSUInteger functionCount;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor;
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
@property(nonatomic, readonly) NSString *entryName;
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
- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                     entryName:(nullable NSString *)entryName
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
                        isGLIR:(BOOL)isGLIR
             inputsDescription:(nullable NSData *)inputsDescription
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants;
- (nullable id<MTLFunction>)newFunctionWithPluginData:(nullable NSData *)pluginData bitcodeType:(uint8_t)bitcodeType;
- (nullable id)reflectionWithOptions:(MTLPipelineOption)options;
- (void)nvDetachDeviceOwner;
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
- (nullable id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                                                error:(NSError *_Nullable *_Nullable)error;
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                completionHandler:(void (^)(id<MTLFunction> _Nullable function, NSError *_Nullable error))completionHandler;
- (void)nvDetachDeviceOwner;
@end

struct NVMTLStageHwCbufs {
    uint8_t num_cbufs;
    uint8_t hw_cbuf_only_bits;
    uint8_t slots[NV_MAX_HW_CBUFS];
    uint32_t max_bytes[NV_MAX_HW_CBUFS];
    uint32_t hw_cbuf_only_slot_mask;
};

@interface NVMTLRenderPipelineState : _MTLRenderPipelineState
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) const NVMTLRenderPipelineHW *hwPipeline;
@property(nonatomic, readonly, nullable) NVMTLBuffer *vertexShaderBuffer;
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
@property(nonatomic, readonly) uint32_t vsActiveBufMask;
@property(nonatomic, readonly) uint32_t fsActiveBufMask;
@property(nonatomic, readonly) uint32_t vsWriteBufMask;
@property(nonatomic, readonly) uint32_t fsWriteBufMask;
@property(nonatomic, readonly) uint32_t objWriteBufMask;
@property(nonatomic, readonly) uint32_t meshWriteBufMask;
@property(nonatomic, readonly) const uint64_t *vsWriteTexMask;
@property(nonatomic, readonly) const uint64_t *fsWriteTexMask;
@property(nonatomic, readonly) const uint64_t *objWriteTexMask;
@property(nonatomic, readonly) const uint64_t *meshWriteTexMask;
@property(nonatomic, readonly) const uint64_t *vsReadTexMask;
@property(nonatomic, readonly) const uint64_t *fsReadTexMask;
@property(nonatomic, readonly) const uint64_t *fsSamePixelTexMask;
@property(nonatomic, readonly) BOOL isMeshPipeline;
@property(nonatomic, readonly) BOOL hasObjectShader;
@property(nonatomic, readonly) BOOL hasStorageWrites;
@property(nonatomic, readonly) BOOL hasIndirectArgBuf;
@property(nonatomic, readonly) BOOL vsUsesBaseDraw;
@property(nonatomic, readonly) uint32_t maxSlmBytesPerLane;
@property(nonatomic, readonly) uint32_t maxCrsBytesPerWarp;
@property(nonatomic, readonly) uint64_t icbTemplateGpuVa;
@property(nonatomic, readonly, nullable) MTLRenderPipelineReflection *synthesizedReflection;
@property(nonatomic, readonly) uint64_t reflectionUsageFlags;
@property(nonatomic, strong, nullable) id originatingMTL4Descriptor;
- (nullable MTLRenderPipelineReflection *)reflection;
- (uint64_t)icbNoHwCbufTemplateGpuVa;
- (NVMTLRenderPipelineState *)icbNoHwCbufPipeline;
- (NVMTLRenderPipelineState *)unalignedVariantForMaxBufferAlign:(uint8_t)align;
- (MTLResourceID)gpuResourceID;
- (uint64_t)uniqueIdentifier;
- (const NVMTLRenderPipelineHW *)hwPipelineForObjectThreads:(MTLSize)objThreads
                                                meshThreads:(MTLSize)meshThreads
                                             outExtraBuffer:
                                                 (NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outExtraBuffer;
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
- (nullable id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)function;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
                                            (MTLVisibleFunctionTableDescriptor *)descriptor
                                                                        stage:(MTLRenderStages)stage;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor;
- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:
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
@property(nonatomic, readonly) const NVMTLComputeBindingSummary *bindingSummary;
@property(nonatomic, readonly) NVMTLShaderCodeSlice codeSlice;
@property(nonatomic, readonly, nullable) NVMTLBuffer *shaderBuffer;
@property(nonatomic, readonly) const uint32_t *inlineSamplers;
@property(nonatomic, readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property(nonatomic, readonly) NSUInteger threadExecutionWidth;
@property(nonatomic, readonly) NSUInteger staticThreadgroupMemoryLength;
@property(nonatomic, readonly) uint64_t icbTemplateGpuVa;
@property(nonatomic, readonly) uint8_t nvConvKind;
@property(nonatomic, readonly) uint64_t nvConvPipelineId;
@property(nonatomic, readonly) BOOL isOpenCL;
@property(nonatomic, strong, nullable) MTLComputePipelineReflection *storedReflection;
@property(nonatomic, assign) MTLSize requiredThreadsPerThreadgroupValue;
- (nullable MTLComputePipelineReflection *)reflection;
- (MTLSize)requiredThreadsPerThreadgroup;
- (MTLResourceID)gpuResourceID;
- (uint64_t)uniqueIdentifier;
- (void)nvDetachDeviceOwner;

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                        partial:(BOOL)partial
                 maxBufferAlign:(uint8_t)maxBufferAlign
             disableUnwrittenRo:(BOOL)disableUnwrittenRo
             openclWriteFmtBits:(uint64_t)clWriteFmtBits
           openclInlineDispatch:(BOOL)clInlineDispatch
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary;

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                        partial:(BOOL)partial
                 maxBufferAlign:(uint8_t)maxBufferAlign
             disableUnwrittenRo:(BOOL)disableUnwrittenRo
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary;

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                        partial:(BOOL)partial
                 maxBufferAlign:(uint8_t)maxBufferAlign
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary;

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
                 maxBufferAlign:(uint8_t)maxBufferAlign
                   outCodeSlice:(NVMTLShaderCodeSlice *)outSlice
                outShaderBuffer:(NVMTLBuffer *__autoreleasing _Nullable *_Nullable)outBuffer
              outBindingSummary:(const NVMTLComputeBindingSummary *_Nullable *_Nullable)outSummary;

- (const NVAirShaderResult *_Nullable)
    airResultForThreadsPerGroup:(MTLSize)threads
                     nonuniform:(BOOL)nonuniform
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

struct NVMTLRtSnapRect {
    uint32_t x0;
    uint32_t y0;
    uint32_t x1;
    uint32_t y1;
};

static constexpr uint32_t kNVMTLRtSnapMaxRects = 8u;

static inline void nvmtlRtSnapAddDirtyRect(NVMTLRtSnapRect *rects,
                                           uint32_t *count,
                                           bool *fullDirty,
                                           uint32_t x0,
                                           uint32_t y0,
                                           uint32_t x1,
                                           uint32_t y1,
                                           uint32_t rtW,
                                           uint32_t rtH) {
    if (!rects || !count || !fullDirty || *fullDirty || rtW == 0u || rtH == 0u) {
        return;
    }
    if (x1 > rtW) {
        x1 = rtW;
    }
    if (y1 > rtH) {
        y1 = rtH;
    }
    if (x0 >= x1 || y0 >= y1) {
        return;
    }
    const uint64_t fullArea = static_cast<uint64_t>(rtW) * static_cast<uint64_t>(rtH);
    const uint64_t newArea = static_cast<uint64_t>(x1 - x0) * static_cast<uint64_t>(y1 - y0);
    if (newArea * 2ull >= fullArea) {
        *fullDirty = true;
        *count = 0u;
        return;
    }
    uint32_t n = *count;
    for (uint32_t i = 0u; i < n; ++i) {
        NVMTLRtSnapRect &r = rects[i];
        if (x0 <= r.x1 && x1 >= r.x0 && y0 <= r.y1 && y1 >= r.y0) {
            if (r.x0 < x0) x0 = r.x0;
            if (r.y0 < y0) y0 = r.y0;
            if (r.x1 > x1) x1 = r.x1;
            if (r.y1 > y1) y1 = r.y1;
            r = rects[n - 1u];
            --n;
            i = UINT32_MAX; // re-check merged rect against remaining entries
        }
    }
    if (n < kNVMTLRtSnapMaxRects) {
        rects[n++] = {x0, y0, x1, y1};
    } else {
        uint32_t bx0 = x0, by0 = y0, bx1 = x1, by1 = y1;
        for (uint32_t i = 0u; i < n; ++i) {
            if (rects[i].x0 < bx0) bx0 = rects[i].x0;
            if (rects[i].y0 < by0) by0 = rects[i].y0;
            if (rects[i].x1 > bx1) bx1 = rects[i].x1;
            if (rects[i].y1 > by1) by1 = rects[i].y1;
        }
        rects[0] = {bx0, by0, bx1, by1};
        n = 1u;
    }
    uint64_t totalArea = 0ull;
    for (uint32_t i = 0u; i < n; ++i) {
        totalArea += static_cast<uint64_t>(rects[i].x1 - rects[i].x0) *
                     static_cast<uint64_t>(rects[i].y1 - rects[i].y0);
    }
    if (totalArea * 2ull >= fullArea) {
        *fullDirty = true;
        *count = 0u;
        return;
    }
    *count = n;
}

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

struct NVMTLPendingRtKey {
    uint64_t key;
    uint32_t fmt;
    uint16_t level;
    uint16_t slice;
};

uint64_t nvmtlSubRectBackingKey(NVMTLTexture *_Nullable root);

@interface NVMTLCommandBuffer : MTLIOAccelCommandBuffer {
  @public
    uint32_t _segmentGen;
}
@property(nonatomic, readonly) NVMTLDevice *nvDevice;
@property(nonatomic, readonly) NVMTLCommandQueue *nvQueue;
@property(nonatomic, readonly) BOOL needSysmemWrite;

- (nullable instancetype)initWithQueue:(NVMTLCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode;
- (NVMTLPushBuf *)pushBuffer;
- (NVMTLPushBuf *)ensurePushSpaceDwords:(size_t)needDwords;
- (void)trackResource:(nullable id)resource;
- (void)trackResource:(nullable __unsafe_unretained id)resource access:(uint32_t)access;
- (void)retainDriverObject:(nullable id)obj;
- (void)trackRawResource:(nullable id)resource access:(uint32_t)access;
- (void)trackHeap:(nullable id<MTLHeap>)heap access:(uint32_t)access;
- (void)markNeedsSysmemWrite;
- (void)markRenderStorageWrite;
- (void)clearPendingRenderStorageWrite;
- (BOOL)hasPendingRenderStorageWrite;
- (BOOL)hasAnyResidencySets;
- (void)markUsedNonCopyEngine;
- (void)markUsedGraphicsEngine;
- (void)markUsedComputeEngine;
- (BOOL)noteAndFlushRenderReadTexture:(nullable id)texture;
- (BOOL)flushPendingRenderBarrierIfNeeded;
- (void)clearPendingRenderHazardState;
- (void)markPendingRenderHazardUnknown;
- (void)didEndCommandEncoder;
- (BOOL)beginRenderPassWithWrittenKeys:(const struct NVMTLPendingRtKey *_Nullable)keys
                                 count:(uint32_t)count
                               unknown:(BOOL)unknown
                       checkPrevRender:(BOOL)checkPrevRender;
- (NVMTLComputeHazardState *)computeHazardState;
- (void)resetComputeHazardState;
- (BOOL)subRectNeedsPullForRoot:(NVMTLTexture *)root outSeed:(uint32_t *)outSeed;
- (void)markSubRectSyncedForRoot:(NVMTLTexture *)root seed:(uint32_t)seed;
- (void)invalidateSubRectBackingForRoot:(NVMTLTexture *)root;
- (void)addBlitBytes:(uint64_t)bytes;
- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0));
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count API_AVAILABLE(macos(15.0));
- (void)adoptTransientSlabs:(NSArray<NVMTLBuffer *> *)slabs;
- (nullable NVMTLTexture *)acquireCopyStagingTextureForSource:(NVMTLTexture *)srcTex
                                                        width:(uint32_t)width
                                                       height:(uint32_t)height;
- (nullable NVMTLTexture *)acquireRenderCopyStagingTextureWithFormat:(MTLPixelFormat)format
                                                               width:(uint32_t)width
                                                              height:(uint32_t)height
                                                           excluding:(nullable NVMTLTexture *)excluded;
- (nullable NVMTLTexture *)acquireExactCopyStagingTextureForSource:(NVMTLTexture *)srcTex
                                                             width:(uint32_t)width
                                                            height:(uint32_t)height
                                                         mipLevels:(uint32_t)mipLevels
                                                  needStorageWrite:(BOOL)needStorageWrite;
- (void)releaseExactCopyStagingTexture:(nullable NVMTLTexture *)tex;
- (BOOL)hasCachedRtSnapshots;
- (nullable NVMTLTexture *)checkoutCachedRtSnapshotForEffective:(NVMTLTexture *)eff
                                                          level:(uint32_t)lvl
                                                          slice:(uint32_t)slice
                                                          width:(uint32_t)w
                                                         height:(uint32_t)h
                                                      mipLevels:(uint32_t)mips
                                               needStorageWrite:(BOOL)needStorageWrite
                                                 outHasFullBase:(bool *)outHasFullBase
                                                   outFullDirty:(bool *)outFullDirty
                                                  outDirtyRects:(NVMTLRtSnapRect *)outRects
                                                  outDirtyCount:(uint32_t *)outCount;
- (void)returnCachedRtSnapshot:(NVMTLTexture *)snap
                  forEffective:(NVMTLTexture *)eff
                        attach:(nullable NVMTLTexture *)att
                         level:(uint32_t)lvl
                         slice:(uint32_t)slice
                           rtW:(uint32_t)rtW
                           rtH:(uint32_t)rtH
                     mipLevels:(uint32_t)mips
                   hasFullBase:(BOOL)hasFullBase
                     fullDirty:(BOOL)fullDirty
                    dirtyRects:(const NVMTLRtSnapRect *)rects
                    dirtyCount:(uint32_t)count
                      wroteAny:(BOOL)wroteAny;
- (void)noteRtWriteForEffective:(NVMTLTexture *)eff
                         attach:(nullable NVMTLTexture *)att
                          level:(uint32_t)lvl
                          slice:(uint32_t)slice
                            rtW:(uint32_t)rtW
                            rtH:(uint32_t)rtH
                      fullDirty:(BOOL)fullDirty
                     dirtyRects:(const NVMTLRtSnapRect *)rects
                     dirtyCount:(uint32_t)count;
- (void)invalidateRtSnapshotsForTexture:(nullable NVMTLTexture *)tex;
- (void)invalidateAllRtSnapshots;
- (void)deferFreeTicSlot:(uint32_t)slot;
- (void)keepSampler:(nullable id<MTLSamplerState>)sampler;
- (void)deferFreeTscSlot:(uint32_t)slot;
- (void)markComputePipelineError;
- (void)markPushBufferError;
- (void)markReplayError:(NSString *)message;
- (void)trackPendingResidencySets;
- (void)flushPushBufferToGpfifoWithSync:(BOOL)sync;
- (void)appendIndirectPushGpuVa:(uint64_t)gpuVa dwordCount:(uint32_t)dwords syncWait:(BOOL)syncWait;
- (void)recordSlmForBytesPerLane:(uint32_t)slmBytesPerLane crsBytesPerWarp:(uint32_t)crsBytesPerWarp;
- (BOOL)prepareForHardwareSubmissionLockedOnQueue:(NVMTLCommandQueue *)queue flushFence:(BOOL)flushFence;
- (void)encodeKernelSyncResource:(id)rawResource
                              op:(uint32_t)op
                           flags:(uint32_t)flags
                           slice:(uint32_t)slice
                           level:(uint32_t)level
                          offset:(uint64_t)offset
                          length:(uint64_t)length;
- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align;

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
- (void)commitAndHold;
- (BOOL)commitAndWaitUntilSubmitted;
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline;
- (void)nvEncodeTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier;
- (void)nvEncodeResolveTimestampsFromVa:(uint64_t)srcVa
                                   toVa:(uint64_t)dstVa
                                  count:(uint32_t)count
                             backingRes:(nullable id)srcRes;
@end

@interface NVMTLRenderCommandEncoder : MTLIOAccelRenderCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor;
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor
                               hadEntryBarrier:(BOOL)hadEntryBarrier;
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor
                               hadEntryBarrier:(BOOL)hadEntryBarrier
                                 recordHazards:(BOOL)recordHazards
                               checkPrevRender:(BOOL)checkPrevRender;
- (nullable instancetype)initDetachedWithDevice:(NVMTLDevice *)device
                                    renderWidth:(uint32_t)renderWidth
                                   renderHeight:(uint32_t)renderHeight
                                       hasDepth:(BOOL)hasDepth
                                     hasStencil:(BOOL)hasStencil
                               visibilityBuffer:(nullable id<MTLBuffer>)visibilityBuffer
                                     openGLMode:(BOOL)openGLMode
                                pointCoordYFlip:(BOOL)pointCoordYFlip
                            hasCustomSampleLocs:(BOOL)hasCustomSampleLocs
                               customSampleLocs:(nullable const uint32_t *)customSampleLocs
                                 colorAttachTex:(NVMTLTexture *const _Nullable *_Nullable)colorAttachTex
                        colorAttachEffectiveTex:(NVMTLTexture *const _Nullable *_Nullable)colorAttachEffectiveTex
                               colorAttachLevel:(nullable const uint32_t *)colorAttachLevel
                               colorAttachSlice:(nullable const uint32_t *)colorAttachSlice
                           colorAttachTrueLevel:(nullable const uint32_t *)colorAttachTrueLevel
                           colorAttachTrueSlice:(nullable const uint32_t *)colorAttachTrueSlice
                       initialColorClearBarrier:(BOOL)initialColorClearBarrier;
- (void)mergeIntoCommandBuffer:(NVMTLCommandBuffer *)commandBuffer;
- (void)nvApplyRawBufferVa:(uint64_t)gpuVa
                    length:(uint32_t)len
           attributeStride:(NSUInteger)stride
                   atIndex:(NSUInteger)index
                     stage:(MTLRenderStages)stage;
- (void)nvApplyResolvedBufferVa:(uint64_t)gpuVa
               resolvedResource:(nullable id)resolvedRes
                 resolvedOffset:(uint64_t)resolvedOff
              resolvedRemaining:(uint64_t)resolvedRem
                         length:(uint32_t)len
                attributeStride:(NSUInteger)stride
                        atIndex:(NSUInteger)index
                          stage:(MTLRenderStages)stage;
- (void)nvApplyRawTextureHandle:(uint32_t)ticHandle atIndex:(NSUInteger)index stage:(MTLRenderStages)stage;
- (void)nvApplyRawSamplerHandle:(uint32_t)tscHandle atIndex:(NSUInteger)index stage:(MTLRenderStages)stage;
- (void)nvDrawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                     indexCount:(NSUInteger)indexCount
                      indexType:(MTLIndexType)indexType
                  indexBufferVa:(uint64_t)idxVa
              indexBufferLength:(NSUInteger)idxLen
                  instanceCount:(NSUInteger)instanceCount
                     baseVertex:(NSInteger)baseVertex
                   baseInstance:(NSUInteger)baseInstance;
- (void)nvDrawPrimitives:(MTLPrimitiveType)primitiveType indirectBufferVa:(uint64_t)indVa;
- (void)nvDrawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                      indexType:(MTLIndexType)indexType
                  indexBufferVa:(uint64_t)idxVa
              indexBufferLength:(NSUInteger)idxLen
               indirectBufferVa:(uint64_t)indVa;
- (void)nvDrawMeshThreadgroupsWithIndirectBufferVa:(uint64_t)indVa
                       threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                         threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup;
- (void)nvSampleTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier;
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
                                  dispatchType:(MTLDispatchType)dispatchType;
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(nullable MTLComputePassDescriptor *)descriptor;
- (void)nvApplyRawBufferVa:(uint64_t)gpuVa length:(uint32_t)len atIndex:(NSUInteger)index;
- (void)nvApplyResolvedBufferVa:(uint64_t)gpuVa
               resolvedResource:(nullable id)resolvedRes
                 resolvedOffset:(uint64_t)resolvedOff
              resolvedRemaining:(uint64_t)resolvedRem
                         length:(uint32_t)len
                        atIndex:(NSUInteger)index;
- (void)nvApplyRawTextureHandle:(uint32_t)ticHandle atIndex:(NSUInteger)index;
- (void)nvApplyRawSamplerHandle:(uint32_t)tscHandle atIndex:(NSUInteger)index;
- (void)nvDispatchThreadgroupsWithIndirectBufferVa:(uint64_t)indVa threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)nvSampleTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier;
- (void)nvBarrierWithFullFlush;
- (NVMTLDevice *)nvConvDevice;
- (NVMTLCommandBuffer *)nvConvCommandBuffer;
- (nullable NVMTLComputePipelineState *)nvConvPipeline;
- (void)nvConvSetPipeline:(nullable NVMTLComputePipelineState *)pipeline;
- (nullable id<MTLBuffer>)nvConvBufferAtIndex:(uint32_t)index outOffset:(nullable NSUInteger *)outOffset;
- (const uint8_t *)nvConvKpBytes;
- (uint32_t)nvConvKpLen;
- (const uint8_t *)nvConvCpBytes;
- (uint32_t)nvConvCpLen;
- (BOOL)nvConvIn;
- (void)setNvConvIn:(BOOL)inFlight;
- (void)nvConvSaveSlot:(uint32_t)index into:(struct NVMTLConvSavedSlot *)outSlot;
- (void)nvConvRestoreSlot:(uint32_t)index from:(const struct NVMTLConvSavedSlot *)inSlot;
@end

struct NVMTLConvSavedSlot {
    id<MTLBuffer> _Nullable buf = nil;
    NSUInteger offset = 0u;
    uint64_t baseVa = 0ull;
    uint64_t bufLen = 0ull;
    uint64_t cbufVa = 0ull;
    uint32_t cbufSize = 0u;
    bool bound = false;
    bool rawVa = false;
};

BOOL NVMTLTensorConvTryDispatch(NVMTLComputeCommandEncoder *enc, MTLSize grid, MTLSize tg);
void NVMTLTensorGemmEnsureInstalled(void);

@interface NVMTLBinaryArchive : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nullable, copy) NSString *label;
@property(nonatomic, readonly) NSUInteger options;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLBinaryArchiveDescriptor *)descriptor
                                options:(NSUInteger)options
                                  error:(NSError *_Nullable *_Nullable)error;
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
- (BOOL)serializeToURL:(NSURL *)url error:(NSError *_Nullable *_Nullable)error;
- (BOOL)serializeToURL:(NSURL *)url options:(NSUInteger)options error:(NSError *_Nullable *_Nullable)error;
- (NSArray<NSString *> *)keys;
- (NSArray<NSString *> *)archiveFunctionIds;
- (NSString *)formattedDescription:(NSUInteger)indent;
- (NVAirShaderResult *_Nullable)copyResultForKey:(const uint8_t[32])key;
- (NVAirShaderResult *_Nullable)copyResultForName:(NSString *)name maxThreads:(uint16_t *)maxThreads;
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
@end

#if defined(__MAC_26_0)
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
#endif

#endif
