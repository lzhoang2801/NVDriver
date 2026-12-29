//
// NVMTLEncoders.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLRenderPass.hpp"
#import <objc/message.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>

static constexpr uint32_t kMaxChunkDw = 1u << 20;
static constexpr uint32_t kRenderPushDwords = 2048u;
static constexpr uint32_t kAllVertexStreams = (1u << NVMTL_MAX_VERTEX_STREAMS) - 1u;
static constexpr NSUInteger kComputeBlitThreshold = 64u * 1024u;

static NVMTLPrimitiveType toHwPrimitiveType(MTLPrimitiveType p) {
    switch (p) {
    case MTLPrimitiveTypePoint:
        return NVMTL_PRIM_POINT;
    case MTLPrimitiveTypeLine:
        return NVMTL_PRIM_LINE;
    case MTLPrimitiveTypeLineStrip:
        return NVMTL_PRIM_LINE_STRIP;
    case MTLPrimitiveTypeTriangleStrip:
        return NVMTL_PRIM_TRIANGLE_STRIP;
    case MTLPrimitiveTypeTriangle:
    default:
        return NVMTL_PRIM_TRIANGLE;
    }
}

static uint64_t resolveBufferGpuVa(id<MTLBuffer> buf, NSUInteger offset) {
    const uint64_t base = buf.gpuAddress;
    return base && offset <= UINT64_MAX - base ? base + offset : 0;
}

// Linked function IDs are pipeline-local even when table bindings outlive a pipeline switch.
using NVMTLFunctionTableOwners = std::unordered_map<NSUInteger, id>;

static bool recordTableOwner(NVMTLFunctionTableOwners &owners, NSUInteger index, id pipeline) {
    try {
        return owners.emplace(index, pipeline).second;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

static bool compatibleFunctionTables(const NVMTLFunctionTableOwners &owners, id pipeline) {
    for (const auto &entry : owners)
        if (entry.second != pipeline)
            return false;
    return true;
}

static bool resolveIcbPipeline(id pipeline,
                               bool inheritBuffers,
                               std::initializer_list<const NVMTLFunctionTableOwners *> stages,
                               uint64_t &templateVa) {
    if (inheritBuffers) {
        for (const auto *owners : stages) {
            if (owners->empty())
                continue;
            // Explicit slots must select the same pipeline as every inherited table.
            if (!pipeline)
                pipeline = owners->begin()->second;
            if (!compatibleFunctionTables(*owners, pipeline))
                return false;
        }
    }
    templateVa = [pipeline icbTemplateGpuVa];
    return !pipeline || templateVa;
}

static bool validVisibleFunctionTables(NVMTLDevice *device,
                                       NVAirStage stage,
                                       const id<MTLVisibleFunctionTable> _Nullable *_Nonnull tables,
                                       NSRange range) {
    if (!tables || !functionTableRangeFits(range, NV_ROOT_CBUF_MAX_BUFFERS))
        return false;
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(tables[i]);
        if (table && (![table isKindOfClass:[NVMTLVisibleFunctionTable class]] ||
                      table.nvDevice != device ||
                      table.stage != stage ||
                      !table.pipeline))
            return false;
    }
    return true;
}

static uint64_t drawBufferAddress(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger size, NSUInteger alignment) {
    const NSUInteger length = buffer.length;
    if (offset % alignment || offset > length || size > length - offset)
        return 0u;
    const uint64_t base = resolveBufferGpuVa(buffer, 0u);
    return base && offset <= UINT64_MAX - base ? base + offset : 0u;
}

static uint32_t resolveTextureHandle(id<MTLTexture> tex) {
    if (tex && [tex isKindOfClass:[NVMTLTexture class]]) {
        return static_cast<NVMTLTexture *>(tex).shaderTextureHandle;
    }
    return 0u;
}

static uint32_t resolveSamplerHandle(id<MTLSamplerState> samp) {
    if (samp && [samp isKindOfClass:[NVMTLSamplerState class]]) {
        // Bindless texture handles pack TSC index in bits [31:20] and TIC index in bits [19:0].
        return nvmtlSamplerHandle(static_cast<NVMTLSamplerState *>(samp).tscSlot);
    }
    return 0u;
}

static uint32_t boundTextureAccess(id<MTLTexture> texture) {
    constexpr NSUInteger allowed =
        MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
    for (id<MTLTexture> view = texture; view; view = view.parentTexture) {
        const MTLTextureUsage usage = view.usage;
        if (!(usage & MTLTextureUsageShaderRead) || (usage & ~allowed))
            return kNVMTLResAccessReadWrite;
    }
    return kNVMTLResAccessRead;
}

static uint32_t toResAccessFromUsage(MTLResourceUsage usage) {
    uint32_t access = 0u;
    if ((usage & MTLResourceUsageWrite) != 0u) {
        access |= kNVMTLResAccessWrite;
    }
    // Older clients can still submit the sample bit independently of read.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    if ((usage & (MTLResourceUsageRead | MTLResourceUsageSample)) != 0u) {
#pragma clang diagnostic pop
        access |= kNVMTLResAccessRead;
    }
    return access ? access : kNVMTLResAccessRead;
}

static void trackHeapResources(NVMTLCommandBuffer *cmdBuf, id<MTLHeap> heap) {
    if (!cmdBuf || !heap) {
        return;
    }
    [cmdBuf trackHeap:heap access:kNVMTLResAccessReadWrite];
}

static uint32_t allocateBlitTic(NVMTLDevice *dev,
                                NVMTLCommandBuffer *cmdBuf,
                                NVMTLTexture *source,
                                uint32_t level,
                                uint32_t slice,
                                NVMTLTextureViewType type,
                                bool stencil = false) {
    const NVMTLTextureLayout *layout = source.hwLayout;
    if (!layout || level >= layout->mip_levels || !source.textureGpuVa) {
        return 0u;
    }
    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = source.pixelFormat;
    if (stencil) {
        if (source.pixelFormat == MTLPixelFormatDepth32Float_Stencil8)
            view.mtl_pixel_format = MTLPixelFormatX32_Stencil8;
        else if (source.pixelFormat == MTLPixelFormatDepth24Unorm_Stencil8)
            view.mtl_pixel_format = MTLPixelFormatX24_Stencil8;
    }
    view.view_type = type;
    view.base_level = level;
    view.num_levels = 1u;
    view.base_array_layer = slice;
    view.array_len = 1u;
    view.swizzle[0] = NVMTL_SWIZZLE_R;
    view.swizzle[1] = NVMTL_SWIZZLE_G;
    view.swizzle[2] = NVMTL_SWIZZLE_B;
    view.swizzle[3] = NVMTL_SWIZZLE_A;
    NVMTLTicDesc tic {};
    if (!nvmtl_texture_pack_tic(dev.hwInfo, layout, &view, source.textureGpuVa, &tic)) {
        return 0u;
    }
    const uint32_t slot = [dev allocTicSlotsWithDescriptors:&tic count:1];
    if (slot) {
        [cmdBuf deferFreeTicSlot:slot];
    }
    return slot;
}

struct NVMTLBlitSource {
    uint32_t tic;
    uint32_t sampler;
    uint32_t draw0;
    NVMTLCopyAspect aspect = NVMTL_COPY_ASPECT_ALL;
    uint32_t depthTic = 0;
    MTLMultisampleDepthResolveFilter depthFilter = MTLMultisampleDepthResolveFilterSample0;
    bool yInvert = false;
};

static bool emitFullscreenBlitPass(NVMTLDevice *dev,
                                   NVMTLCommandBuffer *cmdBuf,
                                   const NVMTLShaderCodeSlice &vs,
                                   const NVMTLShaderCodeSlice &fs,
                                   NVMTLTexture *dstTex,
                                   uint32_t dstLevel,
                                   uint32_t dstSlice,
                                   const NVMTLBlitSource &src,
                                   const NVMTLRenderPassDesc *pass = nullptr) {
    const bool depth = src.aspect == NVMTL_COPY_ASPECT_DEPTH;
    const bool stencil = src.aspect == NVMTL_COPY_ASPECT_STENCIL;
    const NVMTLTextureLayout *layout = dstTex.hwLayout;
    if (!layout || dstLevel >= layout->mip_levels || dstLevel >= 32u || !src.tic) {
        return false;
    }
    const uint32_t dstW = pass ? pass->render_width : std::max(1u, layout->width >> dstLevel);
    const uint32_t dstH = pass ? pass->render_height : std::max(1u, layout->height >> dstLevel);
    [cmdBuf trackResource:vs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:fs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:dstTex access:kNVMTLResAccessWrite];

    const NVMTLDeviceInfo *hw = dev.hwInfo;

    NVMTLRenderPassDesc rp {};
    rp.render_width = dstW;
    rp.render_height = dstH;
    rp.layer_count = 1u;
    rp.sample_count = 1u;
    if (depth || stencil) {
        rp.depth_stencil.has_depth = depth;
        rp.depth_stencil.has_stencil = stencil;
        rp.depth_stencil.is_compressed = [cmdBuf trackCompressedAttachment:dstTex];
        rp.depth_stencil.layout = layout;
        rp.depth_stencil.gpu_va = dstTex.textureGpuVa;
        rp.depth_stencil.mip_level = dstLevel;
        rp.depth_stencil.base_slice = dstSlice;
        rp.depth_stencil.slice_count = 1u;
        rp.depth_stencil.depth_load_action = NVMTL_LOAD_DONT_CARE;
        rp.depth_stencil.stencil_load_action = stencil ? NVMTL_LOAD_CLEAR : NVMTL_LOAD_DONT_CARE;
    } else {
        rp.color_count = 1u;
        rp.color[0].enabled = true;
        rp.color[0].is_compressed = [cmdBuf trackCompressedAttachment:dstTex];
        rp.color[0].layout = layout;
        rp.color[0].mtl_pixel_format = static_cast<uint64_t>(dstTex.pixelFormat);
        rp.color[0].gpu_va = dstTex.textureGpuVa;
        rp.color[0].mip_level = dstLevel;
        rp.color[0].base_slice = dstSlice;
        rp.color[0].slice_count = 1u;
        rp.color[0].load_action = NVMTL_LOAD_DONT_CARE;
    }
    NVMTLRenderPass::ColorShadow shadow {};
    if (rp.color_count && nvmtl_render_pass_needs_shadow(&rp) && !shadow.redirect(cmdBuf, rp, 0, dstTex))
        return false;
    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:kRenderPushDwords];
    if (!nvmtl_emit_barrier(hw, pb) || !nvmtl_emit_render_pass_begin(hw, pb, &rp)) {
        return false;
    }

    NVMTLRenderPipelineHW pipe {};
    pipe.vertex_shader.enabled = true;
    pipe.vertex_shader.hdr_gpu_va = vs.gpuVa;
    pipe.vertex_shader.total_size = vs.totalSize;
    pipe.vertex_shader.num_gprs = vs.numGprs;
    pipe.fragment_shader.enabled = true;
    pipe.fragment_shader.hdr_gpu_va = fs.gpuVa;
    pipe.fragment_shader.total_size = fs.totalSize;
    pipe.fragment_shader.num_gprs = fs.numGprs;
    pipe.rasterization_enabled = true;
    pipe.sample_count = 1u;
    pipe.fragment_shader.writes_depth = depth;
    pipe.color_count = rp.color_count;
    pipe.blend[0].write_mask = NVMTL_WRITE_ALL;

    NVMTLRasterState rs {};
    rs.cull_mode = NVMTL_CULL_NONE;
    rs.front_face = NVMTL_WINDING_CW;
    rs.fill_mode = NVMTL_FILL_SOLID;
    rs.line_width = 1.0f;
    NVMTLDepthStencilStateHW ds {};
    ds.depth_test_enable = depth;
    ds.depth_write_enable = depth;
    ds.depth_compare = NVMTL_CMP_ALWAYS;
    NVMTLViewport vp {0.0, 0.0, static_cast<double>(dstW), static_cast<double>(dstH), 0.0, 1.0};
    NVMTLScissorRect sc {0u, 0u, dstW, dstH};
    if (!nvmtl_emit_render_pipeline(hw, pb, &pipe) ||
        !nvmtl_emit_raster_state(hw, pb, &rs) ||
        !nvmtl_emit_viewport(hw, pb, 0u, &vp) ||
        !nvmtl_emit_scissor(hw, pb, 0u, &sc)) {
        return false;
    }
    NVMTLRootCbuf fsCb {};
    fsCb.sample_count = rp.sample_count;
    fsCb.textures[0] = src.tic;
    fsCb.textures[1] = src.depthTic;
    fsCb.samplers[0] = src.sampler;
    fsCb.base_draw[0] = src.draw0;
    fsCb.base_draw[1] = static_cast<uint32_t>(src.depthFilter);
    fsCb.base_draw[2] = src.yInvert ? dstH : 0u;

    // Without shader stencil export, replace one bit per draw over a stencil-only clear.
    if (stencil) {
        ds.stencil_enable = true;
        ds.front.compare = NVMTL_CMP_ALWAYS;
        ds.front.depth_pass = NVMTL_STENCIL_REPLACE;
    }
    for (uint32_t mask = 1u; mask <= (stencil ? UINT8_MAX : 1u); mask <<= 1u) {
        if (stencil) {
            ds.front.write_mask = static_cast<uint8_t>(mask);
            ds.back = ds.front;
            fsCb.base_draw[3] = mask;
        }
        NVMTLGpuSlabAlloc cbSlab = [cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
        if (!cbSlab.valid || !cbSlab.cpuPtr)
            return false;
        memcpy(cbSlab.cpuPtr, &fsCb, sizeof(fsCb));
        if (!nvmtl_emit_depth_stencil_state(hw, pb, &ds, UINT8_MAX, UINT8_MAX, depth, stencil) ||
            !nvmtl_emit_bind_root_cbuf_graphics(hw, pb, cbSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT) ||
            !nvmtl_emit_draw_primitives(hw, pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u))
            return false;
    }
    return !shadow.linear || shadow.copy(cmdBuf, false);
}

static constexpr MTLStages kQueueRenderStages API_AVAILABLE(macos(26.0)) =
    MTLStageVertex | MTLStageFragment | MTLStageTile | MTLStageObject | MTLStageMesh;

static bool needsQueueBarrier(MTLStages after, MTLStages before, MTLStages consumers) API_AVAILABLE(macos(26.0)) {
#ifdef DEBUG
    constexpr auto known = kQueueRenderStages |
                           MTLStageResourceState |
                           MTLStageDispatch |
                           MTLStageBlit |
                           MTLStageAccelerationStructure |
                           MTLStageMachineLearning;
    if ((after != MTLStageAll && (after & ~known)) || (before != MTLStageAll && (before & ~known))) {
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSLog(@"NVMTLDriver unknown queue barrier stages after=%#lx before=%#lx", after, before);
        });
    }
#endif
    // Queue stamps order channel switches. Drain all producers locally for the requested consumer stages.
    return after && (before & consumers);
}

static uint32_t toFenceRenderStages(MTLRenderStages stages) {
    uint32_t mask = 0u;
    if ((stages & MTLRenderStageVertex) != 0u) {
        mask |= kNVMTLFenceStageRenderVertex;
    }
    if ((stages & MTLRenderStageFragment) != 0u) {
        mask |= kNVMTLFenceStageRenderFragment;
    }
    if (mask == 0u) {
        mask = kNVMTLFenceStageRenderVertex | kNVMTLFenceStageRenderFragment;
    }
    return mask;
}

static uint32_t toHwRenderStageMask(MTLRenderStages stages) {
    uint32_t mask = 0u;
    if ((stages & MTLRenderStageVertex) != 0u) {
        mask |= NVMTL_STAGE_BIT_VERTEX;
    }
    if ((stages & MTLRenderStageFragment) != 0u) {
        mask |= NVMTL_STAGE_BIT_FRAGMENT;
    }
    return mask;
}

struct DetachedResource {
    id resource;
    uint32_t access;
};

static bool emitFencePacket(NVMTLCommandBuffer *cmdBuf,
                            const NVMTLDeviceInfo *hw,
                            NVMTLPushBuf *pb,
                            id<MTLFence> fence,
                            NVMTLFenceEngine engine,
                            uint32_t releaseStages,
                            uint32_t hwStages = 0u,
                            std::vector<NVMTLFenceOp> *detached = nullptr) {
    if (!fence || ![fence isKindOfClass:[NVMTLFence class]])
        return true;
    auto *nvFence = static_cast<NVMTLFence *>(fence);
    const uint64_t semVa = nvFence.semGpuVa;
    if (!hw || !pb || !pb->base || pb->overflowed || !semVa)
        return false;

    NVMTLFenceOp op {nvFence, nullptr, releaseStages};
    NVMTLFenceOp *pending;
    if (detached) {
        if (!appendCommandRecord(*detached, op))
            return false;
        pending = &detached->back();
    } else {
        pending = [cmdBuf recordFenceOperation:op];
        if (!pending)
            return false;
    }
    // Submission order determines both signal and wait values, even when the wait was encoded first.
    return releaseStages ? nvmtl_emit_fence_release(hw, pb, engine, hwStages, semVa, 0u, &pending->payload)
                         : nvmtl_emit_fence_acquire(hw, pb, engine, semVa, 0u, &pending->payload);
}

struct NVMTLEncoderSample {
    NVMTLCounterSampleBuffer *buffer;
    NSUInteger start;
    NSUInteger end;
};

template <class Descriptor>
static bool planEncoderSamples(NVMTLCommandBuffer *cmdBuf,
                               Descriptor *descriptor,
                               std::vector<NVMTLEncoderSample> &samples) {
    auto *attachments = [descriptor sampleBufferAttachments];
    for (NSUInteger i = 0; i < kNVMTLMaxSampleAttachments; ++i) {
        auto *attachment = attachments[i];
        if (![attachment.sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]])
            continue;
        auto *buffer = static_cast<NVMTLCounterSampleBuffer *>(attachment.sampleBuffer);
        NVMTLEncoderSample sample {buffer, attachment.startOfEncoderSampleIndex, attachment.endOfEncoderSampleIndex};
        if (!appendCommandRecord(samples, sample)) {
            [cmdBuf markPushBufferError];
            return false;
        }
    }
    for (const auto &sample : samples)
        [cmdBuf trackResource:sample.buffer];
    return true;
}

static bool emitEncoderSamples(NVMTLCommandBuffer *cmdBuf,
                               const std::vector<NVMTLEncoderSample> &samples,
                               bool start,
                               decltype(&nvmtl_emit_timestamp_compute) emit) {
    for (const auto &sample : samples) {
        const NSUInteger index = start ? sample.start : sample.end;
        if (index < sample.buffer.sampleCount && !emit(cmdBuf.nvDevice.hwInfo,
                                                       [cmdBuf ensurePushSpaceDwords:kNVMTLTimestampDwords],
                                                       sample.buffer.backingGpuVa + index * kNVMTLCounterReportBytes,
                                                       true))
            return false;
    }
    return true;
}

static bool finishRenderPass(NVMTLDevice *dev, NVMTLCommandBuffer *cmdBuf, const NVMTLRenderPass &pass) {
    NVMTLRenderPassDesc resolves {};
    NVMTLDepthStencilAttachmentHW stencilDst {};
    if (!pass.planStores(dev.hwInfo, resolves, stencilDst))
        return false;
    for (uint32_t i = 0; i < pass.hw.color_count; ++i) {
        if (pass.shadows[i].linear &&
            pass.color[i].store == MTLStoreActionStore &&
            !pass.shadows[i].copy(cmdBuf, false))
            return false;
    }
    if (pass.zcullCandidate)
        [cmdBuf finishZcullWithStore:pass.depth.store == MTLStoreActionStore &&
                                     !pass.depth.resolve.texture &&
                                     !resolves.depth_stencil.has_depth];
    for (const auto &sample : pass.samples) {
        for (NSUInteger index : sample.end) {
            if (index < sample.buffer.sampleCount &&
                !nvmtl_emit_timestamp_3d(dev.hwInfo,
                                         [cmdBuf ensurePushSpaceDwords:kNVMTLTimestampDwords],
                                         sample.buffer.backingGpuVa + index * kNVMTLCounterReportBytes,
                                         true))
                return false;
        }
    }
    if (!resolves.color_count && !resolves.depth_stencil.has_depth && !stencilDst.has_stencil)
        return true;
    const auto vs = [dev builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
    if (!vs.valid)
        return false;
    const auto &ds = pass.hw.depth_stencil;
    auto resolve = [&](const NVMTLRenderPass::Attachment &slot,
                       uint32_t srcLevel,
                       uint32_t srcSlice,
                       const auto &dst,
                       NVMTLCopyAspect aspect,
                       NVAirBuiltinShader kind) {
        const auto fs = [dev builtinShaderSlice:kind];
        if (!fs.valid)
            return false;
        const bool stencil = aspect == NVMTL_COPY_ASPECT_STENCIL;
        NVMTLBlitSource src {};
        src.aspect = aspect;
        src.draw0 = pass.hw.sample_count;
        src.yInvert = slot.resolve.yInvert;
        if (aspect == NVMTL_COPY_ASPECT_DEPTH ||
            (stencil && pass.stencilFilter == MTLMultisampleStencilResolveFilterDepthResolvedSample))
            src.depthFilter = pass.depthFilter;
        const bool selectDepth = stencil && src.depthFilter != MTLMultisampleDepthResolveFilterSample0;
        auto *target = static_cast<NVMTLTexture *>(slot.resolve.texture);
        [cmdBuf trackResource:slot.texture access:kNVMTLResAccessRead];
        if (selectDepth)
            [cmdBuf trackResource:pass.depth.texture access:kNVMTLResAccessRead];
        for (uint32_t layer = 0; layer < resolves.layer_count; ++layer) {
            src.tic = allocateBlitTic(dev, cmdBuf, slot.texture, srcLevel, srcSlice + layer, NVMTL_VIEW_2D, stencil);
            if (!src.tic)
                return false;
            if (selectDepth) {
                src.depthTic = allocateBlitTic(
                    dev, cmdBuf, pass.depth.texture, ds.mip_level, ds.base_slice + layer, NVMTL_VIEW_2D);
                if (!src.depthTic)
                    return false;
            }
            if (!emitFullscreenBlitPass(
                    dev, cmdBuf, vs, fs, target, dst.mip_level, dst.base_slice + layer, src, &resolves))
                return false;
        }
        return true;
    };
    for (uint32_t i = 0; i < resolves.color_count; ++i) {
        const auto &src = pass.hw.color[i];
        if (resolves.color[i].enabled && !resolve(pass.color[i],
                                                  src.mip_level,
                                                  src.base_slice,
                                                  resolves.color[i],
                                                  NVMTL_COPY_ASPECT_ALL,
                                                  NVAIR_BUILTIN_MSAA_RESOLVE_FS))
            return false;
    }
    if (resolves.depth_stencil.has_depth && !resolve(pass.depth,
                                                     ds.mip_level,
                                                     ds.base_slice,
                                                     resolves.depth_stencil,
                                                     NVMTL_COPY_ASPECT_DEPTH,
                                                     NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS))
        return false;
    return !stencilDst.has_stencil || resolve(pass.stencil,
                                              ds.has_depth ? ds.stencil_mip_level : ds.mip_level,
                                              ds.has_depth ? ds.stencil_base_slice : ds.base_slice,
                                              stencilDst,
                                              NVMTL_COPY_ASPECT_STENCIL,
                                              NVAIR_BUILTIN_MSAA_STENCIL_RESOLVE_FS);
}

static constexpr size_t kDetachedPushBytes = 64u * 1024u;

static void initRootCbufNullBuffers(NVMTLRootCbuf &cbuf, uint64_t zeroPageVa) {
    if (zeroPageVa == 0ull) {
        return;
    }
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        if (cbuf.buffers[i] == 0ull) {
            cbuf.buffers[i] = zeroPageVa;
            cbuf.buffer_sizes[i] = 0u;
        }
    }
}

struct NVMTLCbufBinding {
    uint64_t va;
    uint32_t size;
};

static bool validIndirectRange(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger size) {
    return (offset & 3u) == 0u && offset <= buffer.length && size <= buffer.length - offset;
}

static uint32_t directHwCbufSize(const NVMTLDeviceInfo *hw, uint64_t va, uint32_t len, uint32_t required) {
    return len >= required ? nvmtl_cbuf_binding_size(hw, va, len) : 0;
}

static bool needsHwCbufCopy(const NVMTLDeviceInfo *hw, const NVMTLRootCbuf &root, const NVMTLStageHwCbufs *stage) {
    for (uint32_t i = 0; i < stage->num_cbufs && i < NV_MAX_HW_CBUFS; ++i) {
        const auto slot = stage->slots[i];
        if (slot < NV_ROOT_CBUF_MAX_BUFFERS &&
            root.buffers[slot] &&
            root.buffer_sizes[slot] &&
            !directHwCbufSize(hw, root.buffers[slot], root.buffer_sizes[slot], stage->max_bytes[i]))
            return true;
    }
    return false;
}

template <typename Allocate>
static NVMTLCbufBinding resolveHwCbuf(NVMTLDevice *dev,
                                      NVMTLPushBuf *pb,
                                      const NVMTLRootCbuf &root,
                                      uint32_t slot,
                                      uint32_t required,
                                      Allocate allocate,
                                      bool &didCopy) {
    const uint64_t va = slot < NV_ROOT_CBUF_MAX_BUFFERS ? root.buffers[slot] : 0ull;
    const uint32_t len = slot < NV_ROOT_CBUF_MAX_BUFFERS ? root.buffer_sizes[slot] : 0u;
    if (va && len) {
        const uint32_t directSize = directHwCbufSize(dev.hwInfo, va, len, required);
        if (directSize) {
            return {va, directSize};
        }

        // Reflection bounds every promoted load, including the last dynamically indexed element.
        const uint32_t span = required ? required : len;
        const uint32_t bounded = span > NV_HW_CBUF_MAX_BYTES ? NV_HW_CBUF_MAX_BYTES : span;
        const uint32_t copyBytes = len < bounded ? len : bounded;
        const uint32_t allocBytes = (bounded + kNVMTLSlabMask) & ~kNVMTLSlabMask;
        NVMTLGpuSlabAlloc tmp = allocate(allocBytes);
        if (tmp.valid && tmp.gpuVa && tmp.size >= allocBytes && pb && (tmp.cpuPtr || allocBytes == copyBytes)) {
            if (allocBytes > copyBytes) {
                memset(static_cast<uint8_t *>(tmp.cpuPtr) + copyBytes, 0, allocBytes - copyBytes);
            }
            if (nvmtl_emit_copy_buffer(dev.hwInfo, pb, va, tmp.gpuVa, copyBytes)) {
                didCopy = true;
                return {tmp.gpuVa, allocBytes};
            }
        }
        return {};
    }
    const uint32_t size = required >= kNVMTLPageBytes ? kNVMTLPageBytes : (required + kNVMTLSlabMask) & ~kNVMTLSlabMask;
    return {dev.zeroPageGpuVa, size ? size : kNVMTLSlabAlignment};
}

struct NVMTLDispatchPlan {
    struct Axis {
        uint32_t grid;
        uint32_t nominal;
        uint32_t groups;
        uint32_t tail;
        uint32_t limit;
        uint32_t runs;

        void configure(NSUInteger extent, NSUInteger stride, NSUInteger groupCount, uint32_t maxGroups) {
            grid = static_cast<uint32_t>(extent);
            nominal = static_cast<uint32_t>(stride);
            groups = static_cast<uint32_t>(groupCount);
            const uint32_t last = grid - (groups - 1u) * nominal;
            tail = last < nominal ? last : 0u;
            limit = maxGroups;
            const uint32_t full = groups - (tail != 0u);
            runs = (full > limit ? 1u + (full - 1u) / limit : (full != 0u)) + (tail != 0u);
        }
    };

    Axis axes[3];
    size_t count;
    bool partial;

    NVMTLDispatchPlan(MTLSize grid, MTLSize threads, MTLSize groups) {
        // Only height and depth are restricted to 16-bit group counts in a QMD.
        axes[0].configure(grid.width, threads.width, groups.width, UINT32_MAX);
        axes[1].configure(grid.height, threads.height, groups.height, UINT16_MAX);
        axes[2].configure(grid.depth, threads.depth, groups.depth, UINT16_MAX);
        count = static_cast<size_t>(axes[0].runs) * axes[1].runs * axes[2].runs;
        partial = axes[0].tail || axes[1].tail || axes[2].tail;
    }

    bool needsOrigin() const { return partial || count > 1u; }

    void select(size_t index, NVMTLRootCbuf &root, NVAirQmdDesc &qd) const {
        for (unsigned i = 0; i < 3; ++i) {
            const Axis &axis = axes[i];
            uint32_t run = 0u;
            if (axis.runs > 1u) {
                run = static_cast<uint32_t>(index % axis.runs);
                index /= axis.runs;
            }
            const bool last = axis.tail && run == axis.runs - 1u;
            const uint32_t origin = last ? axis.groups - 1u : run * axis.limit;
            const uint32_t full = axis.groups - (axis.tail != 0u);
            root.grid_threads[i] = axis.grid;
            root.grid_groups[i] = axis.groups;
            root.dispatch_tg[i] = axis.nominal;
            root.group_origin[i] = origin;
            root.tg_threads[i] = last ? axis.tail : axis.nominal;
            qd.grid_size[i] = last ? 1u : std::min(full - origin, axis.limit);
            qd.local_size[i] = static_cast<uint16_t>(root.tg_threads[i]);
        }
    }
};

struct NVMTLRenderBuffers {
    __strong id<MTLBuffer> slots[NV_ROOT_CBUF_MAX_BUFFERS] {};
    uint32_t bound = 0u;

    void bind(NSUInteger index, id<MTLBuffer> buffer) {
        slots[index] = buffer;
        const uint32_t bit = 1u << index;
        bound = buffer ? bound | bit : bound & ~bit;
    }
};

@implementation NVMTLRenderCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    BOOL _isDetached;
    BOOL _detachedEnded;
    BOOL _detachedMerged;
    BOOL _detOverflowError;
    BOOL _detUsedCompute;
    BOOL _detUsedFragmentInterlock;
    std::vector<DetachedResource> _detachedResources;
    std::vector<NVMTLFenceOp> _detachedFenceOps;
    NSMutableArray<NVMTLBuffer *> *_detachedSlabs;
    uint8_t *_detSlabCpu;
    uint64_t _detSlabGpu;
    size_t _detSlabCap;
    size_t _detSlabCursor;
    NVMTLGpuSlabAlloc _detPushSlab;
    NVMTLPushBuf _detPb;
    size_t _detFlushedDwords;
    std::vector<NVMTLGpfifoWireEntry> _detGpfifo;
    std::vector<uint32_t> _detFreeTics;
    std::vector<uint32_t> _detFreeTscs;
    uint32_t _detReqSlm;
    uint32_t _detReqCrs;
    std::vector<NVAirIcbRenderPrepParams *> _detTemplateDemand;

    NVMTLRenderPipelineState *_pipeline;
    const NVMTLRenderPipelineHW *_emittedHwPipe;
    NVMTLDepthStencilState *_depthStencil;
    NVMTLHW3DState _hw3d;
    NVMTLViewport _viewports[NVMTL_MAX_VIEWPORTS];
    NVMTLScissorRect _scissors[NVMTL_MAX_VIEWPORTS];
    uint16_t _viewportValidMask;
    uint16_t _scissorValidMask;
    NVMTLRenderBuffers _vsBuffers, _fsBuffers, _objBuffers, _meshBuffers;
    NVMTLFunctionTableOwners _vsTableOwners, _fsTableOwners, _objTableOwners, _meshTableOwners;
    NVMTLRootCbuf _vsCbuf;
    id<MTLBuffer> _factorBuffer;
    NSUInteger _factorOffset;
    NSUInteger _factorInstanceStride;
    float _factorScale;
    NVMTLRootCbuf _fsCbuf;
    NVMTLRootCbuf _objCbuf;
    NVMTLRootCbuf _meshCbuf;
    uint64_t _vsBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _vsBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _fsBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _fsBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _objBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _objBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t _objectLines;
    uint32_t _objTgLengths[NV_ROOT_CBUF_MAX_TG_BUFFERS];
    uint64_t _meshBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _meshBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t _vsStreamDirtyMask;
    bool _hasDepth;
    bool _hasStencil;
    bool _nullBufferBindsEnabled;
    bool _rasterDirty;
    bool _dsDirty;
    bool _vsCbufDirty;
    bool _fsCbufDirty;
    bool _objCbufDirty;
    bool _meshCbufDirty;
    uint32_t _copiedHwCbufStages;
    uint32_t _frontStencilRef;
    uint32_t _backStencilRef;
    uint32_t _drawId;
    uint64_t _lastVsCbVa;
    uint64_t _lastObjCbVa;
    uint64_t _lastMeshCbVa;
    uint64_t _visBufVa;
    uint64_t _visBufLen;
    bool _visActive;
    bool _visBoolean;
    bool _visAccumulate;
    uint64_t _visOffset;
    std::unique_ptr<NVMTLRenderPass> _pass;
    std::unique_ptr<NVMTLRenderPass::ResolveChanges> _resolveChanges;
    std::vector<NVMTLRenderPass::ColorShadow> _detachedShadows;
    uint32_t _sampleCount;
    NVAirRenderTargetFormats _formats;
    bool _supportsColorMapping;
    uint8_t _colorMap[NVMTL_MAX_COLOR_TARGETS];
}

- (id)device {
    return _nvDevice;
}

- (void)syncCanonicalRasterState {
    const bool wantGlMode = _hw3d.pass_opengl_mode || _hw3d.pipeline_opengl_mode;
    const bool wantPointLl = (_hw3d.pipeline_point_coord_lower_left != _hw3d.pass_point_coord_y_flip);
    const bool wantPrimEn = !_hw3d.pipeline_is_mesh &&
                            !(_pipeline && _pipeline.hwPipeline->tessellation.enabled) &&
                            _hw3d.primitive_restart_enabled;
    const uint32_t wantPrimIdx =
        _hw3d.prim_restart_override
            ? _hw3d.prim_restart_override_index
            : (_hw3d.indexed_prim_restart_valid ? _hw3d.indexed_prim_restart_index : UINT32_MAX);

    if (_hw3d.raster.opengl_mode != wantGlMode) {
        _hw3d.raster.opengl_mode = wantGlMode;
        _rasterDirty = true;
        for (uint32_t i = 0u; i < NVMTL_MAX_VIEWPORTS; ++i) {
            if ((_viewportValidMask & (1u << i)) != 0u) {
                _viewports[i].opengl_mode = wantGlMode;
                if (!nvmtl_emit_viewport(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], i, &_viewports[i]))
                    [self markEncodingError];
            }
        }
    }
    if (_hw3d.raster.point_coord_lower_left != wantPointLl) {
        _hw3d.raster.point_coord_lower_left = wantPointLl;
        _rasterDirty = true;
    }
    if (_hw3d.raster.primitive_restart_enable != wantPrimEn ||
        _hw3d.raster.primitive_restart_index != wantPrimIdx ||
        (!_hw3d.pipeline_is_mesh && _hw3d.hw_prim_restart_disabled_by_mesh)) {
        _hw3d.raster.primitive_restart_enable = wantPrimEn;
        _hw3d.raster.primitive_restart_index = wantPrimIdx;
        _rasterDirty = true;
    }
}

- (bool)matchesRenderPass:(const NVMTLRenderPipelineHW *)pipeline {
    if (!pipeline || pipeline->sample_count != _sampleCount)
        return false;
    const auto &requested = pipeline->formats;
    auto matches = [](uint16_t format, uint16_t attachment) {
        return format == MTLPixelFormatInvalid || format == attachment;
    };
    unsigned used = 0;
    for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        if (!requested.color[i])
            continue;
        const unsigned physical = _colorMap[i];
        if (requested.color[i] != _formats.color[physical] || (used & (1u << physical)))
            return false;
        used |= 1u << physical;
    }
    return matches(requested.depth, _formats.depth) && matches(requested.stencil, _formats.stencil);
}

- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap *)mapping API_AVAILABLE(macos(26.0)) {
    if (!_supportsColorMapping) {
        [self markEncodingError];
        return;
    }
    uint8_t map[NVMTL_MAX_COLOR_TARGETS];
    for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        const NSUInteger physical = mapping ? [mapping getPhysicalIndexForLogicalIndex:i] : i;
        if (physical >= NVMTL_MAX_COLOR_TARGETS) {
            [self markEncodingError];
            return;
        }
        map[i] = static_cast<uint8_t>(physical);
    }
    if (memcmp(_colorMap, map, sizeof(map))) {
        memcpy(_colorMap, map, sizeof(map));
        _emittedHwPipe = nullptr;
    }
}

- (bool)emitRenderPipeline:(NVMTLRenderPipelineHW &)pipe push:(NVMTLPushBuf *)pb {
    if (_supportsColorMapping) {
        // SET_CT_SELECT routes shader outputs. Blend and write enables address physical targets.
        NVMTLBlendAttachmentHW blend[NVMTL_MAX_COLOR_TARGETS] {};
        uint8_t map[NVMTL_MAX_COLOR_TARGETS];
        unsigned used = 0;
        for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            if (pipe.formats.color[i]) {
                map[i] = _colorMap[i];
                used |= 1u << map[i];
                blend[map[i]] = pipe.blend[i];
            }
        }
        for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            if (!pipe.formats.color[i]) {
                map[i] = __builtin_ctz(~used);
                used |= 1u << map[i];
            }
        }
        if (!nvmtl_emit_color_map(pb, pipe.color_count, map))
            return false;
        memcpy(pipe.blend, blend, sizeof(blend));
        pipe.color_count = NVMTL_MAX_COLOR_TARGETS;
    }
    pipe.opengl_mode |= _hw3d.pass_opengl_mode;
    return nvmtl_emit_render_pipeline(_nvDevice.hwInfo, pb, &pipe);
}

- (void)initCommonStateWithPass:(const NVMTLRenderPass &)pass {
    const bool passGl = pass.openGLMode;
    const bool passYFlip = pass.pointCoordYFlip;
    const uint32_t renderWidth = pass.hw.render_width;
    const uint32_t renderHeight = pass.hw.render_height;
    id<MTLBuffer> visBuf = pass.visibilityBuffer;
    _sampleCount = pass.hw.sample_count;
    _supportsColorMapping = pass.supportsColorMapping;
    for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i)
        _colorMap[i] = i;
    for (unsigned i = 0; i < pass.hw.color_count; ++i)
        _formats.color[i] = static_cast<uint16_t>(pass.color[i].texture.pixelFormat);
    _formats.depth = static_cast<uint16_t>(pass.depth.texture.pixelFormat);
    _formats.stencil = static_cast<uint16_t>(pass.stencil.texture.pixelFormat);
    memset(&_hw3d, 0, sizeof(_hw3d));
    _hw3d.pass_opengl_mode = passGl;
    _hw3d.pass_point_coord_y_flip = passYFlip;
    _hw3d.raster.cull_mode = NVMTL_CULL_NONE;
    _hw3d.raster.front_face = NVMTL_WINDING_CW;
    _hw3d.raster.fill_mode = NVMTL_FILL_SOLID;
    _hw3d.raster.depth_clip = true;
    _hw3d.raster.opengl_mode = passGl;
    _hw3d.raster.viewport_transform_disable = false;
    _hw3d.raster.point_coord_lower_left = passYFlip;
    _hw3d.primitive_restart_enabled = true;
    _hw3d.raster.primitive_restart_enable = true;
    _hw3d.raster.primitive_restart_index = UINT32_MAX;
    _hw3d.raster.point_size = 1.0f;
    _hw3d.raster.depth_bounds_enable = false;
    _hw3d.raster.depth_bounds_min = 0.0f;
    _hw3d.raster.depth_bounds_max = 1.0f;
    _hw3d.raster.line_width = 1.0f;
    _nullBufferBindsEnabled = false;
    _rasterDirty = true;
    _dsDirty = true;
    _vsCbufDirty = true;
    _fsCbufDirty = true;
    _objCbufDirty = true;
    _meshCbufDirty = true;
    _emittedHwPipe = nullptr;
    _lastVsCbVa = 0u;
    _lastObjCbVa = 0u;
    _lastMeshCbVa = 0u;
    _hasDepth = pass.hw.depth_stencil.has_depth;
    _hasStencil = pass.hw.depth_stencil.has_stencil;
    _frontStencilRef = 0u;
    _backStencilRef = 0u;
    _drawId = 0u;
    _factorScale = 1.0f;
    _visBufVa = visBuf ? resolveBufferGpuVa(visBuf, 0u) : 0u;
    _visBufLen = visBuf ? static_cast<uint64_t>(visBuf.length) : 0u;
    _visActive = false;
    _visOffset = 0u;
    _visAccumulate = pass.accumulateVisibility;

    memset(&_vsCbuf, 0, sizeof(_vsCbuf));
    memset(&_fsCbuf, 0, sizeof(_fsCbuf));
    memset(&_objCbuf, 0, sizeof(_objCbuf));
    memset(&_meshCbuf, 0, sizeof(_meshCbuf));
    _fsCbuf.sample_count = std::max(1u, _sampleCount);
    nvmtl_pack_sample_positions(&pass.hw, _fsCbuf.sample_locs);
    const uint64_t zeroVa = _nvDevice.zeroPageGpuVa;
    initRootCbufNullBuffers(_vsCbuf, zeroVa);
    initRootCbufNullBuffers(_fsCbuf, zeroVa);
    initRootCbufNullBuffers(_objCbuf, zeroVa);
    initRootCbufNullBuffers(_meshCbuf, zeroVa);
    memset(_vsBufBaseVa, 0, sizeof(_vsBufBaseVa));
    memset(_vsBufLen, 0, sizeof(_vsBufLen));
    memset(_fsBufBaseVa, 0, sizeof(_fsBufBaseVa));
    memset(_fsBufLen, 0, sizeof(_fsBufLen));
    memset(_objBufBaseVa, 0, sizeof(_objBufBaseVa));
    memset(_objBufLen, 0, sizeof(_objBufLen));
    memset(_objTgLengths, 0, sizeof(_objTgLengths));
    memset(_meshBufBaseVa, 0, sizeof(_meshBufBaseVa));
    memset(_meshBufLen, 0, sizeof(_meshBufLen));
    _vsStreamDirtyMask = 0u;

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:64u];
    memset(_viewports, 0, sizeof(_viewports));
    memset(_scissors, 0, sizeof(_scissors));
    _viewportValidMask = 0u;
    _scissorValidMask = 0u;
    NVMTLViewport defaultVp {0.0,
                             0.0,
                             static_cast<double>(renderWidth),
                             static_cast<double>(renderHeight),
                             0.0,
                             1.0,
                             _hw3d.raster.opengl_mode};
    NVMTLScissorRect defaultSc {0u, 0u, renderWidth, renderHeight};
    _viewports[0] = defaultVp;
    _viewportValidMask = 1u;
    _scissors[0] = defaultSc;
    _scissorValidMask = 1u;
    if (!nvmtl_emit_viewport(_nvDevice.hwInfo, pb, 0u, &defaultVp) ||
        !nvmtl_emit_scissor(_nvDevice.hwInfo, pb, 0u, &defaultSc))
        [self markEncodingError];
}

- (void)allocateDetachedPushSlab {
    _detPushSlab = [self allocTempBytes:kDetachedPushBytes align:kNVMTLSlabAlignment];
    _detFlushedDwords = 0u;
    if (_detPushSlab.valid && _detPushSlab.cpuPtr && _detPushSlab.gpuVa != 0u) {
        nvmtl_push_init(&_detPb,
                        static_cast<uint32_t *>(_detPushSlab.cpuPtr),
                        _detPushSlab.size / sizeof(uint32_t),
                        _detPushSlab.gpuVa);
    } else {
        _detOverflowError = YES;
        nvmtl_push_init(&_detPb, nullptr, 0u, 0u);
    }
}

- (void)flushDetachedPushWithSync:(BOOL)sync {
    if (_detPb.overflowed) {
        _detOverflowError = YES;
        [self allocateDetachedPushSlab];
        return;
    }
    size_t totalDw = nvmtl_push_dwords(&_detPb);
    if (totalDw <= _detFlushedDwords || _detPb.gpu_va == 0u) {
        return;
    }
    size_t pendingDw = totalDw - _detFlushedDwords;
    NVMTLGpfifoWireEntry entry {};
    entry.gpu_va = _detPb.gpu_va + static_cast<uint64_t>(_detFlushedDwords) * sizeof(uint32_t);
    entry.dword_count = static_cast<uint32_t>(pendingDw);
    entry.flags = sync ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
    if (!appendCommandRecord(_detGpfifo, entry)) {
        _detOverflowError = YES;
        return;
    }
    _detFlushedDwords = totalDw;
    if (_detPb.limit - _detPb.cur < kRenderPushDwords) {
        [self allocateDetachedPushSlab];
    }
}

- (NVMTLPushBuf *)activePushBuf {
    return _isDetached ? &_detPb : [_cmdBuf pushBuffer];
}

- (NVMTLPushBuf *)pushBufEnsureDwords:(size_t)needDwords {
    if (!_isDetached) {
        return [_cmdBuf ensurePushSpaceDwords:needDwords];
    }
    if (!_detPb.base || _detPb.overflowed || static_cast<size_t>(_detPb.limit - _detPb.cur) < needDwords) {
        [self flushDetachedPushWithSync:NO];
        if (!_detPb.base || _detPb.overflowed || static_cast<size_t>(_detPb.limit - _detPb.cur) < needDwords) {
            [self allocateDetachedPushSlab];
        }
    }
    return &_detPb;
}

- (NVMTLGpuSlabAlloc)allocTempBytes:(size_t)size align:(size_t)align {
    if (!_isDetached) {
        return [_cmdBuf allocTransientBytes:size align:align];
    }
    NVMTLGpuSlabAlloc out {};
    if (size == 0u || !_nvDevice) {
        return out;
    }
    if (align < 16u) {
        align = 16u;
    }
    if ((align & (align - 1u)) || _detSlabCursor > SIZE_MAX - (align - 1u)) {
        _detOverflowError = YES;
        return out;
    }
    size_t off = (_detSlabCursor + align - 1u) & ~(align - 1u);
    if (!_detSlabCpu || !_detSlabGpu || off > _detSlabCap || size > _detSlabCap - off) {
        NVMTLBuffer *slab = [_nvDevice acquireTransientSlabMinBytes:size];
        if (!slab) {
            _detOverflowError = YES;
            return out;
        }
        [_detachedSlabs addObject:slab];
        _detSlabCpu = static_cast<uint8_t *>([slab contents]);
        _detSlabGpu = [slab gpuAddress];
        _detSlabCap = [slab length];
        if (!_detSlabCpu || !_detSlabGpu || _detSlabCap < size) {
            _detOverflowError = YES;
            return out;
        }
        _detSlabCursor = 0u;
        off = 0u;
    }
    _detSlabCursor = off + size;
    out.gpuVa = _detSlabGpu + off;
    out.cpuPtr = _detSlabCpu + off;
    out.size = size;
    out.valid = true;
    return out;
}

- (void)trackRes:(nullable id)resource access:(uint32_t)access {
    if (!resource) {
        return;
    }
    if (!_isDetached) {
        [_cmdBuf trackResource:resource access:access];
        return;
    }
    if (!appendCommandRecord(_detachedResources, DetachedResource {resource, access}))
        _detOverflowError = YES;
}

- (void)trackRes:(nullable id)resource {
    [self trackRes:resource access:kNVMTLResAccessReadWrite];
}

- (void)trackHeapRes:(nullable id<MTLHeap>)heap {
    if (!heap) {
        return;
    }
    if (!_isDetached) {
        [_cmdBuf trackHeap:heap access:kNVMTLResAccessReadWrite];
        return;
    }
    [self trackRes:heap];
}

- (void)deferFreeTic:(uint32_t)slot {
    if (slot == 0u) {
        return;
    }
    if (!_isDetached) {
        [_cmdBuf deferFreeTicSlot:slot];
    } else if (!appendCommandRecord(_detFreeTics, slot)) {
        [_nvDevice freeTicSlots:slot count:1];
        _detOverflowError = YES;
    }
}

- (void)requireSlm:(uint32_t)slmBytesPerLane crs:(uint32_t)crsBytesPerWarp {
    if (!_isDetached) {
        [_cmdBuf recordSlmForBytesPerLane:slmBytesPerLane crsBytesPerWarp:crsBytesPerWarp];
        return;
    }
    if (slmBytesPerLane > _detReqSlm) {
        _detReqSlm = slmBytesPerLane;
    }
    if (crsBytesPerWarp > _detReqCrs) {
        _detReqCrs = crsBytesPerWarp;
    }
}

- (void)appendIndirectPush:(uint64_t)gpuVa dwords:(uint32_t)dwords syncWait:(BOOL)syncWait {
    if (gpuVa == 0u || dwords == 0u) {
        return;
    }
    if (!_isDetached) {
        [_cmdBuf appendIndirectPushGpuVa:gpuVa dwordCount:dwords syncWait:syncWait];
        return;
    }
    [self flushDetachedPushWithSync:NO];
    uint32_t rem = dwords;
    uint64_t curVa = gpuVa;
    BOOL first = YES;
    while (rem > 0u) {
        uint32_t chunk = (rem > kMaxChunkDw) ? kMaxChunkDw : rem;
        NVMTLGpfifoWireEntry entry {};
        entry.gpu_va = curVa;
        entry.dword_count = chunk;
        entry.flags = (first && syncWait) ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        if (!appendCommandRecord(_detGpfifo, entry)) {
            _detOverflowError = YES;
            return;
        }
        curVa += static_cast<uint64_t>(chunk) * sizeof(uint32_t);
        rem -= chunk;
        first = NO;
    }
}

- (void)dealloc {
    if (_isDetached && !_detachedMerged && _nvDevice) {
        if (_detachedSlabs.count > 0u) {
            [_nvDevice recycleTransientSlabs:_detachedSlabs];
        }
        for (uint32_t slot : _detFreeTics) {
            [_nvDevice freeTicSlots:slot count:1];
        }
        for (uint32_t slot : _detFreeTscs)
            [_nvDevice freeTscSlot:slot];
    }
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor {
    auto pass = NVMTLRenderPass::prepare(commandBuffer, descriptor);
    if (!pass) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer descriptor:descriptor];
    if (!self) {
        return nil;
    }

    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _isDetached = NO;

    if (!pass->begin(_cmdBuf, false)) {
        [_cmdBuf markPushBufferError];
        [super endEncoding];
        return nil;
    }
    _pass = std::move(pass);
    [self initCommonStateWithPass:*_pass];
    return self;
}

- (nullable instancetype)initDetachedWithDevice:(NVMTLDevice *)device pass:(const NVMTLRenderPass &)pass {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }

    _cmdBuf = nil;
    _nvDevice = device;
    _isDetached = YES;
    _detachedEnded = NO;
    _detachedMerged = NO;
    _detachedSlabs = [[NSMutableArray alloc] initWithCapacity:2];
    if (!_detachedSlabs)
        return nil;
    _detSlabCpu = nullptr;
    _detSlabGpu = 0u;
    _detSlabCap = 0u;
    _detSlabCursor = 0u;
    _detReqSlm = 0u;
    _detReqCrs = 0u;
    [self allocateDetachedPushSlab];
    if (_detOverflowError)
        return nil;
    for (const auto &shadow : pass.shadows) {
        if (shadow.linear && !appendCommandRecord(_detachedShadows, shadow))
            return nil;
    }
    [self initCommonStateWithPass:pass];
    return _detOverflowError ? nil : self;
}

- (void)mergeIntoCommandBuffer:(NVMTLCommandBuffer *)commandBuffer pass:(NVMTLRenderPass &)pass {
    if (!_isDetached || _detachedMerged || !commandBuffer) {
        return;
    }
    if (!_detachedEnded) {
        [self endEncoding];
    }
    _detachedMerged = YES;
    if (_resolveChanges) {
        _resolveChanges->apply(pass);
        _resolveChanges.reset();
    }
    if (_detOverflowError) {
        [commandBuffer markPushBufferError];
    }
    if (_detUsedCompute)
        [commandBuffer markUsedComputeEngine];
    if (_detUsedFragmentInterlock)
        [commandBuffer markUsedFragmentInterlock];
    if (_detReqSlm > 0u || _detReqCrs > 0u) {
        [commandBuffer recordSlmForBytesPerLane:_detReqSlm crsBytesPerWarp:_detReqCrs];
    }
    for (const auto &entry : _detachedResources) {
        if ([entry.resource isKindOfClass:[NVMTLSamplerState class]])
            [commandBuffer keepSampler:entry.resource];
        else
            [commandBuffer trackResource:entry.resource access:entry.access];
    }
    _detachedResources.clear();
    if (_detachedSlabs.count > 0u) {
        [commandBuffer adoptTransientSlabs:_detachedSlabs];
        [_detachedSlabs removeAllObjects];
    }
    for (const auto &op : _detachedFenceOps) {
        if (![commandBuffer recordFenceOperation:op]) {
            [commandBuffer markPushBufferError];
            break;
        }
    }
    _detachedFenceOps.clear();
    for (uint32_t slot : _detFreeTics) {
        [commandBuffer deferFreeTicSlot:slot];
    }
    _detFreeTics.clear();
    for (auto *params : _detTemplateDemand)
        [commandBuffer recordRenderTemplateDemand:params];
    _detTemplateDemand.clear();
    for (uint32_t slot : _detFreeTscs)
        [commandBuffer deferFreeTscSlot:slot];
    _detFreeTscs.clear();
    for (const NVMTLGpfifoWireEntry &e : _detGpfifo) {
        [commandBuffer appendIndirectPushGpuVa:e.gpu_va
                                    dwordCount:e.dword_count
                                      syncWait:(e.flags & NVMTL_GPFIFO_FLAG_SYNC) != 0u];
    }
    _detGpfifo.clear();
}

- (void)pushDebugGroup:(NSString *)string {
    if (!_isDetached) {
        [super pushDebugGroup:string];
    }
}

- (void)popDebugGroup {
    if (!_isDetached) {
        [super popDebugGroup];
    }
}

- (void)insertDebugSignpost:(NSString *)string {
    if (!_isDetached) {
        [super insertDebugSignpost:string];
    }
}

- (void)flushActiveVisibilityQuery {
    if (!_visActive || _visBufVa == 0u) {
        return;
    }
    NVMTLGpuSlabAlloc scratch = [self allocTempBytes:16u align:16u];
    if (!scratch.valid || !nvmtl_emit_occlusion_end(_nvDevice.hwInfo,
                                                    [self pushBufEnsureDwords:24u],
                                                    scratch.gpuVa,
                                                    _visBufVa + _visOffset,
                                                    _visBoolean,
                                                    _visAccumulate))
        [self markEncodingError];
    _visActive = false;
}

- (bool)bindStageHwCbufs:(const NVMTLStageHwCbufs *)hwCbufs
            fromRootCbuf:(const NVMTLRootCbuf *)rootCbuf
               stageMask:(uint32_t)stageMask
                 pushBuf:(NVMTLPushBuf *)pb {
    _copiedHwCbufStages &= ~stageMask;
    if (!hwCbufs || !rootCbuf || !pb || hwCbufs->num_cbufs == 0u) {
        return hwCbufs && rootCbuf && pb;
    }
    const uint32_t n = hwCbufs->num_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : hwCbufs->num_cbufs;
    NVMTLCbufBinding bindings[NV_MAX_HW_CBUFS] {};
    bool didCopy = false;
    auto allocate = [&](uint32_t bytes) { return [self allocTempBytes:bytes align:kNVMTLSlabAlignment]; };
    for (uint32_t k = 0u; k < n; ++k) {
        bindings[k] =
            resolveHwCbuf(_nvDevice, pb, *rootCbuf, hwCbufs->slots[k], hwCbufs->max_bytes[k], allocate, didCopy);
        if (!bindings[k].va)
            return false;
    }
    if (didCopy) {
        if (!nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb))
            return false;
        _copiedHwCbufStages |= stageMask;
    }
    for (uint32_t k = 0u; k < n; ++k) {
        if (!nvmtl_emit_bind_cbuf_graphics(
                _nvDevice.hwInfo, pb, 1u + k, bindings[k].va, bindings[k].size, stageMask, (k + 1u == n)))
            return false;
    }
    return true;
}

- (void)markEncodingError {
    if (_isDetached) {
        _detOverflowError = YES;
    } else {
        [_cmdBuf markPushBufferError];
    }
}

- (void)invalidateZcull {
    if (_pass && _pass->zcullCandidate) {
        [_cmdBuf finishZcullWithStore:NO];
        _pass->zcullCandidate = false;
    }
}

- (void)prepareDrawZcull {
    if (!_pass || !_pass->zcullCandidate)
        return;
    const auto *pipe = _emittedHwPipe;
    if (!pipe || pipe->fragment_shader.writes_depth) {
        [self invalidateZcull];
        return;
    }
    if (!pipe->rasterization_enabled || !_depthStencil)
        return;
    const auto ds = _depthStencil.hwState;
    if (!ds.depth_test_enable) {
        if (ds.depth_write_enable && !_hw3d.ds_write_disabled)
            [self invalidateZcull];
        return;
    }
    switch (ds.depth_compare) {
    case NVMTL_CMP_LESS:
    case NVMTL_CMP_LESS_EQUAL:
        [_cmdBuf selectZcullDirection:NO];
        break;
    case NVMTL_CMP_GREATER:
    case NVMTL_CMP_GREATER_EQUAL:
        [_cmdBuf selectZcullDirection:YES];
        break;
    default:
        [self invalidateZcull];
    }
}

- (void)trackRenderBuffers:(const NVMTLRenderBuffers &)buffers stage:(const NVMTLStageHwCbufs *)stage {
    const uint32_t reads = stage && !_isDetached ? stage->readOnlyBuffers : 0u;
    for (uint32_t mask = buffers.bound; mask; mask &= mask - 1u) {
        const unsigned index = __builtin_ctz(mask);
        id<MTLBuffer> buffer = buffers.slots[index];
        const bool readOnly = (reads & (1u << index)) &&
                              [buffer isKindOfClass:[NVMTLBuffer class]] &&
                              !static_cast<NVMTLBuffer *>(buffer).parentHeap;
        [self trackRes:buffer access:readOnly ? kNVMTLResAccessRead : kNVMTLResAccessReadWrite];
    }
}

- (bool)emitVertexStreams:(NVMTLPushBuf *)pb {
    const auto *pipe = _pipeline.hwPipeline;
    for (uint32_t mask = _vsStreamDirtyMask; mask; mask &= mask - 1u) {
        const unsigned i = __builtin_ctz(mask);
        const auto &stream = pipe->vertex_streams[i];
        if (!stream.enabled)
            continue;
        const uint32_t stride =
            stream.stride == NVAIR_ATTRIBUTE_STRIDE_DYNAMIC ? _vsCbuf.attribute_strides[i] : stream.stride;
        const uint32_t size = _vsCbuf.buffer_sizes[i];
        if (!nvmtl_emit_vertex_buffer(_nvDevice.hwInfo,
                                      pb,
                                      i,
                                      size ? _vsCbuf.buffers[i] : 0u,
                                      size,
                                      stride,
                                      stream.per_instance,
                                      stream.divisor))
            return false;
    }
    _vsStreamDirtyMask = 0;
    return true;
}

- (bool)emitDepthStencilState:(NVMTLPushBuf *)pb {
    if (!_dsDirty)
        return true;
    NVMTLDepthStencilStateHW state {};
    if (_depthStencil)
        state = _depthStencil.hwState;
    else
        state.depth_compare = NVMTL_CMP_ALWAYS;
    if (_hw3d.ds_write_disabled) {
        state.depth_write_enable = false;
        state.front.write_mask = 0u;
        state.back.write_mask = 0u;
    }
    uint32_t front = _frontStencilRef, back = _backStencilRef;
    if (_pipeline && _pipeline.hwPipeline->stencil_reference.enabled) {
        front = _pipeline.hwPipeline->stencil_reference.front;
        back = _pipeline.hwPipeline->stencil_reference.back;
    }
    if (!nvmtl_emit_depth_stencil_state(_nvDevice.hwInfo, pb, &state, front, back, _hasDepth, _hasStencil))
        return false;
    _dsDirty = false;
    return true;
}

- (bool)flushDrawStateWithBaseVertex:(int32_t)baseVertex baseInstance:(uint32_t)baseInstance indirect:(bool)indirect {
    if (!compatibleFunctionTables(_vsTableOwners, _pipeline) || !compatibleFunctionTables(_fsTableOwners, _pipeline))
        return false;
    [self trackRenderBuffers:_vsBuffers stage:indirect ? nullptr : _pipeline.vsHwCbufs];
    [self trackRenderBuffers:_fsBuffers stage:indirect ? nullptr : _pipeline.fsHwCbufs];
    if (_pipeline) {
        [self requireSlm:_pipeline.maxSlmBytesPerLane crs:_pipeline.maxCrsBytesPerWarp];
    }
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:kRenderPushDwords];
    if (!pb || !pb->base || pb->overflowed)
        return false;
    if (_pipeline && !_pipeline.isMeshPipeline && _emittedHwPipe != _pipeline.hwPipeline) {
        NVMTLRenderPipelineHW pipe = *_pipeline.hwPipeline;
        if ((_supportsColorMapping && ![self matchesRenderPass:&pipe]) || ![self emitRenderPipeline:pipe push:pb]) {
            return false;
        }
        _emittedHwPipe = _pipeline.hwPipeline;
    }
    [self syncCanonicalRasterState];
    if (_rasterDirty) {
        if (!nvmtl_emit_raster_state(_nvDevice.hwInfo, pb, &_hw3d.raster))
            return false;
        _rasterDirty = false;
        if (!_hw3d.pipeline_is_mesh) {
            _hw3d.hw_prim_restart_disabled_by_mesh = false;
        }
    }
    if (![self emitDepthStencilState:pb])
        return false;
    if (_vsStreamDirtyMask && _pipeline && ![self emitVertexStreams:pb])
        return false;

    const uint32_t bv = static_cast<uint32_t>(baseVertex);
    if (_vsCbuf.base_draw[0] != bv || _vsCbuf.base_draw[1] != baseInstance) {
        _vsCbuf.base_draw[0] = bv;
        _vsCbuf.base_draw[1] = baseInstance;
        _vsCbufDirty = true;
    }
    _vsCbuf.base_draw[2] = _drawId;
    _vsCbuf.base_draw[3] = 0u;
    _fsCbuf.base_draw[2] = _drawId;
    ++_drawId;

    const bool perSample = (_pipeline &&
                            _pipeline.hwPipeline->fragment_shader.uses_sample_shading &&
                            _pipeline.hwPipeline->sample_count > 1u);
    uint32_t wantMasks[NV_ROOT_CBUF_SAMPLE_MASK_WORDS];
    nvmtlSampleMasks(wantMasks, perSample);
    if (memcmp(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks)) != 0) {
        memcpy(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks));
        _fsCbufDirty = true;
    }

    auto bind = [&](const NVMTLRootCbuf &root, const NVMTLStageHwCbufs *cbufs, uint32_t stage) {
        const NVMTLGpuSlabAlloc slab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
        if (!slab.valid || !slab.cpuPtr || !slab.gpuVa || slab.size < sizeof(root))
            return false;
        memcpy(slab.cpuPtr, &root, sizeof(root));
        if (!nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, slab.gpuVa, stage) ||
            (_pipeline && ![self bindStageHwCbufs:cbufs fromRootCbuf:&root stageMask:stage pushBuf:pb]))
            return false;
        if (stage & NVMTL_STAGE_BIT_VERTEX)
            _lastVsCbVa = slab.gpuVa;
        return true;
    };
    uint32_t stages = NVMTL_STAGE_BIT_VERTEX;
    if (_pipeline && _pipeline.hwPipeline->tessellation.enabled)
        stages |= NVMTL_STAGE_BIT_TESSELLATION;
    if ((_vsCbufDirty || !_lastVsCbVa) && !bind(_vsCbuf, _pipeline.vsHwCbufs, stages))
        return false;
    if (_fsCbufDirty && !bind(_fsCbuf, _pipeline.fsHwCbufs, NVMTL_STAGE_BIT_FRAGMENT))
        return false;
    _vsCbufDirty = false;
    _fsCbufDirty = false;
    return !pb->overflowed;
}

- (bool)flushMeshDrawStateWithGrid:(MTLSize)gridGroups
                       gridThreads:(MTLSize)gridThreads
                             objTg:(MTLSize)objTg
                            meshTg:(MTLSize)meshTg
                           partial:(bool)partial
                          indirect:(bool)indirect {
    if (!_pipeline.isMeshPipeline ||
        (_pipeline.hasObjectShader && !compatibleFunctionTables(_objTableOwners, _pipeline)) ||
        !compatibleFunctionTables(_meshTableOwners, _pipeline) ||
        !compatibleFunctionTables(_fsTableOwners, _pipeline) ||
        !nvmtl_valid_mesh_grid(gridGroups.width, gridGroups.height, gridGroups.depth) ||
        gridThreads.width > UINT32_MAX ||
        gridThreads.height > UINT32_MAX ||
        gridThreads.depth > UINT32_MAX)
        return false;

    const NVMTLMeshBindings *bindings = nullptr;
    const NVMTLRenderPipelineHW *hwPipe = [_pipeline hwPipelineForObjectThreads:objTg
                                                                    meshThreads:meshTg
                                                                        partial:partial
                                                                       bindings:&bindings];
    if (![self matchesRenderPass:hwPipe])
        return false;
    if (!objTg.width)
        objTg = [_pipeline defaultMeshGroup:true];
    if (!meshTg.width)
        meshTg = [_pipeline defaultMeshGroup:false];
    [self trackRenderBuffers:_objBuffers stage:indirect ? nullptr : &bindings->object.cbufs];
    [self trackRenderBuffers:_meshBuffers stage:indirect ? nullptr : &bindings->mesh.cbufs];
    [self trackRenderBuffers:_fsBuffers stage:indirect ? nullptr : _pipeline.fsHwCbufs];
    [self trackRes:bindings->object.buffer access:kNVMTLResAccessRead];
    [self trackRes:bindings->mesh.buffer access:kNVMTLResAccessRead];
    [self requireSlm:std::max({_pipeline.maxSlmBytesPerLane, bindings->object.slm, bindings->mesh.slm})
                 crs:std::max({_pipeline.maxCrsBytesPerWarp, bindings->object.crs, bindings->mesh.crs})];

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:kRenderPushDwords];
    if (!pb || !pb->base || pb->overflowed)
        return false;
    const auto &object = hwPipe->object_shader;
    uint32_t total = 0;
    if (object.enabled) {
        const uint32_t limit = std::min(_nvDevice.hwInfo->metal_shared_bytes, NVMTL_MAX_OBJECT_SHARED_BYTES);
        const uint32_t payload = object.payload_smem_size;
        if (object.smem_size > limit || payload > object.smem_size || (payload & (NVAIR_PAYLOAD_ALIGNMENT - 1u)))
            return false;
        // NAK already adds the payload base to each shared address.
        total = (object.smem_size + 15u) & ~15u;
        const uint32_t mask = _pipeline.objectThreadgroupMask;
        for (uint32_t i = 0; i < NV_ROOT_CBUF_MAX_TG_BUFFERS; ++i) {
            const bool used = (mask & (1u << i)) != 0u;
            const uint32_t offset = used ? total - payload : 0u;
            if (_objCbuf.tg_offsets[i] != offset) {
                _objCbuf.tg_offsets[i] = offset;
                _objCbufDirty = true;
            }
            if (used) {
                if (!_objTgLengths[i] || _objTgLengths[i] > limit - total)
                    return false;
                total = (total + _objTgLengths[i] + 15u) & ~15u;
            }
        }
    }
    const uint32_t lines = (total + NVMTL_MESH_SHARED_LINE_BYTES - 1u) / NVMTL_MESH_SHARED_LINE_BYTES;
    if (hwPipe != _emittedHwPipe || lines != _objectLines) {
        NVMTLRenderPipelineHW effPipe = *hwPipe;
        effPipe.object_shader.smem_size = total;
        if (![self emitRenderPipeline:effPipe push:pb])
            return false;
        _hw3d.hw_prim_restart_disabled_by_mesh = true;
        _emittedHwPipe = hwPipe;
        _objectLines = lines;
        _objCbuf.rodata_va = hwPipe->object_shader.rodata_gpu_va;
        _meshCbuf.rodata_va = hwPipe->mesh_shader.rodata_gpu_va;
        _fsCbuf.rodata_va = hwPipe->fragment_shader.rodata_gpu_va;
        _objCbufDirty = true;
        _meshCbufDirty = true;
        _fsCbufDirty = true;
    }
    [self syncCanonicalRasterState];
    if (_rasterDirty) {
        if (!nvmtl_emit_raster_state(_nvDevice.hwInfo, pb, &_hw3d.raster))
            return false;
        _rasterDirty = false;
    }
    if (![self emitDepthStencilState:pb])
        return false;

    _fsCbuf.base_draw[2] = _drawId;
    if (!partial)
        _objCbuf.base_draw[2] = _drawId;
    _meshCbuf.base_draw[2] = _drawId;
    ++_drawId;

    const bool perSample = (hwPipe->fragment_shader.uses_sample_shading && hwPipe->sample_count > 1u);
    uint32_t wantMasks[NV_ROOT_CBUF_SAMPLE_MASK_WORDS];
    nvmtlSampleMasks(wantMasks, perSample);
    if (memcmp(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks)) != 0) {
        memcpy(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks));
        _fsCbufDirty = true;
    }

    const uint32_t gx = static_cast<uint32_t>(gridGroups.width);
    const uint32_t gy = static_cast<uint32_t>(gridGroups.height);
    const uint32_t gz = static_cast<uint32_t>(gridGroups.depth);
    const uint32_t otx = static_cast<uint32_t>(objTg.width ? objTg.width : NVAIR_WARP_SIZE);
    const uint32_t oty = static_cast<uint32_t>(objTg.height ? objTg.height : 1u);
    const uint32_t otz = static_cast<uint32_t>(objTg.depth ? objTg.depth : 1u);
    const uint32_t mtx = static_cast<uint32_t>(meshTg.width ? meshTg.width : NVAIR_WARP_SIZE);
    const uint32_t mty = static_cast<uint32_t>(meshTg.height ? meshTg.height : 1u);
    const uint32_t mtz = static_cast<uint32_t>(meshTg.depth ? meshTg.depth : 1u);

    auto bind = [&](NVMTLRootCbuf &root, const NVMTLStageHwCbufs *cbufs, uint32_t mask, uint64_t &va) {
        const NVMTLGpuSlabAlloc slab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
        if (!slab.valid || !slab.cpuPtr || !slab.gpuVa)
            return false;
        memcpy(slab.cpuPtr, &root, sizeof(root));
        if (!nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, slab.gpuVa, mask) || ![self bindStageHwCbufs:cbufs
                                                                                                      fromRootCbuf:&root
                                                                                                         stageMask:mask
                                                                                                           pushBuf:pb])
            return false;
        va = slab.gpuVa;
        return true;
    };

    if (_pipeline.hasObjectShader) {
        const uint32_t gtx = gridThreads.width ? static_cast<uint32_t>(gridThreads.width) : (gx * otx);
        const uint32_t gty = gridThreads.height ? static_cast<uint32_t>(gridThreads.height) : (gy * oty);
        const uint32_t gtz = gridThreads.depth ? static_cast<uint32_t>(gridThreads.depth) : (gz * otz);
        const auto meshLimit =
            static_cast<uint32_t>([(id<MTLRenderPipelineState>)_pipeline maxTotalThreadgroupsPerMeshGrid]);
        if (_objCbuf.mesh_grid_limit != meshLimit ||
            _objCbuf.grid_groups[0] != gx ||
            _objCbuf.grid_groups[1] != gy ||
            _objCbuf.grid_groups[2] != gz ||
            _objCbuf.tg_threads[0] != otx ||
            _objCbuf.tg_threads[1] != oty ||
            _objCbuf.tg_threads[2] != otz ||
            _objCbuf.grid_threads[0] != gtx ||
            _objCbuf.grid_threads[1] != gty ||
            _objCbuf.grid_threads[2] != gtz) {
            _objCbuf.mesh_grid_limit = meshLimit;
            _objCbuf.grid_groups[0] = gx;
            _objCbuf.grid_groups[1] = gy;
            _objCbuf.grid_groups[2] = gz;
            _objCbuf.tg_threads[0] = otx;
            _objCbuf.tg_threads[1] = oty;
            _objCbuf.tg_threads[2] = otz;
            _objCbuf.grid_threads[0] = gtx;
            _objCbuf.grid_threads[1] = gty;
            _objCbuf.grid_threads[2] = gtz;
            _objCbufDirty = true;
        }
        if (_meshCbuf.tg_threads[0] != mtx || _meshCbuf.tg_threads[1] != mty || _meshCbuf.tg_threads[2] != mtz) {
            _meshCbuf.tg_threads[0] = mtx;
            _meshCbuf.tg_threads[1] = mty;
            _meshCbuf.tg_threads[2] = mtz;
            _meshCbufDirty = true;
        }

        if (_objCbufDirty || !_lastObjCbVa) {
            if (!bind(_objCbuf, &bindings->object.cbufs, NVMTL_STAGE_BIT_OBJECT, _lastObjCbVa))
                return false;
            _objCbufDirty = false;
        }
    } else {
        const uint32_t gtx = gridThreads.width ? static_cast<uint32_t>(gridThreads.width) : (gx * mtx);
        const uint32_t gty = gridThreads.height ? static_cast<uint32_t>(gridThreads.height) : (gy * mty);
        const uint32_t gtz = gridThreads.depth ? static_cast<uint32_t>(gridThreads.depth) : (gz * mtz);
        if (_meshCbuf.grid_groups[0] != gx ||
            _meshCbuf.grid_groups[1] != gy ||
            _meshCbuf.grid_groups[2] != gz ||
            _meshCbuf.tg_threads[0] != mtx ||
            _meshCbuf.tg_threads[1] != mty ||
            _meshCbuf.tg_threads[2] != mtz ||
            _meshCbuf.grid_threads[0] != gtx ||
            _meshCbuf.grid_threads[1] != gty ||
            _meshCbuf.grid_threads[2] != gtz) {
            _meshCbuf.grid_groups[0] = gx;
            _meshCbuf.grid_groups[1] = gy;
            _meshCbuf.grid_groups[2] = gz;
            _meshCbuf.tg_threads[0] = mtx;
            _meshCbuf.tg_threads[1] = mty;
            _meshCbuf.tg_threads[2] = mtz;
            _meshCbuf.grid_threads[0] = gtx;
            _meshCbuf.grid_threads[1] = gty;
            _meshCbuf.grid_threads[2] = gtz;
            _meshCbufDirty = true;
        }
    }
    if (_meshCbufDirty || !_lastMeshCbVa) {
        const uint32_t mask = _pipeline.hasObjectShader ? NVMTL_STAGE_BIT_MESH : NVMTL_STAGE_BIT_OBJECT;
        if (!bind(_meshCbuf, &bindings->mesh.cbufs, mask, _lastMeshCbVa))
            return false;
        if (!_pipeline.hasObjectShader)
            _lastObjCbVa = _lastMeshCbVa;
        _meshCbufDirty = false;
    }
    if (_fsCbufDirty) {
        uint64_t fsVa = 0;
        if (!bind(_fsCbuf, _pipeline.fsHwCbufs, NVMTL_STAGE_BIT_FRAGMENT, fsVa))
            return false;
        _fsCbufDirty = false;
    }
    if (pb->overflowed)
        return false;
    [self prepareDrawZcull];
    return true;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (!pipelineState || ![pipelineState isKindOfClass:[NVMTLRenderPipelineState class]]) {
        return;
    }
    NVMTLRenderPipelineState *newPipe = static_cast<NVMTLRenderPipelineState *>(pipelineState);
    // Mapping may be set after the pipeline. Validate the final pair at draw time.
    if (!_supportsColorMapping && ![self matchesRenderPass:newPipe.hwPipeline]) {
        [self markEncodingError];
        return;
    }
    if (newPipe == _pipeline && (newPipe.isMeshPipeline || _emittedHwPipe == newPipe.hwPipeline)) {
        return;
    }
    if (newPipe.hwPipeline->stencil_reference.enabled || (_pipeline && _pipeline.hwPipeline->stencil_reference.enabled))
        _dsDirty = true;
    _pipeline = newPipe;
    if (newPipe.hwPipeline->fragment_shader.reads_interlock_ticket) {
        if (_isDetached)
            _detUsedFragmentInterlock = YES;
        else
            [_cmdBuf markUsedFragmentInterlock];
    }
    [self trackRes:_pipeline.vertexShaderBuffer access:kNVMTLResAccessRead];
    if (_pipeline.hwPipeline->tessellation.enabled) {
        [self trackRes:_pipeline.patchVertexBuffer access:kNVMTLResAccessRead];
        [self trackRes:_pipeline.patchControlBuffer access:kNVMTLResAccessRead];
    }
    [self trackRes:_pipeline.fragmentShaderBuffer access:kNVMTLResAccessRead];
    [self trackRes:_pipeline.objectShaderBuffer access:kNVMTLResAccessRead];
    [self trackRes:_pipeline.meshShaderBuffer access:kNVMTLResAccessRead];
    _vsCbuf.rodata_va = _pipeline.hwPipeline->vertex_shader.rodata_gpu_va;
    _fsCbuf.rodata_va = _pipeline.hwPipeline->fragment_shader.rodata_gpu_va;
    _objCbuf.rodata_va = _pipeline.hwPipeline->object_shader.rodata_gpu_va;
    _meshCbuf.rodata_va = _pipeline.hwPipeline->mesh_shader.rodata_gpu_va;
    memcpy(_vsCbuf.inline_samplers, _pipeline.vsInlineSamplers, sizeof(_vsCbuf.inline_samplers));
    memcpy(_fsCbuf.inline_samplers, _pipeline.fsInlineSamplers, sizeof(_fsCbuf.inline_samplers));
    memcpy(_objCbuf.inline_samplers, _pipeline.objInlineSamplers, sizeof(_objCbuf.inline_samplers));
    memcpy(_meshCbuf.inline_samplers, _pipeline.meshInlineSamplers, sizeof(_meshCbuf.inline_samplers));
    _vsCbufDirty = true;
    _fsCbufDirty = true;
    _objCbufDirty = true;
    _meshCbufDirty = true;
    const NVMTLRenderPipelineHW *hwPipe = _pipeline.hwPipeline;
    _hw3d.pipeline_opengl_mode = hwPipe->opengl_mode;
    _hw3d.pipeline_point_coord_lower_left = hwPipe->point_coord_lower_left;
    _hw3d.pipeline_is_mesh = _pipeline.isMeshPipeline ? true : false;

    _emittedHwPipe = nullptr;
    if (!_hw3d.pipeline_is_mesh && !_supportsColorMapping) {
        NVMTLRenderPipelineHW effPipe = *hwPipe;
        if ([self emitRenderPipeline:effPipe push:[self pushBufEnsureDwords:512u]])
            _emittedHwPipe = hwPipe;
        else
            [self markEncodingError];
    }
    _vsStreamDirtyMask = kAllVertexStreams;

    [self syncCanonicalRasterState];
    const bool wantDsWriteDis = hwPipe->depth_stencil_write_disabled;
    if (_hw3d.ds_write_disabled != wantDsWriteDis) {
        _hw3d.ds_write_disabled = wantDsWriteDis;
        _dsDirty = true;
    }
}

- (void)setViewport:(MTLViewport)viewport {
    [self setViewports:&viewport count:1u];
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count && i < NVMTL_MAX_VIEWPORTS; ++i) {
        NVMTLViewport vp {viewports[i].originX,
                          viewports[i].originY,
                          viewports[i].width,
                          viewports[i].height,
                          viewports[i].znear,
                          viewports[i].zfar,
                          _hw3d.raster.opengl_mode};
        const uint16_t bit = static_cast<uint16_t>(1u << i);
        if ((_viewportValidMask & bit) != 0u && memcmp(&_viewports[i], &vp, sizeof(vp)) == 0) {
            continue;
        }
        if (!nvmtl_emit_viewport(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], static_cast<uint32_t>(i), &vp)) {
            [self markEncodingError];
            return;
        }
        _viewports[i] = vp;
        _viewportValidMask |= bit;
    }
}

- (void)setScissorRect:(MTLScissorRect)rect {
    [self setScissorRects:&rect count:1u];
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count && i < NVMTL_MAX_VIEWPORTS; ++i) {
        const MTLScissorRect &rect = scissorRects[i];
        NVMTLScissorRect sc {static_cast<uint32_t>(std::min<NSUInteger>(rect.x, UINT16_MAX)),
                             static_cast<uint32_t>(std::min<NSUInteger>(rect.y, UINT16_MAX)),
                             static_cast<uint32_t>(std::min<NSUInteger>(rect.width, UINT16_MAX)),
                             static_cast<uint32_t>(std::min<NSUInteger>(rect.height, UINT16_MAX))};
        const uint16_t bit = static_cast<uint16_t>(1u << i);
        if ((_scissorValidMask & bit) != 0u && memcmp(&_scissors[i], &sc, sizeof(sc)) == 0) {
            continue;
        }
        if (!nvmtl_emit_scissor(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], static_cast<uint32_t>(i), &sc)) {
            [self markEncodingError];
            return;
        }
        _scissors[i] = sc;
        _scissorValidMask |= bit;
    }
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    NVMTLFillMode mode = NVMTL_FILL_SOLID;
    if (fillMode == MTLTriangleFillModeLines) {
        mode = NVMTL_FILL_LINES;
    } else if (static_cast<NSUInteger>(fillMode) == 2u) {
        mode = NVMTL_FILL_POINTS;
    }
    if (_hw3d.raster.fill_mode != mode) {
        _hw3d.raster.fill_mode = mode;
        _rasterDirty = true;
    }
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    const NVMTLWinding winding =
        (frontFacingWinding == MTLWindingCounterClockwise) ? NVMTL_WINDING_CCW : NVMTL_WINDING_CW;
    if (_hw3d.raster.front_face != winding) {
        _hw3d.raster.front_face = winding;
        _rasterDirty = true;
    }
}

- (void)setProvokingVertexMode:(NSUInteger)mode {
    const bool useLast = (mode != 0u);
    if (_hw3d.raster.provoking_vertex_last != useLast) {
        _hw3d.raster.provoking_vertex_last = useLast;
        _rasterDirty = true;
    }
}

- (void)setCullMode:(MTLCullMode)cullMode {
    NVMTLCullMode mode = NVMTL_CULL_NONE;
    if (cullMode == MTLCullModeFront) {
        mode = NVMTL_CULL_FRONT;
    } else if (cullMode == MTLCullModeBack) {
        mode = NVMTL_CULL_BACK;
    }
    if (_hw3d.raster.cull_mode != mode) {
        _hw3d.raster.cull_mode = mode;
        _rasterDirty = true;
    }
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    const bool clip = (depthClipMode == MTLDepthClipModeClip);
    if (_hw3d.raster.depth_clip != clip) {
        _hw3d.raster.depth_clip = clip;
        _rasterDirty = true;
    }
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    if (memcmp(&_hw3d.raster.depth_bias, &depthBias, sizeof(float)) != 0 ||
        memcmp(&_hw3d.raster.depth_slope_scale, &slopeScale, sizeof(float)) != 0 ||
        memcmp(&_hw3d.raster.depth_bias_clamp, &clamp, sizeof(float)) != 0) {
        _hw3d.raster.depth_bias = depthBias;
        _hw3d.raster.depth_slope_scale = slopeScale;
        _hw3d.raster.depth_bias_clamp = clamp;
        _rasterDirty = true;
    }
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    const float bc[4] {red, green, blue, alpha};
    if (memcmp(_hw3d.raster.blend_color, bc, sizeof(bc)) != 0) {
        memcpy(_hw3d.raster.blend_color, bc, sizeof(bc));
        _rasterDirty = true;
    }
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    if (!depthStencilState) {
        if (_depthStencil != nil) {
            _depthStencil = nil;
            _dsDirty = true;
        }
        return;
    }
    if ([depthStencilState isKindOfClass:[NVMTLDepthStencilState class]]) {
        NVMTLDepthStencilState *ds = static_cast<NVMTLDepthStencilState *>(depthStencilState);
        if (ds != _depthStencil) {
            _depthStencil = ds;
            _dsDirty = true;
        }
    }
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    if (_frontStencilRef != referenceValue || _backStencilRef != referenceValue) {
        _frontStencilRef = referenceValue;
        _backStencilRef = referenceValue;
        _dsDirty = true;
    }
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {
    if (_frontStencilRef != frontReferenceValue || _backStencilRef != backReferenceValue) {
        _frontStencilRef = frontReferenceValue;
        _backStencilRef = backReferenceValue;
        _dsDirty = true;
    }
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return;
    _vsTableOwners.erase(index);
    _vsBuffers.bind(index, buffer);
    _vsBufBaseVa[index] = resolveBufferGpuVa(buffer, 0u);
    _vsBufLen[index] = buffer.length;
    [self setVertexBufferOffset:offset attributeStride:stride atIndex:index];
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < NV_ROOT_CBUF_MAX_BUFFERS)
        [self setVertexBufferOffset:offset attributeStride:_vsCbuf.attribute_strides[index] atIndex:index];
}

- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return;
    uint32_t stride32;
    if (_vsTableOwners.contains(index) || !nvmtlAttributeStride(stride, stride32)) {
        [self markEncodingError];
        return;
    }
    const uint64_t baseVa = _vsBufBaseVa[index];
    const uint64_t totalLen = _vsBufLen[index];
    const uint64_t va = baseVa ? baseVa + offset : _nvDevice.zeroPageGpuVa;
    const uint64_t len = baseVa && totalLen > offset ? totalLen - offset : 0u;
    const uint32_t len32 = static_cast<uint32_t>(std::min<uint64_t>(len, UINT32_MAX));
    if (_vsCbuf.buffers[index] == va &&
        _vsCbuf.buffer_sizes[index] == len32 &&
        _vsCbuf.attribute_strides[index] == stride32)
        return;
    _vsCbufDirty = true;
    _vsStreamDirtyMask |= (1u << index);
    _vsCbuf.buffers[index] = va;
    _vsCbuf.buffer_sizes[index] = len32;
    _vsCbuf.attribute_strides[index] = stride32;
}

- (void)setVertexBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
                 offsets:(const NSUInteger *_Nonnull)offsets
               withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setVertexBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}

- (void)setVertexBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
                 offsets:(const NSUInteger *_Nonnull)offsets
        attributeStrides:(const NSUInteger *_Nonnull)strides
               withRange:(NSRange)range {
    if (range.location > NV_ROOT_CBUF_MAX_BUFFERS || range.length > NV_ROOT_CBUF_MAX_BUFFERS - range.location) {
        [self markEncodingError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setVertexBuffer:buffers[i] offset:offsets[i] attributeStride:strides[i] atIndex:range.location + i];
}

- (void)setVertexVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                        atBufferIndex:(NSUInteger)bufferIndex {
    [self setVertexVisibleFunctionTables:&functionTable withBufferRange:NSMakeRange(bufferIndex, 1)];
}

- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                       withBufferRange:(NSRange)range {
    if (!validVisibleFunctionTables(_nvDevice, NVAIR_STAGE_VERTEX, functionTables, range)) {
        [self markEncodingError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(functionTables[i]);
        [self setVertexBuffer:static_cast<id<MTLBuffer>>(table.backingBuffer)
                       offset:table ? kNVMTLFunctionTableOffset : 0
                      atIndex:range.location + i];
        if (table && !recordTableOwner(_vsTableOwners, range.location + i, table.pipeline)) {
            [self markEncodingError];
            return;
        }
    }
}

- (void)bindAccelerationStructure:(nullable id<MTLAccelerationStructure>)structure
                    atBufferIndex:(NSUInteger)index
                            stage:(MTLRenderStages)stage {
    auto *view = static_cast<MTLIOAccelAccelerationStructure *>(structure);
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS || (view && (!nvmtl_is_acceleration_structure(view) ||
                                                       view.device != _nvDevice ||
                                                       ![view respondsToSelector:@selector(bufferOffset)]))) {
        [self markEncodingError];
        return;
    }
    auto buffer = static_cast<id<MTLBuffer>>(view.buffer);
    const NSUInteger offset = view.bufferOffset;
    if (view && (offset >= buffer.length || !resolveBufferGpuVa(buffer, offset))) {
        [self markEncodingError];
        return;
    }
    // Keep the AS view alive with the command buffer, including detached parallel draws.
    [self trackRes:structure access:kNVMTLResAccessRead];
    if (stage == MTLRenderStageVertex)
        [self setVertexBuffer:buffer offset:offset atIndex:index];
    else
        [self setFragmentBuffer:buffer offset:offset atIndex:index];
}

- (void)setVertexAccelerationStructure:(nullable id<MTLAccelerationStructure>)structure
                         atBufferIndex:(NSUInteger)index {
    [self bindAccelerationStructure:structure atBufferIndex:index stage:MTLRenderStageVertex];
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    [self setVertexBytes:bytes length:length attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setVertexBytes:(const void *)bytes
                length:(NSUInteger)length
       attributeStride:(NSUInteger)stride
               atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint32_t stride32;
    if (length > UINT32_MAX || !nvmtlAttributeStride(stride, stride32)) {
        [self markEncodingError];
        return;
    }
    _vsBuffers.bind(index, nil);
    _vsBufBaseVa[index] = 0u;
    _vsBufLen[index] = 0u;
    const NSUInteger allocLen = (length + kNVMTLSlabMask) & ~static_cast<NSUInteger>(kNVMTLSlabMask);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:kNVMTLSlabAlignment];
    if (!slab.valid || !slab.cpuPtr || !slab.gpuVa || slab.size < length) {
        [self markEncodingError];
        return;
    }
    _vsTableOwners.erase(index);
    memcpy(slab.cpuPtr, bytes, length);
    _vsCbuf.attribute_strides[index] = stride32;
    _vsCbuf.buffers[index] = slab.gpuVa;
    _vsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _vsCbufDirty = true;
    _vsStreamDirtyMask |= (1u << index);
}

- (void)setVertexTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture access:boundTextureAccess(texture)];
    const uint32_t tic = resolveTextureHandle(texture);
    if (_vsCbuf.textures[index] != tic) {
        _vsCbuf.textures[index] = tic;
        _vsCbufDirty = true;
    }
}

- (void)setVertexTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)keepSampler:(nullable id<MTLSamplerState>)sampler {
    if (!_isDetached)
        [_cmdBuf keepSampler:sampler];
    else if (sampler && (_detachedResources.empty() || _detachedResources.back().resource != sampler))
        [self trackRes:sampler access:0u];
}

- (uint32_t)bindSampler:(nullable id<MTLSamplerState>)sampler {
    [self keepSampler:sampler];
    return resolveSamplerHandle(sampler);
}

- (uint32_t)bindSampler:(nullable id<MTLSamplerState>)sampler lodMin:(float)lo lodMax:(float)hi {
    [self keepSampler:sampler];
    uint32_t slot;
    uint32_t handle = [_nvDevice resolveClampedSamplerHandle:sampler lodMinClamp:lo lodMaxClamp:hi transientSlot:&slot];
    if (sampler && !handle)
        [self markEncodingError];
    if (slot && !_isDetached) {
        [_cmdBuf deferFreeTscSlot:slot];
    } else if (slot && !appendCommandRecord(_detFreeTscs, slot)) {
        [_nvDevice freeTscSlot:slot];
        _detOverflowError = YES;
        return 0u;
    }
    return handle;
}

- (void)setVertexSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    const uint32_t handle = [self bindSampler:sampler];
    if (_vsCbuf.samplers[index] != handle) {
        _vsCbuf.samplers[index] = handle;
        _vsCbufDirty = true;
    }
}

- (void)setVertexSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setVertexSamplerState:(nullable id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    const uint32_t handle = [self bindSampler:sampler lodMin:lodMinClamp lodMax:lodMaxClamp];
    if (_vsCbuf.samplers[index] != handle) {
        _vsCbuf.samplers[index] = handle;
        _vsCbufDirty = true;
    }
}

- (void)setVertexSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers
                  lodMinClamps:(const float *_Nonnull)lodMinClamps
                  lodMaxClamps:(const float *_Nonnull)lodMaxClamps
                     withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexSamplerState:samplers[i]
                        lodMinClamp:lodMinClamps ? lodMinClamps[i] : 0.0f
                        lodMaxClamp:lodMaxClamps ? lodMaxClamps[i] : FLT_MAX
                            atIndex:range.location + i];
    }
}

- (void)setFragmentBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _fsTableOwners.erase(index);
    _fsBuffers.bind(index, buffer);
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _fsBufBaseVa[index] = baseVa;
    _fsBufLen[index] = totalLen;

    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > UINT32_MAX ? UINT32_MAX : len);
    if (_fsCbuf.buffers[index] != va || _fsCbuf.buffer_sizes[index] != len32) {
        _fsCbuf.buffers[index] = va;
        _fsCbuf.buffer_sizes[index] = len32;
        _fsCbufDirty = true;
    }
}

- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (_fsTableOwners.contains(index)) {
        [self markEncodingError];
        return;
    }
    const uint64_t baseVa = _fsBufBaseVa[index];
    const uint64_t totalLen = _fsBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > UINT32_MAX ? UINT32_MAX : len);
    if (_fsCbuf.buffers[index] != va || _fsCbuf.buffer_sizes[index] != len32) {
        _fsCbuf.buffers[index] = va;
        _fsCbuf.buffer_sizes[index] = len32;
        _fsCbufDirty = true;
    }
}

- (void)setFragmentBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
                   offsets:(const NSUInteger *_Nonnull)offsets
                 withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setFragmentVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                          atBufferIndex:(NSUInteger)bufferIndex {
    [self setFragmentVisibleFunctionTables:&functionTable withBufferRange:NSMakeRange(bufferIndex, 1)];
}

- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                         withBufferRange:(NSRange)range {
    if (!validVisibleFunctionTables(_nvDevice, NVAIR_STAGE_FRAGMENT, functionTables, range)) {
        [self markEncodingError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(functionTables[i]);
        [self setFragmentBuffer:static_cast<id<MTLBuffer>>(table.backingBuffer)
                         offset:table ? kNVMTLFunctionTableOffset : 0
                        atIndex:range.location + i];
        if (table && !recordTableOwner(_fsTableOwners, range.location + i, table.pipeline)) {
            [self markEncodingError];
            return;
        }
    }
}

- (void)setFragmentAccelerationStructure:(nullable id<MTLAccelerationStructure>)structure
                           atBufferIndex:(NSUInteger)index {
    [self bindAccelerationStructure:structure atBufferIndex:index stage:MTLRenderStageFragment];
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _fsBuffers.bind(index, nil);
    _fsBufBaseVa[index] = 0u;
    _fsBufLen[index] = 0u;
    const NSUInteger allocLen = (length + kNVMTLSlabMask) & ~static_cast<NSUInteger>(kNVMTLSlabMask);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:kNVMTLSlabAlignment];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _fsTableOwners.erase(index);
    memcpy(slab.cpuPtr, bytes, length);
    _fsCbuf.buffers[index] = slab.gpuVa;
    _fsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _fsCbufDirty = true;
}

- (void)setFragmentTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture access:boundTextureAccess(texture)];
    const uint32_t tic = resolveTextureHandle(texture);
    if (_fsCbuf.textures[index] != tic) {
        _fsCbuf.textures[index] = tic;
        _fsCbufDirty = true;
    }
}

- (void)setFragmentTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setFragmentSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    const uint32_t handle = [self bindSampler:sampler];
    if (_fsCbuf.samplers[index] != handle) {
        _fsCbuf.samplers[index] = handle;
        _fsCbufDirty = true;
    }
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setFragmentSamplerState:(nullable id<MTLSamplerState>)sampler
                    lodMinClamp:(float)lodMinClamp
                    lodMaxClamp:(float)lodMaxClamp
                        atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    const uint32_t handle = [self bindSampler:sampler lodMin:lodMinClamp lodMax:lodMaxClamp];
    if (_fsCbuf.samplers[index] != handle) {
        _fsCbuf.samplers[index] = handle;
        _fsCbufDirty = true;
    }
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers
                    lodMinClamps:(const float *_Nonnull)lodMinClamps
                    lodMaxClamps:(const float *_Nonnull)lodMaxClamps
                       withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentSamplerState:samplers[i]
                          lodMinClamp:lodMinClamps ? lodMinClamps[i] : 0.0f
                          lodMaxClamp:lodMaxClamps ? lodMaxClamps[i] : FLT_MAX
                              atIndex:range.location + i];
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (!vertexCount || !instanceCount)
        return;
    if ((_pipeline && _pipeline.hwPipeline->tessellation.enabled) ||
        ![self flushDrawStateWithBaseVertex:static_cast<int32_t>(vertexStart)
                               baseInstance:static_cast<uint32_t>(baseInstance)
                                   indirect:false]) {
        [self markEncodingError];
        return;
    }
    [self prepareDrawZcull];
    if (!nvmtl_emit_draw_primitives(_nvDevice.hwInfo,
                                    [self activePushBuf],
                                    toHwPrimitiveType(primitiveType),
                                    static_cast<uint32_t>(vertexStart),
                                    static_cast<uint32_t>(vertexCount),
                                    static_cast<uint32_t>(instanceCount),
                                    static_cast<uint32_t>(baseInstance)))
        [self markEncodingError];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount
            baseInstance:0u];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:1u
            baseInstance:0u];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (!indexCount || !instanceCount)
        return;
    if (indexType != MTLIndexTypeUInt16 && indexType != MTLIndexTypeUInt32) {
        [self markEncodingError];
        return;
    }
    [self trackRes:indexBuffer access:kNVMTLResAccessRead];
    uint64_t idxVa = resolveBufferGpuVa(indexBuffer, indexBufferOffset);
    uint64_t idxSz =
        (indexBuffer && indexBuffer.length > indexBufferOffset) ? (indexBuffer.length - indexBufferOffset) : 0u;

    _hw3d.indexed_prim_restart_valid = true;
    _hw3d.indexed_prim_restart_index = (indexType == MTLIndexTypeUInt16) ? UINT16_MAX : UINT32_MAX;
    if ((_pipeline && _pipeline.hwPipeline->tessellation.enabled) ||
        ![self flushDrawStateWithBaseVertex:static_cast<int32_t>(baseVertex)
                               baseInstance:static_cast<uint32_t>(baseInstance)
                                   indirect:false]) {
        [self markEncodingError];
        return;
    }
    [self prepareDrawZcull];
    if (!nvmtl_emit_draw_indexed(_nvDevice.hwInfo,
                                 [self activePushBuf],
                                 toHwPrimitiveType(primitiveType),
                                 idxVa,
                                 idxSz,
                                 (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
                                 static_cast<uint32_t>(indexCount),
                                 static_cast<uint32_t>(instanceCount),
                                 static_cast<int32_t>(baseVertex),
                                 static_cast<uint32_t>(baseInstance)))
        [self markEncodingError];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:instanceCount
                     baseVertex:0
                   baseInstance:0u];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:1u
                     baseVertex:0
                   baseInstance:0u];
}

- (void)setObjectBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _objTableOwners.erase(index);
    _objBuffers.bind(index, buffer);
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _objBufBaseVa[index] = baseVa;
    _objBufLen[index] = totalLen;
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _objCbuf.buffers[index] = va;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > UINT32_MAX ? UINT32_MAX : len);
    _objCbufDirty = true;
}

- (void)setObjectBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (_objTableOwners.contains(index)) {
        [self markEncodingError];
        return;
    }
    const uint64_t baseVa = _objBufBaseVa[index];
    const uint64_t totalLen = _objBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _objCbuf.buffers[index] = va;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > UINT32_MAX ? UINT32_MAX : len);
    _objCbufDirty = true;
}

- (void)setObjectBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
                 offsets:(const NSUInteger *_Nonnull)offsets
               withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setObjectBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setObjectVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                        atBufferIndex:(NSUInteger)bufferIndex {
    [self setObjectVisibleFunctionTables:&functionTable withBufferRange:NSMakeRange(bufferIndex, 1)];
}

- (void)setObjectVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                       withBufferRange:(NSRange)range {
    if (!validVisibleFunctionTables(_nvDevice, NVAIR_STAGE_OBJECT, functionTables, range)) {
        [self markEncodingError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(functionTables[i]);
        [self setObjectBuffer:static_cast<id<MTLBuffer>>(table.backingBuffer)
                       offset:table ? kNVMTLFunctionTableOffset : 0
                      atIndex:range.location + i];
        if (table && !recordTableOwner(_objTableOwners, range.location + i, table.pipeline)) {
            [self markEncodingError];
            return;
        }
    }
}

- (void)setObjectBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _objBuffers.bind(index, nil);
    _objBufBaseVa[index] = 0u;
    _objBufLen[index] = 0u;
    const NSUInteger allocLen = (length + kNVMTLSlabMask) & ~static_cast<NSUInteger>(kNVMTLSlabMask);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:kNVMTLSlabAlignment];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _objTableOwners.erase(index);
    memcpy(slab.cpuPtr, bytes, length);
    _objCbuf.buffers[index] = slab.gpuVa;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _objCbufDirty = true;
}

- (void)setObjectTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture access:boundTextureAccess(texture)];
    _objCbuf.textures[index] = resolveTextureHandle(texture);
    _objCbufDirty = true;
}

- (void)setObjectTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setObjectTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setObjectSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _objCbuf.samplers[index] = [self bindSampler:sampler];
    _objCbufDirty = true;
}

- (void)setObjectSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setObjectSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setObjectSamplerState:(nullable id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _objCbuf.samplers[index] = [self bindSampler:sampler lodMin:lodMinClamp lodMax:lodMaxClamp];
    _objCbufDirty = true;
}

- (void)setObjectSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers
                  lodMinClamps:(const float *_Nonnull)lodMinClamps
                  lodMaxClamps:(const float *_Nonnull)lodMaxClamps
                     withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setObjectSamplerState:samplers[i]
                        lodMinClamp:lodMinClamps ? lodMinClamps[i] : 0.0f
                        lodMaxClamp:lodMaxClamps ? lodMaxClamps[i] : FLT_MAX
                            atIndex:range.location + i];
    }
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        return;
    }
    if (length > UINT32_MAX) {
        [self markEncodingError];
        return;
    }
    _objTgLengths[index] = static_cast<uint32_t>(length);
    _objCbufDirty = true;
}

- (void)setMeshBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _meshTableOwners.erase(index);
    _meshBuffers.bind(index, buffer);
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _meshBufBaseVa[index] = baseVa;
    _meshBufLen[index] = totalLen;
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _meshCbuf.buffers[index] = va;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > UINT32_MAX ? UINT32_MAX : len);
    _meshCbufDirty = true;
}

- (void)setMeshBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (_meshTableOwners.contains(index)) {
        [self markEncodingError];
        return;
    }
    const uint64_t baseVa = _meshBufBaseVa[index];
    const uint64_t totalLen = _meshBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _meshCbuf.buffers[index] = va;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > UINT32_MAX ? UINT32_MAX : len);
    _meshCbufDirty = true;
}

- (void)setMeshBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
               offsets:(const NSUInteger *_Nonnull)offsets
             withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setMeshBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setMeshVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex {
    [self setMeshVisibleFunctionTables:&functionTable withBufferRange:NSMakeRange(bufferIndex, 1)];
}

- (void)setMeshVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                     withBufferRange:(NSRange)range {
    if (!validVisibleFunctionTables(_nvDevice, NVAIR_STAGE_MESH, functionTables, range)) {
        [self markEncodingError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(functionTables[i]);
        [self setMeshBuffer:static_cast<id<MTLBuffer>>(table.backingBuffer)
                     offset:table ? kNVMTLFunctionTableOffset : 0
                    atIndex:range.location + i];
        if (table && !recordTableOwner(_meshTableOwners, range.location + i, table.pipeline)) {
            [self markEncodingError];
            return;
        }
    }
}

- (void)setMeshBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _meshBuffers.bind(index, nil);
    _meshBufBaseVa[index] = 0u;
    _meshBufLen[index] = 0u;
    const NSUInteger allocLen = (length + kNVMTLSlabMask) & ~static_cast<NSUInteger>(kNVMTLSlabMask);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:kNVMTLSlabAlignment];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _meshTableOwners.erase(index);
    memcpy(slab.cpuPtr, bytes, length);
    _meshCbuf.buffers[index] = slab.gpuVa;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _meshCbufDirty = true;
}

- (void)setMeshTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture access:boundTextureAccess(texture)];
    _meshCbuf.textures[index] = resolveTextureHandle(texture);
    _meshCbufDirty = true;
}

- (void)setMeshTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setMeshTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setMeshSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _meshCbuf.samplers[index] = [self bindSampler:sampler];
    _meshCbufDirty = true;
}

- (void)setMeshSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setMeshSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setMeshSamplerState:(nullable id<MTLSamplerState>)sampler
                lodMinClamp:(float)lodMinClamp
                lodMaxClamp:(float)lodMaxClamp
                    atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _meshCbuf.samplers[index] = [self bindSampler:sampler lodMin:lodMinClamp lodMax:lodMaxClamp];
    _meshCbufDirty = true;
}

- (void)setMeshSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers
                lodMinClamps:(const float *_Nonnull)lodMinClamps
                lodMaxClamps:(const float *_Nonnull)lodMaxClamps
                   withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setMeshSamplerState:samplers[i]
                      lodMinClamp:lodMinClamps ? lodMinClamps[i] : 0.0f
                      lodMaxClamp:lodMaxClamps ? lodMaxClamps[i] : FLT_MAX
                          atIndex:range.location + i];
    }
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    if (threadgroupsPerGrid.width == 0u || threadgroupsPerGrid.height == 0u || threadgroupsPerGrid.depth == 0u) {
        return;
    }
    if (![self flushMeshDrawStateWithGrid:threadgroupsPerGrid
                              gridThreads:MTLSizeMake(0u, 0u, 0u)
                                    objTg:threadsPerObjectThreadgroup
                                   meshTg:threadsPerMeshThreadgroup
                                  partial:false
                                 indirect:false] ||
        !nvmtl_emit_draw_mesh(_nvDevice.hwInfo,
                              [self activePushBuf],
                              static_cast<uint32_t>(threadgroupsPerGrid.width),
                              static_cast<uint32_t>(threadgroupsPerGrid.height),
                              static_cast<uint32_t>(threadgroupsPerGrid.depth))) {
        [self markEncodingError];
        return;
    }
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (void)drawMeshThreads:(MTLSize)threadsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    if (threadsPerGrid.width == 0u || threadsPerGrid.height == 0u || threadsPerGrid.depth == 0u) {
        return;
    }
    // A partial object group can be smaller than the required size of the draw argument.
    if (![_pipeline matchesObjectThreads:threadsPerObjectThreadgroup meshThreads:threadsPerMeshThreadgroup]) {
        [self markEncodingError];
        return;
    }
    const bool object = _pipeline.hasObjectShader;
    MTLSize first = object ? threadsPerObjectThreadgroup : threadsPerMeshThreadgroup;
    if (!first.width)
        first = [_pipeline defaultMeshGroup:object];
    const NSUInteger tw = first.width ? first.width : NVAIR_WARP_SIZE;
    const NSUInteger th = first.height ? first.height : 1u;
    const NSUInteger td = first.depth ? first.depth : 1u;
    if (!nvair_workgroup_threads(tw, th, td)) {
        [self markEncodingError];
        return;
    }
    // Only object shaders accept partial threadgroups. Mesh-only grids expose complete groups in the root buffer.
    auto groupCount = [object](NSUInteger n, NSUInteger size) { return n / size + (object && n % size); };
    const MTLSize groups = MTLSizeMake(groupCount(threadsPerGrid.width, tw),
                                       groupCount(threadsPerGrid.height, th),
                                       groupCount(threadsPerGrid.depth, td));
    if (!groups.width || !groups.height || !groups.depth)
        return;
    if (threadsPerGrid.width > UINT32_MAX ||
        threadsPerGrid.height > UINT32_MAX ||
        threadsPerGrid.depth > UINT32_MAX ||
        !nvmtl_valid_mesh_grid(groups.width, groups.height, groups.depth) ||
        (object && tw * th * td > [(id<MTLRenderPipelineState>)_pipeline maxTotalThreadsPerObjectThreadgroup])) {
        [self markEncodingError];
        return;
    }
    const NVMTLDispatchPlan plan(threadsPerGrid, MTLSizeMake(tw, th, td), groups);
    const bool partial = object && plan.partial;
    const size_t count = partial ? plan.count : 1u;
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:kRenderPushDwords * count];
    if (!pb || !pb->base || pb->overflowed) {
        [self markEncodingError];
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        MTLSize run = groups;
        MTLSize physical = threadsPerObjectThreadgroup;
        if (partial) {
            NVAirQmdDesc box {};
            plan.select(i, _objCbuf, box);
            run = MTLSizeMake(box.grid_size[0], box.grid_size[1], box.grid_size[2]);
            physical = MTLSizeMake(box.local_size[0], box.local_size[1], box.local_size[2]);
            _objCbufDirty = true;
        }
        if (![self flushMeshDrawStateWithGrid:run
                                  gridThreads:object ? threadsPerGrid : MTLSize {}
                                        objTg:physical
                                       meshTg:threadsPerMeshThreadgroup
                                      partial:partial
                                     indirect:false] ||
            !nvmtl_emit_draw_mesh(_nvDevice.hwInfo,
                                  pb,
                                  static_cast<uint32_t>(run.width),
                                  static_cast<uint32_t>(run.height),
                                  static_cast<uint32_t>(run.depth))) {
            [self markEncodingError];
            return;
        }
    }
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self trackRes:indirectBuffer access:kNVMTLResAccessRead];
    uint64_t indVa = resolveBufferGpuVa(indirectBuffer, indirectBufferOffset);
    if (indVa == 0u ||
        (indirectBufferOffset & 3u) ||
        indirectBufferOffset > indirectBuffer.length ||
        indirectBuffer.length - indirectBufferOffset < sizeof(MTLDispatchThreadgroupsIndirectArguments)) {
        [self markEncodingError];
        return;
    }
    [self invalidateZcull];
    // MME writes the first stage root. Neither its preceding nor its next draw may reuse that slab.
    const bool object = _pipeline.hasObjectShader;
    auto &dirty = object ? _objCbufDirty : _meshCbufDirty;
    dirty = true;
    if (![self flushMeshDrawStateWithGrid:MTLSizeMake(1u, 1u, 1u)
                              gridThreads:MTLSizeMake(0u, 0u, 0u)
                                    objTg:threadsPerObjectThreadgroup
                                   meshTg:threadsPerMeshThreadgroup
                                  partial:false
                                 indirect:true] ||
        !nvmtl_emit_draw_mesh_indirect(
            _nvDevice.hwInfo, [self activePushBuf], indVa, _lastObjCbVa, (object ? _objCbuf : _meshCbuf).tg_threads)) {
        [self markEncodingError];
        return;
    }
    dirty = true;
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (bool)prepareIndirectDraw {
    [self invalidateZcull];
    // The macro writes base vertex and instance into the selected VS root.
    _vsCbufDirty = true;
    const bool ready = [self flushDrawStateWithBaseVertex:0 baseInstance:0u indirect:true];
    _vsCbufDirty = true;
    return ready;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
          indirectBuffer:(id<MTLBuffer>)indirectBuffer
    indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [self trackRes:indirectBuffer access:kNVMTLResAccessRead];
    const uint64_t indVa =
        drawBufferAddress(indirectBuffer, indirectBufferOffset, sizeof(MTLDrawPrimitivesIndirectArguments), 4u);
    if (!indVa) {
        [self markEncodingError];
        return;
    }
    if ((_pipeline && _pipeline.hwPipeline->tessellation.enabled) ||
        ![self prepareIndirectDraw] ||
        !nvmtl_emit_draw_indirect(
            _nvDevice.hwInfo, [self activePushBuf], toHwPrimitiveType(primitiveType), indVa, _lastVsCbVa))
        [self markEncodingError];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [self trackRes:indexBuffer access:kNVMTLResAccessRead];
    [self trackRes:indirectBuffer access:kNVMTLResAccessRead];
    const NSUInteger elem = indexType == MTLIndexTypeUInt16 ? 2u : 4u;
    const uint64_t idxVa = drawBufferAddress(indexBuffer, indexBufferOffset, elem, elem);
    uint64_t idxLen =
        (indexBuffer && indexBuffer.length > indexBufferOffset) ? (indexBuffer.length - indexBufferOffset) : 0u;
    const uint64_t indVa =
        drawBufferAddress(indirectBuffer, indirectBufferOffset, sizeof(MTLDrawIndexedPrimitivesIndirectArguments), 4u);
    if (!idxVa || !indVa || (indexType != MTLIndexTypeUInt16 && indexType != MTLIndexTypeUInt32)) {
        [self markEncodingError];
        return;
    }
    _hw3d.indexed_prim_restart_valid = true;
    _hw3d.indexed_prim_restart_index = (indexType == MTLIndexTypeUInt16) ? UINT16_MAX : UINT32_MAX;
    if ((_pipeline && _pipeline.hwPipeline->tessellation.enabled) ||
        ![self prepareIndirectDraw] ||
        !nvmtl_emit_draw_indexed_indirect(_nvDevice.hwInfo,
                                          [self activePushBuf],
                                          toHwPrimitiveType(primitiveType),
                                          idxVa,
                                          idxLen,
                                          (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
                                          indVa,
                                          _lastVsCbVa))
        [self markEncodingError];
}

- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    if (_visActive) {
        [self flushActiveVisibilityQuery];
    }
    if (mode == MTLVisibilityResultModeDisabled)
        return;
    if (mode != MTLVisibilityResultModeCounting && mode != MTLVisibilityResultModeBoolean) {
#ifdef DEBUG
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSLog(@"NVMTLDriver unknown visibility mode %#lx", (unsigned long)mode);
        });
#endif
        [self markEncodingError];
        return;
    }
    if (!_visBufVa ||
        (offset % sizeof(uint64_t)) ||
        offset > _visBufLen ||
        _visBufLen - offset < sizeof(uint64_t) ||
        !nvmtl_emit_occlusion_begin(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u])) {
        [self markEncodingError];
        return;
    }
    _visBoolean = mode == MTLVisibilityResultModeBoolean;
    _visOffset = static_cast<uint64_t>(offset);
    _visActive = true;
}

- (void)setLineWidth:(float)width {
    const float lw = (width > 0.0f) ? width : 1.0f;
    if (memcmp(&_hw3d.raster.line_width, &lw, sizeof(float)) != 0) {
        _hw3d.raster.line_width = lw;
        _rasterDirty = true;
    }
}

- (void)setPointSize:(float)size {
    const float ps = (size > 0.0f) ? size : 1.0f;
    if (memcmp(&_hw3d.raster.point_size, &ps, sizeof(float)) != 0) {
        _hw3d.raster.point_size = ps;
        _rasterDirty = true;
    }
}

- (void)setViewportTransformEnabled:(BOOL)enabled {
    const bool disable = !enabled;
    if (_hw3d.raster.viewport_transform_disable != disable) {
        _hw3d.raster.viewport_transform_disable = disable;
        _rasterDirty = true;
    }
}

- (void)setPrimitiveRestartEnabled:(BOOL)enabled {
    _hw3d.primitive_restart_enabled = enabled;
    [self syncCanonicalRasterState];
}

- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index {
    if (index > UINT32_MAX) {
        [self markEncodingError];
        return;
    }
    _hw3d.prim_restart_override = true;
    _hw3d.prim_restart_override_index = static_cast<uint32_t>(index);
    [self setPrimitiveRestartEnabled:enabled];
}

- (void)enableNullBufferBinds:(BOOL)enable {
    _nullBufferBindsEnabled = enable ? true : false;
    if (_nullBufferBindsEnabled && _nvDevice.zeroPageGpuVa != 0ull) {
        const uint64_t zeroVa = _nvDevice.zeroPageGpuVa;
        initRootCbufNullBuffers(_vsCbuf, zeroVa);
        initRootCbufNullBuffers(_fsCbuf, zeroVa);
        initRootCbufNullBuffers(_objCbuf, zeroVa);
        initRootCbufNullBuffers(_meshCbuf, zeroVa);
        _vsCbufDirty = true;
        _fsCbufDirty = true;
        _objCbufDirty = true;
        _meshCbufDirty = true;
    }
}

- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode {
    (void)mode;
}

- (void)addSplitHandler:(void (^)(id<MTLRenderCommandEncoder>))handler {
    (void)handler;
}

- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound {
    const bool enable = (minBound > 0.0f || maxBound < 1.0f);
    if (_hw3d.raster.depth_bounds_enable != enable ||
        memcmp(&_hw3d.raster.depth_bounds_min, &minBound, sizeof(float)) != 0 ||
        memcmp(&_hw3d.raster.depth_bounds_max, &maxBound, sizeof(float)) != 0) {
        _hw3d.raster.depth_bounds_min = minBound;
        _hw3d.raster.depth_bounds_max = maxBound;
        _hw3d.raster.depth_bounds_enable = enable;
        _rasterDirty = true;
    }
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (!_pass || colorAttachmentIndex >= NVMTL_MAX_COLOR_TARGETS) {
        [self markEncodingError];
        return;
    }
    _pass->color[colorAttachmentIndex].store = storeAction;
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    if (_pass)
        _pass->depth.store = storeAction;
    else
        [self markEncodingError];
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    if (_pass)
        _pass->stencil.store = storeAction;
    else
        [self markEncodingError];
}

- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeActionOptions;
    (void)colorAttachmentIndex;
}

- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}

- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}

- (NVMTLRenderPass::ResolveChanges *)resolveChanges {
    if (!_resolveChanges) {
        _resolveChanges.reset(new (std::nothrow) NVMTLRenderPass::ResolveChanges {});
        if (!_resolveChanges)
            [self markEncodingError];
    }
    return _resolveChanges.get();
}

- (void)setColorResolveTexture:(nullable id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       yInvert:(BOOL)yInvert
                       atIndex:(NSUInteger)index {
    if (index >= NVMTL_MAX_COLOR_TARGETS)
        return;
    if (auto *changes = [self resolveChanges])
        changes->color[index] =
            NVMTLRenderPass::ResolveTarget {texture, level, slice, depthPlane, yInvert != NO, texture == nil};
}

- (void)setColorResolveTexture:(nullable id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       atIndex:(NSUInteger)index {
    [self setColorResolveTexture:texture slice:slice depthPlane:depthPlane level:level yInvert:NO atIndex:index];
}

- (void)setDepthResolveTexture:(nullable id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       yInvert:(BOOL)yInvert {
    if (auto *changes = [self resolveChanges])
        changes->depth =
            NVMTLRenderPass::ResolveTarget {texture, level, slice, depthPlane, yInvert != NO, texture == nil};
}

- (void)setDepthResolveTexture:(nullable id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level {
    [self setDepthResolveTexture:texture slice:slice depthPlane:depthPlane level:level yInvert:NO];
}

- (void)setStencilResolveTexture:(nullable id<MTLTexture>)texture
                           slice:(NSUInteger)slice
                      depthPlane:(NSUInteger)depthPlane
                           level:(NSUInteger)level
                         yInvert:(BOOL)yInvert {
    if (auto *changes = [self resolveChanges])
        changes->stencil =
            NVMTLRenderPass::ResolveTarget {texture, level, slice, depthPlane, yInvert != NO, texture == nil};
}

- (void)setStencilResolveTexture:(nullable id<MTLTexture>)texture
                           slice:(NSUInteger)slice
                      depthPlane:(NSUInteger)depthPlane
                           level:(NSUInteger)level {
    [self setStencilResolveTexture:texture slice:slice depthPlane:depthPlane level:level yInvert:NO];
}

- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!sampleBuffer || ![sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sampleBuffer);
    if (sampleIndex >= csb.sampleCount || csb.backingGpuVa == 0u) {
        return;
    }
    [self trackRes:csb];
    uint64_t reportVa = csb.backingGpuVa + static_cast<uint64_t>(sampleIndex) * 16ull;
    nvmtl_emit_timestamp_3d(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], reportVa, barrier ? true : false);
}

- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value {
    (void)mode;
    (void)value;
}

- (NSUInteger)tileWidth {
    return 0u;
}
- (NSUInteger)tileHeight {
    return 0u;
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)length;
    (void)offset;
    (void)index;
}

- (void)setTileBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)bytes;
    (void)length;
    (void)index;
}

- (void)setTileBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)offset;
    (void)index;
    [_cmdBuf trackResource:buffer];
}

- (void)setTileBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)offset;
    (void)index;
}

- (void)setTileBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
               offsets:(const NSUInteger *_Nonnull)offsets
             withRange:(NSRange)range {
    (void)offsets;
    if (!buffers) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [_cmdBuf trackResource:buffers[i]];
    }
}

- (void)setTileTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    (void)index;
    [_cmdBuf trackResource:texture];
}

- (void)setTileTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    if (!textures) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [_cmdBuf trackResource:textures[i]];
    }
}

- (void)setTileSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    (void)sampler;
    (void)index;
}

- (void)setTileSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    (void)samplers;
    (void)range;
}

- (void)setTileSamplerState:(nullable id<MTLSamplerState>)sampler
                lodMinClamp:(float)lodMinClamp
                lodMaxClamp:(float)lodMaxClamp
                    atIndex:(NSUInteger)index {
    (void)sampler;
    (void)lodMinClamp;
    (void)lodMaxClamp;
    (void)index;
}

- (void)setTileSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers
                lodMinClamps:(const float *_Nonnull)lodMinClamps
                lodMaxClamps:(const float *_Nonnull)lodMaxClamps
                   withRange:(NSRange)range {
    (void)samplers;
    (void)lodMinClamps;
    (void)lodMaxClamps;
    (void)range;
}

- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile {
    (void)threadsPerTile;
}

- (void)setTessellationFactorBuffer:(nullable id<MTLBuffer>)buffer
                             offset:(NSUInteger)offset
                     instanceStride:(NSUInteger)instanceStride {
    _factorBuffer = buffer;
    _factorOffset = offset;
    _factorInstanceStride = instanceStride;
}

- (void)setTessellationFactorScale:(float)scale {
    _factorScale = static_cast<__fp16>(scale);
}

- (bool)encodePatches:(NSUInteger)points
                start:(NSUInteger)start
                count:(NSUInteger)count
            instances:(NSUInteger)instances
                 base:(NSUInteger)base
              patches:(id<MTLBuffer>)patches
          patchOffset:(NSUInteger)patchOffset
              indices:(id<MTLBuffer>)indices
          indexOffset:(NSUInteger)indexOffset
             indirect:(id<MTLBuffer>)indirect
       indirectOffset:(NSUInteger)indirectOffset {
    if (!indirect && (!instances || !count))
        return true;
    if (!_pipeline ||
        !_factorBuffer ||
        start > UINT32_MAX ||
        count > UINT32_MAX ||
        instances > UINT32_MAX ||
        base > UINT32_MAX ||
        start + count > uint64_t {UINT32_MAX} + 1u ||
        base + instances > uint64_t {UINT32_MAX} + 1u)
        return false;
    const auto &tess = _pipeline.hwPipeline->tessellation;
    if (!tess.enabled ||
        points != tess.points ||
        (indices != nil) != (tess.index_bytes != 0) ||
        (tess.scale_enabled && (!std::isfinite(_factorScale) || _factorScale <= 0.0f)))
        return false;
    const uint32_t size =
        tess.quad ? sizeof(MTLQuadTessellationFactorsHalf) : sizeof(MTLTriangleTessellationFactorsHalf);
    NVAirPatchDraw draw {};
    draw.factors = drawBufferAddress(_factorBuffer, _factorOffset, size, alignof(uint32_t));
    if (!draw.factors ||
        _factorBuffer.length - _factorOffset > UINT32_MAX ||
        (tess.per_instance && (_factorInstanceStride > UINT32_MAX || _factorInstanceStride % sizeof(uint32_t))))
        return false;
    draw.factor_bytes = static_cast<uint32_t>(_factorBuffer.length - _factorOffset);
    draw.instance_stride = tess.per_instance ? static_cast<uint32_t>(_factorInstanceStride) : 0u;
    draw.patch_stride = tess.per_patch ? size : 0u;
    draw.scale = tess.scale_enabled ? _factorScale : 1.0f;
    draw.max_factor = tess.max_factor;
    draw.power_of_two = tess.power_of_two;
    if (patches) {
        draw.patches = drawBufferAddress(patches, patchOffset, sizeof(uint32_t), alignof(uint32_t));
        if (!draw.patches)
            return false;
        draw.patch_count =
            static_cast<uint32_t>(std::min<NSUInteger>(UINT32_MAX, (patches.length - patchOffset) / sizeof(uint32_t)));
    }
    if (indices) {
        draw.points = drawBufferAddress(indices, indexOffset, points * tess.index_bytes, tess.index_bytes);
        if (!draw.points)
            return false;
        draw.point_count =
            static_cast<uint32_t>(std::min<NSUInteger>(UINT32_MAX, (indices.length - indexOffset) / tess.index_bytes));
    }
    uint64_t indirectVa = 0;
    if (indirect) {
        // One hardware vertex per patch gives the existing MME draw the same four argument words.
        static_assert(sizeof(MTLDrawPatchIndirectArguments) == sizeof(MTLDrawPrimitivesIndirectArguments));
        static_assert(offsetof(MTLDrawPatchIndirectArguments, patchStart) ==
                      offsetof(MTLDrawPrimitivesIndirectArguments, vertexStart));
        indirectVa =
            drawBufferAddress(indirect, indirectOffset, sizeof(MTLDrawPatchIndirectArguments), alignof(uint32_t));
        if (!indirectVa)
            return false;
    } else {
        const uint64_t patchEnd = start + count;
        const uint64_t last = (patchEnd - 1u) * draw.patch_stride + size;
        if (last > draw.factor_bytes ||
            (base + instances - 1u) * draw.instance_stride > draw.factor_bytes - last ||
            (patches && patchEnd > draw.patch_count) ||
            (indices && !patches && patchEnd * points > draw.point_count))
            return false;
    }
    [self trackRes:_factorBuffer access:kNVMTLResAccessRead];
    if (patches)
        [self trackRes:patches access:kNVMTLResAccessRead];
    if (indices)
        [self trackRes:indices access:kNVMTLResAccessRead];
    _vsCbuf.patch = draw;
    _vsCbufDirty = true;
    if (indirect) {
        [self trackRes:indirect access:kNVMTLResAccessRead];
        return
            [self prepareIndirectDraw] &&
            nvmtl_emit_draw_indirect(_nvDevice.hwInfo, [self activePushBuf], NVMTL_PRIM_PATCH, indirectVa, _lastVsCbVa);
    }
    if (![self flushDrawStateWithBaseVertex:static_cast<int32_t>(start)
                               baseInstance:static_cast<uint32_t>(base)
                                   indirect:false])
        return false;
    [self prepareDrawZcull];
    return nvmtl_emit_draw_primitives(_nvDevice.hwInfo,
                                      [self activePushBuf],
                                      NVMTL_PRIM_PATCH,
                                      static_cast<uint32_t>(start),
                                      static_cast<uint32_t>(count),
                                      static_cast<uint32_t>(instances),
                                      static_cast<uint32_t>(base));
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance {
    if (![self encodePatches:numberOfPatchControlPoints
                       start:patchStart
                       count:patchCount
                   instances:instanceCount
                        base:baseInstance
                     patches:patchIndexBuffer
                 patchOffset:patchIndexBufferOffset
                     indices:nil
                 indexOffset:0
                    indirect:nil
              indirectOffset:0])
        [self markEncodingError];
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
          patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
            indirectBuffer:(id<MTLBuffer>)indirectBuffer
      indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!indirectBuffer || ![self encodePatches:numberOfPatchControlPoints
                                          start:0
                                          count:0
                                      instances:0
                                           base:0
                                        patches:patchIndexBuffer
                                    patchOffset:patchIndexBufferOffset
                                        indices:nil
                                    indexOffset:0
                                       indirect:indirectBuffer
                                 indirectOffset:indirectBufferOffset])
        [self markEncodingError];
}

- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                       patchStart:(NSUInteger)patchStart
                       patchCount:(NSUInteger)patchCount
                 patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
           patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
          controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
    controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                    instanceCount:(NSUInteger)instanceCount
                     baseInstance:(NSUInteger)baseInstance {
    if (!controlPointIndexBuffer || ![self encodePatches:numberOfPatchControlPoints
                                                   start:patchStart
                                                   count:patchCount
                                               instances:instanceCount
                                                    base:baseInstance
                                                 patches:patchIndexBuffer
                                             patchOffset:patchIndexBufferOffset
                                                 indices:controlPointIndexBuffer
                                             indexOffset:controlPointIndexBufferOffset
                                                indirect:nil
                                          indirectOffset:0])
        [self markEncodingError];
}

- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                 patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
           patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
          controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
    controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                   indirectBuffer:(id<MTLBuffer>)indirectBuffer
             indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!indirectBuffer ||
        !controlPointIndexBuffer ||
        ![self encodePatches:numberOfPatchControlPoints
                       start:0
                       count:0
                   instances:0
                        base:0
                     patches:patchIndexBuffer
                 patchOffset:patchIndexBufferOffset
                     indices:controlPointIndexBuffer
                 indexOffset:controlPointIndexBufferOffset
                    indirect:indirectBuffer
              indirectOffset:indirectBufferOffset])
        [self markEncodingError];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange {
    [self executeRenderIcb:indirectCommandBuffer
              directLocation:executionRange.location
                directLength:executionRange.length
              indirectBuffer:nil
        indirectBufferOffset:0u];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [self executeRenderIcb:indirectCommandBuffer
              directLocation:0u
                directLength:0u
              indirectBuffer:indirectRangeBuffer
        indirectBufferOffset:indirectBufferOffset];
}

- (void)executeRenderIcb:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
          directLocation:(NSUInteger)directLocation
            directLength:(NSUInteger)directLength
          indirectBuffer:(nullable id<MTLBuffer>)indirectRangeBuffer
    indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!indirectRangeBuffer && directLength == 0u)
        return;
    [self invalidateZcull];
    if (![indirectCommandBuffer isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        [self markEncodingError];
        return;
    }
    NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(indirectCommandBuffer);
    const NSUInteger maxCmds = icb.maxCommandCount;
    const NSUInteger maxRange = indirectRangeBuffer ? maxCmds : directLength;
    const BOOL inheritPipe = icb.icbDescriptor.inheritPipelineState;
    const BOOL inheritBufs = icb.icbDescriptor.inheritBuffers;
    const uint32_t slotPushDwords = inheritPipe ? NV_ICB_RENDER_PUSH_INHERIT_DW : NV_ICB_RENDER_PUSH_SWITCH_DW;
    const uint64_t rangeVa = indirectRangeBuffer ? resolveBufferGpuVa(indirectRangeBuffer, indirectBufferOffset) : 0;
    if (!icb.backingGpuVa ||
        !maxRange ||
        maxCmds > UINT32_MAX ||
        directLocation > maxCmds ||
        maxRange > maxCmds - directLocation ||
        maxRange > UINT32_MAX / slotPushDwords ||
        (indirectRangeBuffer && (!rangeVa || !validIndirectRange(indirectRangeBuffer,
                                                                 indirectBufferOffset,
                                                                 sizeof(MTLIndirectCommandBufferExecutionRange))))) {
        [self markEncodingError];
        return;
    }
    NVMTLRenderPipelineState *icbPipe = inheritPipe ? _pipeline : nil;
    uint64_t requiredPipeline = 0;
    if ((inheritPipe && !icbPipe) ||
        (inheritBufs && !resolveIcbPipeline(icbPipe, true, {&_vsTableOwners, &_fsTableOwners}, requiredPipeline))) {
        [self markEncodingError];
        return;
    }
    // Validate tables on the original PSO. A single inherited copy cannot span an in-ICB barrier.
    const bool noHwCbufs = inheritPipe && (!inheritBufs ||
                                           needsHwCbufCopy(_nvDevice.hwInfo, _vsCbuf, icbPipe.vsHwCbufs) ||
                                           needsHwCbufCopy(_nvDevice.hwInfo, _fsCbuf, icbPipe.fsHwCbufs));
    if (noHwCbufs) {
        icbPipe = [_pipeline icbNoHwCbufPipeline];
        requiredPipeline = icbPipe.icbTemplateGpuVa;
    }
    const NVAirShaderResult *prepRes = [_nvDevice builtinIcbRenderPrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_ICB_RENDER_PREP_CS];
    if (!prepRes ||
        !prepSlice.valid ||
        !prepSlice.gpuVa ||
        !prepSlice.backingBuffer ||
        (inheritPipe && (!requiredPipeline ||
                         icbPipe.isMeshPipeline ||
                         ![self matchesRenderPass:icbPipe.hwPipeline] ||
                         (noHwCbufs && (icbPipe.vsHwCbufs->num_cbufs || icbPipe.fsHwCbufs->num_cbufs))))) {
        [self markEncodingError];
        return;
    }
    [self trackRes:icb access:kNVMTLResAccessRead];
    if (inheritBufs) {
        [self trackRenderBuffers:_vsBuffers stage:nullptr];
        [self trackRenderBuffers:_fsBuffers stage:nullptr];
    }
    if (indirectRangeBuffer)
        [self trackRes:indirectRangeBuffer access:kNVMTLResAccessRead];
    [self trackRes:prepSlice.backingBuffer access:kNVMTLResAccessRead];
    if (inheritPipe) {
        if (!icbPipe.icbTemplateBacking) {
            [self markEncodingError];
            return;
        }
        [self trackRes:icbPipe.icbTemplateBacking access:kNVMTLResAccessRead];
    }

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:kRenderPushDwords];
    if (!pb || !pb->base || pb->overflowed) {
        [self markEncodingError];
        return;
    }
    if (!inheritPipe && _supportsColorMapping) {
        // Prebuilt ICB templates carry physical blend state and cannot be remapped at replay.
        uint32_t count = 0;
        for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            if (_colorMap[i] != i) {
                [self markEncodingError];
                return;
            }
            if (_formats.color[i])
                count = i + 1;
        }
        if (!nvmtl_emit_color_map(pb, count, _colorMap)) {
            [self markEncodingError];
            return;
        }
    }
    if (inheritPipe && _emittedHwPipe != icbPipe.hwPipeline) {
        if (icbPipe.hwPipeline->tessellation.enabled) {
            [self trackRes:icbPipe.patchVertexBuffer access:kNVMTLResAccessRead];
            [self trackRes:icbPipe.patchControlBuffer access:kNVMTLResAccessRead];
        }
        [self trackRes:icbPipe.vertexShaderBuffer access:kNVMTLResAccessRead];
        [self trackRes:icbPipe.fragmentShaderBuffer access:kNVMTLResAccessRead];
        NVMTLRenderPipelineHW pipe = *icbPipe.hwPipeline;
        if (![self emitRenderPipeline:pipe push:pb]) {
            [self markEncodingError];
            return;
        }
        _emittedHwPipe = icbPipe.hwPipeline;
        _vsStreamDirtyMask = kAllVertexStreams;
    }
    [self syncCanonicalRasterState];
    if (_rasterDirty) {
        if (!nvmtl_emit_raster_state(_nvDevice.hwInfo, pb, &_hw3d.raster)) {
            [self markEncodingError];
            return;
        }
        _rasterDirty = false;
        if (!_hw3d.pipeline_is_mesh) {
            _hw3d.hw_prim_restart_disabled_by_mesh = false;
        }
    }
    if (![self emitDepthStencilState:pb]) {
        [self markEncodingError];
        return;
    }
    if (inheritPipe && _vsStreamDirtyMask) {
        // The command supplies format, address and size. Stepping belongs to the pipeline.
        if (!(inheritBufs ? [self emitVertexStreams:pb] : nvmtl_emit_vertex_stream_steps(pb, icbPipe.hwPipeline))) {
            [self markEncodingError];
            return;
        }
    }

    if (inheritPipe &&
        inheritBufs &&
        (![self bindStageHwCbufs:icbPipe.vsHwCbufs fromRootCbuf:&_vsCbuf stageMask:NVMTL_STAGE_BIT_VERTEX pushBuf:pb] ||
         ![self bindStageHwCbufs:icbPipe.fsHwCbufs
                    fromRootCbuf:&_fsCbuf
                       stageMask:NVMTL_STAGE_BIT_FRAGMENT
                         pushBuf:pb])) {
        [self markEncodingError];
        return;
    }
    const size_t totalPushDwords = static_cast<size_t>(maxRange) * slotPushDwords;
    const size_t totalPushBytes = totalPushDwords * sizeof(uint32_t);
    const size_t totalCbufBytes = static_cast<size_t>(maxRange) * NV_ROOT_CBUF_TOTAL_SIZE;

    NVMTLGpuSlabAlloc defVsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc defFsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outPushSlab = [self allocTempBytes:totalPushBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outVsPool = [self allocTempBytes:totalCbufBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outFsPool = [self allocTempBytes:totalCbufBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc paramsSlab = [self allocTempBytes:sizeof(NVAirIcbRenderPrepParams) align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc prepCbSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    NVMTLGpuSlabAlloc prepQmdSlab = [self allocTempBytes:qmdBytes align:kNVMTLSlabAlignment];
    auto ready = [](const NVMTLGpuSlabAlloc &slab, size_t size) {
        return slab.valid && slab.cpuPtr && slab.gpuVa && slab.size >= size;
    };
    if (!ready(defVsSlab, NV_ROOT_CBUF_TOTAL_SIZE) ||
        !ready(defFsSlab, NV_ROOT_CBUF_TOTAL_SIZE) ||
        !ready(outPushSlab, totalPushBytes) ||
        !ready(outVsPool, totalCbufBytes) ||
        !ready(outFsPool, totalCbufBytes) ||
        !ready(paramsSlab, sizeof(NVAirIcbRenderPrepParams)) ||
        !ready(prepCbSlab, NV_ROOT_CBUF_TOTAL_SIZE) ||
        !ready(prepQmdSlab, qmdBytes) ||
        !qmdBytes ||
        (prepQmdSlab.gpuVa & kNVMTLSlabMask)) {
        [self markEncodingError];
        return;
    }
    memcpy(defVsSlab.cpuPtr, &_vsCbuf, sizeof(_vsCbuf));
    memcpy(defFsSlab.cpuPtr, &_fsCbuf, sizeof(_fsCbuf));

    NVAirIcbRenderPrepParams params {};
    params.factor_scale = _factorScale;
    params.sample_count = _sampleCount;
    params.formats = _formats;
    if (_supportsColorMapping) {
        // The GPU compares against logical PSO formats even for inherited pipelines.
        for (unsigned i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i)
            params.formats.color[i] = _formats.color[_colorMap[i]];
    }
    params.icb_va = icb.backingGpuVa;
    params.indirect_range_va = rangeVa;
    params.default_pipe_va = requiredPipeline;
    if (inheritPipe) {
        params.admitted_templates_va = paramsSlab.gpuVa + offsetof(NVAirIcbRenderPrepParams, default_pipe_va);
        params.admitted_template_count = 1;
    }
    params.default_vs_cbuf_va = defVsSlab.gpuVa;
    params.default_fs_cbuf_va = defFsSlab.gpuVa;
    params.out_push_va = outPushSlab.gpuVa;
    params.out_vs_cbuf_pool_va = outVsPool.gpuVa;
    params.out_fs_cbuf_pool_va = outFsPool.gpuVa;
    params.range_start = static_cast<uint32_t>(directLocation);
    params.range_len = static_cast<uint32_t>(directLength);
    params.max_range = static_cast<uint32_t>(maxRange);
    params.max_icb_cmds = static_cast<uint32_t>(maxCmds);
    params.flags =
        (inheritPipe ? NV_ICB_RENDER_INHERIT_PIPELINE : 0u) | (inheritBufs ? NV_ICB_RENDER_INHERIT_BUFFERS : 0u);
    if (@available(macOS 14.0, *)) {
        if (icb.icbDescriptor.supportDynamicAttributeStride)
            params.flags |= NV_ICB_RENDER_DYNAMIC_STRIDE;
    }
    if (_hw3d.prim_restart_override)
        params.flags |= NV_ICB_RENDER_RESTART_OVERRIDE;
    params.slot_push_dwords = slotPushDwords;
    nvmtl_icb_fill_render_hw_words(&params, _frontStencilRef, _backStencilRef);
    memcpy(paramsSlab.cpuPtr, &params, sizeof(params));
    if (!inheritPipe) {
        auto *demand = static_cast<NVAirIcbRenderPrepParams *>(paramsSlab.cpuPtr);
        if (!_isDetached) {
            [_cmdBuf recordRenderTemplateDemand:demand];
        } else if (!appendCommandRecord(_detTemplateDemand, demand)) {
            _detOverflowError = YES;
            return;
        }
    }

    NVMTLRootCbuf prepCb {};
    nvmtl_icb_render_draw_state(prepCb.base_draw);
    prepCb.base_draw[2] = _hw3d.primitive_restart_enabled;
    prepCb.base_draw[3] = _hw3d.prim_restart_override_index;
    prepCb.buffers[0] = paramsSlab.gpuVa;
    prepCb.buffer_sizes[0] = sizeof(params);
    const uint32_t groupsX = static_cast<uint32_t>((maxRange + NVAIR_WARP_SIZE - 1u) / NVAIR_WARP_SIZE);
    prepCb.grid_groups[0] = groupsX;
    prepCb.grid_groups[1] = 1u;
    prepCb.grid_groups[2] = 1u;
    prepCb.grid_threads[0] = groupsX * NVAIR_WARP_SIZE;
    prepCb.grid_threads[1] = 1u;
    prepCb.grid_threads[2] = 1u;
    prepCb.tg_threads[0] = NVAIR_WARP_SIZE;
    prepCb.tg_threads[1] = 1u;
    prepCb.tg_threads[2] = 1u;
    memcpy(prepCbSlab.cpuPtr, &prepCb, sizeof(prepCb));

    NVAirQmdDesc prepQd {};
    prepQd.program_addr = prepSlice.gpuVa;
    prepQd.smem_size = prepRes->smem_size;
    prepQd.grid_size[0] = groupsX;
    prepQd.grid_size[1] = 1u;
    prepQd.grid_size[2] = 1u;
    prepQd.local_size[0] = NVAIR_WARP_SIZE;
    prepQd.local_size[1] = 1u;
    prepQd.local_size[2] = 1u;
    prepQd.num_cbufs = 1u;
    prepQd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    prepQd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    prepQd.cbufs[0].addr = prepCbSlab.gpuVa;
    if (nvair_fill_qmd(_nvDevice.airCompiler, prepRes, &prepQd, prepQmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
        [self markEncodingError];
        return;
    }

    uint32_t reqSlm = prepRes->slm_size;
    uint32_t reqCrs = prepRes->crs_size;
    if (icb.maxSlmBytesPerLane > reqSlm)
        reqSlm = icb.maxSlmBytesPerLane;
    if (icb.maxCrsBytesPerWarp > reqCrs)
        reqCrs = icb.maxCrsBytesPerWarp;
    [self requireSlm:std::max(reqSlm, icbPipe.maxSlmBytesPerLane) crs:std::max(reqCrs, icbPipe.maxCrsBytesPerWarp)];
    // A render ICB prepares its indirect draws with a compute dispatch.
    if (_isDetached)
        _detUsedCompute = YES;
    else
        [_cmdBuf markUsedComputeEngine];
    pb = [self pushBufEnsureDwords:64u];
    if (!pb ||
        pb->overflowed ||
        !nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, prepQmdSlab.gpuVa) ||
        !nvmtl_emit_indirect_push_barrier(_nvDevice.hwInfo, pb) ||
        pb->overflowed) {
        [self markEncodingError];
        return;
    }
    // Keep each generated packet inside one indirect GPFIFO entry.
    const uint32_t chunkSlots = kMaxChunkDw / slotPushDwords;
    for (uint32_t offset = 0; offset < maxRange; offset += chunkSlots) {
        const uint32_t slots = std::min(chunkSlots, static_cast<uint32_t>(maxRange) - offset);
        [self appendIndirectPush:outPushSlab.gpuVa + uint64_t(offset) * slotPushDwords * 4u
                          dwords:slots * slotPushDwords
                        syncWait:offset == 0];
    }
    _vsCbufDirty = true;
    _fsCbufDirty = true;
    _rasterDirty = true;
    if (!inheritPipe) {
        _emittedHwPipe = nullptr;
        _dsDirty = true;
    }
    if (!inheritPipe || !inheritBufs)
        _vsStreamDirtyMask = kAllVertexStreams;
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    [self trackRes:resource access:toResAccessFromUsage(usage)];
}

- (void)useResources:(const id<MTLResource> _Nonnull *_Nonnull)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    if (!resources) {
        return;
    }
    const uint32_t acc = toResAccessFromUsage(usage);
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackRes:resources[i] access:acc];
    }
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    [self trackRes:resource access:toResAccessFromUsage(usage)];
}

- (void)useResources:(const id<MTLResource> _Nonnull *_Nonnull)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
              stages:(MTLRenderStages)stages {
    (void)stages;
    if (!resources) {
        return;
    }
    const uint32_t acc = toResAccessFromUsage(usage);
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackRes:resources[i] access:acc];
    }
}

- (void)useHeap:(id<MTLHeap>)heap {
    [self trackHeapRes:heap];
}

- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {
    (void)stages;
    [self trackHeapRes:heap];
}

- (void)useHeaps:(const id<MTLHeap> _Nonnull *_Nonnull)heaps count:(NSUInteger)count {
    if (!heaps) {
        return;
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackHeapRes:heaps[i]];
    }
}

- (void)useHeaps:(const id<MTLHeap> _Nonnull *_Nonnull)heaps count:(NSUInteger)count stages:(MTLRenderStages)stages {
    (void)stages;
    if (!heaps) {
        return;
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackHeapRes:heaps[i]];
    }
}

- (void)invalidateCopiedHwCbufs {
    // A producer may have changed the source of a promoted GPU copy without rebinding it.
    _vsCbufDirty |= (_copiedHwCbufStages & NVMTL_STAGE_BIT_VERTEX) != 0u;
    _fsCbufDirty |= (_copiedHwCbufStages & NVMTL_STAGE_BIT_FRAGMENT) != 0u;
    _objCbufDirty |= (_copiedHwCbufStages & NVMTL_STAGE_BIT_OBJECT) != 0u;
    _meshCbufDirty |= (_copiedHwCbufStages & (NVMTL_STAGE_BIT_OBJECT | NVMTL_STAGE_BIT_MESH)) != 0u;
}

- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before API_AVAILABLE(macos(26.0)) {
    if (_detachedEnded || _detOverflowError || !needsQueueBarrier(after, before, kQueueRenderStages))
        return;
    [self invalidateCopiedHwCbufs];
    if (!nvmtl_emit_render_queue_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:20u]))
        [self markEncodingError];
}

- (void)renderBarrierAfter:(MTLRenderStages)after
                    before:(MTLRenderStages)before
                   targets:(BOOL)targets
                 resources:(const id<MTLResource> _Nonnull *_Nullable)resources
                     count:(NSUInteger)count {
    if (_detachedEnded || _detOverflowError)
        return;
    [self invalidateCopiedHwCbufs];
    const uint32_t stages = toHwRenderStageMask(after);
    if (targets && (!stages || (stages & NVMTL_STAGE_BIT_FRAGMENT))) {
        const auto *shadows = _pass ? _pass->shadows : _detachedShadows.data();
        const size_t n = _pass ? _pass->hw.color_count : _detachedShadows.size();
        bool published = false;
        for (size_t i = 0; i < n; ++i) {
            const auto &shadow = shadows[i];
            if (!shadow.linear)
                continue;
            if (resources && std::none_of(resources, resources + count, [&](id<MTLResource> resource) {
                    return shadow.aliases(resource);
                }))
                continue;
            [self trackRes:shadow.linear access:kNVMTLResAccessWrite];
            if (!shadow.emitCopy(_nvDevice.hwInfo, false, ^NVMTLPushBuf *(size_t words) {
                    return [self pushBufEnsureDwords:words];
                })) {
                [self markEncodingError];
                return;
            }
            published = true;
        }
        // The copy finishes with a full render barrier and texture cache invalidation.
        if (published)
            return;
    }
    if (!nvmtl_emit_render_stage_barrier(
            _nvDevice.hwInfo, [self pushBufEnsureDwords:16u], stages, toHwRenderStageMask(before)))
        [self markEncodingError];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before {
    [self renderBarrierAfter:after
                      before:before
                     targets:(scope & MTLBarrierScopeRenderTargets) != 0
                   resources:nullptr
                       count:0];
}

- (void)memoryBarrierWithResources:(const id<MTLResource> _Nonnull *_Nonnull)resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before {
    [self renderBarrierAfter:after before:before targets:count != 0 resources:resources count:count];
}

- (void)textureBarrier {
    [self memoryBarrierWithScope:MTLBarrierScopeRenderTargets
                     afterStages:MTLRenderStageFragment
                    beforeStages:MTLRenderStageFragment];
}

- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {
    if (_detachedEnded || _detOverflowError)
        return;
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:32u];
    const uint32_t hwStages = toHwRenderStageMask(stages);
    if (!emitFencePacket(_cmdBuf,
                         _nvDevice.hwInfo,
                         pb,
                         fence,
                         NVMTL_FENCE_ENGINE_GRAPHICS,
                         toFenceRenderStages(stages),
                         hwStages,
                         _isDetached ? &_detachedFenceOps : nullptr) ||
        !nvmtl_emit_render_stage_barrier(
            _nvDevice.hwInfo, pb, hwStages, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT))
        [self markEncodingError];
}

- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {
    if (_detachedEnded || _detOverflowError)
        return;
    [self invalidateCopiedHwCbufs];
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:32u];
    if (!emitFencePacket(_cmdBuf,
                         _nvDevice.hwInfo,
                         pb,
                         fence,
                         NVMTL_FENCE_ENGINE_GRAPHICS,
                         0u,
                         0u,
                         _isDetached ? &_detachedFenceOps : nullptr) ||
        !nvmtl_emit_barrier(_nvDevice.hwInfo, pb))
        [self markEncodingError];
}

- (void)endEncoding {
    [self flushActiveVisibilityQuery];
    _vsBuffers = NVMTLRenderBuffers {};
    _fsBuffers = NVMTLRenderBuffers {};
    _objBuffers = NVMTLRenderBuffers {};
    _meshBuffers = NVMTLRenderBuffers {};
    _vsTableOwners.clear();
    _fsTableOwners.clear();
    _objTableOwners.clear();
    _meshTableOwners.clear();
    if (_isDetached) {
        if (!_detachedEnded) {
            [self flushDetachedPushWithSync:NO];
            __builtin_ia32_sfence();
            std::atomic_thread_fence(std::memory_order_release);
            _detachedShadows.clear();
            _detachedEnded = YES;
        }
        _pipeline = nil;
        _depthStencil = nil;
        return;
    }
    if (_pass && _resolveChanges) {
        _resolveChanges->apply(*_pass);
        _resolveChanges.reset();
    }
    if (_pass && !finishRenderPass(_nvDevice, _cmdBuf, *_pass))
        [_cmdBuf markPushBufferError];
    [_cmdBuf finishVendorEncoder:self];
    [super endEncoding];
    _pass.reset();
    _pipeline = nil;
    _depthStencil = nil;
    _cmdBuf = nil;
}

@end

@implementation NVMTLParallelRenderCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    std::mutex _lock;
    NSMutableArray<NVMTLRenderCommandEncoder *> *_subEncoders;
    std::unique_ptr<NVMTLRenderPass> _pass;
}

- (id)device {
    return _nvDevice;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                          renderPassDescriptor:(MTLRenderPassDescriptor *)descriptor {
    auto pass = NVMTLRenderPass::prepare(commandBuffer, descriptor);
    if (!pass) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer renderPassDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _subEncoders = [[NSMutableArray alloc] initWithCapacity:4];
    if (!pass->begin(_cmdBuf, true)) {
        [_cmdBuf markPushBufferError];
        [super endEncoding];
        return nil;
    }
    _pass = std::move(pass);
    return self;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoder {
    std::lock_guard<std::mutex> guard(_lock);
    if (!_pass || ![_cmdBuf canCreateEncoder])
        return nil;
    NVMTLRenderCommandEncoder *sub = [[NVMTLRenderCommandEncoder alloc] initDetachedWithDevice:_nvDevice pass:*_pass];
    if (!sub) {
        [_cmdBuf markPushBufferError];
        return nil;
    }
    [_subEncoders addObject:sub];
    return static_cast<id<MTLRenderCommandEncoder>>(sub);
}

- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before API_AVAILABLE(macos(26.0)) {
    if (!needsQueueBarrier(after, before, kQueueRenderStages))
        return;
    std::lock_guard<std::mutex> guard(_lock);
    if (_pass && !nvmtl_emit_render_queue_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:20u]))
        [_cmdBuf markPushBufferError];
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    std::lock_guard<std::mutex> guard(_lock);
    if (_pass && colorAttachmentIndex < NVMTL_MAX_COLOR_TARGETS) {
        _pass->color[colorAttachmentIndex].store = storeAction;
    }
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    std::lock_guard<std::mutex> guard(_lock);
    if (_pass)
        _pass->depth.store = storeAction;
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    std::lock_guard<std::mutex> guard(_lock);
    if (_pass)
        _pass->stencil.store = storeAction;
}

- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeActionOptions;
    (void)colorAttachmentIndex;
}

- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}

- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    (void)storeActionOptions;
}

- (void)endEncoding {
    NSMutableArray<NVMTLRenderCommandEncoder *> *subs = nil;
    std::unique_ptr<NVMTLRenderPass> pass;
    {
        std::lock_guard<std::mutex> guard(_lock);
        if (!_pass)
            return;
        pass = std::move(_pass);
        subs = _subEncoders;
        _subEncoders = nil;
    }
    // Fold child resolve changes in creation order, independent of thread completion.
    for (NVMTLRenderCommandEncoder *sub in subs) {
        [sub mergeIntoCommandBuffer:_cmdBuf pass:*pass];
    }
    [subs removeAllObjects];
    subs = nil;
    if (!finishRenderPass(_nvDevice, _cmdBuf, *pass))
        [_cmdBuf markPushBufferError];
    [_cmdBuf finishVendorEncoder:self];
    [super endEncoding];
    _cmdBuf = nil;
}

@end

static void combineThreadgroups(MTLSize &groups,
                                MTLSize &threads,
                                MTLSize grid,
                                const NVAirShaderResult *res,
                                uint32_t tpcs,
                                NSUInteger maxThreads) {
    if (!res ||
        !res->reflection.can_pair_threadgroups ||
        res->reflection.has_fixed_workgroup_size ||
        res->smem_size ||
        res->smem_scratch_per_thread ||
        res->num_control_barriers ||
        !tpcs ||
        !res->max_warps_per_sm ||
        grid.width < threads.width ||
        grid.height < threads.height) {
        return;
    }
    const NSUInteger lanes = threads.width * threads.height;
    const uint64_t wave = 2ull * tpcs * res->max_warps_per_sm;
    if (lanes < 32u) {
        // The compiler proved that only global coordinates are observable. Pack whole tiles into full warps.
        if (grid.width % threads.width ||
            grid.height % threads.height ||
            32u % lanes ||
            grid.width * grid.height / 32u < wave ||
            maxThreads < 32u) {
            return;
        }
        if (res->reflection.num_bindings > NVAIR_MAX_BINDINGS) {
            return;
        }
        for (uint32_t i = 0; i < res->reflection.num_bindings; ++i) {
            if (res->reflection.bindings[i].kind == NVAIR_BINDING_THREADGROUP) {
                return;
            }
        }
        const NSUInteger target =
            maxThreads >= 64u && res->local_size[0] >= 64u && res->max_warps_per_sm >= 2u ? 64u : 32u;
        NSUInteger x = 1u, y = 1u;
        while (x * lanes < target && groups.width % (2u * x) == 0u) {
            x *= 2u;
        }
        while (x * y * lanes < target && groups.height % (2u * y) == 0u) {
            y *= 2u;
        }
        if (x * y * lanes >= 32u && x * y * lanes <= res->local_size[0]) {
            groups.width /= x;
            groups.height /= y;
            threads.width *= x;
            threads.height *= y;
        }
        return;
    }
    if (groups.width * groups.height < wave) {
        return;
    }
    // Keep each warp's tile intact. Only combine along an axis with no partial group.
    for (unsigned factor : {2u, 3u}) {
        if (factor > res->max_warps_per_sm || 32u * factor > maxThreads || 32u * factor > res->local_size[0]) {
            return;
        }
        if (threads.height == 1u && grid.width % (factor * threads.width) == 0u) {
            groups.width /= factor;
            threads.width *= factor;
            return;
        }
        if (grid.height % (factor * threads.height) == 0u) {
            groups.height /= factor;
            threads.height *= factor;
            return;
        }
    }
}

static bool layoutThreadgroupMemory(const NVAirShaderResult *res,
                                    NSUInteger threads,
                                    uint32_t mask,
                                    const NSUInteger *lengths,
                                    NSUInteger limit,
                                    uint32_t &previousMask,
                                    NVMTLRootCbuf &root,
                                    uint32_t &bytes) {
    if (threads == 0u || threads > NVAIR_MAX_WORKGROUP_THREADS || mask >> NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        return false;
    }
    const uint64_t scratch = ((threads + 31u) & ~31ull) * res->smem_scratch_per_thread;
    uint64_t cursor = ((scratch > res->smem_size ? scratch : res->smem_size) + 15u) & ~15ull;
    // Clear slots from the previous pipeline even when the new shader has no dynamic storage.
    uint32_t slots = mask | previousMask;
    while (slots) {
        const unsigned i = __builtin_ctz(slots);
        slots &= slots - 1u;
        const NSUInteger length = (mask & (1u << i)) ? lengths[i] : 0u;
        if (length > UINT32_MAX || cursor > UINT32_MAX) {
            return false;
        }
        root.tg_offsets[i] = length ? static_cast<uint32_t>(cursor) : 0u;
        cursor += (length + 15u) & ~15ull;
    }
    if (cursor > limit || cursor > UINT32_MAX) {
        return false;
    }
    previousMask = mask;
    bytes = static_cast<uint32_t>(cursor);
    return true;
}

struct NVMTLStorageTextures {
    uint64_t words[2] {};

    bool any() const { return words[0] || words[1]; }

    void record(uint32_t i, const NVMTLComputeBindingSummary &summary, const NVMTLTextureLayout *layout) {
        // Conservative residency tracking for indirect arguments must not change a direct sampler's TIC.
        if ((summary.texAcc[i] & kNVMTLResAccessWrite) && layout && layout->sample_count > 1u)
            words[i / 64] |= uint64_t {1} << (i % 64);
    }

    bool apply(id<MTLTexture> const __strong *textures, const NVMTLRootCbuf &src, NVMTLRootCbuf &dst) const {
        dst = src;
        for (uint32_t word = 0; word < 2; ++word) {
            for (uint64_t mask = words[word]; mask; mask &= mask - 1) {
                const uint32_t i = word * 64 + static_cast<uint32_t>(__builtin_ctzll(mask));
                dst.textures[i] = static_cast<NVMTLTexture *>(textures[i]).storageTextureHandle;
                if (!dst.textures[i])
                    return false;
            }
        }
        return true;
    }
};

@implementation NVMTLComputeCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    NVMTLComputePipelineState *_pipeline;
    NVMTLFunctionTableOwners _csTableOwners;
    MTLDispatchType _dispatchType;
    NVMTLRootCbuf _cbuf;
    __strong id<MTLBuffer> _csBufObjs[NV_ROOT_CBUF_MAX_BUFFERS];
    __strong id<MTLTexture> _csTexObjs[NV_ROOT_CBUF_MAX_TEXTURES];
    uint64_t _csBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _csBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    NSUInteger _tgMemLengths[NV_ROOT_CBUF_MAX_TG_BUFFERS];
    uint32_t _boundBufMask;
    uint64_t _boundTexMask[2];
    NVMTLRangeSet _explicitReadBufRanges;
    NVMTLRangeSet _explicitWriteBufRanges;
    NVMTLRangeSet _explicitReadTexRanges;
    NVMTLRangeSet _explicitWriteTexRanges;
    bool _hasExplicitRanges;
    bool _explicitUnknownWrite;
    bool _nullBufferBindsEnabled;
    uint32_t _tgOffsetMask;
    bool _invalidBindings;
    std::vector<NVMTLEncoderSample> _samples;
}

- (MTLDispatchType)dispatchType {
    return _dispatchType;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                  dispatchType:(MTLDispatchType)dispatchType
                                    descriptor:(nullable MTLComputePassDescriptor *)descriptor {
    if (!commandBuffer) {
        return nil;
    }
    std::vector<NVMTLEncoderSample> samples;
    if (!planEncoderSamples(commandBuffer, descriptor, samples))
        return nil;
    self = [super initWithCommandBuffer:commandBuffer];
    if (!self) {
        return nil;
    }
    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _dispatchType = dispatchType;
    _hasExplicitRanges = false;
    _explicitUnknownWrite = false;
    _nullBufferBindsEnabled = false;
    _tgOffsetMask = 0u;
    _boundBufMask = 0u;
    _boundTexMask[0] = 0ull;
    _boundTexMask[1] = 0ull;
    memset(&_cbuf, 0, sizeof(_cbuf));
    initRootCbufNullBuffers(_cbuf, _nvDevice.zeroPageGpuVa);
    memset(_csBufBaseVa, 0, sizeof(_csBufBaseVa));
    memset(_csBufLen, 0, sizeof(_csBufLen));
    memset(_tgMemLengths, 0, sizeof(_tgMemLengths));
    _samples = std::move(samples);
    if (![commandBuffer beginComputeEncodingWithDispatchType:dispatchType
                                                      dwords:_samples.size() * kNVMTLTimestampDwords] ||
        !emitEncoderSamples(_cmdBuf, _samples, true, nvmtl_emit_timestamp_compute)) {
        [_cmdBuf markPushBufferError];
        [super endEncoding];
        return nil;
    }
    return self;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (state && [state isKindOfClass:[NVMTLComputePipelineState class]]) {
        _pipeline = static_cast<NVMTLComputePipelineState *>(state);
        [_cmdBuf trackResource:_pipeline.shaderBuffer access:kNVMTLResAccessRead];
        memcpy(_cbuf.inline_samplers, _pipeline.inlineSamplers, sizeof(_cbuf.inline_samplers));
    }
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setBuffer:buffer offset:offset attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer
             offset:(NSUInteger)offset
    attributeStride:(NSUInteger)stride
            atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return;
    _csTableOwners.erase(index);
    _csBufObjs[index] = buffer;
    if (buffer)
        _boundBufMask |= (1u << index);
    else
        _boundBufMask &= ~(1u << index);
    _csBufBaseVa[index] = resolveBufferGpuVa(buffer, 0u);
    _csBufLen[index] = buffer.length;
    [self setBufferOffset:offset attributeStride:stride atIndex:index];
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < NV_ROOT_CBUF_MAX_BUFFERS)
        [self setBufferOffset:offset attributeStride:_cbuf.attribute_strides[index] atIndex:index];
}

- (void)setBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS)
        return;
    if (_csTableOwners.contains(index)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    uint32_t stride32;
    if (!nvmtlAttributeStride(stride, stride32)) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    const uint64_t baseVa = _csBufBaseVa[index];
    const uint64_t totalLen = _csBufLen[index];
    const uint64_t va = baseVa ? baseVa + offset : _nvDevice.zeroPageGpuVa;
    const uint64_t len = baseVa && totalLen > offset ? totalLen - offset : 0u;
    const uint32_t len32 = static_cast<uint32_t>(std::min<uint64_t>(len, UINT32_MAX));
    _cbuf.buffers[index] = va;
    _cbuf.buffer_sizes[index] = len32;
    _cbuf.attribute_strides[index] = stride32;
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
             offsets:(const NSUInteger *_Nonnull)offsets
    attributeStrides:(const NSUInteger *_Nonnull)strides
           withRange:(NSRange)range {
    if (range.location > NV_ROOT_CBUF_MAX_BUFFERS || range.length > NV_ROOT_CBUF_MAX_BUFFERS - range.location) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setBuffer:buffers[i] offset:offsets[i] attributeStride:strides[i] atIndex:range.location + i];
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)bufferIndex {
    [self setVisibleFunctionTables:&visibleFunctionTable withBufferRange:NSMakeRange(bufferIndex, 1)];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                 withBufferRange:(NSRange)range {
    if (!validVisibleFunctionTables(_nvDevice, NVAIR_STAGE_COMPUTE, visibleFunctionTables, range)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i) {
        auto *table = static_cast<NVMTLVisibleFunctionTable *>(visibleFunctionTables[i]);
        [self setBuffer:static_cast<id<MTLBuffer>>(table.backingBuffer)
                 offset:table ? kNVMTLFunctionTableOffset : 0
                atIndex:range.location + i];
        if (table && !recordTableOwner(_csTableOwners, range.location + i, table.pipeline)) {
            [_cmdBuf markComputePipelineError];
            return;
        }
    }
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    [self setBytes:bytes length:length attributeStride:kNVMTLAttributeStrideStatic atIndex:index];
}

- (void)setBytes:(const void *)bytes
             length:(NSUInteger)length
    attributeStride:(NSUInteger)stride
            atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint32_t stride32;
    if (length > UINT32_MAX || !nvmtlAttributeStride(stride, stride32)) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    _csBufObjs[index] = nil;
    _boundBufMask &= ~(1u << index);
    _csBufBaseVa[index] = 0u;
    _csBufLen[index] = 0u;
    const NSUInteger allocLen = (length + kNVMTLSlabMask) & ~static_cast<NSUInteger>(kNVMTLSlabMask);
    NVMTLGpuSlabAlloc slab = [_cmdBuf allocTransientBytes:allocLen align:kNVMTLSlabAlignment];
    if (!slab.valid || !slab.cpuPtr || !slab.gpuVa || slab.size < length) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    _csTableOwners.erase(index);
    memcpy(slab.cpuPtr, bytes, length);
    _cbuf.attribute_strides[index] = stride32;
    _cbuf.buffers[index] = slab.gpuVa;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
}

- (BOOL)populateHwCbufsOnQmd:(NVAirQmdDesc *)qd forResult:(const NVAirShaderResult *)res pushBuf:(NVMTLPushBuf *)pb {
    const uint32_t n = res->reflection.num_hw_cbufs;
    if (n > NV_MAX_HW_CBUFS || qd->num_cbufs > std::size(qd->cbufs) - n)
        return NO;
    bool didCopy = false;
    auto allocate = [&](uint32_t bytes) { return [_cmdBuf allocTransientBytes:bytes align:kNVMTLSlabAlignment]; };
    for (uint32_t k = 0u; k < n; ++k) {
        const uint32_t slot = res->reflection.hw_cbuf_slots[k];
        const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
        if (slot >= NV_ROOT_CBUF_MAX_BUFFERS || req > NV_HW_CBUF_MAX_BYTES)
            return NO;
        const auto binding = resolveHwCbuf(_nvDevice, pb, _cbuf, slot, req, allocate, didCopy);
        if (!binding.va || !binding.size)
            return NO;
        auto &dst = qd->cbufs[qd->num_cbufs++];
        dst.index = 1u + k;
        dst.size = binding.size;
        dst.addr = binding.va;
    }
    return !didCopy || (nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb) &&
                        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, false, false, true));
}

- (void)setTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    _csTexObjs[index] = texture;
    if (texture) {
        _boundTexMask[index >> 6] |= (1ull << (index & 63u));
    } else {
        _boundTexMask[index >> 6] &= ~(1ull << (index & 63u));
    }
    _cbuf.textures[index] = resolveTextureHandle(texture);
}

- (void)setTextures:(const id<MTLTexture> _Nullable *_Nonnull)textures withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    [_cmdBuf keepSampler:sampler];
    _cbuf.samplers[index] = resolveSamplerHandle(sampler);
}

- (void)setSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setSamplerState:(nullable id<MTLSamplerState>)sampler
            lodMinClamp:(float)lodMinClamp
            lodMaxClamp:(float)lodMaxClamp
                atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    [_cmdBuf keepSampler:sampler];
    uint32_t slot;
    _cbuf.samplers[index] = [_nvDevice resolveClampedSamplerHandle:sampler
                                                       lodMinClamp:lodMinClamp
                                                       lodMaxClamp:lodMaxClamp
                                                     transientSlot:&slot];
    if (sampler && !_cbuf.samplers[index])
        [_cmdBuf markPushBufferError];
    if (slot)
        [_cmdBuf deferFreeTscSlot:slot];
}

- (void)setSamplerStates:(const id<MTLSamplerState> _Nullable *_Nonnull)samplers
            lodMinClamps:(const float *_Nonnull)lodMinClamps
            lodMaxClamps:(const float *_Nonnull)lodMaxClamps
               withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setSamplerState:samplers[i]
                  lodMinClamp:lodMinClamps ? lodMinClamps[i] : 0.0f
                  lodMaxClamp:lodMaxClamps ? lodMaxClamps[i] : FLT_MAX
                      atIndex:range.location + i];
    }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        return;
    }
    if (length > _nvDevice.maxThreadgroupMemoryLength) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    _tgMemLengths[index] = length;
}

static bool textureHasExternalBacking(NVMTLTexture *texture) {
    auto *root = texture.rootTexture;
    return root.surfaceRef || root.backingBuffer.hasExternalBacking;
}

- (BOOL)hasDisjointBuffers:(const NVAirReflection &)reflection {
    const uint32_t reads = reflection.disjoint_ro_buffer_mask;
    const uint32_t writes = reflection.writable_buffer_mask;
    if (!reads ||
        !writes ||
        (reads & writes) ||
        ((reads | writes) >> NV_ROOT_CBUF_MAX_BUFFERS) ||
        reflection.has_untracked_global_writes)
        return NO;
    constexpr uint64_t cacheLineBytes = 128;
    constexpr uint64_t mask = cacheLineBytes - 1;
    NVMTLVaRange writers[NV_ROOT_CBUF_MAX_BUFFERS];
    unsigned count = 0;
    for (uint32_t slots : {writes, reads}) {
        while (slots) {
            const unsigned slot = __builtin_ctz(slots);
            slots &= slots - 1;
            const uint64_t va = _cbuf.buffers[slot];
            uint64_t len = _cbuf.buffer_sizes[slot];
            if (!va || !len)
                return NO;
            if (id<MTLBuffer> buffer = _csBufObjs[slot]) {
                // Imported storage can have distinct VAs for the same physical bytes.
                if (![buffer isKindOfClass:[NVMTLBuffer class]] ||
                    static_cast<NVMTLBuffer *>(buffer).hasExternalBacking)
                    return NO;
                const uint64_t base = _csBufBaseVa[slot];
                if (!base || va < base || va - base >= _csBufLen[slot])
                    return NO;
                // The root table saturates lengths at UINT32_MAX.
                len = _csBufLen[slot] - (va - base);
            }
            if (len > UINT64_MAX - va || va + len > UINT64_MAX - mask)
                return NO;
            const NVMTLVaRange range {va & ~mask, (va + len + mask) & ~mask};
            if (writes & (1u << slot)) {
                writers[count++] = range;
            } else {
                for (unsigned i = 0; i < count; ++i)
                    if (range.start < writers[i].end && writers[i].start < range.end)
                        return NO;
            }
        }
    }
    return YES;
}

- (void)dispatchGridGroups:(MTLSize)groups gridThreads:(MTLSize)gridThreads threadsPerGroup:(MTLSize)threadsPerGroup {
    if (_invalidBindings || !groups.width || !groups.height || !groups.depth) {
        return;
    }
    const auto *base = _pipeline.airResult;
    const uint32_t requested =
        nvair_workgroup_threads(threadsPerGroup.width, threadsPerGroup.height, threadsPerGroup.depth);
    if (!base ||
        !compatibleFunctionTables(_csTableOwners, _pipeline) ||
        !requested ||
        groups.width > UINT32_MAX ||
        groups.height > UINT32_MAX ||
        groups.depth > UINT32_MAX ||
        gridThreads.width > UINT32_MAX ||
        gridThreads.height > UINT32_MAX ||
        gridThreads.depth > UINT32_MAX) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    if (requested <= 32u && threadsPerGroup.depth == 1u) {
        combineThreadgroups(groups,
                            threadsPerGroup,
                            gridThreads,
                            base,
                            _nvDevice.hwInfo->tpc_count,
                            _pipeline.maxTotalThreadsPerThreadgroup);
    }
    const NVMTLDispatchPlan plan(gridThreads, threadsPerGroup, groups);
    const NSUInteger totalTgThreads = threadsPerGroup.width * threadsPerGroup.height * threadsPerGroup.depth;
    NVMTLShaderCodeSlice slice {};
    NVMTLBuffer *shBuf = nil;
    const NVMTLComputeBindingSummary *summary = nullptr;
    const NVAirShaderResult *res = [_pipeline airResultForThreadsPerGroup:threadsPerGroup
                                                               nonuniform:plan.needsOrigin()
                                                          disjointBuffers:[self hasDisjointBuffers:base->reflection]
                                                             outCodeSlice:&slice
                                                          outShaderBuffer:&shBuf
                                                        outBindingSummary:&summary];
    // A descriptor constrains the nominal size. Only the selected shader can constrain a short edge group.
    if (!res || !slice.valid || !summary || (plan.partial && res->reflection.has_fixed_workgroup_size)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    if (shBuf) {
        [_cmdBuf trackResource:shBuf access:kNVMTLResAccessRead];
    }

    static Class sClsTex = [NVMTLTexture class];
    const bool incomplete = !summary->numBindings || summary->hasIndirectArgBuf;

    NVMTLVaRange curReadBufs[NV_ROOT_CBUF_MAX_BUFFERS + 1];
    NVMTLVaRange curWriteBufs[NV_ROOT_CBUF_MAX_BUFFERS];
    NVMTLVaRange curReadTexs[NV_ROOT_CBUF_MAX_TEXTURES];
    NVMTLVaRange curWriteTexs[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t nCurReadBufs = 0u;
    uint32_t nCurWriteBufs = 0u;
    uint32_t nCurReadTexs = 0u;
    uint32_t nCurWriteTexs = 0u;
    // Fail closed when bindings are absent, explicit tracking overflowed, or indirect argument buffers may alias.
    bool thisUnknownWrite = incomplete || _explicitUnknownWrite;
    bool needsVisibility = _dispatchType != MTLDispatchTypeSerial || _hasExplicitRanges || res->reflection.num_hw_cbufs;
    bool thisWroteTex = !_explicitWriteTexRanges.empty();
    if (_cbuf.stage_region_va && res->reflection.stage_input_buffer_mask) {
        curReadBufs[nCurReadBufs++] =
            NVMTLVaRange {_cbuf.stage_region_va, _cbuf.stage_region_va + sizeof(MTLStageInRegionIndirectArguments)};
    }
    NVMTLStorageTextures storage;

    uint32_t bmask = incomplete ? _boundBufMask : (_boundBufMask & summary->activeBufMask);
    while (bmask != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bmask));
        bmask &= bmask - 1u;
        id<MTLBuffer> buf = _csBufObjs[i];
        if (!buf) {
            continue;
        }
        const uint32_t acc = incomplete ? kNVMTLResAccessReadWrite : summary->bufAcc[i];
        [_cmdBuf trackResource:buf access:acc];
        uint64_t va = _cbuf.buffers[i];
        uint64_t sz = _cbuf.buffer_sizes[i];
        if (!va || !sz || sz > UINT64_MAX - va || _csBufLen[i] > UINT32_MAX) {
            thisUnknownWrite = true;
        } else {
            needsVisibility |= buf.storageMode != MTLStorageModePrivate;
            NVMTLVaRange r {va, va + sz};
            if (acc & kNVMTLResAccessWrite) {
                thisUnknownWrite |=
                    [buf isKindOfClass:[NVMTLBuffer class]] && static_cast<NVMTLBuffer *>(buf).hasExternalBacking;
                curWriteBufs[nCurWriteBufs++] = r;
            }
            if (acc & kNVMTLResAccessRead)
                curReadBufs[nCurReadBufs++] = r;
        }
    }
    for (uint32_t word = 0u; word < 2u; ++word) {
        uint64_t tmask = incomplete ? _boundTexMask[word] : (_boundTexMask[word] & summary->activeTexMask[word]);
        while (tmask != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(tmask));
            tmask &= tmask - 1ull;
            const uint32_t i = (word << 6) | bit;
            id<MTLTexture> tex = _csTexObjs[i];
            if (!tex) {
                continue;
            }
            needsVisibility = true;
            const uint32_t acc = incomplete ? kNVMTLResAccessReadWrite : summary->texAcc[i];
            [_cmdBuf trackResource:tex access:acc];
            if ([tex isKindOfClass:sClsTex]) {
                NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(tex);
                const NVMTLTextureLayout *layout = nvTex.hwLayout;
                storage.record(i, *summary, layout);
                uint64_t va = nvTex.textureGpuVa;
                uint64_t sz = (layout && layout->size_bytes > 0u) ? layout->size_bytes : kNVMTLPageBytes;
                if (!va || !layout || !layout->size_bytes || sz > UINT64_MAX - va) {
                    thisUnknownWrite = true;
                } else {
                    NVMTLVaRange r {va, va + sz};
                    if (acc & kNVMTLResAccessWrite) {
                        // Imported pages may also be bound as a constant buffer at an unrelated GPU address.
                        thisUnknownWrite |= textureHasExternalBacking(nvTex);
                        curWriteTexs[nCurWriteTexs++] = r;
                        thisWroteTex = true;
                    }
                    if (acc & kNVMTLResAccessRead) {
                        curReadTexs[nCurReadTexs++] = r;
                    }
                }
            } else {
                thisUnknownWrite = true;
                thisWroteTex = true;
            }
        }
    }

    uint32_t smemCursor = 0u;
    if (!layoutThreadgroupMemory(res,
                                 totalTgThreads,
                                 summary->tgBindMask,
                                 _tgMemLengths,
                                 _nvDevice.maxThreadgroupMemoryLength,
                                 _tgOffsetMask,
                                 _cbuf,
                                 smemCursor)) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    const size_t count = plan.count;
    const size_t pushWords = (res->reflection.num_hw_cbufs ? 160u : 32u) + 12u * (count - 1u);
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:pushWords];
    if (!pb || !pb->cur || pb->overflowed || static_cast<size_t>(pb->limit - pb->cur) < pushWords) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    const uint32_t stride = (qmdBytes + kNVMTLSlabMask) & ~kNVMTLSlabMask;
    NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE * count align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:stride * (count - 1u) + qmdBytes
                                                       align:kNVMTLSlabAlignment];
    if (!cbSlab.valid ||
        !cbSlab.cpuPtr ||
        !cbSlab.gpuVa ||
        !qmdSlab.valid ||
        !qmdSlab.cpuPtr ||
        !nvmtl_qmd_range_valid(qmdSlab.gpuVa, qmdSlab.size)) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    // Assemble all roots in cached memory. The transient slab can be write-combined BAR1.
    NVMTLRootCbuf adjusted;
    NVMTLRootCbuf &root = storage.any() ? adjusted : _cbuf;
    if (storage.any() && !storage.apply(_csTexObjs, _cbuf, adjusted)) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    NVMTLVaRange curHwCbufs[NV_MAX_HW_CBUFS];
    uint32_t nCurHwCbufs = 0u;
    const uint32_t hwCbufCount =
        res->reflection.num_hw_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : res->reflection.num_hw_cbufs;
    for (uint32_t k = 0u; k < hwCbufCount; ++k) {
        const uint32_t slot = res->reflection.hw_cbuf_slots[k];
        if (slot >= NV_ROOT_CBUF_MAX_BUFFERS) {
            continue;
        }
        const uint64_t va = _cbuf.buffers[slot];
        const uint32_t len = _cbuf.buffer_sizes[slot];
        if (va == 0ull || (va == _nvDevice.zeroPageGpuVa && len == 0u)) {
            continue;
        }
        const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
        uint32_t eff = (len > req) ? len : req;
        if (eff == 0u) {
            eff = kNVMTLSlabAlignment;
        }
        if (eff > NV_HW_CBUF_MAX_BYTES) {
            eff = NV_HW_CBUF_MAX_BYTES;
        }
        if (eff > UINT64_MAX - va) {
            thisUnknownWrite = true;
            continue;
        }
        curHwCbufs[nCurHwCbufs++] = NVMTLVaRange {va, va + static_cast<uint64_t>(eff)};
    }

    NVMTLComputeHazardState *hz = [_cmdBuf computeHazardState];
    [_cmdBuf recordSlmForBytesPerLane:res->slm_size crsBytesPerWarp:res->crs_size];
    const bool hwCbufDirty =
        (nCurHwCbufs > 0u) && (hz->dirtyConstUnknown || hz->dirtyConstBufRanges.overlapsSpan(curHwCbufs, nCurHwCbufs));
    bool wait = false, flush = false, invTex = false, invConst = hwCbufDirty;
    if (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) {
        bool bufHazard = hz->writtenBufRanges.overlapsSpan(curReadBufs, nCurReadBufs) ||
                         hz->writtenBufRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
                         hz->writtenBufRanges.overlapsSpan(curHwCbufs, nCurHwCbufs);
        bool texHazard = hz->writtenTexRanges.overlapsSpan(curReadTexs, nCurReadTexs) ||
                         hz->writtenTexRanges.overlapsSpan(curWriteTexs, nCurWriteTexs) ||
                         hz->readTexRanges.overlapsSpan(curWriteTexs, nCurWriteTexs);
        bool crossHazard = hz->writtenBufRanges.overlapsSpan(curReadTexs, nCurReadTexs) ||
                           hz->writtenBufRanges.overlapsSpan(curWriteTexs, nCurWriteTexs) ||
                           hz->readBufRanges.overlapsSpan(curWriteTexs, nCurWriteTexs) ||
                           hz->writtenTexRanges.overlapsSpan(curReadBufs, nCurReadBufs) ||
                           hz->writtenTexRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
                           hz->readTexRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
                           hz->writtenTexRanges.overlapsSpan(curHwCbufs, nCurHwCbufs);
        if (__builtin_expect(_hasExplicitRanges, 0)) {
            bufHazard = bufHazard ||
                        hz->writtenBufRanges.overlapsSet(_explicitReadBufRanges) ||
                        hz->writtenBufRanges.overlapsSet(_explicitWriteBufRanges) ||
                        hz->readBufRanges.overlapsSet(_explicitWriteBufRanges);
            texHazard = texHazard ||
                        hz->writtenTexRanges.overlapsSet(_explicitReadTexRanges) ||
                        hz->writtenTexRanges.overlapsSet(_explicitWriteTexRanges) ||
                        hz->readTexRanges.overlapsSet(_explicitWriteTexRanges);
            crossHazard = crossHazard ||
                          hz->writtenBufRanges.overlapsSet(_explicitReadTexRanges) ||
                          hz->writtenBufRanges.overlapsSet(_explicitWriteTexRanges) ||
                          hz->readBufRanges.overlapsSet(_explicitWriteTexRanges) ||
                          hz->writtenTexRanges.overlapsSet(_explicitReadBufRanges) ||
                          hz->writtenTexRanges.overlapsSet(_explicitWriteBufRanges) ||
                          hz->readTexRanges.overlapsSet(_explicitWriteBufRanges);
        }
        const bool war = hz->readBufRanges.overlapsSpan(curWriteBufs, nCurWriteBufs);
        const bool unknown = hz->anyUnknownWrite || thisUnknownWrite;
        flush = unknown ||
                bufHazard ||
                texHazard ||
                crossHazard ||
                (war && (hz->needsVisibility || needsVisibility || hwCbufDirty || hz->dirtyConstUnknown));
        wait = war && !flush;
        invTex = flush && (texHazard || crossHazard || hz->wroteAnyTex || unknown);
        invConst |= unknown;
    }
    invTex |= hz->pendingTextureInvalidation && (thisUnknownWrite ||
                                                 nCurReadTexs ||
                                                 nCurWriteTexs ||
                                                 !_explicitReadTexRanges.empty() ||
                                                 !_explicitWriteTexRanges.empty());
    if ((wait && !nvmtl_emit_compute_wfi(pb)) ||
        ((flush || invConst || invTex) &&
         !nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, flush, flush, invTex, invConst))) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    NVAirQmdDesc qd {};
    qd.program_addr = slice.gpuVa;
    qd.smem_size = smemCursor;
    qd.num_cbufs = 1u;
    qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    if (![self populateHwCbufsOnQmd:&qd forResult:res pushBuf:pb]) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    root.rodata_va = slice.rodataGpuVa;
    // Prepare every immutable root and QMD before publishing any part of the logical dispatch.
    for (size_t i = 0; i < count; ++i) {
        plan.select(i, root, qd);
        memcpy(static_cast<NVMTLRootCbuf *>(cbSlab.cpuPtr) + i, &root, sizeof(root));
        qd.cbufs[0].addr = cbSlab.gpuVa + i * NV_ROOT_CBUF_TOTAL_SIZE;
        auto *qmd = static_cast<uint8_t *>(qmdSlab.cpuPtr) + i * stride;
        if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, qmd, qmdBytes) != NVAIR_OK) {
            [_cmdBuf markComputePipelineError];
            return;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (!nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, qmdSlab.gpuVa + i * stride)) {
            [_cmdBuf markComputePipelineError];
            return;
        }
    }
    if (flush) {
        hz->resetAfterBarrier(invConst, invTex);
    } else {
        if (wait) {
            // WFI retires readers, but earlier writes still require a visibility barrier.
            hz->readBufRanges.clear();
            hz->readTexRanges.clear();
        }
        if (invConst) {
            hz->dirtyConstBufRanges.clear();
            hz->dirtyConstUnknown = false;
            hz->pendingConstantInvalidation = false;
        }
        if (invTex)
            hz->pendingTextureInvalidation = false;
    }
#ifdef DEBUG
    if (hz->captureBarriers) {
        hz->disjointDispatches += res->reflection.requires_disjoint_buffers;
        hz->executionWaits += wait;
        hz->visibilityFlushes += flush;
        hz->constantInvalidations += invConst;
    }
#endif
    hz->needsVisibility |= needsVisibility;
    hz->hasDispatched = true;

    auto appendRangesBounded = [](NVMTLRangeSet &dst, const NVMTLVaRange *src, uint32_t n, bool &overflowFlag) {
        if (n == 0u || overflowFlag) {
            return;
        }
        if (!dst.appendUnique(src, n)) {
            overflowFlag = true;
        }
    };
    appendRangesBounded(hz->writtenBufRanges, curWriteBufs, nCurWriteBufs, hz->anyUnknownWrite);
    appendRangesBounded(hz->readBufRanges, curReadBufs, nCurReadBufs, hz->anyUnknownWrite);
    appendRangesBounded(hz->writtenTexRanges, curWriteTexs, nCurWriteTexs, hz->anyUnknownWrite);
    appendRangesBounded(hz->readTexRanges, curReadTexs, nCurReadTexs, hz->anyUnknownWrite);
    appendRangesBounded(hz->dirtyConstBufRanges, curWriteBufs, nCurWriteBufs, hz->dirtyConstUnknown);
    appendRangesBounded(hz->dirtyConstBufRanges, curWriteTexs, nCurWriteTexs, hz->dirtyConstUnknown);
    if (__builtin_expect(_hasExplicitRanges, 0)) {
        if (!_explicitWriteBufRanges.empty()) {
            appendRangesBounded(hz->writtenBufRanges,
                                _explicitWriteBufRanges.ranges,
                                _explicitWriteBufRanges.count,
                                hz->anyUnknownWrite);
            appendRangesBounded(hz->dirtyConstBufRanges,
                                _explicitWriteBufRanges.ranges,
                                _explicitWriteBufRanges.count,
                                hz->dirtyConstUnknown);
        }
        if (!_explicitReadBufRanges.empty()) {
            appendRangesBounded(
                hz->readBufRanges, _explicitReadBufRanges.ranges, _explicitReadBufRanges.count, hz->anyUnknownWrite);
        }
        if (!_explicitWriteTexRanges.empty()) {
            appendRangesBounded(hz->writtenTexRanges,
                                _explicitWriteTexRanges.ranges,
                                _explicitWriteTexRanges.count,
                                hz->anyUnknownWrite);
            appendRangesBounded(hz->dirtyConstBufRanges,
                                _explicitWriteTexRanges.ranges,
                                _explicitWriteTexRanges.count,
                                hz->dirtyConstUnknown);
        }
        if (!_explicitReadTexRanges.empty()) {
            appendRangesBounded(
                hz->readTexRanges, _explicitReadTexRanges.ranges, _explicitReadTexRanges.count, hz->anyUnknownWrite);
        }
    }
    hz->wroteAnyTex |= thisWroteTex;
    hz->anyUnknownWrite |= thisUnknownWrite;
    hz->dirtyConstUnknown |= thisUnknownWrite;
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!threadsPerThreadgroup.width ||
        !threadsPerThreadgroup.height ||
        !threadsPerThreadgroup.depth ||
        threadgroupsPerGrid.width > UINT32_MAX / threadsPerThreadgroup.width ||
        threadgroupsPerGrid.height > UINT32_MAX / threadsPerThreadgroup.height ||
        threadgroupsPerGrid.depth > UINT32_MAX / threadsPerThreadgroup.depth) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    MTLSize totalThreads = MTLSizeMake(threadgroupsPerGrid.width * threadsPerThreadgroup.width,
                                       threadgroupsPerGrid.height * threadsPerThreadgroup.height,
                                       threadgroupsPerGrid.depth * threadsPerThreadgroup.depth);
    [self dispatchGridGroups:threadgroupsPerGrid gridThreads:totalThreads threadsPerGroup:threadsPerThreadgroup];
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!threadsPerThreadgroup.width || !threadsPerThreadgroup.height || !threadsPerThreadgroup.depth) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    auto groupsFor = [](NSUInteger n, NSUInteger size) { return n ? (n - 1u) / size + 1u : 0u; };
    const MTLSize groups = MTLSizeMake(groupsFor(threadsPerGrid.width, threadsPerThreadgroup.width),
                                       groupsFor(threadsPerGrid.height, threadsPerThreadgroup.height),
                                       groupsFor(threadsPerGrid.depth, threadsPerThreadgroup.depth));
    [self dispatchGridGroups:groups gridThreads:threadsPerGrid threadsPerGroup:threadsPerThreadgroup];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_invalidBindings) {
        return;
    }
    const uint32_t totalTgThreads =
        nvair_workgroup_threads(threadsPerThreadgroup.width, threadsPerThreadgroup.height, threadsPerThreadgroup.depth);
    const auto *base = _pipeline.airResult;
    if (!base ||
        !compatibleFunctionTables(_csTableOwners, _pipeline) ||
        !totalTgThreads ||
        !validIndirectRange(indirectBuffer, indirectBufferOffset, sizeof(MTLDispatchThreadgroupsIndirectArguments))) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    const uint64_t indVa = resolveBufferGpuVa(indirectBuffer, indirectBufferOffset);
    uint32_t qmdOff[3] {};
    uint32_t qmdSz[3] {};
    const NVAirShaderResult *prepRes = [_nvDevice builtinIndirectDispatchPrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS];
    if (!indVa ||
        !prepRes ||
        !prepSlice.valid ||
        !nvair_qmd_dispatch_size_layout(_nvDevice.airCompiler, qmdOff, qmdSz)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_cmdBuf trackResource:indirectBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:prepSlice.backingBuffer access:kNVMTLResAccessRead];
    NVMTLShaderCodeSlice targetSlice {};
    NVMTLBuffer *targetShBuf = nil;
    const NVMTLComputeBindingSummary *summary = nullptr;
    const NVAirShaderResult *res = [_pipeline airResultForThreadsPerGroup:threadsPerThreadgroup
                                                               nonuniform:NO
                                                          disjointBuffers:[self hasDisjointBuffers:base->reflection]
                                                             outCodeSlice:&targetSlice
                                                          outShaderBuffer:&targetShBuf
                                                        outBindingSummary:&summary];
    if (!res || !targetSlice.valid || !summary) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    if (targetShBuf) {
        [_cmdBuf trackResource:targetShBuf access:kNVMTLResAccessRead];
    }
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        if (_csBufObjs[i])
            [_cmdBuf trackResource:_csBufObjs[i] access:kNVMTLResAccessReadWrite];
    }
    NVMTLStorageTextures storage;
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_TEXTURES; ++i) {
        id<MTLTexture> tex = _csTexObjs[i];
        if (!tex)
            continue;
        [_cmdBuf trackResource:tex access:kNVMTLResAccessReadWrite];
        if ([tex isKindOfClass:[NVMTLTexture class]])
            storage.record(i, *summary, static_cast<NVMTLTexture *>(tex).hwLayout);
    }

    uint32_t smemCursor = 0u;
    if (!layoutThreadgroupMemory(res,
                                 totalTgThreads,
                                 summary->tgBindMask,
                                 _tgMemLengths,
                                 _nvDevice.maxThreadgroupMemoryLength,
                                 _tgOffsetMask,
                                 _cbuf,
                                 smemCursor)) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    _cbuf.rodata_va = targetSlice.rodataGpuVa;

    memset(_cbuf.grid_groups, 0, sizeof(_cbuf.grid_groups));
    memset(_cbuf.grid_threads, 0, sizeof(_cbuf.grid_threads));
    memset(_cbuf.group_origin, 0, sizeof(_cbuf.group_origin));
    _cbuf.tg_threads[0] = static_cast<uint32_t>(threadsPerThreadgroup.width);
    _cbuf.tg_threads[1] = static_cast<uint32_t>(threadsPerThreadgroup.height);
    _cbuf.tg_threads[2] = static_cast<uint32_t>(threadsPerThreadgroup.depth);
    _cbuf.tg_threads[3] = 0u;
    memcpy(_cbuf.dispatch_tg, _cbuf.tg_threads, sizeof(_cbuf.dispatch_tg));

    NVMTLGpuSlabAlloc targetCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    NVMTLGpuSlabAlloc targetQmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc prepCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc prepQmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outPushSlab = [_cmdBuf allocTransientBytes:(4u * sizeof(uint32_t)) align:kNVMTLSlabAlignment];
    if (!targetCbSlab.valid ||
        !targetCbSlab.cpuPtr ||
        !targetQmdSlab.valid ||
        !targetQmdSlab.cpuPtr ||
        !nvmtl_qmd_range_valid(targetQmdSlab.gpuVa, qmdBytes) ||
        !prepCbSlab.valid ||
        !prepCbSlab.cpuPtr ||
        !prepQmdSlab.valid ||
        !prepQmdSlab.cpuPtr ||
        !outPushSlab.valid ||
        !outPushSlab.cpuPtr) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    NVMTLRootCbuf adjusted;
    if (storage.any() && !storage.apply(_csTexObjs, _cbuf, adjusted)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    memcpy(targetCbSlab.cpuPtr, storage.any() ? &adjusted : &_cbuf, sizeof(_cbuf));

    uint32_t reqSlm = (res->slm_size > prepRes->slm_size) ? res->slm_size : prepRes->slm_size;
    uint32_t reqCrs = (res->crs_size > prepRes->crs_size) ? res->crs_size : prepRes->crs_size;
    NVMTLComputeHazardState *hz = [_cmdBuf computeHazardState];
    [_cmdBuf recordSlmForBytesPerLane:reqSlm crsBytesPerWarp:reqCrs];
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:(res->reflection.num_hw_cbufs > 0u) ? 192u : 64u];
    const bool flush = (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) || hz->needsIndirectBarrier();
    if (!pb || (flush && !nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb))) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    NVAirQmdDesc targetQd {};
    targetQd.program_addr = targetSlice.gpuVa;
    targetQd.smem_size = smemCursor;
    targetQd.grid_size[0] = 1u;
    targetQd.grid_size[1] = 1u;
    targetQd.grid_size[2] = 1u;
    targetQd.local_size[0] = static_cast<uint16_t>(_cbuf.tg_threads[0]);
    targetQd.local_size[1] = static_cast<uint16_t>(_cbuf.tg_threads[1]);
    targetQd.local_size[2] = static_cast<uint16_t>(_cbuf.tg_threads[2]);
    targetQd.num_cbufs = 1u;
    targetQd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    targetQd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    targetQd.cbufs[0].addr = targetCbSlab.gpuVa;
    if (![self populateHwCbufsOnQmd:&targetQd forResult:res pushBuf:pb] ||
        nvair_fill_qmd(_nvDevice.airCompiler, res, &targetQd, targetQmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    NVAirIcbComputePrepParams hwWords {};
    nvmtl_icb_fill_compute_hw_words(_nvDevice.hwInfo, &hwWords);

    NVMTLRootCbuf prepCb {};
    prepCb.buffers[0] = indVa;
    prepCb.buffers[1] = targetQmdSlab.gpuVa + qmdOff[0];
    prepCb.buffers[2] = targetQmdSlab.gpuVa + qmdOff[1];
    prepCb.buffers[3] = targetQmdSlab.gpuVa + qmdOff[2];
    prepCb.buffers[4] = targetCbSlab.gpuVa;
    prepCb.buffers[5] = outPushSlab.gpuVa;
    prepCb.tg_threads[0] = _cbuf.tg_threads[0];
    prepCb.tg_threads[1] = _cbuf.tg_threads[1];
    prepCb.tg_threads[2] = _cbuf.tg_threads[2];
    prepCb.tg_threads[3] = static_cast<uint32_t>(targetQmdSlab.gpuVa / NVMTL_QMD_ALIGNMENT);
    prepCb.base_draw[1] = hwWords.hw_nop;
    prepCb.base_draw[2] = hwWords.hw_pcas_a_hdr;
    prepCb.base_draw[3] = hwWords.hw_pcas_b_immd;
    memcpy(prepCbSlab.cpuPtr, &prepCb, sizeof(prepCb));

    NVAirQmdDesc prepQd {};
    prepQd.program_addr = prepSlice.gpuVa;
    prepQd.smem_size = prepRes->smem_size;
    prepQd.grid_size[0] = 1u;
    prepQd.grid_size[1] = 1u;
    prepQd.grid_size[2] = 1u;
    prepQd.local_size[0] = 1u;
    prepQd.local_size[1] = 1u;
    prepQd.local_size[2] = 1u;
    prepQd.num_cbufs = 1u;
    prepQd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    prepQd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    prepQd.cbufs[0].addr = prepCbSlab.gpuVa;
    if (nvair_fill_qmd(_nvDevice.airCompiler, prepRes, &prepQd, prepQmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    if (!nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, prepQmdSlab.gpuVa) ||
        !nvmtl_emit_indirect_push_barrier(_nvDevice.hwInfo, pb)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_cmdBuf appendIndirectPushGpuVa:outPushSlab.gpuVa dwordCount:4u syncWait:YES];
    if (![_cmdBuf canCreateEncoder])
        return;
    if (flush)
        hz->resetAll();
    hz->hasDispatched = true;
    hz->anyUnknownWrite = true;
    hz->dirtyConstUnknown = true;
#ifdef DEBUG
    if (hz->captureBarriers)
        hz->disjointDispatches += res->reflection.requires_disjoint_buffers;
#endif
}

- (void)setStageInRegion:(MTLRegion)region {
    if (region.origin.x > UINT32_MAX ||
        region.origin.y > UINT32_MAX ||
        region.size.width > UINT32_MAX ||
        region.size.height > UINT32_MAX) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    _cbuf.stage_region_va = 0;
    _cbuf.stage_region.origin[0] = static_cast<uint32_t>(region.origin.x);
    _cbuf.stage_region.origin[1] = static_cast<uint32_t>(region.origin.y);
    _cbuf.stage_region.size[0] = static_cast<uint32_t>(region.size.width);
    _cbuf.stage_region.size[1] = static_cast<uint32_t>(region.size.height);
}

- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                      indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    _cbuf.stage_region_va = drawBufferAddress(
        indirectBuffer, indirectBufferOffset, sizeof(MTLStageInRegionIndirectArguments), alignof(uint32_t));
    if (!_cbuf.stage_region_va) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_cmdBuf trackResource:indirectBuffer access:kNVMTLResAccessRead];
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width;
    (void)height;
}

- (nullable id)newKernelDebugInfo {
    return nil;
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange {
    [self executeComputeIcb:indirectCommandBuffer
              directLocation:executionRange.location
                directLength:executionRange.length
              indirectBuffer:nil
        indirectBufferOffset:0u];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [self executeComputeIcb:indirectCommandBuffer
              directLocation:0u
                directLength:0u
              indirectBuffer:indirectRangeBuffer
        indirectBufferOffset:indirectBufferOffset];
}

- (void)executeComputeIcb:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
           directLocation:(NSUInteger)directLocation
             directLength:(NSUInteger)directLength
           indirectBuffer:(nullable id<MTLBuffer>)indirectRangeBuffer
     indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!indirectCommandBuffer || ![indirectCommandBuffer isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        return;
    }
    NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(indirectCommandBuffer);
    [_cmdBuf trackResource:icb access:kNVMTLResAccessRead];
    if (indirectRangeBuffer) {
        [_cmdBuf trackResource:indirectRangeBuffer access:kNVMTLResAccessRead];
    }

    const NSUInteger maxCmds = icb.maxCommandCount;
    if (maxCmds == 0u || icb.backingGpuVa == 0u) {
        return;
    }
    if (!indirectRangeBuffer && directLength == 0u) {
        return;
    }
    const NSUInteger maxRange = indirectRangeBuffer ? maxCmds : directLength;
    const BOOL inheritPipe = icb.icbDescriptor.inheritPipelineState;
    const BOOL inheritBufs = icb.icbDescriptor.inheritBuffers;
    uint64_t requiredPipeline = 0;
    if ((inheritPipe && !_pipeline) ||
        !resolveIcbPipeline(inheritPipe ? _pipeline : nil, inheritBufs, {&_csTableOwners}, requiredPipeline)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    const uint32_t boxShift =
        (icb.icbDescriptor.commandTypes & MTLIndirectCommandTypeConcurrentDispatchThreads) ? 3u : 0u;
    const uint64_t rangeVa = indirectRangeBuffer ? resolveBufferGpuVa(indirectRangeBuffer, indirectBufferOffset) : 0u;
    const NVAirShaderResult *prepRes = [_nvDevice builtinIcbComputePrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS];
    if (!prepRes ||
        !prepSlice.valid ||
        directLocation > maxCmds ||
        maxRange > maxCmds - directLocation ||
        maxRange > ((UINT32_MAX / NV_ICB_COMPUTE_PUSH_DWORDS) >> boxShift) ||
        (indirectRangeBuffer && (!rangeVa || !validIndirectRange(indirectRangeBuffer,
                                                                 indirectBufferOffset,
                                                                 sizeof(MTLIndirectCommandBufferExecutionRange))))) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_nvDevice trackComputeTemplates:_cmdBuf];
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_BUFFERS; ++i) {
        if (_csBufObjs[i])
            [_cmdBuf trackResource:_csBufObjs[i] access:kNVMTLResAccessReadWrite];
    }
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_TEXTURES; ++i) {
        if (_csTexObjs[i])
            [_cmdBuf trackResource:_csTexObjs[i] access:kNVMTLResAccessReadWrite];
    }

    const size_t boxes = maxRange << boxShift;
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    const uint32_t qmdStride = (qmdBytes > kNVMTLSlabAlignment) ? 2u * kNVMTLSlabAlignment : kNVMTLSlabAlignment;
    const size_t totalPushDwords = boxes * NV_ICB_COMPUTE_PUSH_DWORDS;
    const size_t totalPushBytes = totalPushDwords * sizeof(uint32_t);
    const size_t totalQmdBytes = boxes * qmdStride;
    const size_t totalCbufBytes = boxes * NV_ROOT_CBUF_TOTAL_SIZE;

    NVMTLGpuSlabAlloc defCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outPushSlab = [_cmdBuf allocTransientBytes:totalPushBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outQmdPool = [_cmdBuf allocTransientBytes:totalQmdBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc outCbPool = [_cmdBuf allocTransientBytes:totalCbufBytes align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc paramsSlab = [_cmdBuf allocTransientBytes:sizeof(NVAirIcbComputePrepParams)
                                                          align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc prepCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
    NVMTLGpuSlabAlloc prepQmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:kNVMTLSlabAlignment];
    if (!defCbSlab.valid ||
        !outPushSlab.valid ||
        !outQmdPool.valid ||
        !nvmtl_qmd_range_valid(outQmdPool.gpuVa, totalQmdBytes) ||
        !outCbPool.valid ||
        !paramsSlab.valid ||
        !prepCbSlab.valid ||
        !prepQmdSlab.valid) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    memcpy(defCbSlab.cpuPtr, &_cbuf, sizeof(_cbuf));

    NVAirIcbComputePrepParams params {};
    params.icb_va = icb.backingGpuVa;
    params.indirect_range_va = rangeVa;
    params.default_qmd_va = requiredPipeline;
    params.box_shift = boxShift;
    params.default_cbuf_va = defCbSlab.gpuVa;
    params.out_push_va = outPushSlab.gpuVa;
    params.out_qmd_pool_va = outQmdPool.gpuVa;
    params.out_cbuf_pool_va = outCbPool.gpuVa;
    params.range_start = static_cast<uint32_t>(directLocation);
    params.range_len = static_cast<uint32_t>(directLength);
    params.max_range = static_cast<uint32_t>(maxRange);
    params.max_icb_cmds = static_cast<uint32_t>(maxCmds);
    params.flags = (inheritPipe ? NV_ICB_COMPUTE_INHERIT_PIPELINE : 0u) |
                   (inheritBufs ? NV_ICB_COMPUTE_INHERIT_BUFFERS : 0u) |
                   ((_dispatchType == MTLDispatchTypeSerial) ? NV_ICB_COMPUTE_SERIAL : 0u);
    if (@available(macOS 14.0, *)) {
        if (icb.icbDescriptor.supportDynamicAttributeStride)
            params.flags |= NV_ICB_COMPUTE_DYNAMIC_STRIDE;
    }
    params.qmd_stride = qmdStride;
    nvmtl_icb_fill_compute_hw_words(_nvDevice.hwInfo, &params);
    memcpy(paramsSlab.cpuPtr, &params, sizeof(params));

    NVMTLRootCbuf prepCb {};
    prepCb.buffers[0] = paramsSlab.gpuVa;
    prepCb.buffer_sizes[0] = sizeof(params);
    const uint32_t groupsX = static_cast<uint32_t>((boxes + NVAIR_WARP_SIZE - 1u) / NVAIR_WARP_SIZE);
    prepCb.grid_groups[0] = groupsX;
    prepCb.grid_groups[1] = 1u;
    prepCb.grid_groups[2] = 1u;
    prepCb.grid_threads[0] = groupsX * NVAIR_WARP_SIZE;
    prepCb.grid_threads[1] = 1u;
    prepCb.grid_threads[2] = 1u;
    prepCb.tg_threads[0] = NVAIR_WARP_SIZE;
    prepCb.tg_threads[1] = 1u;
    prepCb.tg_threads[2] = 1u;
    memcpy(prepCbSlab.cpuPtr, &prepCb, sizeof(prepCb));

    NVAirQmdDesc prepQd {};
    prepQd.program_addr = prepSlice.gpuVa;
    prepQd.smem_size = prepRes->smem_size;
    prepQd.grid_size[0] = groupsX;
    prepQd.grid_size[1] = 1u;
    prepQd.grid_size[2] = 1u;
    prepQd.local_size[0] = NVAIR_WARP_SIZE;
    prepQd.local_size[1] = 1u;
    prepQd.local_size[2] = 1u;
    prepQd.num_cbufs = 1u;
    prepQd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    prepQd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    prepQd.cbufs[0].addr = prepCbSlab.gpuVa;
    if (nvair_fill_qmd(_nvDevice.airCompiler, prepRes, &prepQd, prepQmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    NVMTLComputeHazardState *hz = [_cmdBuf computeHazardState];
    [_cmdBuf recordSlmForBytesPerLane:prepRes->slm_size crsBytesPerWarp:prepRes->crs_size];
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:40u];
    const bool flush = (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) || hz->needsIndirectBarrier();
    if (!pb || (flush && !nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb))) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    if (!nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, prepQmdSlab.gpuVa) ||
        !nvmtl_emit_indirect_push_barrier(_nvDevice.hwInfo, pb)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_cmdBuf appendIndirectPushGpuVa:outPushSlab.gpuVa dwordCount:static_cast<uint32_t>(totalPushDwords) syncWait:YES];
    if (![_cmdBuf canCreateEncoder])
        return;
    if (flush)
        hz->resetAll();
    hz->hasDispatched = true;
    hz->anyUnknownWrite = true;
    hz->dirtyConstUnknown = true;
}

- (void)recordExplicitResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (!resource) {
        return;
    }
    const uint32_t access = toResAccessFromUsage(usage);
    const bool isWrite = (access & kNVMTLResAccessWrite) != 0u;
    const bool isRead = (access & kNVMTLResAccessRead) != 0u;
    if ([resource isKindOfClass:[NVMTLBuffer class]]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(resource);
        uint64_t va = [buf gpuAddress];
        uint64_t sz = static_cast<uint64_t>([buf length]);
        if (va && sz && sz <= UINT64_MAX - va) {
            _explicitUnknownWrite |= isWrite && buf.hasExternalBacking;
            NVMTLVaRange r {va, va + sz};
            if (isRead && !_explicitReadBufRanges.appendUnique(&r, 1u)) {
                _explicitUnknownWrite = true;
            }
            if (isWrite && !_explicitWriteBufRanges.appendUnique(&r, 1u)) {
                _explicitUnknownWrite = true;
            }
            _hasExplicitRanges = true;
            return;
        }
    } else if ([resource isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *tex = static_cast<NVMTLTexture *>(resource);
        uint64_t va = tex.textureGpuVa;
        uint64_t sz = (tex.hwLayout && tex.hwLayout->size_bytes > 0u) ? tex.hwLayout->size_bytes : kNVMTLPageBytes;
        if (va && sz <= UINT64_MAX - va) {
            _explicitUnknownWrite |= isWrite && textureHasExternalBacking(tex);
            NVMTLVaRange r {va, va + sz};
            if (isRead && !_explicitReadTexRanges.appendUnique(&r, 1u)) {
                _explicitUnknownWrite = true;
            }
            if (isWrite && !_explicitWriteTexRanges.appendUnique(&r, 1u)) {
                _explicitUnknownWrite = true;
            }
            _hasExplicitRanges = true;
            return;
        }
    } else {
        // Indirect references alias the buffers used for direct compute bindings.
        MTLIOAccelBuffer *backing = nil;
        if ([resource isKindOfClass:[MTLIOAccelIntersectionFunctionTable class]])
            resource = static_cast<id<MTLResource>>(
                static_cast<MTLIOAccelIntersectionFunctionTable *>(resource).visibleFunctionTable);
        if ([resource isKindOfClass:[NVMTLVisibleFunctionTable class]])
            backing = static_cast<NVMTLVisibleFunctionTable *>(resource).backingBuffer;
        else if (nvmtl_is_acceleration_structure(resource))
            backing = static_cast<MTLIOAccelAccelerationStructure *>(resource).buffer;
        else if ([resource isKindOfClass:[NVMTLIndirectCommandBuffer class]])
            backing = static_cast<NVMTLIndirectCommandBuffer *>(resource).backingBuffer;
        if (backing) {
            [self recordExplicitResource:static_cast<id<MTLResource>>(backing) usage:usage];
            return;
        }
    }
    if (isWrite) {
        _explicitUnknownWrite = true;
    }
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    [self recordExplicitResource:resource usage:usage];
    [_cmdBuf trackResource:resource access:toResAccessFromUsage(usage)];
}

- (void)useResources:(const id<MTLResource> _Nonnull *_Nonnull)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    if (!resources) {
        return;
    }
    const uint32_t acc = toResAccessFromUsage(usage);
    for (NSUInteger i = 0u; i < count; ++i) {
        [self recordExplicitResource:resources[i] usage:usage];
        [_cmdBuf trackResource:resources[i] access:acc];
    }
}

- (void)useHeap:(id<MTLHeap>)heap {
    if (heap && [heap isKindOfClass:[NVMTLHeap class]]) {
        NVMTLHeap *nvHeap = static_cast<NVMTLHeap *>(heap);
        uint64_t va = [nvHeap gpuAddress];
        uint64_t sz = static_cast<uint64_t>([nvHeap size]);
        if (va && sz && sz <= UINT64_MAX - va) {
            const NVMTLVaRange r {va, va + sz};
            if (!_explicitReadBufRanges.appendUnique(&r, 1u) ||
                !_explicitWriteBufRanges.appendUnique(&r, 1u) ||
                !_explicitReadTexRanges.appendUnique(&r, 1u) ||
                !_explicitWriteTexRanges.appendUnique(&r, 1u)) {
                _explicitUnknownWrite = true;
            }
            _hasExplicitRanges = true;
        } else {
            _explicitUnknownWrite = true;
        }
    } else if (heap) {
        _explicitUnknownWrite = true;
    }
    trackHeapResources(_cmdBuf, heap);
}

- (void)useHeaps:(const id<MTLHeap> _Nonnull *_Nonnull)heaps count:(NSUInteger)count {
    if (!heaps) {
        return;
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        [self useHeap:heaps[i]];
    }
}

- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before API_AVAILABLE(macos(26.0)) {
    if (_cmdBuf && needsQueueBarrier(after, before, MTLStageDispatch))
        [self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    auto &hz = *[_cmdBuf computeHazardState];
    const bool unknown = _explicitUnknownWrite || hz.anyUnknownWrite || hz.dirtyConstUnknown;
    const bool alias = hz.writtenBufRanges.overlapsSet(hz.readTexRanges) ||
                       hz.writtenTexRanges.overlapsSet(hz.readBufRanges) ||
                       hz.writtenTexRanges.overlapsSet(hz.writtenBufRanges);
    const bool invTex = scope != MTLBarrierScopeBuffers || unknown || alias;
    const bool invConst = scope != MTLBarrierScopeTextures || unknown || alias;
    if (!nvmtl_emit_compute_barrier_scoped(
            _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], true, true, invTex, invConst)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    hz.resetAfterBarrier(invConst, invTex);
}

- (void)memoryBarrierWithResources:(const id<MTLResource> _Nonnull *_Nonnull)resources count:(NSUInteger)count {
    if (!resources || count == 0u)
        return;
    constexpr auto full = MTLBarrierScopeTextures | MTLBarrierScopeBuffers;
    MTLBarrierScope scope = MTLBarrierScope {};
    const auto &hz = *[_cmdBuf computeHazardState];
    auto overlapsAny = [](uint64_t va,
                          uint64_t size,
                          const NVMTLRangeSet &reads,
                          const NVMTLRangeSet &writes,
                          const NVMTLRangeSet &explicitReads,
                          const NVMTLRangeSet &explicitWrites) {
        if (!va || !size || size > UINT64_MAX - va)
            return true;
        const NVMTLVaRange range {va, va + size};
        return reads.overlapsSpan(&range, 1) ||
               writes.overlapsSpan(&range, 1) ||
               explicitReads.overlapsSpan(&range, 1) ||
               explicitWrites.overlapsSpan(&range, 1);
    };
    for (NSUInteger i = 0; i < count && scope != full; ++i) {
        id<MTLResource> resource = resources[i];
        if ([resource isKindOfClass:[NVMTLBuffer class]]) {
            auto *buffer = static_cast<NVMTLBuffer *>(resource);
            if (buffer.hasExternalBacking ||
                buffer.parentHeap ||
                overlapsAny(buffer.gpuAddress,
                            buffer.length,
                            hz.readTexRanges,
                            hz.writtenTexRanges,
                            _explicitReadTexRanges,
                            _explicitWriteTexRanges))
                scope = full;
            else
                scope |= MTLBarrierScopeBuffers;
        } else if ([resource isKindOfClass:[NVMTLTexture class]]) {
            auto *root = static_cast<NVMTLTexture *>(resource).rootTexture;
            if (root.backingBuffer ||
                root.surfaceRef ||
                root.parentHeap ||
                overlapsAny(root.textureGpuVa,
                            root.hwLayout ? root.hwLayout->size_bytes : 0,
                            hz.readBufRanges,
                            hz.writtenBufRanges,
                            _explicitReadBufRanges,
                            _explicitWriteBufRanges))
                scope = full;
            else
                scope |= MTLBarrierScopeTextures;
        } else {
            scope = full;
        }
    }
    [self memoryBarrierWithScope:scope];
}

- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!sampleBuffer || ![sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sampleBuffer);
    if (sampleIndex >= csb.sampleCount || csb.backingGpuVa == 0u) {
        return;
    }
    [_cmdBuf trackResource:csb];
    const uint64_t reportVa = csb.backingGpuVa + static_cast<uint64_t>(sampleIndex) * kNVMTLCounterReportBytes;
    if (!nvmtl_emit_timestamp_compute(
            _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:kNVMTLTimestampDwords], reportVa, barrier))
        [_cmdBuf markPushBufferError];
}

- (void)updateFence:(id<MTLFence>)fence {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    if (!emitFencePacket(_cmdBuf, _nvDevice.hwInfo, pb, fence, NVMTL_FENCE_ENGINE_COMPUTE, kNVMTLFenceStageCompute) ||
        !nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    [_cmdBuf resetComputeHazardState];
}

- (void)waitForFence:(id<MTLFence>)fence {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    if (!emitFencePacket(_cmdBuf, _nvDevice.hwInfo, pb, fence, NVMTL_FENCE_ENGINE_COMPUTE, 0u) ||
        !nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb) ||
        !nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    [_cmdBuf resetComputeHazardState];
}

- (void)enableNullBufferBinds:(BOOL)enable {
    _nullBufferBindsEnabled = enable ? true : false;
    if (_nullBufferBindsEnabled) {
        initRootCbufNullBuffers(_cbuf, _nvDevice.zeroPageGpuVa);
    }
}

- (void)endEncoding {
    if (!emitEncoderSamples(_cmdBuf, _samples, false, nvmtl_emit_timestamp_compute))
        [_cmdBuf markPushBufferError];
    _csTableOwners.clear();
    for (uint32_t mask = _boundBufMask; mask != 0u; mask &= mask - 1u) {
        _csBufObjs[__builtin_ctz(mask)] = nil;
    }
    for (uint32_t word = 0u; word < 2u; ++word) {
        for (uint64_t mask = _boundTexMask[word]; mask != 0ull; mask &= mask - 1ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(mask));
            _csTexObjs[(word << 6) | bit] = nil;
        }
    }
    _explicitReadBufRanges.clear();
    _explicitWriteBufRanges.clear();
    _explicitReadTexRanges.clear();
    _explicitWriteTexRanges.clear();
    _hasExplicitRanges = false;
    _explicitUnknownWrite = false;
    [_cmdBuf finishVendorEncoder:self];
    [super endEncoding];
    _pipeline = nil;
    _samples.clear();
    _cmdBuf = nil;
}

@end

enum class NVMTLBlitLastEngine : uint8_t {
    None = 0,
    Copy,
    Compute,
    Graphics,
};

@implementation NVMTLBlitCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    NVMTLBlitLastEngine _lastEngine;
    __weak NVMTLBuffer *_stencilScratch;
    std::vector<NVMTLEncoderSample> _samples;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer {
    return [self initWithCommandBuffer:commandBuffer descriptor:nil];
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(nullable MTLBlitPassDescriptor *)descriptor {
    if (!commandBuffer) {
        return nil;
    }
    std::vector<NVMTLEncoderSample> samples;
    if (!planEncoderSamples(commandBuffer, descriptor, samples))
        return nil;
    self = [super initWithCommandBuffer:commandBuffer];
    if (!self) {
        return nil;
    }
    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _lastEngine = NVMTLBlitLastEngine::None;
    _samples = std::move(samples);
    if (![commandBuffer beginBlitEncodingWithDwords:_samples.size() * kNVMTLTimestampDwords] ||
        !emitEncoderSamples(_cmdBuf, _samples, true, nvmtl_emit_timestamp_copy)) {
        [_cmdBuf markPushBufferError];
        [super endEncoding];
        return nil;
    }
    return self;
}

- (bool)prepareForCopyOpOnPushBuf:(NVMTLPushBuf *)pb {
    if (_lastEngine == NVMTLBlitLastEngine::Copy) {
        return nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        return nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        return nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
    return true;
}

- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before API_AVAILABLE(macos(26.0)) {
    if (!needsQueueBarrier(after, before, MTLStageBlit))
        return;
    // Stay legal on copy-only channels. A later compute blit also invalidates its shader caches.
    if (_lastEngine == NVMTLBlitLastEngine::None)
        _lastEngine = NVMTLBlitLastEngine::Copy;
    if (![self prepareForCopyOpOnPushBuf:[_cmdBuf ensurePushSpaceDwords:16u]])
        [_cmdBuf markPushBufferError];
}

- (bool)prepareForComputeOpOnPushBuf:(NVMTLPushBuf *)pb {
    if (_lastEngine == NVMTLBlitLastEngine::Compute)
        return nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    if (_lastEngine == NVMTLBlitLastEngine::Copy)
        return nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb) && nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    if (_lastEngine == NVMTLBlitLastEngine::Graphics)
        return nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    return true;
}

- (BOOL)emitComputeBufferCopySrcVa:(uint64_t)srcVa dstVa:(uint64_t)dstVa bytes:(uint64_t)bytes {
    const NVAirShaderResult *res = [_nvDevice builtinBufferCopyResult];
    NVMTLShaderCodeSlice slice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_BUFFER_COPY_CS];
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    if (!res || !slice.valid || qmdBytes == 0u) {
        return NO;
    }
    [_cmdBuf markUsedComputeEngine];
    [_cmdBuf trackResource:slice.backingBuffer access:kNVMTLResAccessRead];
    [_cmdBuf recordSlmForBytesPerLane:res->slm_size crsBytesPerWarp:res->crs_size];

    static constexpr uint64_t kMaxChunkBytes = 1ull << 30;
    BOOL firstChunk = YES;
    uint64_t rem = bytes;
    while (rem >= 16ull) {
        uint64_t chunk = (rem > kMaxChunkBytes) ? kMaxChunkBytes : (rem & ~15ull);
        uint32_t vec4Count = static_cast<uint32_t>(chunk >> 4);
        uint32_t groups = (vec4Count + NVAIR_BLIT_WORKGROUP_THREADS - 1u) / NVAIR_BLIT_WORKGROUP_THREADS;

        NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
        NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:kNVMTLSlabAlignment];
        if (!cbSlab.valid || !cbSlab.cpuPtr || !qmdSlab.valid || !qmdSlab.cpuPtr) {
            return NO;
        }

        NVMTLRootCbuf cb {};
        cb.buffers[0] = srcVa;
        cb.buffers[1] = dstVa;
        cb.base_draw[0] = vec4Count;
        cb.grid_groups[0] = groups;
        cb.grid_groups[1] = 1u;
        cb.grid_groups[2] = 1u;
        cb.tg_threads[0] = NVAIR_BLIT_WORKGROUP_THREADS;
        cb.tg_threads[1] = 1u;
        cb.tg_threads[2] = 1u;
        memcpy(cbSlab.cpuPtr, &cb, sizeof(cb));

        NVAirQmdDesc qd {};
        qd.program_addr = slice.gpuVa;
        qd.smem_size = res->smem_size;
        qd.grid_size[0] = groups;
        qd.grid_size[1] = 1u;
        qd.grid_size[2] = 1u;
        qd.local_size[0] = NVAIR_BLIT_WORKGROUP_THREADS;
        qd.local_size[1] = 1u;
        qd.local_size[2] = 1u;
        qd.num_cbufs = 1u;
        qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
        qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
        qd.cbufs[0].addr = cbSlab.gpuVa;
        if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, qmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
            return NO;
        }

        NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:48u];
        if ((firstChunk && ![self prepareForComputeOpOnPushBuf:pb]) ||
            !nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, qmdSlab.gpuVa))
            return NO;
        firstChunk = NO;
        _lastEngine = NVMTLBlitLastEngine::Compute;

        srcVa += chunk;
        dstVa += chunk;
        rem -= chunk;
    }
    return YES;
}

- (BOOL)emitComputeBufferFillDstVa:(uint64_t)dstVa bytes:(uint64_t)bytes fill32:(uint32_t)fill32 {
    const NVAirShaderResult *res = [_nvDevice builtinBufferFillResult];
    NVMTLShaderCodeSlice slice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_BUFFER_FILL_CS];
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    if (!res || !slice.valid || qmdBytes == 0u) {
        return NO;
    }
    [_cmdBuf markUsedComputeEngine];
    [_cmdBuf trackResource:slice.backingBuffer access:kNVMTLResAccessRead];
    [_cmdBuf recordSlmForBytesPerLane:res->slm_size crsBytesPerWarp:res->crs_size];

    static constexpr uint64_t kMaxChunkBytes = 1ull << 30;
    BOOL firstChunk = YES;
    uint64_t rem = bytes;
    while (rem >= 16ull) {
        uint64_t chunk = (rem > kMaxChunkBytes) ? kMaxChunkBytes : (rem & ~15ull);
        uint32_t vec4Count = static_cast<uint32_t>(chunk >> 4);
        uint32_t groups = (vec4Count + NVAIR_BLIT_WORKGROUP_THREADS - 1u) / NVAIR_BLIT_WORKGROUP_THREADS;

        NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:kNVMTLSlabAlignment];
        NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:kNVMTLSlabAlignment];
        if (!cbSlab.valid || !cbSlab.cpuPtr || !qmdSlab.valid || !qmdSlab.cpuPtr) {
            return NO;
        }

        NVMTLRootCbuf cb {};
        cb.buffers[0] = dstVa;
        cb.base_draw[0] = vec4Count;
        cb.base_draw[1] = fill32;
        cb.grid_groups[0] = groups;
        cb.grid_groups[1] = 1u;
        cb.grid_groups[2] = 1u;
        cb.tg_threads[0] = NVAIR_BLIT_WORKGROUP_THREADS;
        cb.tg_threads[1] = 1u;
        cb.tg_threads[2] = 1u;
        memcpy(cbSlab.cpuPtr, &cb, sizeof(cb));

        NVAirQmdDesc qd {};
        qd.program_addr = slice.gpuVa;
        qd.smem_size = res->smem_size;
        qd.grid_size[0] = groups;
        qd.grid_size[1] = 1u;
        qd.grid_size[2] = 1u;
        qd.local_size[0] = NVAIR_BLIT_WORKGROUP_THREADS;
        qd.local_size[1] = 1u;
        qd.local_size[2] = 1u;
        qd.num_cbufs = 1u;
        qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
        qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
        qd.cbufs[0].addr = cbSlab.gpuVa;
        if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, qmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
            return NO;
        }

        NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:48u];
        if ((firstChunk && ![self prepareForComputeOpOnPushBuf:pb]) ||
            !nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, qmdSlab.gpuVa))
            return NO;
        firstChunk = NO;
        _lastEngine = NVMTLBlitLastEngine::Compute;

        dstVa += chunk;
        rem -= chunk;
    }
    return YES;
}

- (void)emitBufferCopySrcVa:(uint64_t)srcVa dstVa:(uint64_t)dstVa bytes:(uint64_t)bytes {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:64u];
    if (![self prepareForCopyOpOnPushBuf:pb] || !nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, srcVa, dstVa, bytes)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

- (void)emitBufferFillDstVa:(uint64_t)dstVa bytes:(uint64_t)bytes value:(uint8_t)value {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:96u];
    if (![self prepareForCopyOpOnPushBuf:pb] || !nvmtl_emit_fill_buffer(_nvDevice.hwInfo, pb, dstVa, bytes, value)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    [_cmdBuf trackResource:sourceBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:destinationBuffer access:kNVMTLResAccessWrite];
    if (size == 0u) {
        return;
    }
    uint64_t srcVa = resolveBufferGpuVa(sourceBuffer, sourceOffset);
    uint64_t dstVa = resolveBufferGpuVa(destinationBuffer, destinationOffset);
    if (srcVa == 0u || dstVa == 0u || srcVa == dstVa) {
        return;
    }

    // Saturate VRAM bandwidth on large VRAM-to-VRAM copies via compute. Single-PCE copy engine bottlenecks VRAM.
    const uint64_t sz64 = static_cast<uint64_t>(size);
    [_cmdBuf addBlitBytes:sz64];
    const BOOL srcInVram =
        ([sourceBuffer isKindOfClass:[NVMTLBuffer class]] && static_cast<NVMTLBuffer *>(sourceBuffer).isVramBacked);
    const BOOL dstInVram = ([destinationBuffer isKindOfClass:[NVMTLBuffer class]] &&
                            static_cast<NVMTLBuffer *>(destinationBuffer).isVramBacked);
    const BOOL allowComputeBlit = !_cmdBuf.nvQueue.isAsyncCopyQueue;
    const BOOL nonOverlapping = (srcVa >= dstVa + sz64) || (dstVa >= srcVa + sz64);
    if (allowComputeBlit &&
        srcInVram &&
        dstInVram &&
        size >= kComputeBlitThreshold &&
        (srcVa & 15ull) == 0ull &&
        (dstVa & 15ull) == 0ull &&
        nonOverlapping) {
        const uint64_t vecBytes = sz64 & ~15ull;
        const uint64_t tailBytes = sz64 & 15ull;
        if (![self emitComputeBufferCopySrcVa:srcVa dstVa:dstVa bytes:vecBytes]) {
            [_cmdBuf markPushBufferError];
            return;
        }
        if (tailBytes)
            [self emitBufferCopySrcVa:srcVa + vecBytes dstVa:dstVa + vecBytes bytes:tailBytes];
    } else {
        [self emitBufferCopySrcVa:srcVa dstVa:dstVa bytes:sz64];
    }
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    [_cmdBuf trackResource:buffer access:kNVMTLResAccessWrite];
    if (range.length == 0u) {
        return;
    }
    uint64_t dstVa = resolveBufferGpuVa(buffer, range.location);
    if (dstVa == 0u) {
        return;
    }

    const uint64_t sz64 = static_cast<uint64_t>(range.length);
    [_cmdBuf addBlitBytes:sz64];
    const BOOL dstInVram =
        ([buffer isKindOfClass:[NVMTLBuffer class]] && static_cast<NVMTLBuffer *>(buffer).isVramBacked);
    const BOOL allowComputeBlit = !_cmdBuf.nvQueue.isAsyncCopyQueue;
    if (allowComputeBlit && dstInVram && range.length >= kComputeBlitThreshold && (dstVa & 15ull) == 0ull) {
        const uint32_t fill32 = static_cast<uint32_t>(value) * (UINT32_MAX / UINT8_MAX);
        const uint64_t vecBytes = sz64 & ~15ull;
        const uint64_t tailBytes = sz64 & 15ull;
        if (![self emitComputeBufferFillDstVa:dstVa bytes:vecBytes fill32:fill32]) {
            [_cmdBuf markPushBufferError];
            return;
        }
        if (tailBytes)
            [self emitBufferFillDstVa:dstVa + vecBytes bytes:tailBytes value:value];
    } else {
        [self emitBufferFillDstVa:dstVa bytes:sz64 value:value];
    }
}

static bool validBlitRange(
    id<MTLTexture> texture, NSUInteger level, NSUInteger levels, NSUInteger slice, NSUInteger slices) {
    if (![texture isKindOfClass:[NVMTLTexture class]])
        return false;
    NVMTLTexture *tex = static_cast<NVMTLTexture *>(texture);
    const NSUInteger levelCount = tex.mipmapLevelCount;
    const NSUInteger sliceCount = tex.ticSliceCount;
    return level < levelCount &&
           levels <= levelCount - level &&
           slice < sliceCount &&
           slices <= sliceCount - slice &&
           level <= UINT32_MAX - tex.ticBaseLevel &&
           slice <= UINT32_MAX - tex.ticBaseSlice;
}

static bool initBlitTexture(NVMTLCopySurface &surface,
                            id<MTLTexture> texture,
                            NSUInteger level,
                            NSUInteger slice,
                            MTLOrigin origin,
                            NSUInteger layers,
                            MTLBlitOption options) {
    const bool volume = texture.textureType == MTLTextureType3D;
    const bool depth = options & MTLBlitOptionDepthFromDepthStencil;
    const bool stencil = options & MTLBlitOptionStencilFromDepthStencil;
    if ((depth && stencil) ||
        origin.x > UINT32_MAX ||
        origin.y > UINT32_MAX ||
        origin.z > UINT32_MAX ||
        (!volume && origin.z) ||
        !validBlitRange(texture, level, 1u, slice, volume ? 1u : layers))
        return false;
    NVMTLTexture *tex = static_cast<NVMTLTexture *>(texture);
    surface.gpu_va = tex.textureGpuVa;
    surface.layout = tex.hwLayout;
    if (!surface.layout)
        return false;
    surface.mip_level = static_cast<uint32_t>(level) + tex.ticBaseLevel;
    surface.slice = static_cast<uint32_t>(slice) + tex.ticBaseSlice;
    surface.x = static_cast<uint32_t>(origin.x);
    surface.y = static_cast<uint32_t>(origin.y);
    surface.z = static_cast<uint32_t>(origin.z);
    if (!volume && surface.layout->dim == NVMTL_TEX_DIM_3D) {
        surface.z = surface.slice;
        surface.slice = 0u;
    }
    surface.aspect = depth ? NVMTL_COPY_ASPECT_DEPTH : stencil ? NVMTL_COPY_ASPECT_STENCIL : NVMTL_COPY_ASPECT_ALL;
    return true;
}

- (void)copySurface:(NVMTLCopySurface)src
                 to:(NVMTLCopySurface)dst
               size:(MTLSize)size
             source:(id)source
        destination:(id)destination {
    const uint32_t width = static_cast<uint32_t>(size.width);
    const uint32_t height = static_cast<uint32_t>(size.height);
    const uint32_t layers = static_cast<uint32_t>(std::max<NSUInteger>(1u, size.depth));
    NVMTLCopyRequirements req {};
    if (size.width > UINT32_MAX ||
        size.height > UINT32_MAX ||
        size.depth > UINT32_MAX ||
        !nvmtl_copy_texture_requirements(_nvDevice.hwInfo, &src, &dst, width, height, layers, &req)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    NVMTLBuffer *scratch = nil;
    bool adoptScratch = false;
    if (src.is_buffer || dst.is_buffer) {
        NVMTLCopySurface &buf = src.is_buffer ? src : dst;
        id<MTLBuffer> buffer = src.is_buffer ? source : destination;
        const NVMTLTextureLayout *layout = src.is_buffer ? dst.layout : src.layout;
        NVMTLFormatInfo format {};
        if (!nvmtl_format_lookup_for_device(_nvDevice.hwInfo, layout->mtl_pixel_format, &format)) {
            [_cmdBuf markPushBufferError];
            return;
        }
        const uint64_t bytesPerBlock = buf.aspect == NVMTL_COPY_ASPECT_DEPTH     ? 4u
                                       : buf.aspect == NVMTL_COPY_ASPECT_STENCIL ? 1u
                                                                                 : format.block_bytes;
        const uint64_t rowBytes = (1u + (size.width - 1u) / format.block_width) * bytesPerBlock;
        const uint64_t rows = 1u + (size.height - 1u) / format.block_height;
        const uint64_t pitch = buf.row_stride_bytes ? buf.row_stride_bytes : rowBytes;
        const uint64_t end = pitch * (rows - 1u) + rowBytes;
        const uint64_t stride = buf.image_stride_bytes ? buf.image_stride_bytes : pitch * rows;
        const uint64_t base = buffer.gpuAddress;
        const uint64_t offset = buf.gpu_va - base;
        if (!base ||
            buf.gpu_va < base ||
            pitch < rowBytes ||
            pitch > UINT32_MAX ||
            offset > buffer.length ||
            end > buffer.length - offset ||
            (layers > 1u && (stride < end || layers - 1u > (buffer.length - offset - end) / stride))) {
            [_cmdBuf markPushBufferError];
            return;
        }
        if (req.scratch_rows) {
            buf.scratch_bytes = req.scratch_rows * req.scratch_pitch;
            // Both stencil passes are non-pipelined. The command buffer owns each slab through completion.
            scratch = _stencilScratch;
            if (!scratch || scratch.length < buf.scratch_bytes) {
                scratch = [_nvDevice acquireTransientSlabMinBytes:buf.scratch_bytes];
                adoptScratch = true;
            }
            if (!scratch || !scratch.gpuAddress || scratch.length < buf.scratch_bytes) {
                if (adoptScratch && scratch)
                    [_nvDevice recycleTransientSlab:scratch];
                [_cmdBuf markPushBufferError];
                return;
            }
            buf.scratch_va = scratch.gpuAddress;
        }
    }
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:req.dwords + 24u];
    [_cmdBuf trackResource:source access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:destination access:kNVMTLResAccessWrite];
    if (scratch) {
        if (adoptScratch) {
            NSArray *slabs = [[NSArray alloc] initWithObjects:scratch, nil];
            [_cmdBuf adoptTransientSlabs:slabs];
            _stencilScratch = scratch;
        }
        [_cmdBuf trackResource:scratch access:kNVMTLResAccessReadWrite];
    }
    if (![self prepareForCopyOpOnPushBuf:pb] ||
        !nvmtl_emit_copy_texture(_nvDevice.hwInfo, pb, &src, &dst, width, height, layers)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    _lastEngine = NVMTLBlitLastEngine::Copy;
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
    NVMTLCopySurface src {}, dst {};
    if (sourceBytesPerRow > UINT32_MAX ||
        sourceBytesPerImage > UINT32_MAX ||
        sourceOffset > sourceBuffer.length ||
        !initBlitTexture(dst,
                         destinationTexture,
                         destinationLevel,
                         destinationSlice,
                         destinationOrigin,
                         sourceSize.depth,
                         options)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    src.is_buffer = true;
    src.gpu_va = resolveBufferGpuVa(sourceBuffer, sourceOffset);
    src.row_stride_bytes = static_cast<uint32_t>(sourceBytesPerRow);
    src.image_stride_bytes = static_cast<uint32_t>(sourceBytesPerImage);
    src.aspect = dst.aspect;

    uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
    const uint64_t sliceBytes =
        sourceBytesPerImage ? static_cast<uint64_t>(sourceBytesPerImage)
                            : static_cast<uint64_t>(sourceBytesPerRow) * static_cast<uint64_t>(sourceSize.height);
    [_cmdBuf addBlitBytes:sliceBytes * static_cast<uint64_t>(totalSlices)];
    [self copySurface:src to:dst size:sourceSize source:sourceBuffer destination:destinationTexture];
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
    NVMTLCopySurface src {}, dst {};
    if (destinationBytesPerRow > UINT32_MAX ||
        destinationBytesPerImage > UINT32_MAX ||
        destinationOffset > destinationBuffer.length ||
        !initBlitTexture(src, sourceTexture, sourceLevel, sourceSlice, sourceOrigin, sourceSize.depth, options)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    dst.is_buffer = true;
    dst.gpu_va = resolveBufferGpuVa(destinationBuffer, destinationOffset);
    dst.row_stride_bytes = static_cast<uint32_t>(destinationBytesPerRow);
    dst.image_stride_bytes = static_cast<uint32_t>(destinationBytesPerImage);
    dst.aspect = src.aspect;

    uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
    const uint64_t sliceBytes = destinationBytesPerImage ? static_cast<uint64_t>(destinationBytesPerImage)
                                                         : static_cast<uint64_t>(destinationBytesPerRow) *
                                                               static_cast<uint64_t>(sourceSize.height);
    [_cmdBuf addBlitBytes:sliceBytes * static_cast<uint64_t>(totalSlices)];
    [self copySurface:src to:dst size:sourceSize source:sourceTexture destination:destinationBuffer];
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
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
                options:(MTLBlitOption)options {
    NVMTLCopySurface src {}, dst {};
    if (!initBlitTexture(src, sourceTexture, sourceLevel, sourceSlice, sourceOrigin, sourceSize.depth, options) ||
        !initBlitTexture(dst,
                         destinationTexture,
                         destinationLevel,
                         destinationSlice,
                         destinationOrigin,
                         sourceSize.depth,
                         options)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    [_cmdBuf addBlitBytes:src.layout->size_bytes];
    [self copySurface:src to:dst size:sourceSize source:sourceTexture destination:destinationTexture];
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
    [self copyFromTexture:sourceTexture
              sourceSlice:sourceSlice
              sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin
               sourceSize:sourceSize
                toTexture:destinationTexture
         destinationSlice:destinationSlice
         destinationLevel:destinationLevel
        destinationOrigin:destinationOrigin
                  options:MTLBlitOptionNone];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    if (!sourceTexture || !destinationTexture || sliceCount == 0u || levelCount == 0u) {
        return;
    }
    if (!validBlitRange(sourceTexture, sourceLevel, levelCount, sourceSlice, sliceCount) ||
        !validBlitRange(destinationTexture, destinationLevel, levelCount, destinationSlice, sliceCount)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    const MTLOrigin zeroOrigin = MTLOriginMake(0u, 0u, 0u);
    for (NSUInteger l = 0u; l < levelCount; ++l) {
        NSUInteger sLvl = sourceLevel + l;
        NSUInteger dLvl = destinationLevel + l;
        NSUInteger w = sourceTexture.width >> sLvl;
        NSUInteger h = sourceTexture.height >> sLvl;
        NSUInteger d = sourceTexture.depth >> sLvl;
        if (w == 0u)
            w = 1u;
        if (h == 0u)
            h = 1u;
        if (d == 0u)
            d = 1u;
        MTLSize sz = MTLSizeMake(w, h, d);
        for (NSUInteger s = 0u; s < sliceCount; ++s) {
            [self copyFromTexture:sourceTexture
                      sourceSlice:(sourceSlice + s)
                      sourceLevel:sLvl
                     sourceOrigin:zeroOrigin
                       sourceSize:sz
                        toTexture:destinationTexture
                 destinationSlice:(destinationSlice + s)
                 destinationLevel:dLvl
                destinationOrigin:zeroOrigin];
        }
    }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    if (!sourceTexture || !destinationTexture) {
        return;
    }
    NSUInteger srcFaces =
        (sourceTexture.textureType == MTLTextureTypeCube || sourceTexture.textureType == MTLTextureTypeCubeArray) ? 6u
                                                                                                                  : 1u;
    NSUInteger dstFaces = (destinationTexture.textureType == MTLTextureTypeCube ||
                           destinationTexture.textureType == MTLTextureTypeCubeArray)
                              ? 6u
                              : 1u;
    NSUInteger srcSlices = (sourceTexture.arrayLength ? sourceTexture.arrayLength : 1u) * srcFaces;
    NSUInteger dstSlices = (destinationTexture.arrayLength ? destinationTexture.arrayLength : 1u) * dstFaces;
    NSUInteger slices = (srcSlices < dstSlices) ? srcSlices : dstSlices;
    NSUInteger levels = (sourceTexture.mipmapLevelCount < destinationTexture.mipmapLevelCount)
                            ? sourceTexture.mipmapLevelCount
                            : destinationTexture.mipmapLevelCount;
    [self copyFromTexture:sourceTexture
              sourceSlice:0u
              sourceLevel:0u
                toTexture:destinationTexture
         destinationSlice:0u
         destinationLevel:0u
               sliceCount:slices
               levelCount:levels];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    if (![texture isKindOfClass:[NVMTLTexture class]] || texture.mipmapLevelCount <= 1u) {
        return;
    }
    NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texture);
    const NVMTLTextureLayout *layout = nvTex.hwLayout;
    NVMTLFormatInfo fi {};
    if (!layout ||
        layout->sample_count > 1u ||
        !nvTex.textureGpuVa ||
        (layout->dim != NVMTL_TEX_DIM_2D && layout->dim != NVMTL_TEX_DIM_3D) ||
        !nvmtl_format_lookup_for_device(_nvDevice.hwInfo, nvTex.pixelFormat, &fi) ||
        !fi.rt_format ||
        fi.is_depth ||
        fi.is_stencil ||
        fi.is_compressed ||
        fi.is_integer) {
        [_cmdBuf markPushBufferError];
        return;
    }
    const bool is3D = nvTex.textureType == MTLTextureType3D;
    NVMTLShaderCodeSlice vs = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
    NVMTLShaderCodeSlice fs =
        [_nvDevice builtinShaderSlice:(is3D ? NVAIR_BUILTIN_MIPGEN_3D_FS : NVAIR_BUILTIN_MIPGEN_2D_FS)];
    const uint32_t sampler = nvmtlSamplerHandle(_nvDevice.linearClampTscSlot);
    if (!vs.valid || !fs.valid || !sampler) {
        [_cmdBuf markPushBufferError];
        return;
    }

    [_cmdBuf markUsedGraphicsEngine];
    [_cmdBuf trackResource:texture access:kNVMTLResAccessReadWrite];
    const uint32_t endLevel = nvTex.ticBaseLevel + static_cast<uint32_t>(nvTex.mipmapLevelCount);
    const uint32_t endSlice = nvTex.ticBaseSlice + nvTex.ticSliceCount;
    for (uint32_t lvl = nvTex.ticBaseLevel + 1u; lvl < endLevel; ++lvl) {
        const uint32_t depth = is3D ? std::max(1u, layout->depth >> lvl) : 1u;
        for (uint32_t slice = nvTex.ticBaseSlice; slice < endSlice; ++slice) {
            const uint32_t tic =
                allocateBlitTic(_nvDevice, _cmdBuf, nvTex, lvl - 1u, slice, is3D ? NVMTL_VIEW_3D : NVMTL_VIEW_2D);
            if (!tic) {
                [_cmdBuf markPushBufferError];
                return;
            }
            for (uint32_t z = 0u; z < depth; ++z) {
                uint32_t wBits = 0u;
                if (is3D) {
                    const float wCoord = (static_cast<float>(z) + 0.5f) / static_cast<float>(depth);
                    memcpy(&wBits, &wCoord, sizeof(wBits));
                }
                if (!emitFullscreenBlitPass(_nvDevice,
                                            _cmdBuf,
                                            vs,
                                            fs,
                                            nvTex,
                                            lvl,
                                            is3D ? z : slice,
                                            NVMTLBlitSource {tic, sampler, wBits})) {
                    [_cmdBuf markPushBufferError];
                    return;
                }
            }
        }
    }
    if (!nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u])) {
        [_cmdBuf markPushBufferError];
    }
    _lastEngine = NVMTLBlitLastEngine::Graphics;
}

- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (!buffer || ![buffer isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        return;
    }
    NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(buffer);
    [_cmdBuf trackResource:icb access:kNVMTLResAccessWrite];
    if (icb.backingGpuVa == 0u || range.location >= icb.maxCommandCount) {
        return;
    }
    NSUInteger count = range.length;
    if (range.location + count > icb.maxCommandCount) {
        count = icb.maxCommandCount - range.location;
    }
    if (count == 0u) {
        return;
    }
    uint64_t dstVa = icb.backingGpuVa + NV_ICB_HEADER_BYTES + static_cast<uint64_t>(range.location) * NV_ICB_SLOT_BYTES;
    uint64_t bytes = static_cast<uint64_t>(count) * NV_ICB_SLOT_BYTES;
    [self emitBufferFillDstVa:dstVa bytes:bytes value:0u];
}

- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    if (!source ||
        !destination ||
        ![source isKindOfClass:[NVMTLIndirectCommandBuffer class]] ||
        ![destination isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        return;
    }
    NVMTLIndirectCommandBuffer *srcIcb = static_cast<NVMTLIndirectCommandBuffer *>(source);
    NVMTLIndirectCommandBuffer *dstIcb = static_cast<NVMTLIndirectCommandBuffer *>(destination);
    [_cmdBuf trackResource:srcIcb access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:dstIcb access:kNVMTLResAccessWrite];
    if (srcIcb.backingGpuVa == 0u ||
        dstIcb.backingGpuVa == 0u ||
        sourceRange.location >= srcIcb.maxCommandCount ||
        destinationIndex >= dstIcb.maxCommandCount) {
        return;
    }
    NSUInteger count = sourceRange.length;
    if (sourceRange.location + count > srcIcb.maxCommandCount) {
        count = srcIcb.maxCommandCount - sourceRange.location;
    }
    if (destinationIndex + count > dstIcb.maxCommandCount) {
        count = dstIcb.maxCommandCount - destinationIndex;
    }
    if (count == 0u) {
        return;
    }
    uint64_t srcVa =
        srcIcb.backingGpuVa + NV_ICB_HEADER_BYTES + static_cast<uint64_t>(sourceRange.location) * NV_ICB_SLOT_BYTES;
    uint64_t dstVa =
        dstIcb.backingGpuVa + NV_ICB_HEADER_BYTES + static_cast<uint64_t>(destinationIndex) * NV_ICB_SLOT_BYTES;
    uint64_t bytes = static_cast<uint64_t>(count) * NV_ICB_SLOT_BYTES;
    [self emitBufferCopySrcVa:srcVa dstVa:dstVa bytes:bytes];
}

- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range {
    (void)range;
    (void)indirectCommandBuffer;
}

- (void)synchronizeResource:(id<MTLResource>)resource {
    if (!resource) {
        return;
    }
    if ([resource isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(resource);
        if (icb.backingBuffer) {
            [self synchronizeResource:static_cast<id<MTLResource>>(icb.backingBuffer)];
            return;
        }
    }
    if ([resource isKindOfClass:[NVMTLBuffer class]]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(resource);
        if (buf.isDualBackedManaged && [buf length] > 0u) {
            id rawRes = buf.parentHeap ? static_cast<id>(buf.parentHeap.backingResource) : static_cast<id>(buf);
            const uint64_t off = buf.parentHeap ? static_cast<uint64_t>(buf.heapOffset) : 0u;
            [_cmdBuf trackResource:buf access:kNVMTLResAccessRead];
            [_cmdBuf encodeKernelSyncResource:rawRes
                                           op:NVMTL_SYNC_OP_VID_TO_SYS
                                        flags:0u
                                        slice:0u
                                        level:0u
                                       offset:off
                                       length:static_cast<uint64_t>([buf length])];
            _lastEngine = NVMTLBlitLastEngine::Copy;
            return;
        }
    } else if ([resource isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *root = static_cast<NVMTLTexture *>(resource).rootTexture;
        const NVMTLTextureLayout *layout = root.hwLayout;
        if (layout && layout->size_bytes > 0u) {
            if (root.backingBuffer && !root.usesLinearShadow && root.backingBuffer.isDualBackedManaged) {
                id rawRes = root.backingBuffer.parentHeap
                                ? static_cast<id>(root.backingBuffer.parentHeap.backingResource)
                                : static_cast<id>(root.backingBuffer);
                const uint64_t baseOff =
                    root.backingBuffer.parentHeap ? static_cast<uint64_t>(root.backingBuffer.heapOffset) : 0u;
                [_cmdBuf trackResource:root.backingBuffer access:kNVMTLResAccessRead];
                [_cmdBuf encodeKernelSyncResource:rawRes
                                               op:NVMTL_SYNC_OP_VID_TO_SYS
                                            flags:0u
                                            slice:0u
                                            level:0u
                                           offset:baseOff + static_cast<uint64_t>([root bufferOffset])
                                           length:layout->size_bytes];
                _lastEngine = NVMTLBlitLastEngine::Copy;
                return;
            }
            if (root.parentHeap && root.parentHeap.isDualBackedManaged && root.parentHeap.backingResource) {
                [_cmdBuf trackResource:root access:kNVMTLResAccessRead];
                [_cmdBuf encodeKernelSyncResource:root.parentHeap.backingResource
                                               op:NVMTL_SYNC_OP_VID_TO_SYS
                                            flags:0u
                                            slice:0u
                                            level:0u
                                           offset:static_cast<uint64_t>(root.heapOffset)
                                           length:layout->size_bytes];
                _lastEngine = NVMTLBlitLastEngine::Copy;
                return;
            }
            if (root.isDualBackedManaged || (root.surfaceRef && root.isVramBacked)) {
                [_cmdBuf trackResource:root access:kNVMTLResAccessRead];
                [_cmdBuf encodeKernelSyncResource:root
                                               op:NVMTL_SYNC_OP_VID_TO_SYS
                                            flags:0u
                                            slice:0u
                                            level:0u
                                           offset:0u
                                           length:(root.usesLinearShadow || root.surfaceRef) ? 0u : layout->size_bytes];
                _lastEngine = NVMTLBlitLastEngine::Copy;
                return;
            }
        }
    }
    [_cmdBuf trackResource:resource access:kNVMTLResAccessRead];
    if (resource.storageMode != MTLStorageModePrivate)
        [_cmdBuf markNeedsSysmemWrite];
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    if (![self prepareForCopyOpOnPushBuf:pb])
        [_cmdBuf markPushBufferError];
}

- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    if (!texture || ![texture isKindOfClass:[NVMTLTexture class]]) {
        [self synchronizeResource:texture];
        return;
    }
    NVMTLTexture *tex = static_cast<NVMTLTexture *>(texture);
    NVMTLTexture *root = tex.rootTexture;
    const NVMTLTextureLayout *layout = root.hwLayout;
    const BOOL isDual = root.isDualBackedManaged ||
                        (root.backingBuffer && root.backingBuffer.isDualBackedManaged) ||
                        (root.parentHeap && root.parentHeap.isDualBackedManaged);
    if (!layout || layout->size_bytes == 0u || !isDual) {
        [self synchronizeResource:texture];
        return;
    }

    const uint32_t absLevel = static_cast<uint32_t>(level + [tex ticBaseLevel]);
    const uint32_t absSlice = static_cast<uint32_t>(slice + [tex ticBaseSlice]);
    if (root.usesLinearShadow && root.isDualBackedManaged && !root.parentHeap) {
        const NVMTLLinearShadowLayout *ls = root.linearShadowLayout;
        if (absLevel < ls->mip_levels && (ls->is_3d ? (absSlice == 0u) : (absSlice < ls->array_len))) {
            [_cmdBuf trackResource:root access:kNVMTLResAccessRead];
            [_cmdBuf encodeKernelSyncResource:root
                                           op:NVMTL_SYNC_OP_VID_TO_SYS
                                        flags:NVMTL_SYNC_FLAG_SLICE_LEVEL
                                        slice:absSlice
                                        level:absLevel
                                       offset:0u
                                       length:0u];
            _lastEngine = NVMTLBlitLastEngine::Copy;
        }
        return;
    }

    uint64_t copyOff = 0u;
    uint64_t copyLen = layout->size_bytes;
    if (absLevel < layout->mip_levels && layout->dim != NVMTL_TEX_DIM_3D) {
        const uint64_t sliceStride = layout->array_stride_bytes ? layout->array_stride_bytes : layout->size_bytes;
        const uint64_t sliceBase = static_cast<uint64_t>(absSlice) * sliceStride;
        const uint64_t lvlOff = layout->levels[absLevel].offset_bytes;
        const uint64_t nextOff =
            (absLevel + 1u < layout->mip_levels) ? layout->levels[absLevel + 1u].offset_bytes : sliceStride;
        if (sliceBase + lvlOff < layout->size_bytes && nextOff > lvlOff) {
            copyOff = sliceBase + lvlOff;
            copyLen = nextOff - lvlOff;
            if (copyOff + copyLen > layout->size_bytes) {
                copyLen = layout->size_bytes - copyOff;
            }
        }
    }

    id rawRes = nil;
    uint64_t baseOff = 0u;
    if (root.backingBuffer) {
        rawRes = root.backingBuffer.parentHeap ? static_cast<id>(root.backingBuffer.parentHeap.backingResource)
                                               : static_cast<id>(root.backingBuffer);
        baseOff = (root.backingBuffer.parentHeap ? static_cast<uint64_t>(root.backingBuffer.heapOffset) : 0u) +
                  static_cast<uint64_t>([root bufferOffset]);
    } else if (root.parentHeap) {
        rawRes = root.parentHeap.backingResource;
        baseOff = static_cast<uint64_t>(root.heapOffset);
    } else {
        rawRes = root;
    }
    [_cmdBuf trackResource:root access:kNVMTLResAccessRead];
    if (rawRes && copyLen > 0u) {
        [_cmdBuf encodeKernelSyncResource:rawRes
                                       op:NVMTL_SYNC_OP_VID_TO_SYS
                                    flags:0u
                                    slice:0u
                                    level:0u
                                   offset:baseOff + copyOff
                                   length:copyLen];
        _lastEngine = NVMTLBlitLastEngine::Copy;
    }
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {
    (void)texture;
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    (void)texture;
}

- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!sampleBuffer || ![sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sampleBuffer);
    if (sampleIndex >= csb.sampleCount || csb.backingGpuVa == 0u) {
        return;
    }
    [_cmdBuf trackResource:csb];
    uint64_t reportVa = csb.backingGpuVa + static_cast<uint64_t>(sampleIndex) * 16ull;
    if (!nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], reportVa, barrier))
        [_cmdBuf markPushBufferError];
}

- (void)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer
                inRange:(NSRange)range
      destinationBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset {
    if (!sampleBuffer ||
        !destinationBuffer ||
        range.length == 0u ||
        ![sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sampleBuffer);
    if (range.location > csb.sampleCount || range.length > csb.sampleCount - range.location || csb.backingGpuVa == 0u) {
        return;
    }
    uint64_t dstVa = resolveBufferGpuVa(destinationBuffer, destinationOffset);
    if (dstVa == 0u) {
        return;
    }
    [_cmdBuf markUsedGraphicsEngine];
    [_cmdBuf trackResource:csb access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:destinationBuffer access:kNVMTLResAccessWrite];
    uint64_t srcVa = csb.backingGpuVa + static_cast<uint64_t>(range.location) * 16ull;
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    if (!nvmtl_emit_barrier(_nvDevice.hwInfo, pb) ||
        !nvmtl_emit_resolve_timestamps(_nvDevice.hwInfo, pb, srcVa, dstVa, static_cast<uint32_t>(range.length))) {
        [_cmdBuf markPushBufferError];
        return;
    }
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

- (void)updateFence:(id<MTLFence>)fence {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    const NVMTLFenceEngine eng = (_lastEngine == NVMTLBlitLastEngine::Compute)    ? NVMTL_FENCE_ENGINE_COMPUTE
                                 : (_lastEngine == NVMTLBlitLastEngine::Graphics) ? NVMTL_FENCE_ENGINE_GRAPHICS
                                                                                  : NVMTL_FENCE_ENGINE_COPY;
    if (!emitFencePacket(_cmdBuf, _nvDevice.hwInfo, pb, fence, eng, kNVMTLFenceStageBlit)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    if (eng == NVMTL_FENCE_ENGINE_COPY ? !nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb)
                                       : ![self prepareForCopyOpOnPushBuf:pb])
        [_cmdBuf markPushBufferError];
}

- (void)waitForFence:(id<MTLFence>)fence {
    // The producer is unknown until admission. Dedicated copy channels cannot issue shader methods.
    const bool copyOnly = _cmdBuf.nvQueue.isAsyncCopyQueue;
    if (!copyOnly)
        [_cmdBuf markUsedComputeEngine];
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    if (!emitFencePacket(_cmdBuf, _nvDevice.hwInfo, pb, fence, NVMTL_FENCE_ENGINE_COPY, 0u) ||
        (!copyOnly && !nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, false, false)) ||
        !nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb))
        [_cmdBuf markPushBufferError];
}

- (void)endEncoding {
    if ((_lastEngine == NVMTLBlitLastEngine::Compute || _lastEngine == NVMTLBlitLastEngine::Graphics) &&
        ![self prepareForCopyOpOnPushBuf:[_cmdBuf ensurePushSpaceDwords:16u]])
        [_cmdBuf markPushBufferError];
    if (!emitEncoderSamples(_cmdBuf, _samples, false, nvmtl_emit_timestamp_copy))
        [_cmdBuf markPushBufferError];
    [_cmdBuf finishVendorEncoder:self];
    [super endEncoding];
    _samples.clear();
    _cmdBuf = nil;
}

@end
