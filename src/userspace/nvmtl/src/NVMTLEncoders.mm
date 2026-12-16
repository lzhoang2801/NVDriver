//
// NVMTLEncoders.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <objc/message.h>

#include <algorithm>
#include <cstring>

static NVMTLLoadAction toHwLoadAction(MTLLoadAction a) {
    switch (a) {
    case MTLLoadActionLoad:
        return NVMTL_LOAD_LOAD;
    case MTLLoadActionClear:
        return NVMTL_LOAD_CLEAR;
    case MTLLoadActionDontCare:
    default:
        return NVMTL_LOAD_DONT_CARE;
    }
}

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
    if (!buf) {
        return 0u;
    }
    if ([buf respondsToSelector:@selector(gpuAddress)]) {
        return [buf gpuAddress] + static_cast<uint64_t>(offset);
    }
    return 0u;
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
        return (static_cast<NVMTLSamplerState *>(samp).tscSlot & 0xfffu) << 20u;
    }
    return 0u;
}

static uint32_t toResAccessFromUsage(MTLResourceUsage usage) {
    uint32_t access = 0u;
    if ((usage & MTLResourceUsageWrite) != 0u) {
        access |= kNVMTLResAccessWrite;
    }
    if ((usage & (MTLResourceUsageRead | static_cast<MTLResourceUsage>(1u << 2))) != 0u) {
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
                                NVMTLTextureViewType type) {
    const NVMTLTextureLayout *layout = source.hwLayout;
    if (!layout || level >= layout->mip_levels || !source.textureGpuVa) {
        return 0u;
    }
    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = static_cast<uint64_t>(source.pixelFormat);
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
    const uint32_t slot = [dev allocTicSlotWithDescriptor:&tic];
    if (slot) {
        [cmdBuf deferFreeTicSlot:slot];
    }
    return slot;
}

static bool emitFullscreenBlitPass(NVMTLDevice *dev,
                                   NVMTLCommandBuffer *cmdBuf,
                                   const NVMTLShaderCodeSlice &vs,
                                   const NVMTLShaderCodeSlice &fs,
                                   NVMTLTexture *dstTex,
                                   uint32_t dstLevel,
                                   uint32_t dstSlice,
                                   uint32_t srcTicSlot,
                                   uint32_t srcSampHandle,
                                   bool depth,
                                   uint32_t draw0,
                                   uint32_t depthFilter = 0u,
                                   bool yInvert = false) {
    const NVMTLTextureLayout *layout = dstTex.hwLayout;
    if (!layout || dstLevel >= layout->mip_levels || dstLevel >= 32u || !srcTicSlot) {
        return false;
    }
    const uint32_t dstW = std::max(1u, layout->width >> dstLevel);
    const uint32_t dstH = std::max(1u, layout->height >> dstLevel);
    [cmdBuf trackResource:vs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:fs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:dstTex access:kNVMTLResAccessWrite];

    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:2048u];
    const NVMTLDeviceInfo *hw = dev.hwInfo;

    NVMTLRenderPassDesc rp {};
    rp.render_width = dstW;
    rp.render_height = dstH;
    rp.layer_count = 1u;
    rp.sample_count = 1u;
    if (depth) {
        rp.depth_stencil.has_depth = true;
        rp.depth_stencil.has_stencil = false;
        rp.depth_stencil.is_compressed = dstTex.isCompressedVram ? true : false;
        rp.depth_stencil.layout = layout;
        rp.depth_stencil.gpu_va = dstTex.textureGpuVa;
        rp.depth_stencil.mip_level = dstLevel;
        rp.depth_stencil.base_slice = dstSlice;
        rp.depth_stencil.slice_count = 1u;
        rp.depth_stencil.depth_load_action = NVMTL_LOAD_DONT_CARE;
        rp.depth_stencil.stencil_load_action = NVMTL_LOAD_DONT_CARE;
    } else {
        rp.color_count = 1u;
        rp.color[0].enabled = true;
        rp.color[0].is_compressed = dstTex.isCompressedVram ? true : false;
        rp.color[0].layout = layout;
        rp.color[0].mtl_pixel_format = static_cast<uint64_t>(dstTex.pixelFormat);
        rp.color[0].gpu_va = dstTex.textureGpuVa;
        rp.color[0].mip_level = dstLevel;
        rp.color[0].base_slice = dstSlice;
        rp.color[0].slice_count = 1u;
        rp.color[0].load_action = NVMTL_LOAD_DONT_CARE;
    }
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
    pipe.blend[0].write_mask = 0xfu;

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
        !nvmtl_emit_depth_stencil_state(hw, pb, &ds, 0u, 0u, depth, false) ||
        !nvmtl_emit_viewport(hw, pb, 0u, &vp) ||
        !nvmtl_emit_scissor(hw, pb, 0u, &sc)) {
        return false;
    }
    NVMTLRootCbuf fsCb {};
    fsCb.textures[0] = srcTicSlot;
    fsCb.samplers[0] = srcSampHandle;
    fsCb.base_draw[0] = draw0;
    fsCb.base_draw[1] = depthFilter;
    fsCb.base_draw[2] = yInvert ? dstH : 0u;
    NVMTLGpuSlabAlloc cbSlab = [cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    if (!cbSlab.valid || !cbSlab.cpuPtr) {
        return false;
    }
    memcpy(cbSlab.cpuPtr, &fsCb, sizeof(fsCb));
    return nvmtl_emit_bind_root_cbuf_graphics(hw, pb, cbSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT) &&
           nvmtl_emit_draw_primitives(hw, pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u);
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

static bool emitStageScopedFenceWait(NVMTLCommandBuffer *cmdBuf,
                                     const NVMTLDeviceInfo *hw,
                                     NVMTLPushBuf *pb,
                                     id<MTLFence> fence,
                                     NVMTLFenceEngine waitEngine,
                                     uint32_t waitStageMask) {
    uint32_t srcStages = 0u;
    if (fence && [fence isKindOfClass:[NVMTLFence class]]) {
        NVMTLFence *nvFence = static_cast<NVMTLFence *>(fence);
        srcStages = [nvFence lastUpdatedStages];
        const uint64_t semVa = nvFence.semGpuVa;
        const uint32_t targetVal = [nvFence currentSignalValue];
        if (semVa != 0u && targetVal > 0u) {
            if (cmdBuf && nvFence.semBackingBuffer) {
                [cmdBuf trackResource:nvFence.semBackingBuffer access:kNVMTLResAccessRead];
            }
            nvmtl_emit_fence_acquire(hw, pb, waitEngine, semVa, targetVal);
        }
    }
    const uint32_t renderMask = kNVMTLFenceStageRenderVertex | kNVMTLFenceStageRenderFragment;
    if (srcStages == kNVMTLFenceStageBlit && waitStageMask == kNVMTLFenceStageBlit) {
        nvmtl_emit_copy_barrier(hw, pb);
        return false;
    } else if (srcStages == kNVMTLFenceStageCompute && waitStageMask == kNVMTLFenceStageCompute) {
        nvmtl_emit_compute_barrier(hw, pb);
        return true;
    } else if (srcStages == kNVMTLFenceStageBlit && waitStageMask == kNVMTLFenceStageCompute) {
        nvmtl_emit_copy_barrier(hw, pb);
        nvmtl_emit_compute_barrier_scoped(hw, pb, false, true, true, true);
        return false;
    } else if (srcStages == kNVMTLFenceStageCompute && waitStageMask == kNVMTLFenceStageBlit) {
        nvmtl_emit_compute_barrier_scoped(hw, pb, true, true, false, false);
        nvmtl_emit_copy_barrier(hw, pb);
        return false;
    } else if (srcStages != 0u && (srcStages & ~renderMask) == 0u && (waitStageMask & ~renderMask) == 0u) {
        if (cmdBuf) {
            [cmdBuf markUsedGraphicsEngine];
        }
        uint32_t hwAfter = ((srcStages & kNVMTLFenceStageRenderVertex) ? NVMTL_STAGE_BIT_VERTEX : 0u) |
                           ((srcStages & kNVMTLFenceStageRenderFragment) ? NVMTL_STAGE_BIT_FRAGMENT : 0u);
        uint32_t hwBefore = ((waitStageMask & kNVMTLFenceStageRenderVertex) ? NVMTL_STAGE_BIT_VERTEX : 0u) |
                            ((waitStageMask & kNVMTLFenceStageRenderFragment) ? NVMTL_STAGE_BIT_FRAGMENT : 0u);
        nvmtl_emit_render_stage_barrier(hw, pb, hwAfter, hwBefore);
        return false;
    } else if (waitEngine == NVMTL_FENCE_ENGINE_COMPUTE) {
        nvmtl_emit_compute_barrier(hw, pb);
        return true;
    } else if (waitEngine == NVMTL_FENCE_ENGINE_COPY) {
        nvmtl_emit_copy_barrier(hw, pb);
        return false;
    } else {
        if (cmdBuf) {
            [cmdBuf markUsedGraphicsEngine];
        }
        nvmtl_emit_barrier(hw, pb);
        return true;
    }
}

struct NVMTLResolveOp {
    __unsafe_unretained NVMTLTexture *srcTex;
    uint32_t srcLevel;
    uint32_t srcSlice;
    __unsafe_unretained NVMTLTexture *dstTex;
    uint32_t dstLevel;
    uint32_t dstSlice;
    uint32_t sliceCount;
    bool isDepth;
    bool yInvert;
    uint32_t colorIndex;
    uint32_t depthFilter;
};

struct NVMTLEndSampleOp {
    __unsafe_unretained NVMTLCounterSampleBuffer *sampleBuffer;
    uint32_t sampleIndex;
};

static uint32_t toHwDepthResolveFilter(MTLMultisampleDepthResolveFilter filter) {
    switch (filter) {
    case MTLMultisampleDepthResolveFilterMin:
        return 1u;
    case MTLMultisampleDepthResolveFilterMax:
        return 2u;
    case MTLMultisampleDepthResolveFilterSample0:
    default:
        return 0u;
    }
}

static bool storeActionWantsResolve(MTLStoreAction action) {
    return action == MTLStoreActionMultisampleResolve || action == MTLStoreActionStoreAndMultisampleResolve;
}

static bool compatibleResolve(
    NVMTLDevice *dev, NVMTLTexture *src, uint32_t srcLevel, NVMTLTexture *dst, uint32_t dstLevel, bool depth) {
    const NVMTLTextureLayout *from = src.hwLayout;
    const NVMTLTextureLayout *to = dst.hwLayout;
    if (!from ||
        !to ||
        src.sampleCount <= 1u ||
        dst.sampleCount != 1u ||
        srcLevel >= from->mip_levels ||
        dstLevel >= to->mip_levels ||
        srcLevel >= 32u ||
        dstLevel >= 32u ||
        src.pixelFormat != dst.pixelFormat) {
        return false;
    }
    NVMTLFormatInfo format {};
    return nvmtl_format_lookup_for_device(dev.hwInfo, src.pixelFormat, &format) &&
           (depth ? format.is_depth : format.rt_format != 0u) &&
           std::max(1u, from->width >> srcLevel) == std::max(1u, to->width >> dstLevel) &&
           std::max(1u, from->height >> srcLevel) == std::max(1u, to->height >> dstLevel);
}

static bool executeResolveOps(NVMTLDevice *dev,
                              NVMTLCommandBuffer *cmdBuf,
                              const std::vector<NVMTLResolveOp> &ops,
                              const MTLStoreAction colorStoreActions[NVMTL_MAX_COLOR_TARGETS],
                              MTLStoreAction depthStoreAction) {
    NVMTLShaderCodeSlice vs {};
    NVMTLShaderCodeSlice colorFs {};
    NVMTLShaderCodeSlice depthFs {};
    for (const NVMTLResolveOp &op : ops) {
        if (!storeActionWantsResolve(op.isDepth ? depthStoreAction : colorStoreActions[op.colorIndex])) {
            continue;
        }
        if (!compatibleResolve(dev, op.srcTex, op.srcLevel, op.dstTex, op.dstLevel, op.isDepth)) {
            return false;
        }
        if (!vs.valid) {
            vs = [dev builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
        }
        NVMTLShaderCodeSlice &fs = op.isDepth ? depthFs : colorFs;
        if (!fs.valid) {
            fs = [dev
                builtinShaderSlice:op.isDepth ? NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS : NVAIR_BUILTIN_MSAA_RESOLVE_FS];
        }
        if (!vs.valid || !fs.valid) {
            return false;
        }
        for (uint32_t s = 0u; s < op.sliceCount; ++s) {
            const uint32_t tic = allocateBlitTic(dev, cmdBuf, op.srcTex, op.srcLevel, op.srcSlice + s, NVMTL_VIEW_2D);
            if (!tic || !emitFullscreenBlitPass(dev,
                                                cmdBuf,
                                                vs,
                                                fs,
                                                op.dstTex,
                                                op.dstLevel,
                                                op.dstSlice + s,
                                                tic,
                                                0u,
                                                op.isDepth,
                                                static_cast<uint32_t>(op.srcTex.sampleCount),
                                                op.depthFilter,
                                                op.yInvert)) {
                return false;
            }
        }
    }
    return true;
}

static bool subresourceInRange(
    NVMTLTexture *texture, NSUInteger level, NSUInteger slice, NSUInteger depthPlane, uint32_t layers) {
    if (level >= texture.mipmapLevelCount || level >= 32u) {
        return false;
    }
    const bool volume = texture.textureType == MTLTextureType3D;
    const NSUInteger first = volume ? depthPlane : slice;
    const NSUInteger count = volume ? std::max<NSUInteger>(1u, texture.depth >> level) : texture.ticSliceCount;
    return first < count && layers <= count - first;
}

static bool validResolveTarget(
    id<MTLTexture> texture, NSUInteger level, NSUInteger slice, NSUInteger depthPlane, uint32_t layers) {
    return [texture isKindOfClass:[NVMTLTexture class]] &&
           texture.sampleCount == 1u &&
           subresourceInRange(static_cast<NVMTLTexture *>(texture), level, slice, depthPlane, layers);
}

static bool prepareRenderTargets(NVMTLDevice *dev, MTLRenderPassDescriptor *descriptor, NVMTLRenderPassDesc *outRp) {
    if (descriptor.renderTargetArrayLength > UINT32_MAX) {
        return false;
    }
    const uint32_t layerCount = static_cast<uint32_t>(std::max<NSUInteger>(1u, descriptor.renderTargetArrayLength));
    outRp->layer_count = layerCount;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att.texture) {
            continue;
        }
        if (![att.texture isKindOfClass:[NVMTLTexture class]]) {
            return false;
        }
        NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(att.texture);
        if (!subresourceInRange(nvTex, att.level, att.slice, att.depthPlane, layerCount)) {
            return false;
        }
        if (att.resolveTexture &&
            nvTex.sampleCount > 1u &&
            !validResolveTarget(
                att.resolveTexture, att.resolveLevel, att.resolveSlice, att.resolveDepthPlane, layerCount)) {
            return false;
        }
        NVMTLColorAttachmentHW *dst = &outRp->color[i];
        dst->enabled = true;
        dst->is_compressed = nvTex.isCompressedVram ? true : false;
        dst->layout = nvTex.hwLayout;
        dst->mtl_pixel_format = static_cast<uint64_t>(nvTex.pixelFormat);
        dst->gpu_va = nvTex.textureGpuVa;
        dst->mip_level = static_cast<uint32_t>(att.level + nvTex.ticBaseLevel);
        uint32_t baseSlice = (nvTex.textureType == MTLTextureType3D)
                                 ? static_cast<uint32_t>(att.depthPlane)
                                 : static_cast<uint32_t>(att.slice + nvTex.ticBaseSlice);
        dst->base_slice = baseSlice;
        dst->slice_count = layerCount;
        outRp->color_count = i + 1u;
    }
    MTLRenderPassDepthAttachmentDescriptor *datt = descriptor.depthAttachment;
    MTLRenderPassStencilAttachmentDescriptor *satt = descriptor.stencilAttachment;
    id<MTLTexture> dsTex = datt.texture ? datt.texture : satt.texture;
    if (dsTex) {
        if (![dsTex isKindOfClass:[NVMTLTexture class]] ||
            (satt.texture && ![satt.texture isKindOfClass:[NVMTLTexture class]])) {
            return false;
        }
        NVMTLTexture *nvDs = static_cast<NVMTLTexture *>(dsTex);
        const NSUInteger dsLevel = datt.texture ? datt.level : satt.level;
        const NSUInteger dsSlice = datt.texture ? datt.slice : satt.slice;
        if (!subresourceInRange(nvDs, dsLevel, dsSlice, 0u, layerCount)) {
            return false;
        }
        if (datt.texture &&
            datt.resolveTexture &&
            nvDs.sampleCount > 1u &&
            !validResolveTarget(
                datt.resolveTexture, datt.resolveLevel, datt.resolveSlice, datt.resolveDepthPlane, layerCount)) {
            return false;
        }
        outRp->depth_stencil.has_depth = (datt && datt.texture != nil);
        outRp->depth_stencil.has_stencil = (satt && satt.texture != nil);
        outRp->depth_stencil.is_compressed = nvDs.isCompressedVram ? true : false;
        outRp->depth_stencil.layout = nvDs.hwLayout;
        outRp->depth_stencil.gpu_va = nvDs.textureGpuVa;
        outRp->depth_stencil.mip_level = static_cast<uint32_t>(dsLevel + nvDs.ticBaseLevel);
        outRp->depth_stencil.base_slice = static_cast<uint32_t>(dsSlice + nvDs.ticBaseSlice);
        outRp->depth_stencil.slice_count = layerCount;
        if (datt.texture && satt.texture) {
            NVMTLTexture *nvSt = static_cast<NVMTLTexture *>(satt.texture);
            if (!subresourceInRange(nvSt, satt.level, satt.slice, 0u, layerCount)) {
                return false;
            }
            outRp->depth_stencil.stencil_is_compressed = nvSt.isCompressedVram ? true : false;
            outRp->depth_stencil.stencil_layout = nvSt.hwLayout;
            outRp->depth_stencil.stencil_gpu_va = nvSt.textureGpuVa;
            outRp->depth_stencil.stencil_mip_level = static_cast<uint32_t>(satt.level + nvSt.ticBaseLevel);
            outRp->depth_stencil.stencil_base_slice = static_cast<uint32_t>(satt.slice + nvSt.ticBaseSlice);
        }
    }
    return nvmtl_render_pass_is_valid(dev.hwInfo, outRp);
}

static bool prepareRenderPassOnCommandBuffer(NVMTLDevice *dev,
                                             NVMTLCommandBuffer *cmdBuf,
                                             MTLRenderPassDescriptor *descriptor,
                                             NVMTLRenderPassDesc *outRp,
                                             MTLStoreAction outColorStores[NVMTL_MAX_COLOR_TARGETS],
                                             MTLStoreAction *outDepthStore,
                                             MTLStoreAction *outStencilStore,
                                             NSMutableArray **ioResolveTexRefs,
                                             std::vector<NVMTLResolveOp> *outResolveOps,
                                             NSMutableArray **ioSampleBufRefs,
                                             std::vector<NVMTLEndSampleOp> *outEndSamples) {
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        outColorStores[i] = MTLStoreActionDontCare;
    }
    *outDepthStore = MTLStoreActionDontCare;
    *outStencilStore = MTLStoreActionDontCare;

    uint32_t width = static_cast<uint32_t>(descriptor.renderTargetWidth);
    uint32_t height = static_cast<uint32_t>(descriptor.renderTargetHeight);
    const uint32_t layerCount = outRp->layer_count;
    const uint32_t maxColor = outRp->color_count;
    for (uint32_t i = 0u; i < maxColor; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!outRp->color[i].enabled) {
            continue;
        }
        [cmdBuf trackResource:att.texture];
        outColorStores[i] = att.storeAction;
        NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(att.texture);
        NVMTLColorAttachmentHW *dst = &outRp->color[i];
        dst->load_action = toHwLoadAction(att.loadAction);
        dst->clear_color[0] = att.clearColor.red;
        dst->clear_color[1] = att.clearColor.green;
        dst->clear_color[2] = att.clearColor.blue;
        dst->clear_color[3] = att.clearColor.alpha;
        uint32_t mipW = static_cast<uint32_t>(nvTex.width >> att.level);
        uint32_t mipH = static_cast<uint32_t>(nvTex.height >> att.level);
        if (mipW == 0u)
            mipW = 1u;
        if (mipH == 0u)
            mipH = 1u;
        if (width == 0u)
            width = mipW;
        if (height == 0u)
            height = mipH;
        if (outRp->sample_count == 0u)
            outRp->sample_count = static_cast<uint32_t>(nvTex.sampleCount);

        if (att.resolveTexture && [att.resolveTexture isKindOfClass:[NVMTLTexture class]] && nvTex.sampleCount > 1u) {
            NVMTLTexture *resTex = static_cast<NVMTLTexture *>(att.resolveTexture);
            [cmdBuf trackResource:resTex];
            if (!*ioResolveTexRefs) {
                *ioResolveTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
            }
            [*ioResolveTexRefs addObject:nvTex];
            [*ioResolveTexRefs addObject:resTex];
            NVMTLResolveOp op {};
            op.srcTex = nvTex;
            op.srcLevel = dst->mip_level;
            op.srcSlice = dst->base_slice;
            op.dstTex = resTex;
            op.dstLevel = static_cast<uint32_t>(att.resolveLevel + resTex.ticBaseLevel);
            op.dstSlice = (resTex.textureType == MTLTextureType3D)
                              ? static_cast<uint32_t>(att.resolveDepthPlane)
                              : static_cast<uint32_t>(att.resolveSlice + resTex.ticBaseSlice);
            op.sliceCount = layerCount;
            op.isDepth = false;
            SEL yInvSel = sel_registerName("yInvert");
            if ([att respondsToSelector:yInvSel]) {
                op.yInvert = reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(att, yInvSel) ? true : false;
            }
            op.colorIndex = i;
            outResolveOps->push_back(op);
        } else if (att.storeAction == MTLStoreActionUnknown || storeActionWantsResolve(att.storeAction)) {
            NVMTLResolveOp missing {};
            missing.colorIndex = i;
            outResolveOps->push_back(missing);
        }
    }

    MTLRenderPassDepthAttachmentDescriptor *datt = descriptor.depthAttachment;
    MTLRenderPassStencilAttachmentDescriptor *satt = descriptor.stencilAttachment;
    if (datt) {
        *outDepthStore = datt.storeAction;
    }
    if (satt) {
        *outStencilStore = satt.storeAction;
    }
    id<MTLTexture> dsTex = datt.texture ? datt.texture : satt.texture;
    if (dsTex) {
        [cmdBuf trackResource:dsTex];
        if (satt.texture && satt.texture != dsTex) {
            [cmdBuf trackResource:satt.texture];
        }
        NVMTLTexture *nvDs = static_cast<NVMTLTexture *>(dsTex);
        const NSUInteger dsLevel = datt.texture ? datt.level : satt.level;
        outRp->depth_stencil.depth_load_action = datt ? toHwLoadAction(datt.loadAction) : NVMTL_LOAD_DONT_CARE;
        outRp->depth_stencil.stencil_load_action = satt ? toHwLoadAction(satt.loadAction) : NVMTL_LOAD_DONT_CARE;
        outRp->depth_stencil.clear_depth = datt ? static_cast<float>(datt.clearDepth) : 1.0f;
        outRp->depth_stencil.clear_stencil = satt ? static_cast<uint8_t>(satt.clearStencil & 0xffu) : 0u;
        uint32_t mipW = static_cast<uint32_t>(nvDs.width >> dsLevel);
        uint32_t mipH = static_cast<uint32_t>(nvDs.height >> dsLevel);
        if (mipW == 0u)
            mipW = 1u;
        if (mipH == 0u)
            mipH = 1u;
        if (width == 0u)
            width = mipW;
        if (height == 0u)
            height = mipH;
        if (outRp->sample_count == 0u)
            outRp->sample_count = static_cast<uint32_t>(nvDs.sampleCount);

        if (datt &&
            datt.texture &&
            datt.resolveTexture &&
            [datt.resolveTexture isKindOfClass:[NVMTLTexture class]] &&
            nvDs.sampleCount > 1u) {
            NVMTLTexture *resTex = static_cast<NVMTLTexture *>(datt.resolveTexture);
            [cmdBuf trackResource:resTex];
            if (!*ioResolveTexRefs) {
                *ioResolveTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
            }
            [*ioResolveTexRefs addObject:nvDs];
            [*ioResolveTexRefs addObject:resTex];
            NVMTLResolveOp op {};
            op.srcTex = nvDs;
            op.srcLevel = outRp->depth_stencil.mip_level;
            op.srcSlice = outRp->depth_stencil.base_slice;
            op.dstTex = resTex;
            op.dstLevel = static_cast<uint32_t>(datt.resolveLevel + resTex.ticBaseLevel);
            op.dstSlice = static_cast<uint32_t>(datt.resolveSlice + resTex.ticBaseSlice);
            op.sliceCount = layerCount;
            op.isDepth = true;
            SEL yInvSel = sel_registerName("yInvert");
            if ([datt respondsToSelector:yInvSel]) {
                op.yInvert = reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(datt, yInvSel) ? true : false;
            }
            op.depthFilter = toHwDepthResolveFilter(datt.depthResolveFilter);
            outResolveOps->push_back(op);
        } else if (datt.texture &&
                   (datt.storeAction == MTLStoreActionUnknown || storeActionWantsResolve(datt.storeAction))) {
            NVMTLResolveOp missing {};
            missing.isDepth = true;
            outResolveOps->push_back(missing);
        }
    }

    if (descriptor.visibilityResultBuffer) {
        [cmdBuf trackResource:descriptor.visibilityResultBuffer];
    }

    outRp->render_width = width ? width : 1u;
    outRp->render_height = height ? height : 1u;
    if (!outRp->sample_count) {
        outRp->sample_count = static_cast<uint32_t>(std::max<NSUInteger>(1u, descriptor.defaultRasterSampleCount));
    }

    if ([descriptor respondsToSelector:@selector(getSamplePositions:count:)]) {
        const NSUInteger programmedCount = [descriptor getSamplePositions:nullptr count:0u];
        if (programmedCount == outRp->sample_count && programmedCount <= 8u) {
            MTLSamplePosition customPos[8] {};
            const NSUInteger posCount = [descriptor getSamplePositions:customPos count:programmedCount];
            if (posCount == programmedCount) {
                outRp->has_custom_sample_positions = true;
                for (uint32_t si = 0; si < posCount; ++si) {
                    auto quantize = [](float coord) {
                        return static_cast<uint8_t>(lroundf(fminf(15.0f, fmaxf(0.0f, coord * 16.0f))));
                    };
                    outRp->sample_pos_x[si] = quantize(customPos[si].x);
                    outRp->sample_pos_y[si] = quantize(customPos[si].y);
                }
            }
        }
    }

    const size_t needDw =
        312u + maxColor * 24u + static_cast<size_t>(layerCount) * (static_cast<size_t>(maxColor) + 2u) * 6u;
    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:needDw];
    if (!nvmtl_emit_render_pass_begin(dev.hwInfo, pb, outRp)) {
        return false;
    }

    if ([descriptor respondsToSelector:@selector(sampleBufferAttachments)]) {
        MTLRenderPassSampleBufferAttachmentDescriptorArray *sba = descriptor.sampleBufferAttachments;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLRenderPassSampleBufferAttachmentDescriptor *sa = sba[i];
            if (!sa || !sa.sampleBuffer || ![sa.sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
                continue;
            }
            NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sa.sampleBuffer);
            [cmdBuf trackResource:csb];
            if (!*ioSampleBufRefs) {
                *ioSampleBufRefs = [[NSMutableArray alloc] initWithCapacity:4];
            }
            [*ioSampleBufRefs addObject:csb];
            auto emitStart = [&](NSUInteger idx) {
                if (idx != MTLCounterDontSample && idx < csb.sampleCount) {
                    uint64_t va = csb.backingGpuVa + static_cast<uint64_t>(idx) * 16ull;
                    nvmtl_emit_timestamp_3d(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:16u], va, true);
                }
            };
            emitStart(sa.startOfVertexSampleIndex);
            emitStart(sa.startOfFragmentSampleIndex);
            auto recordEnd = [&](NSUInteger idx) {
                if (idx != MTLCounterDontSample && idx < csb.sampleCount) {
                    NVMTLEndSampleOp op {csb, static_cast<uint32_t>(idx)};
                    outEndSamples->push_back(op);
                }
            };
            recordEnd(sa.endOfVertexSampleIndex);
            recordEnd(sa.endOfFragmentSampleIndex);
        }
    }
    return true;
}

static constexpr size_t kDetachedPushBytes = 64u * 1024u;

static void readRenderPassOpenGLFlags(MTLRenderPassDescriptor *descriptor,
                                      bool *outOpenGLMode,
                                      bool *outPointCoordYFlip) {
    bool glMode = false;
    bool yFlip = false;
    if (descriptor) {
        SEL glModeSel = sel_registerName("openGLModeEnabled");
        if ([descriptor respondsToSelector:glModeSel]) {
            glMode = reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, glModeSel) ? true : false;
        }
        SEL yFlipSel = sel_registerName("pointCoordYFlipEnabled");
        if ([descriptor respondsToSelector:yFlipSel]) {
            yFlip = reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(descriptor, yFlipSel) ? true : false;
        }
    }
    if (outOpenGLMode) {
        *outOpenGLMode = glMode;
    }
    if (outPointCoordYFlip) {
        *outPointCoordYFlip = yFlip;
    }
}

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

template <typename Allocate>
static NVMTLCbufBinding resolveHwCbuf(NVMTLDevice *dev,
                                      NVMTLPushBuf *pb,
                                      const NVMTLRootCbuf &root,
                                      uint32_t slot,
                                      uint32_t required,
                                      Allocate allocate,
                                      bool &didCopy,
                                      bool requireCopy = false) {
    const uint64_t va = slot < NV_ROOT_CBUF_MAX_BUFFERS ? root.buffers[slot] : 0ull;
    const uint32_t len = slot < NV_ROOT_CBUF_MAX_BUFFERS ? root.buffer_sizes[slot] : 0u;
    if (va && len) {
        const uint32_t directSize = nvmtl_cbuf_binding_size(dev.hwInfo, va, len);
        if (directSize && len >= required) {
            return {va, directSize};
        }

        // Reflection bounds every promoted load, including the last dynamically indexed element.
        const uint32_t span = required ? required : len;
        const uint32_t bounded = span > NV_HW_CBUF_MAX_BYTES ? NV_HW_CBUF_MAX_BYTES : span;
        const uint32_t copyBytes = len < bounded ? len : bounded;
        const uint32_t allocBytes = (bounded + 255u) & ~255u;
        NVMTLGpuSlabAlloc tmp = allocate(allocBytes);
        if (tmp.valid &&
            tmp.gpuVa &&
            (!requireCopy || tmp.size >= allocBytes) &&
            pb &&
            (tmp.cpuPtr || allocBytes == copyBytes)) {
            if (allocBytes > copyBytes) {
                memset(static_cast<uint8_t *>(tmp.cpuPtr) + copyBytes, 0, allocBytes - copyBytes);
            }
            if (nvmtl_emit_copy_buffer(dev.hwInfo, pb, va, tmp.gpuVa, copyBytes)) {
                didCopy = true;
                return {tmp.gpuVa, allocBytes};
            }
        }
        if (requireCopy)
            return {};
    }
    const uint32_t size = required >= 4096u ? 4096u : (required + 255u) & ~255u;
    return {dev.zeroPageGpuVa, size ? size : 256u};
}

struct NVMTLDispatchPlan {
    struct Axis {
        uint32_t grid;
        uint32_t nominal;
        uint32_t groups;
        uint32_t tail;
        uint32_t limit;
        uint32_t runs;

        void configure(NSUInteger extent, NSUInteger stride, NSUInteger count, uint32_t maxGroups) {
            grid = static_cast<uint32_t>(extent);
            nominal = static_cast<uint32_t>(stride);
            groups = static_cast<uint32_t>(count);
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

@implementation NVMTLRenderCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    BOOL _isDetached;
    BOOL _detachedEnded;
    BOOL _detachedMerged;
    BOOL _detOverflowError;
    NSMutableArray *_detachedResources;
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

    NVMTLRenderPipelineState *_pipeline;
    const NVMTLRenderPipelineHW *_emittedHwPipe;
    NVMTLDepthStencilState *_depthStencil;
    NVMTLHW3DState _hw3d;
    NVMTLViewport _viewports[16];
    NVMTLScissorRect _scissors[16];
    uint16_t _viewportValidMask;
    uint16_t _scissorValidMask;
    NVMTLRootCbuf _vsCbuf;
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
    uint32_t _frontStencilRef;
    uint32_t _backStencilRef;
    uint32_t _drawId;
    uint64_t _lastVsCbVa;
    uint64_t _lastObjCbVa;
    uint64_t _lastMeshCbVa;
    uint64_t _visBufVa;
    uint64_t _visBufLen;
    bool _visActive;
    uint64_t _visOffset;
    MTLStoreAction _colorStoreActions[NVMTL_MAX_COLOR_TARGETS];
    MTLStoreAction _depthStoreAction;
    MTLStoreAction _stencilStoreAction;
    bool _hasStencilResolveTarget;
    NVMTLTexture *_colorAttachTex[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachLevel[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachSlice[NVMTL_MAX_COLOR_TARGETS];
    NVMTLTexture *_depthAttachTex;
    uint32_t _depthAttachLevel;
    uint32_t _depthAttachSlice;
    uint32_t _depthResolveFilter;
    uint32_t _rpLayerCount;
    NSMutableArray *_resolveTexRefs;
    std::vector<NVMTLResolveOp> _resolveOps;
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
}

- (id)device {
    return _nvDevice;
}

- (void)syncCanonicalRasterState {
    const bool wantGlMode = _hw3d.pass_opengl_mode || _hw3d.pipeline_opengl_mode;
    const bool wantPointLl = (_hw3d.pipeline_point_coord_lower_left != _hw3d.pass_point_coord_y_flip);
    const bool wantPrimEn =
        _hw3d.pipeline_is_mesh ? false : (_hw3d.prim_restart_override ? _hw3d.prim_restart_override_enable : true);
    const uint32_t wantPrimIdx =
        _hw3d.prim_restart_override
            ? _hw3d.prim_restart_override_index
            : (_hw3d.indexed_prim_restart_valid ? _hw3d.indexed_prim_restart_index : 0xffffffffu);

    if (_hw3d.raster.opengl_mode != wantGlMode) {
        _hw3d.raster.opengl_mode = wantGlMode;
        _rasterDirty = true;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if ((_viewportValidMask & (1u << i)) != 0u) {
                _viewports[i].opengl_mode = wantGlMode;
                nvmtl_emit_viewport(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], i, &_viewports[i]);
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

- (void)initCommonStateWithRenderWidth:(uint32_t)renderWidth
                          renderHeight:(uint32_t)renderHeight
                              hasDepth:(BOOL)hasDepth
                            hasStencil:(BOOL)hasStencil
                      visibilityBuffer:(nullable id<MTLBuffer>)visBuf {
    const bool passGl = _hw3d.pass_opengl_mode;
    const bool passYFlip = _hw3d.pass_point_coord_y_flip;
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
    _hw3d.raster.primitive_restart_enable = true;
    _hw3d.raster.primitive_restart_index = 0xffffffffu;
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
    _hasDepth = hasDepth ? true : false;
    _hasStencil = hasStencil ? true : false;
    _frontStencilRef = 0u;
    _backStencilRef = 0u;
    _drawId = 0u;
    _visBufVa = visBuf ? resolveBufferGpuVa(visBuf, 0u) : 0u;
    _visBufLen = visBuf ? static_cast<uint64_t>(visBuf.length) : 0u;
    _visActive = false;
    _visOffset = 0u;

    memset(&_vsCbuf, 0, sizeof(_vsCbuf));
    memset(&_fsCbuf, 0, sizeof(_fsCbuf));
    memset(&_objCbuf, 0, sizeof(_objCbuf));
    memset(&_meshCbuf, 0, sizeof(_meshCbuf));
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
    nvmtl_emit_viewport(_nvDevice.hwInfo, pb, 0u, &defaultVp);
    nvmtl_emit_scissor(_nvDevice.hwInfo, pb, 0u, &defaultSc);
}

- (void)allocateDetachedPushSlab {
    _detPushSlab = [self allocTempBytes:kDetachedPushBytes align:256u];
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
    _detGpfifo.push_back(entry);
    _detFlushedDwords = totalDw;
    if (_detPb.limit - _detPb.cur < 2048) {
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
    size_t off = (_detSlabCursor + align - 1u) & ~(align - 1u);
    if (!_detSlabCpu || _detSlabGpu == 0u || off + size > _detSlabCap) {
        NVMTLBuffer *slab = [_nvDevice acquireTransientSlabMinBytes:size];
        if (!slab) {
            _detOverflowError = YES;
            return out;
        }
        [_detachedSlabs addObject:slab];
        _detSlabCpu = static_cast<uint8_t *>([slab contents]);
        _detSlabGpu = [slab gpuAddress];
        _detSlabCap = [slab length];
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
    [_detachedResources addObject:resource];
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
    } else {
        _detFreeTics.push_back(slot);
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
    static constexpr uint32_t kMaxChunkDw = 0x100000u;
    uint32_t rem = dwords;
    uint64_t curVa = gpuVa;
    BOOL first = YES;
    while (rem > 0u) {
        uint32_t chunk = (rem > kMaxChunkDw) ? kMaxChunkDw : rem;
        NVMTLGpfifoWireEntry entry {};
        entry.gpu_va = curVa;
        entry.dword_count = chunk;
        entry.flags = (first && syncWait) ? NVMTL_GPFIFO_FLAG_SYNC : 0u;
        _detGpfifo.push_back(entry);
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
            [_nvDevice freeTicSlot:slot];
        }
        for (uint32_t slot : _detFreeTscs)
            [_nvDevice freeTscSlot:slot];
    }
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor {
    if (!commandBuffer || !descriptor) {
        return nil;
    }
    NVMTLRenderPassDesc rp {};
    if (!prepareRenderTargets(commandBuffer.nvDevice, descriptor, &rp)) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer descriptor:descriptor];
    if (!self) {
        return nil;
    }

    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _isDetached = NO;

    NSMutableArray *resolveRefs = nil;
    NSMutableArray *sampleRefs = nil;
    if (!prepareRenderPassOnCommandBuffer(_nvDevice,
                                          _cmdBuf,
                                          descriptor,
                                          &rp,
                                          _colorStoreActions,
                                          &_depthStoreAction,
                                          &_stencilStoreAction,
                                          &resolveRefs,
                                          &_resolveOps,
                                          &sampleRefs,
                                          &_endSampleOps)) {
        [super endEncoding];
        return nil;
    }
    _hasStencilResolveTarget = descriptor.stencilAttachment.resolveTexture != nil;
    _resolveTexRefs = resolveRefs;
    _sampleBufRefs = sampleRefs;
    _rpLayerCount = rp.layer_count ? rp.layer_count : 1u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (att && att.texture && [att.texture isKindOfClass:[NVMTLTexture class]]) {
            _colorAttachTex[i] = static_cast<NVMTLTexture *>(att.texture);
            _colorAttachLevel[i] = rp.color[i].mip_level;
            _colorAttachSlice[i] = rp.color[i].base_slice;
        }
    }
    MTLRenderPassDepthAttachmentDescriptor *datt = descriptor.depthAttachment;
    if (datt && datt.texture && [datt.texture isKindOfClass:[NVMTLTexture class]]) {
        _depthAttachTex = static_cast<NVMTLTexture *>(datt.texture);
        _depthAttachLevel = rp.depth_stencil.mip_level;
        _depthAttachSlice = rp.depth_stencil.base_slice;
        _depthResolveFilter = toHwDepthResolveFilter(datt.depthResolveFilter);
    }
    readRenderPassOpenGLFlags(descriptor, &_hw3d.pass_opengl_mode, &_hw3d.pass_point_coord_y_flip);

    [self initCommonStateWithRenderWidth:rp.render_width
                            renderHeight:rp.render_height
                                hasDepth:rp.depth_stencil.has_depth ? YES : NO
                              hasStencil:rp.depth_stencil.has_stencil ? YES : NO
                        visibilityBuffer:descriptor.visibilityResultBuffer];
    nvmtl_pack_sample_positions(&rp, _fsCbuf.sample_locs);
    return self;
}

- (nullable instancetype)initDetachedWithDevice:(NVMTLDevice *)device
                                    renderWidth:(uint32_t)renderWidth
                                   renderHeight:(uint32_t)renderHeight
                                       hasDepth:(BOOL)hasDepth
                                     hasStencil:(BOOL)hasStencil
                               visibilityBuffer:(nullable id<MTLBuffer>)visibilityBuffer
                                     openGLMode:(BOOL)openGLMode
                                pointCoordYFlip:(BOOL)pointCoordYFlip
                                sampleLocations:(const uint32_t *)sampleLocations {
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
    _hw3d.pass_opengl_mode = openGLMode ? true : false;
    _hw3d.pass_point_coord_y_flip = pointCoordYFlip ? true : false;
    _detachedResources = [[NSMutableArray alloc] initWithCapacity:16];
    _detachedSlabs = [[NSMutableArray alloc] initWithCapacity:2];
    _detSlabCpu = nullptr;
    _detSlabGpu = 0u;
    _detSlabCap = 0u;
    _detSlabCursor = 0u;
    _detReqSlm = 0u;
    _detReqCrs = 0u;
    [self allocateDetachedPushSlab];

    [self initCommonStateWithRenderWidth:(renderWidth ? renderWidth : 1u)
                            renderHeight:(renderHeight ? renderHeight : 1u)hasDepth:hasDepth
                              hasStencil:hasStencil
                        visibilityBuffer:visibilityBuffer];
    memcpy(_fsCbuf.sample_locs, sampleLocations, sizeof(_fsCbuf.sample_locs));
    return self;
}

- (void)mergeIntoCommandBuffer:(NVMTLCommandBuffer *)commandBuffer {
    if (!_isDetached || _detachedMerged || !commandBuffer) {
        return;
    }
    if (!_detachedEnded) {
        [self endEncoding];
    }
    _detachedMerged = YES;
    if (_detOverflowError || (_hasStencilResolveTarget && storeActionWantsResolve(_stencilStoreAction))) {
        [commandBuffer markPushBufferError];
    }
    if (_detReqSlm > 0u || _detReqCrs > 0u) {
        [commandBuffer recordSlmForBytesPerLane:_detReqSlm crsBytesPerWarp:_detReqCrs];
    }
    for (id res in _detachedResources) {
        if ([res isKindOfClass:[NVMTLSamplerState class]])
            [commandBuffer keepSampler:res];
        else
            [commandBuffer trackResource:res];
    }
    [_detachedResources removeAllObjects];
    if (_detachedSlabs.count > 0u) {
        [commandBuffer adoptTransientSlabs:_detachedSlabs];
        [_detachedSlabs removeAllObjects];
    }
    for (uint32_t slot : _detFreeTics) {
        [commandBuffer deferFreeTicSlot:slot];
    }
    _detFreeTics.clear();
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
    if (scratch.valid && scratch.gpuVa != 0u) {
        NVMTLPushBuf *pb = [self pushBufEnsureDwords:48u];
        nvmtl_emit_occlusion_end(_nvDevice.hwInfo, pb, scratch.gpuVa, _visBufVa + _visOffset);
    }
    _visActive = false;
}

- (bool)bindStageHwCbufs:(const NVMTLStageHwCbufs *)hwCbufs
            fromRootCbuf:(const NVMTLRootCbuf *)rootCbuf
               stageMask:(uint32_t)stageMask
                 pushBuf:(NVMTLPushBuf *)pb {
    if (!hwCbufs || !rootCbuf || !pb || hwCbufs->num_cbufs == 0u) {
        return hwCbufs && rootCbuf && pb;
    }
    const uint32_t n = hwCbufs->num_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : hwCbufs->num_cbufs;
    NVMTLCbufBinding bindings[NV_MAX_HW_CBUFS] {};
    bool didCopy = false;
    auto allocate = [&](uint32_t bytes) { return [self allocTempBytes:bytes align:256u]; };
    for (uint32_t k = 0u; k < n; ++k) {
        bindings[k] =
            resolveHwCbuf(_nvDevice, pb, *rootCbuf, hwCbufs->slots[k], hwCbufs->max_bytes[k], allocate, didCopy, true);
        if (!bindings[k].va)
            return false;
    }
    if (didCopy && !nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb))
        return false;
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

- (bool)flushDrawStateWithBaseVertex:(int32_t)baseVertex baseInstance:(uint32_t)baseInstance {
    if (_pipeline) {
        [self requireSlm:_pipeline.maxSlmBytesPerLane crs:_pipeline.maxCrsBytesPerWarp];
    }
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:2048u];
    if (!pb || !pb->base || pb->overflowed)
        return false;
    if (_pipeline && !_pipeline.isMeshPipeline && _emittedHwPipe != _pipeline.hwPipeline) {
        NVMTLRenderPipelineHW pipe = *_pipeline.hwPipeline;
        pipe.opengl_mode |= _hw3d.pass_opengl_mode;
        if (!nvmtl_emit_render_pipeline(_nvDevice.hwInfo, pb, &pipe)) {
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
    if (_dsDirty) {
        NVMTLDepthStencilStateHW dshw {};
        if (_depthStencil) {
            dshw = _depthStencil.hwState;
        } else {
            dshw.depth_compare = NVMTL_CMP_ALWAYS;
        }
        if (_hw3d.ds_write_disabled) {
            dshw.depth_write_enable = false;
            dshw.front.write_mask = 0u;
            dshw.back.write_mask = 0u;
        }
        if (!nvmtl_emit_depth_stencil_state(
                _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil))
            return false;
        _dsDirty = false;
    }
    if (_vsStreamDirtyMask != 0u && _pipeline) {
        const NVMTLRenderPipelineHW *hwPipe = _pipeline.hwPipeline;
        for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_STREAMS; ++i) {
            if ((_vsStreamDirtyMask & (1u << i)) == 0u) {
                continue;
            }
            const NVMTLVertexStreamLayoutHW &sl = hwPipe->vertex_streams[i];
            if (sl.enabled) {
                const bool bound = (_vsBufBaseVa[i] != 0u || _vsCbuf.buffer_sizes[i] != 0u);
                if (!nvmtl_emit_vertex_buffer(_nvDevice.hwInfo,
                                              pb,
                                              i,
                                              bound ? _vsCbuf.buffers[i] : 0ull,
                                              bound ? _vsCbuf.buffer_sizes[i] : 0u,
                                              sl.stride,
                                              sl.per_instance,
                                              sl.divisor))
                    return false;
            }
        }
        _vsStreamDirtyMask = 0u;
    }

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
    uint32_t wantMasks[4];
    if (perSample) {
        wantMasks[0] = 0x00020001u;
        wantMasks[1] = 0x00080004u;
        wantMasks[2] = 0x00200010u;
        wantMasks[3] = 0x00800040u;
    } else {
        wantMasks[0] = 0xffffffffu;
        wantMasks[1] = 0xffffffffu;
        wantMasks[2] = 0xffffffffu;
        wantMasks[3] = 0xffffffffu;
    }
    if (memcmp(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks)) != 0) {
        memcpy(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks));
        _fsCbufDirty = true;
    }

    auto bind = [&](const NVMTLRootCbuf &root, const NVMTLStageHwCbufs *cbufs, uint32_t stage) {
        const NVMTLGpuSlabAlloc slab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        if (!slab.valid || !slab.cpuPtr || !slab.gpuVa || slab.size < sizeof(root))
            return false;
        memcpy(slab.cpuPtr, &root, sizeof(root));
        if (!nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, slab.gpuVa, stage) ||
            (_pipeline && ![self bindStageHwCbufs:cbufs fromRootCbuf:&root stageMask:stage pushBuf:pb]))
            return false;
        if (stage == NVMTL_STAGE_BIT_VERTEX)
            _lastVsCbVa = slab.gpuVa;
        return true;
    };
    if ((_vsCbufDirty || !_lastVsCbVa) && !bind(_vsCbuf, _pipeline.vsHwCbufs, NVMTL_STAGE_BIT_VERTEX))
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
                           partial:(bool)partial {
    if (!objTg.width)
        objTg = [_pipeline defaultMeshGroup:true];
    if (!meshTg.width)
        meshTg = [_pipeline defaultMeshGroup:false];
    if (!_pipeline.isMeshPipeline ||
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
    if (!hwPipe)
        return false;
    [self trackRes:bindings->object.buffer access:kNVMTLResAccessRead];
    [self trackRes:bindings->mesh.buffer access:kNVMTLResAccessRead];
    [self requireSlm:std::max({_pipeline.maxSlmBytesPerLane, bindings->object.slm, bindings->mesh.slm})
                 crs:std::max({_pipeline.maxCrsBytesPerWarp, bindings->object.crs, bindings->mesh.crs})];

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:2048u];
    if (!pb || !pb->base || pb->overflowed)
        return false;
    const auto &object = hwPipe->object_shader;
    uint32_t total = 0;
    if (object.enabled) {
        const uint32_t limit = std::min(_nvDevice.hwInfo->metal_shared_bytes, 511u * 128u);
        const uint32_t payload = object.payload_smem_size;
        if (object.smem_size > limit || payload > object.smem_size || (payload & 127u))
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
    const uint32_t lines = (total + 127u) / 128u;
    if (hwPipe != _emittedHwPipe || lines != _objectLines) {
        NVMTLRenderPipelineHW effPipe = *hwPipe;
        effPipe.object_shader.smem_size = total;
        if (_hw3d.pass_opengl_mode) {
            effPipe.opengl_mode = true;
        }
        if (!nvmtl_emit_render_pipeline(_nvDevice.hwInfo, pb, &effPipe))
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
    if (_dsDirty) {
        NVMTLDepthStencilStateHW dshw {};
        if (_depthStencil) {
            dshw = _depthStencil.hwState;
        } else {
            dshw.depth_compare = NVMTL_CMP_ALWAYS;
        }
        if (_hw3d.ds_write_disabled) {
            dshw.depth_write_enable = false;
            dshw.front.write_mask = 0u;
            dshw.back.write_mask = 0u;
        }
        if (!nvmtl_emit_depth_stencil_state(
                _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil))
            return false;
        _dsDirty = false;
    }

    _fsCbuf.base_draw[2] = _drawId;
    if (!partial)
        _objCbuf.base_draw[2] = _drawId;
    _meshCbuf.base_draw[2] = _drawId;
    ++_drawId;

    const bool perSample = (hwPipe->fragment_shader.uses_sample_shading && hwPipe->sample_count > 1u);
    uint32_t wantMasks[4];
    if (perSample) {
        wantMasks[0] = 0x00020001u;
        wantMasks[1] = 0x00080004u;
        wantMasks[2] = 0x00200010u;
        wantMasks[3] = 0x00800040u;
    } else {
        wantMasks[0] = 0xffffffffu;
        wantMasks[1] = 0xffffffffu;
        wantMasks[2] = 0xffffffffu;
        wantMasks[3] = 0xffffffffu;
    }
    if (memcmp(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks)) != 0) {
        memcpy(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks));
        _fsCbufDirty = true;
    }

    const uint32_t gx = static_cast<uint32_t>(gridGroups.width);
    const uint32_t gy = static_cast<uint32_t>(gridGroups.height);
    const uint32_t gz = static_cast<uint32_t>(gridGroups.depth);
    const uint32_t otx = static_cast<uint32_t>(objTg.width ? objTg.width : 32u);
    const uint32_t oty = static_cast<uint32_t>(objTg.height ? objTg.height : 1u);
    const uint32_t otz = static_cast<uint32_t>(objTg.depth ? objTg.depth : 1u);
    const uint32_t mtx = static_cast<uint32_t>(meshTg.width ? meshTg.width : 32u);
    const uint32_t mty = static_cast<uint32_t>(meshTg.height ? meshTg.height : 1u);
    const uint32_t mtz = static_cast<uint32_t>(meshTg.depth ? meshTg.depth : 1u);

    auto bind = [&](NVMTLRootCbuf &root, const NVMTLStageHwCbufs *cbufs, uint32_t mask, uint64_t &va) {
        const NVMTLGpuSlabAlloc slab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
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
        if (_objCbuf.grid_groups[0] != gx ||
            _objCbuf.grid_groups[1] != gy ||
            _objCbuf.grid_groups[2] != gz ||
            _objCbuf.tg_threads[0] != otx ||
            _objCbuf.tg_threads[1] != oty ||
            _objCbuf.tg_threads[2] != otz ||
            _objCbuf.grid_threads[0] != gtx ||
            _objCbuf.grid_threads[1] != gty ||
            _objCbuf.grid_threads[2] != gtz) {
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
    return !pb->overflowed;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (!pipelineState || ![pipelineState isKindOfClass:[NVMTLRenderPipelineState class]]) {
        return;
    }
    NVMTLRenderPipelineState *newPipe = static_cast<NVMTLRenderPipelineState *>(pipelineState);
    if (newPipe == _pipeline && (newPipe.isMeshPipeline || _emittedHwPipe == newPipe.hwPipeline)) {
        return;
    }
    _pipeline = newPipe;
    [self trackRes:_pipeline.vertexShaderBuffer access:kNVMTLResAccessRead];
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
    if (!_hw3d.pipeline_is_mesh) {
        NVMTLRenderPipelineHW effPipe = *hwPipe;
        effPipe.opengl_mode |= _hw3d.pass_opengl_mode;
        if (nvmtl_emit_render_pipeline(_nvDevice.hwInfo, [self pushBufEnsureDwords:512u], &effPipe))
            _emittedHwPipe = hwPipe;
        else
            [self markEncodingError];
    }
    _vsStreamDirtyMask = 0x7fffffffu;

    [self syncCanonicalRasterState];
    const bool wantDsWriteDis = hwPipe->depth_stencil_write_disabled;
    if (_hw3d.ds_write_disabled != wantDsWriteDis) {
        _hw3d.ds_write_disabled = wantDsWriteDis;
        _dsDirty = true;
    }
}

- (void)setViewport:(MTLViewport)viewport {
    NVMTLViewport vp {viewport.originX,
                      viewport.originY,
                      viewport.width,
                      viewport.height,
                      viewport.znear,
                      viewport.zfar,
                      _hw3d.raster.opengl_mode};
    if ((_viewportValidMask & 1u) != 0u && memcmp(&_viewports[0], &vp, sizeof(vp)) == 0) {
        return;
    }
    _viewports[0] = vp;
    _viewportValidMask |= 1u;
    nvmtl_emit_viewport(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], 0u, &vp);
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count && i < 16u; ++i) {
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
        _viewports[i] = vp;
        _viewportValidMask |= bit;
        nvmtl_emit_viewport(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], static_cast<uint32_t>(i), &vp);
    }
}

- (void)setScissorRect:(MTLScissorRect)rect {
    NVMTLScissorRect sc {static_cast<uint32_t>(rect.x),
                         static_cast<uint32_t>(rect.y),
                         static_cast<uint32_t>(rect.width),
                         static_cast<uint32_t>(rect.height)};
    if ((_scissorValidMask & 1u) != 0u && memcmp(&_scissors[0], &sc, sizeof(sc)) == 0) {
        return;
    }
    _scissors[0] = sc;
    _scissorValidMask |= 1u;
    nvmtl_emit_scissor(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], 0u, &sc);
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count && i < 16u; ++i) {
        NVMTLScissorRect sc {static_cast<uint32_t>(scissorRects[i].x),
                             static_cast<uint32_t>(scissorRects[i].y),
                             static_cast<uint32_t>(scissorRects[i].width),
                             static_cast<uint32_t>(scissorRects[i].height)};
        const uint16_t bit = static_cast<uint16_t>(1u << i);
        if ((_scissorValidMask & bit) != 0u && memcmp(&_scissors[i], &sc, sizeof(sc)) == 0) {
            continue;
        }
        _scissors[i] = sc;
        _scissorValidMask |= bit;
        nvmtl_emit_scissor(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], static_cast<uint32_t>(i), &sc);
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
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    [self trackRes:buffer];
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    const bool prevBound = (_vsBufBaseVa[index] != 0u || _vsCbuf.buffer_sizes[index] != 0u);
    _vsBufBaseVa[index] = baseVa;
    _vsBufLen[index] = totalLen;

    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    if (_vsCbuf.buffers[index] != va || _vsCbuf.buffer_sizes[index] != len32 || (baseVa == 0u && prevBound)) {
        _vsCbuf.buffers[index] = va;
        _vsCbuf.buffer_sizes[index] = len32;
        _vsCbufDirty = true;
        _vsStreamDirtyMask |= (1u << index);
    }
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint64_t baseVa = _vsBufBaseVa[index];
    const uint64_t totalLen = _vsBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    if (_vsCbuf.buffers[index] != va || _vsCbuf.buffer_sizes[index] != len32) {
        _vsCbuf.buffers[index] = va;
        _vsCbuf.buffer_sizes[index] = len32;
        _vsCbufDirty = true;
        _vsStreamDirtyMask |= (1u << index);
    }
}

- (void)setVertexBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
                 offsets:(const NSUInteger *_Nonnull)offsets
               withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setVertexVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                        atBufferIndex:(NSUInteger)bufferIndex {
    id<MTLBuffer> backing =
        (functionTable && [functionTable isKindOfClass:[NVMTLVisibleFunctionTable class]])
            ? static_cast<id<MTLBuffer>>(static_cast<NVMTLVisibleFunctionTable *>(functionTable).backingBuffer)
            : nil;
    [self setVertexBuffer:backing offset:0u atIndex:bufferIndex];
}

- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                       withBufferRange:(NSRange)range {
    if (!functionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexVisibleFunctionTable:functionTables[i] atBufferIndex:range.location + i];
    }
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _vsBufBaseVa[index] = 0u;
    _vsBufLen[index] = 0u;
    const NSUInteger allocLen = (length + 255u) & ~static_cast<NSUInteger>(255u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:256u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _vsCbuf.buffers[index] = slab.gpuVa;
    _vsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _vsCbufDirty = true;
    _vsStreamDirtyMask |= (1u << index);
}

- (void)setVertexTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture];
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
    else if (sampler && _detachedResources.lastObject != sampler)
        [_detachedResources addObject:sampler];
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
    if (slot && _isDetached)
        _detFreeTscs.push_back(slot);
    else if (slot)
        [_cmdBuf deferFreeTscSlot:slot];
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
    [self trackRes:buffer];
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _fsBufBaseVa[index] = baseVa;
    _fsBufLen[index] = totalLen;

    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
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
    const uint64_t baseVa = _fsBufBaseVa[index];
    const uint64_t totalLen = _fsBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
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
    id<MTLBuffer> backing =
        (functionTable && [functionTable isKindOfClass:[NVMTLVisibleFunctionTable class]])
            ? static_cast<id<MTLBuffer>>(static_cast<NVMTLVisibleFunctionTable *>(functionTable).backingBuffer)
            : nil;
    [self setFragmentBuffer:backing offset:0u atIndex:bufferIndex];
}

- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                         withBufferRange:(NSRange)range {
    if (!functionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentVisibleFunctionTable:functionTables[i] atBufferIndex:range.location + i];
    }
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _fsBufBaseVa[index] = 0u;
    _fsBufLen[index] = 0u;
    const NSUInteger allocLen = (length + 255u) & ~static_cast<NSUInteger>(255u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:256u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _fsCbuf.buffers[index] = slab.gpuVa;
    _fsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _fsCbufDirty = true;
}

- (void)setFragmentTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture];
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
    if (![self flushDrawStateWithBaseVertex:static_cast<int32_t>(vertexStart)
                               baseInstance:static_cast<uint32_t>(baseInstance)]) {
        [self markEncodingError];
        return;
    }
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
    [self trackRes:indexBuffer access:kNVMTLResAccessRead];
    uint64_t idxVa = resolveBufferGpuVa(indexBuffer, indexBufferOffset);
    uint64_t idxSz =
        (indexBuffer && indexBuffer.length > indexBufferOffset) ? (indexBuffer.length - indexBufferOffset) : 0u;

    _hw3d.indexed_prim_restart_valid = true;
    _hw3d.indexed_prim_restart_index = (indexType == MTLIndexTypeUInt16) ? 0xffffu : 0xffffffffu;
    if (![self flushDrawStateWithBaseVertex:static_cast<int32_t>(baseVertex)
                               baseInstance:static_cast<uint32_t>(baseInstance)]) {
        [self markEncodingError];
        return;
    }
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
    [self trackRes:buffer];
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _objBufBaseVa[index] = baseVa;
    _objBufLen[index] = totalLen;
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _objCbuf.buffers[index] = va;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    _objCbufDirty = true;
}

- (void)setObjectBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint64_t baseVa = _objBufBaseVa[index];
    const uint64_t totalLen = _objBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _objCbuf.buffers[index] = va;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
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
    id<MTLBuffer> backing =
        (functionTable && [functionTable isKindOfClass:[NVMTLVisibleFunctionTable class]])
            ? static_cast<id<MTLBuffer>>(static_cast<NVMTLVisibleFunctionTable *>(functionTable).backingBuffer)
            : nil;
    [self setObjectBuffer:backing offset:0u atIndex:bufferIndex];
}

- (void)setObjectVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                       withBufferRange:(NSRange)range {
    if (!functionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setObjectVisibleFunctionTable:functionTables[i] atBufferIndex:range.location + i];
    }
}

- (void)setObjectBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _objBufBaseVa[index] = 0u;
    _objBufLen[index] = 0u;
    const NSUInteger allocLen = (length + 255u) & ~static_cast<NSUInteger>(255u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:256u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _objCbuf.buffers[index] = slab.gpuVa;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _objCbufDirty = true;
}

- (void)setObjectTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture];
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
    [self trackRes:buffer];
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _meshBufBaseVa[index] = baseVa;
    _meshBufLen[index] = totalLen;
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _meshCbuf.buffers[index] = va;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    _meshCbufDirty = true;
}

- (void)setMeshBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint64_t baseVa = _meshBufBaseVa[index];
    const uint64_t totalLen = _meshBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _meshCbuf.buffers[index] = va;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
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
    id<MTLBuffer> backing =
        (functionTable && [functionTable isKindOfClass:[NVMTLVisibleFunctionTable class]])
            ? static_cast<id<MTLBuffer>>(static_cast<NVMTLVisibleFunctionTable *>(functionTable).backingBuffer)
            : nil;
    [self setMeshBuffer:backing offset:0u atIndex:bufferIndex];
}

- (void)setMeshVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)functionTables
                     withBufferRange:(NSRange)range {
    if (!functionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setMeshVisibleFunctionTable:functionTables[i] atBufferIndex:range.location + i];
    }
}

- (void)setMeshBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _meshBufBaseVa[index] = 0u;
    _meshBufLen[index] = 0u;
    const NSUInteger allocLen = (length + 255u) & ~static_cast<NSUInteger>(255u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:256u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _meshCbuf.buffers[index] = slab.gpuVa;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _meshCbufDirty = true;
}

- (void)setMeshTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [self trackRes:texture];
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
                                  partial:false] ||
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
    const bool object = _pipeline.hasObjectShader;
    MTLSize first = object ? threadsPerObjectThreadgroup : threadsPerMeshThreadgroup;
    if (!first.width)
        first = [_pipeline defaultMeshGroup:object];
    const NSUInteger tw = first.width ? first.width : 32u;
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
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:2048u * count];
    if (!pb || !pb->base || pb->overflowed) {
        [self markEncodingError];
        return;
    }
    auto *begin = pb->cur;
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
                                      partial:partial] ||
            !nvmtl_emit_draw_mesh(_nvDevice.hwInfo,
                                  pb,
                                  static_cast<uint32_t>(run.width),
                                  static_cast<uint32_t>(run.height),
                                  static_cast<uint32_t>(run.depth))) {
            pb->cur = begin;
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
    // MME writes the first stage root. Neither its preceding nor its next draw may reuse that slab.
    const bool object = _pipeline.hasObjectShader;
    auto &dirty = object ? _objCbufDirty : _meshCbufDirty;
    dirty = true;
    if (![self flushMeshDrawStateWithGrid:MTLSizeMake(1u, 1u, 1u)
                              gridThreads:MTLSizeMake(0u, 0u, 0u)
                                    objTg:threadsPerObjectThreadgroup
                                   meshTg:threadsPerMeshThreadgroup
                                  partial:false] ||
        !nvmtl_emit_draw_mesh_indirect(
            _nvDevice.hwInfo, [self activePushBuf], indVa, _lastObjCbVa, (object ? _objCbuf : _meshCbuf).tg_threads)) {
        [self markEncodingError];
        return;
    }
    dirty = true;
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (bool)prepareIndirectDraw {
    // The macro writes base vertex and instance into the selected VS root.
    _vsCbufDirty = true;
    const bool ready = [self flushDrawStateWithBaseVertex:0 baseInstance:0u];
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
    if (![self prepareIndirectDraw] ||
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
    _hw3d.indexed_prim_restart_index = (indexType == MTLIndexTypeUInt16) ? 0xffffu : 0xffffffffu;
    if (![self prepareIndirectDraw] ||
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
    if (mode == MTLVisibilityResultModeDisabled || _visBufVa == 0u || offset + 8u > _visBufLen) {
        return;
    }
    nvmtl_emit_occlusion_begin(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u]);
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
    const uint32_t idx = _hw3d.prim_restart_override
                             ? _hw3d.prim_restart_override_index
                             : (_hw3d.indexed_prim_restart_valid ? _hw3d.indexed_prim_restart_index : 0xffffffffu);
    [self setPrimitiveRestartEnabled:enabled index:idx];
}

- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(uint32_t)index {
    _hw3d.prim_restart_override = true;
    _hw3d.prim_restart_override_enable = enabled ? true : false;
    _hw3d.prim_restart_override_index = index;
    [self syncCanonicalRasterState];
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
    if (colorAttachmentIndex < NVMTL_MAX_COLOR_TARGETS) {
        _colorStoreActions[colorAttachmentIndex] = storeAction;
    }
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    _depthStoreAction = storeAction;
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    _stencilStoreAction = storeAction;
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

- (void)setColorResolveTexture:(nullable id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       yInvert:(BOOL)yInvert
                       atIndex:(NSUInteger)index {
    if (index >= NVMTL_MAX_COLOR_TARGETS) {
        return;
    }
    NVMTLTexture *srcTex = _colorAttachTex[index];
    NVMTLTexture *resTex = static_cast<NVMTLTexture *>(texture);
    if (texture && (!srcTex ||
                    srcTex.sampleCount <= 1u ||
                    !validResolveTarget(texture, level, slice, depthPlane, _rpLayerCount) ||
                    !compatibleResolve(_nvDevice,
                                       srcTex,
                                       _colorAttachLevel[index],
                                       resTex,
                                       static_cast<uint32_t>(level + resTex.ticBaseLevel),
                                       false))) {
        if (_colorStoreActions[index] == MTLStoreActionUnknown) {
            NVMTLResolveOp invalid {};
            invalid.colorIndex = static_cast<uint32_t>(index);
            _resolveOps.push_back(invalid);
        } else if (storeActionWantsResolve(_colorStoreActions[index])) {
            [self markEncodingError];
        }
        return;
    }
    for (auto it = _resolveOps.begin(); it != _resolveOps.end();) {
        if (!it->isDepth && it->colorIndex == static_cast<uint32_t>(index)) {
            it = _resolveOps.erase(it);
        } else {
            ++it;
        }
    }
    if (!texture) {
        return;
    }
    [self trackRes:resTex access:kNVMTLResAccessWrite];
    if (!_resolveTexRefs) {
        _resolveTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_resolveTexRefs addObject:srcTex];
    [_resolveTexRefs addObject:resTex];
    NVMTLResolveOp op {};
    op.srcTex = srcTex;
    op.srcLevel = _colorAttachLevel[index];
    op.srcSlice = _colorAttachSlice[index];
    op.dstTex = resTex;
    op.dstLevel = static_cast<uint32_t>(level + resTex.ticBaseLevel);
    op.dstSlice = (resTex.textureType == MTLTextureType3D) ? static_cast<uint32_t>(depthPlane)
                                                           : static_cast<uint32_t>(slice + resTex.ticBaseSlice);
    op.sliceCount = _rpLayerCount ? _rpLayerCount : 1u;
    op.isDepth = false;
    op.yInvert = yInvert ? true : false;
    op.colorIndex = static_cast<uint32_t>(index);
    _resolveOps.push_back(op);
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
    NVMTLTexture *srcTex = _depthAttachTex;
    NVMTLTexture *resTex = static_cast<NVMTLTexture *>(texture);
    if (texture &&
        (!srcTex ||
         srcTex.sampleCount <= 1u ||
         !validResolveTarget(texture, level, slice, depthPlane, _rpLayerCount) ||
         !compatibleResolve(
             _nvDevice, srcTex, _depthAttachLevel, resTex, static_cast<uint32_t>(level + resTex.ticBaseLevel), true))) {
        if (_depthStoreAction == MTLStoreActionUnknown) {
            NVMTLResolveOp invalid {};
            invalid.isDepth = true;
            _resolveOps.push_back(invalid);
        } else if (storeActionWantsResolve(_depthStoreAction)) {
            [self markEncodingError];
        }
        return;
    }
    for (auto it = _resolveOps.begin(); it != _resolveOps.end();) {
        if (it->isDepth) {
            it = _resolveOps.erase(it);
        } else {
            ++it;
        }
    }
    if (!texture) {
        return;
    }
    [self trackRes:resTex access:kNVMTLResAccessWrite];
    if (!_resolveTexRefs) {
        _resolveTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_resolveTexRefs addObject:srcTex];
    [_resolveTexRefs addObject:resTex];
    NVMTLResolveOp op {};
    op.srcTex = srcTex;
    op.srcLevel = _depthAttachLevel;
    op.srcSlice = _depthAttachSlice;
    op.dstTex = resTex;
    op.dstLevel = static_cast<uint32_t>(level + resTex.ticBaseLevel);
    op.dstSlice = static_cast<uint32_t>(slice + resTex.ticBaseSlice);
    op.sliceCount = _rpLayerCount ? _rpLayerCount : 1u;
    op.isDepth = true;
    op.yInvert = yInvert ? true : false;
    op.depthFilter = _depthResolveFilter;
    _resolveOps.push_back(op);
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
    _hasStencilResolveTarget = texture != nil;
    (void)slice;
    (void)depthPlane;
    (void)level;
    (void)yInvert;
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
    (void)offset;
    (void)instanceStride;
    [_cmdBuf trackResource:buffer access:kNVMTLResAccessRead];
}

- (void)setTessellationFactorScale:(float)scale {
    (void)scale;
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance {
    (void)numberOfPatchControlPoints;
    (void)patchStart;
    (void)patchCount;
    (void)patchIndexBufferOffset;
    (void)instanceCount;
    (void)baseInstance;
    [_cmdBuf trackResource:patchIndexBuffer access:kNVMTLResAccessRead];
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
          patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
            indirectBuffer:(id<MTLBuffer>)indirectBuffer
      indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)numberOfPatchControlPoints;
    (void)patchIndexBufferOffset;
    (void)indirectBufferOffset;
    [_cmdBuf trackResource:patchIndexBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:indirectBuffer access:kNVMTLResAccessRead];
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
    (void)numberOfPatchControlPoints;
    (void)patchStart;
    (void)patchCount;
    (void)patchIndexBufferOffset;
    (void)controlPointIndexBufferOffset;
    (void)instanceCount;
    (void)baseInstance;
    [_cmdBuf trackResource:patchIndexBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:controlPointIndexBuffer access:kNVMTLResAccessRead];
}

- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                 patchIndexBuffer:(nullable id<MTLBuffer>)patchIndexBuffer
           patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
          controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
    controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                   indirectBuffer:(id<MTLBuffer>)indirectBuffer
             indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)numberOfPatchControlPoints;
    (void)patchIndexBufferOffset;
    (void)controlPointIndexBufferOffset;
    (void)indirectBufferOffset;
    [_cmdBuf trackResource:patchIndexBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:controlPointIndexBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:indirectBuffer access:kNVMTLResAccessRead];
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
    if (inheritPipe && !inheritBufs)
        icbPipe = [_pipeline icbNoHwCbufPipeline];
    const NVAirShaderResult *prepRes = [_nvDevice builtinIcbRenderPrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_ICB_RENDER_PREP_CS];
    if (!prepRes ||
        !prepSlice.valid ||
        !prepSlice.gpuVa ||
        !prepSlice.backingBuffer ||
        (inheritPipe && (!icbPipe.icbTemplateGpuVa ||
                         icbPipe.isMeshPipeline ||
                         (!inheritBufs && (icbPipe.vsHwCbufs->num_cbufs || icbPipe.fsHwCbufs->num_cbufs))))) {
        [self markEncodingError];
        return;
    }
    [self trackRes:icb access:kNVMTLResAccessRead];
    if (indirectRangeBuffer)
        [self trackRes:indirectRangeBuffer access:kNVMTLResAccessRead];
    [self trackRes:prepSlice.backingBuffer access:kNVMTLResAccessRead];
    uint32_t templateSlm = 0, templateCrs = 0;
    NSArray<NVMTLBuffer *> *resources = [_nvDevice renderTemplateResourcesWithSlm:&templateSlm crs:&templateCrs];
    if (!resources) {
        [self markEncodingError];
        return;
    }
    for (NVMTLBuffer *buffer in resources)
        [self trackRes:buffer access:kNVMTLResAccessRead];
    if (!inheritPipe)
        [self requireSlm:templateSlm crs:templateCrs];

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:2048u];
    if (!pb || !pb->base || pb->overflowed) {
        [self markEncodingError];
        return;
    }
    if (inheritPipe && _emittedHwPipe != icbPipe.hwPipeline) {
        [self trackRes:icbPipe.vertexShaderBuffer access:kNVMTLResAccessRead];
        [self trackRes:icbPipe.fragmentShaderBuffer access:kNVMTLResAccessRead];
        NVMTLRenderPipelineHW pipe = *icbPipe.hwPipeline;
        pipe.opengl_mode |= _hw3d.pass_opengl_mode;
        if (!nvmtl_emit_render_pipeline(_nvDevice.hwInfo, pb, &pipe)) {
            [self markEncodingError];
            return;
        }
        _emittedHwPipe = icbPipe.hwPipeline;
        _vsStreamDirtyMask = 0x7fffffffu;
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
    if (_dsDirty) {
        NVMTLDepthStencilStateHW dshw {};
        if (_depthStencil) {
            dshw = _depthStencil.hwState;
        } else {
            dshw.depth_compare = NVMTL_CMP_ALWAYS;
        }
        if (_hw3d.ds_write_disabled) {
            dshw.depth_write_enable = false;
            dshw.front.write_mask = 0u;
            dshw.back.write_mask = 0u;
        }
        if (!nvmtl_emit_depth_stencil_state(
                _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil)) {
            [self markEncodingError];
            return;
        }
        _dsDirty = false;
    }
    if (_vsStreamDirtyMask != 0u && inheritPipe) {
        const NVMTLRenderPipelineHW *hwPipe = _pipeline.hwPipeline;
        for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_STREAMS; ++i) {
            if ((_vsStreamDirtyMask & (1u << i)) == 0u) {
                continue;
            }
            const NVMTLVertexStreamLayoutHW &sl = hwPipe->vertex_streams[i];
            if (sl.enabled) {
                const bool bound = (_vsBufBaseVa[i] != 0u || _vsCbuf.buffer_sizes[i] != 0u);
                if (!nvmtl_emit_vertex_buffer(_nvDevice.hwInfo,
                                              pb,
                                              i,
                                              bound ? _vsCbuf.buffers[i] : 0ull,
                                              bound ? _vsCbuf.buffer_sizes[i] : 0u,
                                              sl.stride,
                                              sl.per_instance,
                                              sl.divisor)) {
                    [self markEncodingError];
                    return;
                }
            }
        }
        _vsStreamDirtyMask = 0u;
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

    NVMTLGpuSlabAlloc defVsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    NVMTLGpuSlabAlloc defFsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    NVMTLGpuSlabAlloc outPushSlab = [self allocTempBytes:totalPushBytes align:256u];
    NVMTLGpuSlabAlloc outVsPool = [self allocTempBytes:totalCbufBytes align:256u];
    NVMTLGpuSlabAlloc outFsPool = [self allocTempBytes:totalCbufBytes align:256u];
    NVMTLGpuSlabAlloc paramsSlab = [self allocTempBytes:sizeof(NVAirIcbRenderPrepParams) align:256u];
    NVMTLGpuSlabAlloc prepCbSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    NVMTLGpuSlabAlloc prepQmdSlab = [self allocTempBytes:qmdBytes align:256u];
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
        (prepQmdSlab.gpuVa & 255u)) {
        [self markEncodingError];
        return;
    }
    memcpy(defVsSlab.cpuPtr, &_vsCbuf, sizeof(_vsCbuf));
    memcpy(defFsSlab.cpuPtr, &_fsCbuf, sizeof(_fsCbuf));

    NVAirIcbRenderPrepParams params {};
    params.icb_va = icb.backingGpuVa;
    params.indirect_range_va = rangeVa;
    params.default_pipe_va = icbPipe ? icbPipe.icbTemplateGpuVa : 0ull;
    params.default_vs_cbuf_va = defVsSlab.gpuVa;
    params.default_fs_cbuf_va = defFsSlab.gpuVa;
    params.out_push_va = outPushSlab.gpuVa;
    params.out_vs_cbuf_pool_va = outVsPool.gpuVa;
    params.out_fs_cbuf_pool_va = outFsPool.gpuVa;
    params.range_start = static_cast<uint32_t>(directLocation);
    params.range_len = static_cast<uint32_t>(directLength);
    params.max_range = static_cast<uint32_t>(maxRange);
    params.max_icb_cmds = static_cast<uint32_t>(maxCmds);
    params.flags = (inheritPipe ? 1u : 0u) | (inheritBufs ? 2u : 0u);
    if (_hw3d.prim_restart_override)
        params.flags |= 4u;
    params.slot_push_dwords = slotPushDwords;
    nvmtl_icb_fill_render_hw_words(_nvDevice.hwInfo, &params);
    memcpy(paramsSlab.cpuPtr, &params, sizeof(params));

    NVMTLRootCbuf prepCb {};
    nvmtl_icb_render_draw_state(prepCb.base_draw);
    prepCb.base_draw[2] = !_hw3d.prim_restart_override || _hw3d.prim_restart_override_enable;
    prepCb.base_draw[3] = _hw3d.prim_restart_override_index;
    prepCb.buffers[0] = paramsSlab.gpuVa;
    prepCb.buffer_sizes[0] = sizeof(params);
    const uint32_t groupsX = static_cast<uint32_t>((maxRange + 31u) / 32u);
    prepCb.grid_groups[0] = groupsX;
    prepCb.grid_groups[1] = 1u;
    prepCb.grid_groups[2] = 1u;
    prepCb.grid_threads[0] = groupsX * 32u;
    prepCb.grid_threads[1] = 1u;
    prepCb.grid_threads[2] = 1u;
    prepCb.tg_threads[0] = 32u;
    prepCb.tg_threads[1] = 1u;
    prepCb.tg_threads[2] = 1u;
    memcpy(prepCbSlab.cpuPtr, &prepCb, sizeof(prepCb));

    NVAirQmdDesc prepQd {};
    prepQd.program_addr = prepSlice.gpuVa;
    prepQd.smem_size = prepRes->smem_size;
    prepQd.grid_size[0] = groupsX;
    prepQd.grid_size[1] = 1u;
    prepQd.grid_size[2] = 1u;
    prepQd.local_size[0] = 32u;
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
    constexpr uint32_t maxChunk = 0x100000u;
    const uint32_t chunkSlots = maxChunk / slotPushDwords;
    for (uint32_t offset = 0; offset < maxRange; offset += chunkSlots) {
        const uint32_t slots = std::min(chunkSlots, static_cast<uint32_t>(maxRange) - offset);
        [self appendIndirectPush:outPushSlab.gpuVa + uint64_t(offset) * slotPushDwords * 4u
                          dwords:slots * slotPushDwords
                        syncWait:offset == 0];
    }
    _vsCbufDirty = true;
    _fsCbufDirty = true;
    _rasterDirty = true;
    if (!inheritPipe)
        _emittedHwPipe = nullptr;
    if (!inheritPipe || !inheritBufs)
        _vsStreamDirtyMask = 0x7fffffffu;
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

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before {
    (void)scope;
    nvmtl_emit_render_stage_barrier(
        _nvDevice.hwInfo, [self pushBufEnsureDwords:16u], toHwRenderStageMask(after), toHwRenderStageMask(before));
}

- (void)memoryBarrierWithResources:(const id<MTLResource> _Nonnull *_Nonnull)resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before {
    if (resources) {
        for (NSUInteger i = 0u; i < count; ++i) {
            [self trackRes:resources[i]];
        }
    }
    nvmtl_emit_render_stage_barrier(
        _nvDevice.hwInfo, [self pushBufEnsureDwords:16u], toHwRenderStageMask(after), toHwRenderStageMask(before));
}

- (void)textureBarrier {
    nvmtl_emit_render_stage_barrier(
        _nvDevice.hwInfo, [self pushBufEnsureDwords:16u], NVMTL_STAGE_BIT_FRAGMENT, NVMTL_STAGE_BIT_FRAGMENT);
}

- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:32u];
    const uint32_t hwStages = toHwRenderStageMask(stages);
    if (fence && [fence isKindOfClass:[NVMTLFence class]]) {
        NVMTLFence *nvFence = static_cast<NVMTLFence *>(fence);
        const uint32_t sigVal = [nvFence advanceSignalValueForStages:toFenceRenderStages(stages)];
        if (nvFence.semGpuVa != 0u) {
            if (nvFence.semBackingBuffer) {
                [self trackRes:nvFence.semBackingBuffer access:kNVMTLResAccessWrite];
            }
            nvmtl_emit_fence_release(
                _nvDevice.hwInfo, pb, NVMTL_FENCE_ENGINE_GRAPHICS, hwStages, nvFence.semGpuVa, sigVal);
        }
    }
    nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, pb, hwStages, NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_FRAGMENT);
}

- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {
    emitStageScopedFenceWait(_cmdBuf,
                             _nvDevice.hwInfo,
                             [self pushBufEnsureDwords:32u],
                             fence,
                             NVMTL_FENCE_ENGINE_GRAPHICS,
                             toFenceRenderStages(stages));
}

- (void)endEncoding {
    [self flushActiveVisibilityQuery];
    if (_isDetached) {
        if (!_detachedEnded) {
            [self flushDetachedPushWithSync:NO];
            _detachedEnded = YES;
        }
        _pipeline = nil;
        _depthStencil = nil;
        return;
    }
    for (const NVMTLEndSampleOp &op : _endSampleOps) {
        uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
        nvmtl_emit_timestamp_3d(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
    }
    _endSampleOps.clear();
    if ((_hasStencilResolveTarget && storeActionWantsResolve(_stencilStoreAction)) ||
        !executeResolveOps(_nvDevice, _cmdBuf, _resolveOps, _colorStoreActions, _depthStoreAction)) {
        [_cmdBuf markPushBufferError];
    }
    _resolveOps.clear();
    [super endEncoding];
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        _colorAttachTex[i] = nil;
    }
    _depthAttachTex = nil;
    _pipeline = nil;
    _depthStencil = nil;
    [_resolveTexRefs removeAllObjects];
    _resolveTexRefs = nil;
    [_sampleBufRefs removeAllObjects];
    _sampleBufRefs = nil;
    _cmdBuf = nil;
}

@end

@implementation NVMTLParallelRenderCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    std::mutex _lock;
    NSMutableArray<NVMTLRenderCommandEncoder *> *_subEncoders;
    uint32_t _renderWidth;
    uint32_t _renderHeight;
    BOOL _hasDepth;
    BOOL _hasStencil;
    uint32_t _sampleLocs[4];
    bool _passOpenGLMode;
    bool _passPointCoordYFlip;
    id<MTLBuffer> _visBuffer;
    MTLStoreAction _colorStoreActions[NVMTL_MAX_COLOR_TARGETS];
    MTLStoreAction _depthStoreAction;
    MTLStoreAction _stencilStoreAction;
    bool _hasStencilResolveTarget;
    NSMutableArray *_resolveTexRefs;
    std::vector<NVMTLResolveOp> _resolveOps;
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
}

- (id)device {
    return _nvDevice;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                          renderPassDescriptor:(MTLRenderPassDescriptor *)descriptor {
    if (!commandBuffer || !descriptor) {
        return nil;
    }
    NVMTLRenderPassDesc rp {};
    if (!prepareRenderTargets(commandBuffer.nvDevice, descriptor, &rp)) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer renderPassDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _subEncoders = [[NSMutableArray alloc] initWithCapacity:4];
    _visBuffer = descriptor.visibilityResultBuffer;

    NSMutableArray *resolveRefs = nil;
    NSMutableArray *sampleRefs = nil;
    if (!prepareRenderPassOnCommandBuffer(_nvDevice,
                                          _cmdBuf,
                                          descriptor,
                                          &rp,
                                          _colorStoreActions,
                                          &_depthStoreAction,
                                          &_stencilStoreAction,
                                          &resolveRefs,
                                          &_resolveOps,
                                          &sampleRefs,
                                          &_endSampleOps)) {
        [super endEncoding];
        return nil;
    }
    _hasStencilResolveTarget = descriptor.stencilAttachment.resolveTexture != nil;
    _resolveTexRefs = resolveRefs;
    _sampleBufRefs = sampleRefs;
    _renderWidth = rp.render_width;
    _renderHeight = rp.render_height;
    _hasDepth = rp.depth_stencil.has_depth ? YES : NO;
    _hasStencil = rp.depth_stencil.has_stencil ? YES : NO;
    nvmtl_pack_sample_positions(&rp, _sampleLocs);
    readRenderPassOpenGLFlags(descriptor, &_passOpenGLMode, &_passPointCoordYFlip);
    // Flush render pass setup so sub-encoder GPFIFO chunks follow it in order.
    [_cmdBuf flushPushBufferToGpfifoWithSync:NO];
    return self;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoder {
    NVMTLRenderCommandEncoder *sub =
        [[NVMTLRenderCommandEncoder alloc] initDetachedWithDevice:_nvDevice
                                                      renderWidth:_renderWidth
                                                     renderHeight:_renderHeight
                                                         hasDepth:_hasDepth
                                                       hasStencil:_hasStencil
                                                 visibilityBuffer:_visBuffer
                                                       openGLMode:_passOpenGLMode ? YES : NO
                                                  pointCoordYFlip:_passPointCoordYFlip ? YES : NO
                                                  sampleLocations:_sampleLocs];
    if (!sub) {
        return nil;
    }
    std::lock_guard<std::mutex> guard(_lock);
    [_subEncoders addObject:sub];
    return static_cast<id<MTLRenderCommandEncoder>>(sub);
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    std::lock_guard<std::mutex> guard(_lock);
    if (colorAttachmentIndex < NVMTL_MAX_COLOR_TARGETS) {
        _colorStoreActions[colorAttachmentIndex] = storeAction;
    }
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    std::lock_guard<std::mutex> guard(_lock);
    _depthStoreAction = storeAction;
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    std::lock_guard<std::mutex> guard(_lock);
    _stencilStoreAction = storeAction;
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
    {
        std::lock_guard<std::mutex> guard(_lock);
        subs = _subEncoders;
        _subEncoders = nil;
    }
    for (NVMTLRenderCommandEncoder *sub in subs) {
        [sub mergeIntoCommandBuffer:_cmdBuf];
    }
    [subs removeAllObjects];
    subs = nil;
    for (const NVMTLEndSampleOp &op : _endSampleOps) {
        uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
        nvmtl_emit_timestamp_3d(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
    }
    _endSampleOps.clear();
    if ((_hasStencilResolveTarget && storeActionWantsResolve(_stencilStoreAction)) ||
        !executeResolveOps(_nvDevice, _cmdBuf, _resolveOps, _colorStoreActions, _depthStoreAction)) {
        [_cmdBuf markPushBufferError];
    }
    _resolveOps.clear();
    [super endEncoding];
    _visBuffer = nil;
    [_resolveTexRefs removeAllObjects];
    _resolveTexRefs = nil;
    [_sampleBufRefs removeAllObjects];
    _sampleBufRefs = nil;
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
    if (threads == 0u || threads > 1024u || mask >> NV_ROOT_CBUF_MAX_TG_BUFFERS) {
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

@implementation NVMTLComputeCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    NVMTLComputePipelineState *_pipeline;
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
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
}

- (MTLDispatchType)dispatchType {
    return _dispatchType;
}

- (void)resetHazardTracking {
    [_cmdBuf resetComputeHazardState];
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                  dispatchType:(MTLDispatchType)dispatchType {
    if (!commandBuffer) {
        return nil;
    }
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
    return self;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(nullable MTLComputePassDescriptor *)descriptor {
    MTLDispatchType dt = descriptor ? descriptor.dispatchType : MTLDispatchTypeSerial;
    self = [self initWithCommandBuffer:commandBuffer dispatchType:dt];
    if (!self) {
        return nil;
    }
    if (descriptor && [descriptor respondsToSelector:@selector(sampleBufferAttachments)]) {
        MTLComputePassSampleBufferAttachmentDescriptorArray *sba = descriptor.sampleBufferAttachments;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLComputePassSampleBufferAttachmentDescriptor *sa = sba[i];
            if (!sa || !sa.sampleBuffer || ![sa.sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
                continue;
            }
            NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sa.sampleBuffer);
            [_cmdBuf trackResource:csb];
            if (!_sampleBufRefs) {
                _sampleBufRefs = [[NSMutableArray alloc] initWithCapacity:4];
            }
            [_sampleBufRefs addObject:csb];
            if (sa.startOfEncoderSampleIndex != MTLCounterDontSample &&
                sa.startOfEncoderSampleIndex < csb.sampleCount) {
                uint64_t va = csb.backingGpuVa + static_cast<uint64_t>(sa.startOfEncoderSampleIndex) * 16ull;
                nvmtl_emit_timestamp_compute(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
            }
            if (sa.endOfEncoderSampleIndex != MTLCounterDontSample && sa.endOfEncoderSampleIndex < csb.sampleCount) {
                NVMTLEndSampleOp op {csb, static_cast<uint32_t>(sa.endOfEncoderSampleIndex)};
                _endSampleOps.push_back(op);
            }
        }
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
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _csBufObjs[index] = buffer;
    if (buffer) {
        _boundBufMask |= (1u << index);
    } else {
        _boundBufMask &= ~(1u << index);
    }
    const uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    const uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _csBufBaseVa[index] = baseVa;
    _csBufLen[index] = totalLen;

    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _cbuf.buffers[index] = va;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    const uint64_t baseVa = _csBufBaseVa[index];
    const uint64_t totalLen = _csBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    _cbuf.buffers[index] = va;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)bufferIndex {
    id<MTLBuffer> backing =
        (visibleFunctionTable && [visibleFunctionTable isKindOfClass:[NVMTLVisibleFunctionTable class]])
            ? static_cast<id<MTLBuffer>>(static_cast<NVMTLVisibleFunctionTable *>(visibleFunctionTable).backingBuffer)
            : nil;
    [self setBuffer:backing offset:0u atIndex:bufferIndex];
}

- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> _Nullable *_Nonnull)visibleFunctionTables
                 withBufferRange:(NSRange)range {
    if (!visibleFunctionTables) {
        return;
    }
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVisibleFunctionTable:visibleFunctionTables[i] atBufferIndex:range.location + i];
    }
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (length > UINT32_MAX) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    _csBufObjs[index] = nil;
    _boundBufMask &= ~(1u << index);
    _csBufBaseVa[index] = 0u;
    _csBufLen[index] = 0u;
    const NSUInteger allocLen = (length + 255u) & ~static_cast<NSUInteger>(255u);
    NVMTLGpuSlabAlloc slab = [_cmdBuf allocTransientBytes:allocLen align:256u];
    if (!slab.valid || !slab.cpuPtr || !slab.gpuVa || slab.size < length) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _cbuf.buffers[index] = slab.gpuVa;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
}

- (void)populateHwCbufsOnQmd:(NVAirQmdDesc *)qd forResult:(const NVAirShaderResult *)res pushBuf:(NVMTLPushBuf *)pb {
    if (!qd || !res || res->reflection.num_hw_cbufs == 0u) {
        return;
    }
    const uint32_t n = res->reflection.num_hw_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : res->reflection.num_hw_cbufs;
    bool didCopy = false;
    auto allocate = [&](uint32_t bytes) { return [_cmdBuf allocTransientBytes:bytes align:256u]; };
    for (uint32_t k = 0u; k < n && qd->num_cbufs < 8u; ++k) {
        const uint32_t slot = res->reflection.hw_cbuf_slots[k];
        const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
        const NVMTLCbufBinding binding = resolveHwCbuf(_nvDevice, pb, _cbuf, slot, req, allocate, didCopy);
        const uint32_t dstIdx = qd->num_cbufs++;
        qd->cbufs[dstIdx].index = 1u + k;
        qd->cbufs[dstIdx].size = binding.size;
        qd->cbufs[dstIdx].addr = binding.va;
    }
    if (didCopy && pb) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, false, false, true);
    }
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

- (void)dispatchGridGroups:(MTLSize)groups gridThreads:(MTLSize)gridThreads threadsPerGroup:(MTLSize)threadsPerGroup {
    if (_invalidBindings || !groups.width || !groups.height || !groups.depth) {
        return;
    }
    const auto *base = _pipeline.airResult;
    const uint32_t requested =
        nvair_workgroup_threads(threadsPerGroup.width, threadsPerGroup.height, threadsPerGroup.depth);
    if (!base ||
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
    const uint32_t numBindings = summary->numBindings;
    const bool hasIndirectArgBuf = summary->hasIndirectArgBuf;

    NVMTLVaRange curReadBufs[NV_ROOT_CBUF_MAX_BUFFERS];
    NVMTLVaRange curWriteBufs[NV_ROOT_CBUF_MAX_BUFFERS];
    NVMTLVaRange curReadTexs[NV_ROOT_CBUF_MAX_TEXTURES];
    NVMTLVaRange curWriteTexs[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t nCurReadBufs = 0u;
    uint32_t nCurWriteBufs = 0u;
    uint32_t nCurReadTexs = 0u;
    uint32_t nCurWriteTexs = 0u;
    // Fail closed when bindings are absent, explicit tracking overflowed, or indirect argument buffers may alias.
    bool thisUnknownWrite = (numBindings == 0u || _explicitUnknownWrite || hasIndirectArgBuf);
    bool thisWroteTex = !_explicitWriteTexRanges.empty();
    bool hasWritableMsaaTex = false;

    uint32_t bmask = (numBindings == 0u) ? _boundBufMask : (_boundBufMask & summary->activeBufMask);
    while (bmask != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bmask));
        bmask &= bmask - 1u;
        id<MTLBuffer> buf = _csBufObjs[i];
        if (!buf) {
            continue;
        }
        const uint32_t acc = (numBindings == 0u) ? kNVMTLResAccessReadWrite : summary->bufAcc[i];
        [_cmdBuf trackResource:buf access:acc];
        uint64_t va = _cbuf.buffers[i];
        uint64_t sz = _cbuf.buffer_sizes[i];
        if (va != 0u && sz > 0u) {
            NVMTLVaRange r {va, va + sz};
            if (acc & kNVMTLResAccessWrite)
                curWriteBufs[nCurWriteBufs++] = r;
            if (acc & kNVMTLResAccessRead)
                curReadBufs[nCurReadBufs++] = r;
        }
    }
    for (uint32_t word = 0u; word < 2u; ++word) {
        uint64_t tmask =
            (numBindings == 0u) ? _boundTexMask[word] : (_boundTexMask[word] & summary->activeTexMask[word]);
        while (tmask != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(tmask));
            tmask &= tmask - 1ull;
            const uint32_t i = (word << 6) | bit;
            id<MTLTexture> tex = _csTexObjs[i];
            if (!tex) {
                continue;
            }
            const uint32_t acc = (numBindings == 0u) ? kNVMTLResAccessReadWrite : summary->texAcc[i];
            [_cmdBuf trackResource:tex access:acc];
            if ([tex isKindOfClass:sClsTex]) {
                NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(tex);
                const NVMTLTextureLayout *layout = nvTex.hwLayout;
                if ((acc & kNVMTLResAccessWrite) != 0u && layout && layout->sample_count > 1u) {
                    hasWritableMsaaTex = true;
                }
                uint64_t va = nvTex.textureGpuVa;
                uint64_t sz = (layout && layout->size_bytes > 0u) ? layout->size_bytes : 4096u;
                if (va != 0u) {
                    NVMTLVaRange r {va, va + sz};
                    if (acc & kNVMTLResAccessWrite) {
                        curWriteTexs[nCurWriteTexs++] = r;
                        thisWroteTex = true;
                    }
                    if (acc & kNVMTLResAccessRead) {
                        curReadTexs[nCurReadTexs++] = r;
                    }
                }
            } else if (acc & kNVMTLResAccessWrite) {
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
    const uint32_t stride = (qmdBytes + 255u) & ~255u;
    NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE * count align:256u];
    NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:stride * (count - 1u) + qmdBytes align:256u];
    if (!cbSlab.valid || !cbSlab.cpuPtr || !cbSlab.gpuVa || !qmdSlab.valid || !qmdSlab.cpuPtr || !qmdSlab.gpuVa) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    // Assemble all roots in cached memory. The transient slab can be write-combined BAR1.
    NVMTLRootCbuf adjusted;
    NVMTLRootCbuf &root = hasWritableMsaaTex ? adjusted : _cbuf;
    if (__builtin_expect(hasWritableMsaaTex, 0)) {
        adjusted = _cbuf;
        for (uint32_t word = 0u; word < 2u; ++word) {
            uint64_t tmask =
                (numBindings == 0u) ? _boundTexMask[word] : (_boundTexMask[word] & summary->activeTexMask[word]);
            while (tmask != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(tmask));
                tmask &= tmask - 1ull;
                const uint32_t i = (word << 6) | bit;
                const uint32_t acc = (numBindings == 0u) ? kNVMTLResAccessReadWrite : summary->texAcc[i];
                if ((acc & kNVMTLResAccessWrite) != 0u && _csTexObjs[i] && [_csTexObjs[i] isKindOfClass:sClsTex]) {
                    NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(_csTexObjs[i]);
                    if (nvTex.hwLayout && nvTex.hwLayout->sample_count > 1u) {
                        root.textures[i] = nvTex.storageTextureHandle;
                    }
                }
            }
        }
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
            eff = 256u;
        }
        if (eff > NV_HW_CBUF_MAX_BYTES) {
            eff = NV_HW_CBUF_MAX_BYTES;
        }
        curHwCbufs[nCurHwCbufs++] = NVMTLVaRange {va, va + static_cast<uint64_t>(eff)};
    }

    NVMTLComputeHazardState *hz = [_cmdBuf computeHazardState];
    [_cmdBuf recordSlmForBytesPerLane:res->slm_size crsBytesPerWarp:res->crs_size];
    const bool hwCbufDirty =
        (nCurHwCbufs > 0u) && (hz->dirtyConstUnknown || hz->dirtyConstBufRanges.overlapsSpan(curHwCbufs, nCurHwCbufs));
    if (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) {
        bool bufHazard = hz->writtenBufRanges.overlapsSpan(curReadBufs, nCurReadBufs) ||
                         hz->writtenBufRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
                         hz->readBufRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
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
        bool needBarrier = hz->anyUnknownWrite || thisUnknownWrite || bufHazard || texHazard || crossHazard;
        if (needBarrier) {
            bool invTex = texHazard || crossHazard || hz->wroteAnyTex || hz->anyUnknownWrite || thisUnknownWrite;
            bool invConst = hwCbufDirty || hz->anyUnknownWrite || thisUnknownWrite;
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, invTex, invConst);
            hz->resetAfterBarrier(invConst);
        } else if (hwCbufDirty) {
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, false, false, true);
            hz->dirtyConstBufRanges.clear();
            hz->dirtyConstUnknown = false;
        }
    } else if (hwCbufDirty) {
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, false, false, false, true);
        hz->dirtyConstBufRanges.clear();
        hz->dirtyConstUnknown = false;
    }

    NVAirQmdDesc qd {};
    qd.program_addr = slice.gpuVa;
    qd.smem_size = smemCursor;
    qd.num_cbufs = 1u;
    qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    [self populateHwCbufsOnQmd:&qd forResult:res pushBuf:pb];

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
    if (!_pipeline ||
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
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_TEXTURES; ++i) {
        if (_csTexObjs[i])
            [_cmdBuf trackResource:_csTexObjs[i] access:kNVMTLResAccessReadWrite];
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

    NVMTLGpuSlabAlloc targetCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    NVMTLGpuSlabAlloc targetQmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:256u];
    NVMTLGpuSlabAlloc prepCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    NVMTLGpuSlabAlloc prepQmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:256u];
    NVMTLGpuSlabAlloc outPushSlab = [_cmdBuf allocTransientBytes:(4u * sizeof(uint32_t)) align:256u];
    if (!targetCbSlab.valid ||
        !targetCbSlab.cpuPtr ||
        !targetQmdSlab.valid ||
        !targetQmdSlab.cpuPtr ||
        !prepCbSlab.valid ||
        !prepCbSlab.cpuPtr ||
        !prepQmdSlab.valid ||
        !prepQmdSlab.cpuPtr ||
        !outPushSlab.valid ||
        !outPushSlab.cpuPtr) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    memcpy(targetCbSlab.cpuPtr, &_cbuf, sizeof(_cbuf));

    uint32_t reqSlm = (res->slm_size > prepRes->slm_size) ? res->slm_size : prepRes->slm_size;
    uint32_t reqCrs = (res->crs_size > prepRes->crs_size) ? res->crs_size : prepRes->crs_size;
    NVMTLComputeHazardState *hz = [_cmdBuf computeHazardState];
    [_cmdBuf recordSlmForBytesPerLane:reqSlm crsBytesPerWarp:reqCrs];
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:(res->reflection.num_hw_cbufs > 0u) ? 192u : 64u];
    if (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
        [self resetHazardTracking];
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
    [self populateHwCbufsOnQmd:&targetQd forResult:res pushBuf:pb];
    if (nvair_fill_qmd(_nvDevice.airCompiler, res, &targetQd, targetQmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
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
    prepCb.tg_threads[3] = static_cast<uint32_t>(targetQmdSlab.gpuVa >> 8);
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

    nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, prepQmdSlab.gpuVa);
    nvmtl_emit_indirect_push_barrier(_nvDevice.hwInfo, pb);
    [_cmdBuf appendIndirectPushGpuVa:outPushSlab.gpuVa dwordCount:4u syncWait:YES];
    hz->hasDispatched = true;
    hz->anyUnknownWrite = true;
    hz->dirtyConstUnknown = true;
}

- (void)setStageInRegion:(MTLRegion)region {
    (void)region;
}

- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                      indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)indirectBufferOffset;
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
    const uint64_t defaultPipeline = inheritPipe ? _pipeline.icbTemplateGpuVa : 0u;
    const uint32_t boxShift =
        (icb.icbDescriptor.commandTypes & MTLIndirectCommandTypeConcurrentDispatchThreads) ? 3u : 0u;
    const uint64_t rangeVa = indirectRangeBuffer ? resolveBufferGpuVa(indirectRangeBuffer, indirectBufferOffset) : 0u;
    const NVAirShaderResult *prepRes = [_nvDevice builtinIcbComputePrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_ICB_COMPUTE_PREP_CS];
    if (!prepRes ||
        !prepSlice.valid ||
        (inheritPipe && !defaultPipeline) ||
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
    const uint32_t qmdStride = (qmdBytes > 256u) ? 512u : 256u;
    const size_t totalPushDwords = boxes * NV_ICB_COMPUTE_PUSH_DWORDS;
    const size_t totalPushBytes = totalPushDwords * sizeof(uint32_t);
    const size_t totalQmdBytes = boxes * qmdStride;
    const size_t totalCbufBytes = boxes * NV_ROOT_CBUF_TOTAL_SIZE;

    NVMTLGpuSlabAlloc defCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    NVMTLGpuSlabAlloc outPushSlab = [_cmdBuf allocTransientBytes:totalPushBytes align:256u];
    NVMTLGpuSlabAlloc outQmdPool = [_cmdBuf allocTransientBytes:totalQmdBytes align:256u];
    NVMTLGpuSlabAlloc outCbPool = [_cmdBuf allocTransientBytes:totalCbufBytes align:256u];
    NVMTLGpuSlabAlloc paramsSlab = [_cmdBuf allocTransientBytes:sizeof(NVAirIcbComputePrepParams) align:256u];
    NVMTLGpuSlabAlloc prepCbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    NVMTLGpuSlabAlloc prepQmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:256u];
    if (!defCbSlab.valid ||
        !outPushSlab.valid ||
        !outQmdPool.valid ||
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
    params.default_qmd_va = defaultPipeline;
    params.box_shift = boxShift;
    params.default_cbuf_va = defCbSlab.gpuVa;
    params.out_push_va = outPushSlab.gpuVa;
    params.out_qmd_pool_va = outQmdPool.gpuVa;
    params.out_cbuf_pool_va = outCbPool.gpuVa;
    params.range_start = static_cast<uint32_t>(directLocation);
    params.range_len = static_cast<uint32_t>(directLength);
    params.max_range = static_cast<uint32_t>(maxRange);
    params.max_icb_cmds = static_cast<uint32_t>(maxCmds);
    params.flags =
        (inheritPipe ? 1u : 0u) | (inheritBufs ? 2u : 0u) | ((_dispatchType == MTLDispatchTypeSerial) ? 4u : 0u);
    params.qmd_stride = qmdStride;
    nvmtl_icb_fill_compute_hw_words(_nvDevice.hwInfo, &params);
    memcpy(paramsSlab.cpuPtr, &params, sizeof(params));

    NVMTLRootCbuf prepCb {};
    prepCb.buffers[0] = paramsSlab.gpuVa;
    prepCb.buffer_sizes[0] = sizeof(params);
    const uint32_t groupsX = static_cast<uint32_t>((boxes + 31u) / 32u);
    prepCb.grid_groups[0] = groupsX;
    prepCb.grid_groups[1] = 1u;
    prepCb.grid_groups[2] = 1u;
    prepCb.grid_threads[0] = groupsX * 32u;
    prepCb.grid_threads[1] = 1u;
    prepCb.grid_threads[2] = 1u;
    prepCb.tg_threads[0] = 32u;
    prepCb.tg_threads[1] = 1u;
    prepCb.tg_threads[2] = 1u;
    memcpy(prepCbSlab.cpuPtr, &prepCb, sizeof(prepCb));

    NVAirQmdDesc prepQd {};
    prepQd.program_addr = prepSlice.gpuVa;
    prepQd.smem_size = prepRes->smem_size;
    prepQd.grid_size[0] = groupsX;
    prepQd.grid_size[1] = 1u;
    prepQd.grid_size[2] = 1u;
    prepQd.local_size[0] = 32u;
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
    if (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
        [self resetHazardTracking];
    }
    nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, prepQmdSlab.gpuVa);
    nvmtl_emit_indirect_push_barrier(_nvDevice.hwInfo, pb);
    [_cmdBuf appendIndirectPushGpuVa:outPushSlab.gpuVa dwordCount:static_cast<uint32_t>(totalPushDwords) syncWait:YES];
    hz->hasDispatched = true;
    hz->anyUnknownWrite = true;
    hz->dirtyConstUnknown = true;
}

- (void)recordExplicitResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (!resource) {
        return;
    }
    const bool isWrite = (usage & MTLResourceUsageWrite) != 0u;
    const bool isRead = ((usage & (MTLResourceUsageRead | static_cast<MTLResourceUsage>(1u << 2))) != 0u) || !isWrite;
    if ([resource isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(resource);
        if (icb.backingBuffer) {
            [self recordExplicitResource:static_cast<id<MTLResource>>(icb.backingBuffer) usage:usage];
            return;
        }
    }
    if ([resource isKindOfClass:[NVMTLBuffer class]]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(resource);
        uint64_t va = [buf gpuAddress];
        uint64_t sz = static_cast<uint64_t>([buf length]);
        if (va != 0u && sz > 0u) {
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
        uint64_t sz = (tex.hwLayout && tex.hwLayout->size_bytes > 0u) ? tex.hwLayout->size_bytes : 4096u;
        if (va != 0u) {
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
        if (va != 0u && sz > 0u) {
            NVMTLVaRange r {va, va + sz};
            if (!_explicitReadBufRanges.appendUnique(&r, 1u) || !_explicitWriteBufRanges.appendUnique(&r, 1u)) {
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

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    nvmtl_emit_compute_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u]);
    [self resetHazardTracking];
}

- (void)memoryBarrierWithResources:(const id<MTLResource> _Nonnull *_Nonnull)resources count:(NSUInteger)count {
    for (NSUInteger i = 0u; i < count; ++i) {
        [_cmdBuf trackResource:resources[i]];
    }
    nvmtl_emit_compute_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u]);
    [self resetHazardTracking];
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
    nvmtl_emit_timestamp_compute(
        _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], reportVa, barrier ? true : false);
}

- (void)updateFence:(id<MTLFence>)fence {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    if (fence && [fence isKindOfClass:[NVMTLFence class]]) {
        NVMTLFence *nvFence = static_cast<NVMTLFence *>(fence);
        const uint32_t sigVal = [nvFence advanceSignalValueForStages:kNVMTLFenceStageCompute];
        if (nvFence.semGpuVa != 0u) {
            if (nvFence.semBackingBuffer) {
                [_cmdBuf trackResource:nvFence.semBackingBuffer access:kNVMTLResAccessWrite];
            }
            nvmtl_emit_fence_release(_nvDevice.hwInfo, pb, NVMTL_FENCE_ENGINE_COMPUTE, 0u, nvFence.semGpuVa, sigVal);
        }
    }
    nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    [self resetHazardTracking];
}

- (void)waitForFence:(id<MTLFence>)fence {
    if (emitStageScopedFenceWait(_cmdBuf,
                                 _nvDevice.hwInfo,
                                 [_cmdBuf ensurePushSpaceDwords:32u],
                                 fence,
                                 NVMTL_FENCE_ENGINE_COMPUTE,
                                 kNVMTLFenceStageCompute)) {
        [self resetHazardTracking];
    }
}

- (void)enableNullBufferBinds:(BOOL)enable {
    _nullBufferBindsEnabled = enable ? true : false;
    if (_nullBufferBindsEnabled) {
        initRootCbufNullBuffers(_cbuf, _nvDevice.zeroPageGpuVa);
    }
}

- (void)endEncoding {
    for (const NVMTLEndSampleOp &op : _endSampleOps) {
        uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
        nvmtl_emit_timestamp_compute(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
    }
    _endSampleOps.clear();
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
    [super endEncoding];
    _pipeline = nil;
    [_sampleBufRefs removeAllObjects];
    _sampleBufRefs = nil;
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
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer {
    return [self initWithCommandBuffer:commandBuffer descriptor:nil];
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(nullable MTLBlitPassDescriptor *)descriptor {
    if (!commandBuffer) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer];
    if (!self) {
        return nil;
    }
    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _lastEngine = NVMTLBlitLastEngine::None;
    if (descriptor && [descriptor respondsToSelector:@selector(sampleBufferAttachments)]) {
        MTLBlitPassSampleBufferAttachmentDescriptorArray *sba = descriptor.sampleBufferAttachments;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLBlitPassSampleBufferAttachmentDescriptor *sa = sba[i];
            if (!sa || !sa.sampleBuffer || ![sa.sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
                continue;
            }
            NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(sa.sampleBuffer);
            [_cmdBuf trackResource:csb];
            if (!_sampleBufRefs) {
                _sampleBufRefs = [[NSMutableArray alloc] initWithCapacity:4];
            }
            [_sampleBufRefs addObject:csb];
            if (sa.startOfEncoderSampleIndex != MTLCounterDontSample &&
                sa.startOfEncoderSampleIndex < csb.sampleCount) {
                uint64_t va = csb.backingGpuVa + static_cast<uint64_t>(sa.startOfEncoderSampleIndex) * 16ull;
                nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
            }
            if (sa.endOfEncoderSampleIndex != MTLCounterDontSample && sa.endOfEncoderSampleIndex < csb.sampleCount) {
                NVMTLEndSampleOp op {csb, static_cast<uint32_t>(sa.endOfEncoderSampleIndex)};
                _endSampleOps.push_back(op);
            }
        }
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

- (void)prepareForComputeOpOnPushBuf:(NVMTLPushBuf *)pb {
    if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Copy) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    }
}

- (BOOL)emitComputeBufferCopySrcVa:(uint64_t)srcVa dstVa:(uint64_t)dstVa bytes:(uint64_t)bytes {
    const NVAirShaderResult *res = [_nvDevice builtinBufferCopyResult];
    NVMTLShaderCodeSlice slice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_BUFFER_COPY_CS];
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    if (!res || !slice.valid || qmdBytes == 0u) {
        return NO;
    }
    [_cmdBuf markUsedNonCopyEngine];
    [_cmdBuf trackResource:slice.backingBuffer access:kNVMTLResAccessRead];
    [_cmdBuf recordSlmForBytesPerLane:res->slm_size crsBytesPerWarp:res->crs_size];

    static constexpr uint64_t kMaxChunkBytes = 1ull << 30;
    BOOL firstChunk = YES;
    uint64_t rem = bytes;
    while (rem >= 16ull) {
        uint64_t chunk = (rem > kMaxChunkBytes) ? kMaxChunkBytes : (rem & ~15ull);
        uint32_t vec4Count = static_cast<uint32_t>(chunk >> 4);
        uint32_t groups = (vec4Count + 255u) >> 8;

        NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:256u];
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
        cb.tg_threads[0] = 256u;
        cb.tg_threads[1] = 1u;
        cb.tg_threads[2] = 1u;
        memcpy(cbSlab.cpuPtr, &cb, sizeof(cb));

        NVAirQmdDesc qd {};
        qd.program_addr = slice.gpuVa;
        qd.smem_size = res->smem_size;
        qd.grid_size[0] = groups;
        qd.grid_size[1] = 1u;
        qd.grid_size[2] = 1u;
        qd.local_size[0] = 256u;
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
        if (firstChunk) {
            [self prepareForComputeOpOnPushBuf:pb];
            firstChunk = NO;
        }
        nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, qmdSlab.gpuVa);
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
    [_cmdBuf markUsedNonCopyEngine];
    [_cmdBuf trackResource:slice.backingBuffer access:kNVMTLResAccessRead];
    [_cmdBuf recordSlmForBytesPerLane:res->slm_size crsBytesPerWarp:res->crs_size];

    static constexpr uint64_t kMaxChunkBytes = 1ull << 30;
    BOOL firstChunk = YES;
    uint64_t rem = bytes;
    while (rem >= 16ull) {
        uint64_t chunk = (rem > kMaxChunkBytes) ? kMaxChunkBytes : (rem & ~15ull);
        uint32_t vec4Count = static_cast<uint32_t>(chunk >> 4);
        uint32_t groups = (vec4Count + 255u) >> 8;

        NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:256u];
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
        cb.tg_threads[0] = 256u;
        cb.tg_threads[1] = 1u;
        cb.tg_threads[2] = 1u;
        memcpy(cbSlab.cpuPtr, &cb, sizeof(cb));

        NVAirQmdDesc qd {};
        qd.program_addr = slice.gpuVa;
        qd.smem_size = res->smem_size;
        qd.grid_size[0] = groups;
        qd.grid_size[1] = 1u;
        qd.grid_size[2] = 1u;
        qd.local_size[0] = 256u;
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
        if (firstChunk) {
            [self prepareForComputeOpOnPushBuf:pb];
            firstChunk = NO;
        }
        nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, qmdSlab.gpuVa);
        _lastEngine = NVMTLBlitLastEngine::Compute;

        dstVa += chunk;
        rem -= chunk;
    }
    return YES;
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

    // Saturate VRAM bandwidth on large VRAM-to-VRAM copies via compute; single-PCE copy engine bottlenecks VRAM.
    static constexpr NSUInteger kComputeBlitThreshold = 65536u;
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
        if ([self emitComputeBufferCopySrcVa:srcVa dstVa:dstVa bytes:vecBytes]) {
            if (tailBytes > 0ull) {
                NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:64u];
                [self prepareForCopyOpOnPushBuf:pb];
                nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, srcVa + vecBytes, dstVa + vecBytes, tailBytes);
                _lastEngine = NVMTLBlitLastEngine::Copy;
            }
            return;
        }
    }

    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:64u];
    [self prepareForCopyOpOnPushBuf:pb];
    nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, srcVa, dstVa, sz64);
    _lastEngine = NVMTLBlitLastEngine::Copy;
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

    static constexpr NSUInteger kComputeBlitThreshold = 65536u;
    const uint64_t sz64 = static_cast<uint64_t>(range.length);
    [_cmdBuf addBlitBytes:sz64];
    const BOOL dstInVram =
        ([buffer isKindOfClass:[NVMTLBuffer class]] && static_cast<NVMTLBuffer *>(buffer).isVramBacked);
    const BOOL allowComputeBlit = !_cmdBuf.nvQueue.isAsyncCopyQueue;
    if (allowComputeBlit && dstInVram && range.length >= kComputeBlitThreshold && (dstVa & 15ull) == 0ull) {
        const uint32_t fill32 = static_cast<uint32_t>(value) * 0x01010101u;
        const uint64_t vecBytes = sz64 & ~15ull;
        const uint64_t tailBytes = sz64 & 15ull;
        if ([self emitComputeBufferFillDstVa:dstVa bytes:vecBytes fill32:fill32]) {
            if (tailBytes > 0ull) {
                NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:96u];
                [self prepareForCopyOpOnPushBuf:pb];
                nvmtl_emit_fill_buffer(_nvDevice.hwInfo, pb, dstVa + vecBytes, tailBytes, value);
                _lastEngine = NVMTLBlitLastEngine::Copy;
            }
            return;
        }
    }

    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:96u];
    [self prepareForCopyOpOnPushBuf:pb];
    nvmtl_emit_fill_buffer(_nvDevice.hwInfo, pb, dstVa, sz64, value);
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

static uint32_t toHwCopyAspect(MTLBlitOption options) {
    if ((options & MTLBlitOptionStencilFromDepthStencil) != 0u) {
        return NVMTL_COPY_ASPECT_STENCIL;
    }
    if ((options & MTLBlitOptionDepthFromDepthStencil) != 0u) {
        return NVMTL_COPY_ASPECT_DEPTH;
    }
    return NVMTL_COPY_ASPECT_ALL;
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
        !nvmtl_copy_texture_requirements(&src, &dst, width, height, layers, &req)) {
        [_cmdBuf markPushBufferError];
        return;
    }
    NVMTLBuffer *scratch = nil;
    bool adoptScratch = false;
    if (src.is_buffer || dst.is_buffer) {
        NVMTLCopySurface &buf = src.is_buffer ? src : dst;
        if (buf.aspect) {
            id<MTLBuffer> buffer = src.is_buffer ? source : destination;
            const uint64_t offset = buf.gpu_va - buffer.gpuAddress;
            const uint64_t bytes = size.width * (buf.aspect == NVMTL_COPY_ASPECT_DEPTH ? 4u : 1u);
            const uint64_t pitch = buf.row_stride_bytes ? buf.row_stride_bytes : bytes;
            const uint64_t end = pitch * (size.height - 1u) + bytes;
            const uint64_t stride = buf.image_stride_bytes ? buf.image_stride_bytes : pitch * size.height;
            if (!buffer.gpuAddress ||
                offset > buffer.length ||
                end > buffer.length - offset ||
                (layers > 1u &&
                 (stride < end || stride > UINT32_MAX || layers - 1u > (buffer.length - offset - end) / stride))) {
                [_cmdBuf markPushBufferError];
                return;
            }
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
    if (![destinationTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    if (sourceBytesPerRow > UINT32_MAX || sourceBytesPerImage > UINT32_MAX || sourceOffset > sourceBuffer.length) {
        [_cmdBuf markPushBufferError];
        return;
    }
    NVMTLTexture *dstTex = static_cast<NVMTLTexture *>(destinationTexture);

    NVMTLCopySurface src {};
    src.is_buffer = true;
    src.gpu_va = resolveBufferGpuVa(sourceBuffer, sourceOffset);
    src.row_stride_bytes = static_cast<uint32_t>(sourceBytesPerRow);
    src.image_stride_bytes = static_cast<uint32_t>(sourceBytesPerImage);
    src.aspect = toHwCopyAspect(options);

    NVMTLCopySurface dst {};
    dst.is_buffer = false;
    dst.gpu_va = dstTex.textureGpuVa;
    dst.layout = dstTex.hwLayout;
    dst.mip_level = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
    dst.slice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
    dst.x = static_cast<uint32_t>(destinationOrigin.x);
    dst.y = static_cast<uint32_t>(destinationOrigin.y);
    dst.z = static_cast<uint32_t>(destinationOrigin.z);
    dst.aspect = src.aspect;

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
    if (![sourceTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    if (destinationBytesPerRow > UINT32_MAX ||
        destinationBytesPerImage > UINT32_MAX ||
        destinationOffset > destinationBuffer.length) {
        [_cmdBuf markPushBufferError];
        return;
    }
    NVMTLTexture *srcTex = static_cast<NVMTLTexture *>(sourceTexture);

    NVMTLCopySurface src {};
    src.is_buffer = false;
    src.gpu_va = srcTex.textureGpuVa;
    src.layout = srcTex.hwLayout;
    src.mip_level = static_cast<uint32_t>(sourceLevel + srcTex.ticBaseLevel);
    src.slice = static_cast<uint32_t>(sourceSlice + srcTex.ticBaseSlice);
    src.x = static_cast<uint32_t>(sourceOrigin.x);
    src.y = static_cast<uint32_t>(sourceOrigin.y);
    src.z = static_cast<uint32_t>(sourceOrigin.z);
    src.aspect = toHwCopyAspect(options);

    NVMTLCopySurface dst {};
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
    if (![sourceTexture isKindOfClass:[NVMTLTexture class]] ||
        ![destinationTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    NVMTLTexture *srcTex = static_cast<NVMTLTexture *>(sourceTexture);
    NVMTLTexture *dstTex = static_cast<NVMTLTexture *>(destinationTexture);

    NVMTLCopySurface src {};
    src.is_buffer = false;
    src.gpu_va = srcTex.textureGpuVa;
    src.layout = srcTex.hwLayout;
    src.mip_level = static_cast<uint32_t>(sourceLevel + srcTex.ticBaseLevel);
    src.slice = static_cast<uint32_t>(sourceSlice + srcTex.ticBaseSlice);
    src.x = static_cast<uint32_t>(sourceOrigin.x);
    src.y = static_cast<uint32_t>(sourceOrigin.y);
    src.z = static_cast<uint32_t>(sourceOrigin.z);
    src.aspect = toHwCopyAspect(options);

    NVMTLCopySurface dst {};
    dst.is_buffer = false;
    dst.gpu_va = dstTex.textureGpuVa;
    dst.layout = dstTex.hwLayout;
    dst.mip_level = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
    dst.slice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
    dst.x = static_cast<uint32_t>(destinationOrigin.x);
    dst.y = static_cast<uint32_t>(destinationOrigin.y);
    dst.z = static_cast<uint32_t>(destinationOrigin.z);
    dst.aspect = src.aspect;

    uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
    const uint64_t estTexBytes = (srcTex.hwLayout && srcTex.hwLayout->size_bytes > 0u)
                                     ? srcTex.hwLayout->size_bytes
                                     : static_cast<uint64_t>(sourceSize.width) *
                                           static_cast<uint64_t>(sourceSize.height) *
                                           static_cast<uint64_t>(totalSlices) *
                                           4u;
    [_cmdBuf addBlitBytes:estTexBytes];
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
    const uint32_t sampler = (_nvDevice.linearClampTscSlot & 0xfffu) << 20u;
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
                if (!emitFullscreenBlitPass(
                        _nvDevice, _cmdBuf, vs, fs, nvTex, lvl, is3D ? z : slice, tic, sampler, false, wBits)) {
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
    [_cmdBuf trackResource:icb];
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
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:64u];
    [self prepareForCopyOpOnPushBuf:pb];
    nvmtl_emit_fill_buffer(_nvDevice.hwInfo, pb, dstVa, bytes, 0u);
    _lastEngine = NVMTLBlitLastEngine::Copy;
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
    [_cmdBuf trackResource:srcIcb];
    [_cmdBuf trackResource:dstIcb];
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
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:64u];
    [self prepareForCopyOpOnPushBuf:pb];
    nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, srcVa, dstVa, bytes);
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range {
    (void)range;
    [_cmdBuf trackResource:indirectCommandBuffer];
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
    [_cmdBuf trackResource:resource access:kNVMTLResAccessReadWrite];
    [_cmdBuf markNeedsSysmemWrite];
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    [self prepareForCopyOpOnPushBuf:pb];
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
    [_cmdBuf trackResource:texture];
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    [_cmdBuf trackResource:texture];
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
    nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], reportVa, barrier ? true : false);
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
    nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    nvmtl_emit_resolve_timestamps(_nvDevice.hwInfo, pb, srcVa, dstVa, static_cast<uint32_t>(range.length));
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

- (void)updateFence:(id<MTLFence>)fence {
    NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:32u];
    const NVMTLFenceEngine eng = (_lastEngine == NVMTLBlitLastEngine::Compute)    ? NVMTL_FENCE_ENGINE_COMPUTE
                                 : (_lastEngine == NVMTLBlitLastEngine::Graphics) ? NVMTL_FENCE_ENGINE_GRAPHICS
                                                                                  : NVMTL_FENCE_ENGINE_COPY;
    if (fence && [fence isKindOfClass:[NVMTLFence class]]) {
        NVMTLFence *nvFence = static_cast<NVMTLFence *>(fence);
        const uint32_t sigVal = [nvFence advanceSignalValueForStages:kNVMTLFenceStageBlit];
        if (nvFence.semGpuVa != 0u) {
            if (nvFence.semBackingBuffer) {
                [_cmdBuf trackResource:nvFence.semBackingBuffer access:kNVMTLResAccessWrite];
            }
            nvmtl_emit_fence_release(_nvDevice.hwInfo, pb, eng, 0u, nvFence.semGpuVa, sigVal);
        }
    }
    if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        nvmtl_emit_barrier(_nvDevice.hwInfo, pb);
    } else {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
    }
}

- (void)waitForFence:(id<MTLFence>)fence {
    uint32_t srcStages = 0u;
    if (fence && [fence isKindOfClass:[NVMTLFence class]]) {
        srcStages = [static_cast<NVMTLFence *>(fence) lastUpdatedStages];
    }
    if (srcStages != kNVMTLFenceStageBlit) {
        [_cmdBuf markUsedNonCopyEngine];
    }
    emitStageScopedFenceWait(_cmdBuf,
                             _nvDevice.hwInfo,
                             [_cmdBuf ensurePushSpaceDwords:32u],
                             fence,
                             NVMTL_FENCE_ENGINE_COPY,
                             kNVMTLFenceStageBlit);
}

- (void)endEncoding {
    if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u]);
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u]);
    }
    for (const NVMTLEndSampleOp &op : _endSampleOps) {
        uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
        nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
    }
    _endSampleOps.clear();
    [super endEncoding];
    [_sampleBufRefs removeAllObjects];
    _sampleBufRefs = nil;
    _cmdBuf = nil;
}

@end
