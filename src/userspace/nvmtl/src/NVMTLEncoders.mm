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
#include <tuple>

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
    case static_cast<MTLPrimitiveType>(6): // GL_TRIANGLE_FAN
        return NVMTL_PRIM_TRIANGLE_FAN;
    case MTLPrimitiveTypeTriangle:
    default:
        return NVMTL_PRIM_TRIANGLE;
    }
}

static __attribute__((always_inline)) inline uint64_t resolveBufferGpuVa(__unsafe_unretained id<MTLBuffer> buf,
                                                                         NSUInteger offset) {
    __unsafe_unretained id raw = nvmtlUnwrapProxyUnretained(buf);
    if (!raw) {
        return 0u;
    }
    if (__builtin_expect(object_getClass(raw) == gNVMTLBufClass, 1) || [raw respondsToSelector:@selector(gpuAddress)]) {
        return [static_cast<id<MTLBuffer>>(raw) gpuAddress] + static_cast<uint64_t>(offset);
    }
    return 0u;
}

static uint32_t resolveTextureHandle(id<MTLTexture> tex) {
    id raw = nvmtlUnwrapProxy(tex);
    if (raw && [raw isKindOfClass:[NVMTLTexture class]]) {
        return static_cast<NVMTLTexture *>(raw).shaderTextureHandle;
    }
    return 0u;
}

static uint32_t resolveSamplerHandle(id<MTLSamplerState> samp) {
    id raw = nvmtlUnwrapProxy(samp);
    if (raw && [raw isKindOfClass:[NVMTLSamplerState class]]) {
        // Bindless texture handles pack TSC index in bits [31:20] and TIC index in bits [19:0].
        return (static_cast<NVMTLSamplerState *>(raw).tscSlot & 0xfffu) << 20u;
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

static bool colorAttachmentNeedsLinearShadow(NVMTLTexture *nvTex, bool passHasBlockLinearAttachment) {
    if (!nvTex) {
        return false;
    }
    const NVMTLTextureLayout *lay = nvTex.hwLayout;
    if (!lay || !lay->is_linear) {
        return false;
    }
    // Ada/Ampere/Turing NV9097 SET_COLOR_TARGET with LAYOUT_PITCH requires 128B aligned base VA
    // and 128B aligned row stride, and forbids mixing LAYOUT_PITCH with LAYOUT_BLOCKLINEAR
    // attachments (other MRTs or depth/stencil) in the same render pass (violating any triggers Xid 69).
    const uint64_t va = nvTex.textureGpuVa;
    const uint32_t pitch = lay->levels[0].row_stride_bytes;
    return passHasBlockLinearAttachment || ((va & 0x7Full) != 0ull) || ((pitch & 0x7Fu) != 0u);
}

static void emitSubRectIOSurfaceCopyOnPushBuf(const NVMTLDeviceInfo *hw,
                                              NVMTLPushBuf *pb,
                                              NVMTLTexture *rootTex,
                                              bool shadowToBacking) {
    if (!hw || !pb || !rootTex || !rootTex.subRectShadowTex || rootTex.subRectBackingGpuVa == 0u) {
        return;
    }
    const NVMTLTextureLayout *shLay = rootTex.hwLayout;
    const NVMTLTextureLayout *bkLay = rootTex.subRectBackingLayout;
    if (!shLay || !bkLay || shLay->width == 0u || shLay->height == 0u) {
        return;
    }
    NVMTLCopySurface shSurf {};
    shSurf.is_buffer = false;
    shSurf.gpu_va = rootTex.subRectShadowTex.textureGpuVa;
    shSurf.layout = shLay;
    shSurf.aspect = NVMTL_COPY_ASPECT_ALL;

    NVMTLCopySurface bkSurf {};
    bkSurf.gpu_va = rootTex.subRectBackingGpuVa;
    bkSurf.aspect = NVMTL_COPY_ASPECT_ALL;
    if (bkLay->is_linear) {
        bkSurf.is_buffer = true;
        bkSurf.row_stride_bytes = bkLay->levels[0].row_stride_bytes;
        bkSurf.image_stride_bytes = static_cast<uint32_t>(bkLay->size_bytes);
        bkSurf.layout = nullptr;
    } else {
        bkSurf.is_buffer = false;
        bkSurf.layout = bkLay;
    }

    if (shadowToBacking) {
        nvmtl_emit_copy_texture(hw, pb, &shSurf, &bkSurf, shLay->width, shLay->height, 1u);
    } else {
        nvmtl_emit_copy_texture(hw, pb, &bkSurf, &shSurf, shLay->width, shLay->height, 1u);
    }
}

static bool subRectIOSurfaceNeedsPull(NVMTLCommandBuffer *cmdBuf, NVMTLTexture *rootTex, uint32_t *outSeed) {
    if (!rootTex || !rootTex.subRectShadowTex) {
        return false;
    }
    if (cmdBuf) {
        return [cmdBuf subRectNeedsPullForRoot:rootTex outSeed:outSeed] ? true : false;
    }
    const uint32_t curSeed = rootTex.surfaceRef ? IOSurfaceGetSeed(rootTex.surfaceRef) : 0u;
    if (outSeed) {
        *outSeed = curSeed;
    }
    return true;
}

static void markSubRectIOSurfaceSynced(NVMTLCommandBuffer *cmdBuf, NVMTLTexture *rootTex, uint32_t seed) {
    if (!rootTex || !rootTex.subRectShadowTex) {
        return;
    }
    if (cmdBuf) {
        [cmdBuf markSubRectSyncedForRoot:rootTex seed:seed];
    } else {
        rootTex.subRectShadowSynced = YES;
        rootTex.subRectLastSeed = seed;
    }
}

static bool texturesAliasSameBacking(NVMTLTexture *a, NVMTLTexture *b) {
    if (!a || !b) {
        return false;
    }
    NVMTLTexture *ra = a.rootTexture;
    NVMTLTexture *rb = b.rootTexture;
    if (ra == rb) {
        return true;
    }
    if (ra.textureGpuVa != 0u && rb.textureGpuVa != 0u && ra.textureGpuVa == rb.textureGpuVa) {
        return true;
    }
    if (ra.surfaceRef && rb.surfaceRef) {
        const IOSurfaceID idA = IOSurfaceGetID(ra.surfaceRef);
        const IOSurfaceID idB = IOSurfaceGetID(rb.surfaceRef);
        if (idA != 0u && idA == idB && [ra iosurfacePlane] == [rb iosurfacePlane]) {
            return true;
        }
    }
    return false;
}

static void emitLinearShadowTextureCopyOnPushBuf(const NVMTLDeviceInfo *hw,
                                                 NVMTLPushBuf *pb,
                                                 NVMTLTexture *srcTex,
                                                 NVMTLTexture *dstTex,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 uint32_t srcLevel,
                                                 uint32_t srcSlice,
                                                 uint32_t dstLevel,
                                                 uint32_t dstSlice) {
    if (!hw || !pb || !srcTex || !dstTex || width == 0u || height == 0u) {
        return;
    }
    NVMTLCopySurface src {};
    src.is_buffer = false;
    src.gpu_va = srcTex.textureGpuVa;
    src.layout = srcTex.hwLayout;
    src.mip_level = srcLevel;
    src.slice = srcSlice;
    src.aspect = NVMTL_COPY_ASPECT_ALL;

    NVMTLCopySurface dst {};
    dst.is_buffer = false;
    dst.gpu_va = dstTex.textureGpuVa;
    dst.layout = dstTex.hwLayout;
    dst.mip_level = dstLevel;
    dst.slice = dstSlice;
    dst.aspect = NVMTL_COPY_ASPECT_ALL;

    nvmtl_emit_copy_texture(hw, pb, &src, &dst, width, height, 1u);
}

static void emitLinearShadowTextureCopy(const NVMTLDeviceInfo *hw,
                                        NVMTLCommandBuffer *cmdBuf,
                                        NVMTLTexture *srcTex,
                                        NVMTLTexture *dstTex,
                                        uint32_t width,
                                        uint32_t height,
                                        uint32_t srcLevel,
                                        uint32_t srcSlice,
                                        uint32_t dstLevel,
                                        uint32_t dstSlice) {
    if (!hw || !cmdBuf || !srcTex || !dstTex || width == 0u || height == 0u) {
        return;
    }
    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:64u];
    emitLinearShadowTextureCopyOnPushBuf(
        hw, pb, srcTex, dstTex, width, height, srcLevel, srcSlice, dstLevel, dstSlice);
}

static id<MTLTexture> resolveXrShadowTextureForView(NVMTLTexture *nvTex, NVMTLCommandBuffer *cmdBuf) {
    if (!nvTex) {
        return nil;
    }
    NVMTLTexture *root = nvTex.rootTexture;
    [root syncCpuToXrFloatShadowIfNeeded];
    NVMTLTexture *xrShadow = root.xrFloatShadowTex;
    if (!xrShadow || !root.xrShadowValid) {
        return static_cast<id<MTLTexture>>(nvTex);
    }
    const MTLTextureSwizzleChannels nvSwiz = nvTex.ticSwizzle;
    const MTLTextureSwizzleChannels rootSwiz = root.ticSwizzle;
    const bool sameSwizzle = (nvSwiz.red == rootSwiz.red && nvSwiz.green == rootSwiz.green &&
                              nvSwiz.blue == rootSwiz.blue && nvSwiz.alpha == rootSwiz.alpha);
    if (nvTex == root ||
        (nvTex.ticBaseLevel == 0u && nvTex.ticBaseSlice == 0u &&
         nvTex.textureType == xrShadow.textureType &&
         nvTex.mipmapLevelCount == xrShadow.mipmapLevelCount &&
         nvTex.arrayLength == xrShadow.arrayLength && sameSwizzle)) {
        return static_cast<id<MTLTexture>>(xrShadow);
    }
    MTLTextureSwizzleChannels viewSwiz = nvSwiz;
    const uint64_t pf = static_cast<uint64_t>(nvTex.pixelFormat);
    if ((pf == 554u || pf == 555u) && viewSwiz.alpha == MTLTextureSwizzleAlpha) {
        viewSwiz.alpha = MTLTextureSwizzleOne;
    }
    const NSUInteger xrFaces =
        (nvTex.textureType == MTLTextureTypeCube || nvTex.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    id<MTLTexture> view = [xrShadow newTextureViewWithPixelFormat:xrShadow.pixelFormat
                                                      textureType:nvTex.textureType
                                                           levels:NSMakeRange(nvTex.ticBaseLevel,
                                                                              nvTex.mipmapLevelCount)
                                                           slices:NSMakeRange(nvTex.ticBaseSlice,
                                                                              nvTex.arrayLength * xrFaces)
                                                          swizzle:viewSwiz];
    if (view) {
        if (cmdBuf) {
            [cmdBuf retainDriverObject:view];
        }
        return view;
    }
    return static_cast<id<MTLTexture>>(xrShadow);
}

static void emitFullscreenBlitPass(NVMTLDevice *dev,
                                   NVMTLCommandBuffer *cmdBuf,
                                   const NVMTLShaderCodeSlice &vs,
                                   const NVMTLShaderCodeSlice &fs,
                                   NVMTLTexture *dstTex,
                                   uint32_t dstLevel,
                                   uint32_t dstSlice,
                                   uint32_t dstW,
                                   uint32_t dstH,
                                   uint32_t srcTicSlot,
                                   uint32_t srcSampHandle,
                                   uint32_t baseDraw0,
                                   uint32_t baseDraw2 = 0u) {
    if (!dev || !cmdBuf || !dstTex || !vs.valid || !fs.valid || dstW == 0u || dstH == 0u) {
        return;
    }

    NVMTLTexture *rtTex = dstTex;
    uint32_t rtLevel = dstLevel;
    uint32_t rtSlice = dstSlice;
    bool usingLinearShadow = false;
    if (colorAttachmentNeedsLinearShadow(dstTex, false)) {
        NVMTLTexture *shadow = [dstTex ensureAlignedRenderTargetShadowTexture];
        if (shadow) {
            [cmdBuf trackResource:shadow access:kNVMTLResAccessReadWrite];
            rtTex = shadow;
            rtLevel = 0u;
            rtSlice = 0u;
            usingLinearShadow = true;
        }
    }

    [cmdBuf trackResource:vs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:fs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:dstTex access:kNVMTLResAccessWrite];

    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:2048u];
    const NVMTLDeviceInfo *hw = dev.hwInfo;
    nvmtl_emit_render_to_render_barrier(hw, pb, false);

    NVMTLRenderPassDesc rp {};
    rp.render_width = dstW;
    rp.render_height = dstH;
    rp.layer_count = 1u;
    rp.sample_count = 1u;
    rp.color_count = 1u;
    rp.color[0].enabled = true;
    rp.color[0].is_compressed = rtTex.isCompressedVram ? true : false;
    rp.color[0].layout = rtTex.hwLayout;
    rp.color[0].gpu_va = rtTex.textureGpuVa;
    rp.color[0].mip_level = rtLevel;
    rp.color[0].base_slice = rtSlice;
    rp.color[0].slice_count = 1u;
    rp.color[0].load_action = NVMTL_LOAD_DONT_CARE;
    nvmtl_emit_render_pass_begin(hw, pb, &rp);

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
    pipe.color_count = 1u;
    pipe.blend[0].write_mask = 0xfu;
    nvmtl_emit_render_pipeline(hw, pb, &pipe);

    NVMTLRasterState rs {};
    rs.cull_mode = NVMTL_CULL_NONE;
    rs.front_face = NVMTL_WINDING_CW;
    rs.fill_mode = NVMTL_FILL_SOLID;
    rs.depth_clip = false;
    nvmtl_emit_raster_state(hw, pb, &rs);

    NVMTLDepthStencilStateHW ds {};
    ds.depth_compare = NVMTL_CMP_ALWAYS;
    nvmtl_emit_depth_stencil_state(hw, pb, &ds, 0u, 0u, false, false);

    NVMTLViewport vp {0.0, 0.0, static_cast<double>(dstW), static_cast<double>(dstH), 0.0, 1.0};
    NVMTLScissorRect sc {0u, 0u, dstW, dstH};
    nvmtl_emit_viewport(hw, pb, 0u, &vp);
    nvmtl_emit_scissor(hw, pb, 0u, &sc);
    for (uint32_t s = 1u; s < 16u; ++s) {
        nvmtl_emit_scissor_disable(hw, pb, s);
    }

    NVMTLRootCbuf fsCb {};
    fsCb.textures[0] = srcTicSlot;
    fsCb.samplers[0] = srcSampHandle;
    fsCb.base_draw[0] = baseDraw0;
    fsCb.base_draw[2] = baseDraw2;
    NVMTLGpuSlabAlloc cbSlab = [cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    if (cbSlab.valid && cbSlab.cpuPtr) {
        memcpy(cbSlab.cpuPtr, &fsCb, sizeof(fsCb));
        nvmtl_emit_bind_root_cbuf_graphics(hw, pb, cbSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT);
    } else {
        [cmdBuf markPushBufferError];
        return;
    }
    nvmtl_emit_draw_primitives(hw, pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u);
    if (usingLinearShadow) {
        NVMTLPushBuf *wbPb = [cmdBuf ensurePushSpaceDwords:96u];
        nvmtl_emit_render_to_copy_barrier(hw, wbPb, false);
        emitLinearShadowTextureCopy(hw, cmdBuf, rtTex, dstTex, dstW, dstH, 0u, 0u, dstLevel, dstSlice);
        nvmtl_emit_copy_barrier(hw, [cmdBuf ensurePushSpaceDwords:24u]);
    }
}

static uint64_t stripSrgbMtlFormat(uint64_t fmt) {
    switch (fmt) {
    case 11u:
        return 10u; // R8Unorm_sRGB -> R8Unorm
    case 31u:
        return 70u; // RG8Unorm_sRGB (promoted to RGBA8_SRGB storage) -> RGBA8Unorm
    case 71u:
        return 70u; // RGBA8Unorm_sRGB -> RGBA8Unorm
    case 81u:
        return 80u; // BGRA8Unorm_sRGB -> BGRA8Unorm
    default:
        return fmt;
    }
}

static bool isSignedIntMtlFormat(uint64_t fmt) {
    switch (fmt) {
    case 14u:  // R8Sint
    case 24u:  // R16Sint
    case 34u:  // RG8Sint
    case 54u:  // R32Sint
    case 64u:  // RG16Sint
    case 74u:  // RGBA8Sint
    case 104u: // RG32Sint
    case 114u: // RGBA16Sint
    case 124u: // RGBA32Sint
        return true;
    default:
        return false;
    }
}

static bool swizzleChannelsEqual(MTLTextureSwizzleChannels a, MTLTextureSwizzleChannels b) {
    return a.red == b.red && a.green == b.green && a.blue == b.blue && a.alpha == b.alpha;
}

static NVMTLTexture *allocUncompressedStaging2D(NVMTLDevice *dev,
                                                NVMTLCommandBuffer *cmdBuf,
                                                uint64_t linearMtlFormat,
                                                uint32_t width,
                                                uint32_t height,
                                                NVMTLTexture *excluded = nil) {
    (void)dev;
    if (!cmdBuf || width == 0u || height == 0u) {
        return nil;
    }
    return [cmdBuf acquireRenderCopyStagingTextureWithFormat:static_cast<MTLPixelFormat>(linearMtlFormat)
                                                       width:width
                                                      height:height
                                                   excluding:excluded];
}

static NVMTLTexture *allocCopyStagingTexture(NVMTLDevice *dev,
                                             NVMTLCommandBuffer *cmdBuf,
                                             NVMTLTexture *srcTex,
                                             uint32_t width,
                                             uint32_t height) {
    (void)dev;
    if (!cmdBuf) {
        return nil;
    }
    return [cmdBuf acquireCopyStagingTextureForSource:srcTex width:width height:height];
}

static bool emitSubRectPointCopyPass(NVMTLDevice *dev,
                                     NVMTLCommandBuffer *cmdBuf,
                                     NVMTLTexture *srcTex,
                                     uint32_t srcLevel,
                                     uint32_t srcSlice,
                                     uint32_t srcX,
                                     uint32_t srcY,
                                     NVMTLTexture *dstTex,
                                     uint32_t dstLevel,
                                     uint32_t dstSlice,
                                     uint32_t dstX,
                                     uint32_t dstY,
                                     uint32_t copyW,
                                     uint32_t copyH) {
    if (!dev || !cmdBuf || !srcTex || !dstTex || copyW == 0u || copyH == 0u) {
        return false;
    }
    const NVMTLTextureLayout *srcLay = srcTex.hwLayout;
    const NVMTLTextureLayout *dstLay = dstTex.hwLayout;
    if (!srcLay || !dstLay || srcTex.textureGpuVa == 0u || dstTex.textureGpuVa == 0u ||
        srcLay->dim != NVMTL_TEX_DIM_2D || dstLay->dim != NVMTL_TEX_DIM_2D) {
        return false;
    }
    const uint64_t srcLinearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(srcTex.pixelFormat));
    const uint64_t dstLinearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(dstTex.pixelFormat));
    NVMTLFormatInfo dstFi {};
    if (!nvmtl_format_lookup_for_device(dev.hwInfo, dstLinearFmt, &dstFi) || dstFi.rt_format == 0u ||
        dstFi.is_depth || dstFi.is_stencil || dstFi.is_compressed) {
        return false;
    }
    const NVAirBuiltinShader fsKind = dstFi.is_integer
                                          ? (isSignedIntMtlFormat(dstLinearFmt) ? NVAIR_BUILTIN_TEX_COPY_I32_FS
                                                                                : NVAIR_BUILTIN_TEX_COPY_U32_FS)
                                          : NVAIR_BUILTIN_TEX_COPY_F32_FS;
    NVMTLShaderCodeSlice vs = [dev builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
    NVMTLShaderCodeSlice fs = [dev builtinShaderSlice:fsKind];
    if (!vs.valid || !fs.valid) {
        return false;
    }

    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = srcLinearFmt;
    view.view_type = NVMTL_VIEW_2D;
    view.base_level = srcLevel;
    view.num_levels = 1u;
    view.base_array_layer = srcSlice;
    view.array_len = 1u;
    view.swizzle[0] = NVMTL_SWIZZLE_R;
    view.swizzle[1] = NVMTL_SWIZZLE_G;
    view.swizzle[2] = NVMTL_SWIZZLE_B;
    view.swizzle[3] = NVMTL_SWIZZLE_A;
    NVMTLTicDesc tic {};
    if (!nvmtl_texture_pack_tic(dev.hwInfo, srcLay, &view, srcTex.textureGpuVa, &tic)) {
        return false;
    }
    const uint32_t tmpTic = [dev allocTicSlotWithDescriptor:&tic];
    if (tmpTic == 0u) {
        return false;
    }
    [cmdBuf deferFreeTicSlot:tmpTic];

    uint32_t dstMipW = dstLay->width >> dstLevel;
    uint32_t dstMipH = dstLay->height >> dstLevel;
    if (dstMipW == 0u)
        dstMipW = 1u;
    if (dstMipH == 0u)
        dstMipH = 1u;

    NVMTLTexture *rtTex = dstTex;
    uint32_t rtLevel = dstLevel;
    uint32_t rtSlice = dstSlice;
    bool usingLinearShadow = false;
    const bool isPartial = (dstX != 0u || dstY != 0u || copyW < dstMipW || copyH < dstMipH);
    if (colorAttachmentNeedsLinearShadow(dstTex, false)) {
        NVMTLTexture *shadow = [dstTex ensureAlignedRenderTargetShadowTexture];
        if (shadow) {
            [cmdBuf trackResource:shadow access:kNVMTLResAccessReadWrite];
            if (isPartial) {
                emitLinearShadowTextureCopy(dev.hwInfo, cmdBuf, dstTex, shadow, dstMipW, dstMipH, dstLevel, dstSlice, 0u, 0u);
                nvmtl_emit_copy_barrier(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:24u]);
            }
            rtTex = shadow;
            rtLevel = 0u;
            rtSlice = 0u;
            usingLinearShadow = true;
        }
    }

    NVMTLTextureLayout rtLayCopy = *rtTex.hwLayout;
    rtLayCopy.mtl_pixel_format = dstLinearFmt;
    rtLayCopy.pipe_format = dstFi.pipe_format;

    [cmdBuf markUsedGraphicsEngine];
    [cmdBuf trackResource:vs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:fs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:srcTex access:kNVMTLResAccessRead];
    [cmdBuf trackResource:dstTex access:kNVMTLResAccessWrite];

    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:2048u];
    const NVMTLDeviceInfo *hw = dev.hwInfo;
    nvmtl_emit_render_to_render_barrier(hw, pb, false);

    NVMTLRenderPassDesc rp {};
    rp.render_width = dstMipW;
    rp.render_height = dstMipH;
    rp.layer_count = 1u;
    rp.sample_count = 1u;
    rp.color_count = 1u;
    rp.color[0].enabled = true;
    rp.color[0].is_compressed = rtTex.isCompressedVram ? true : false;
    rp.color[0].layout = &rtLayCopy;
    rp.color[0].gpu_va = rtTex.textureGpuVa;
    rp.color[0].mip_level = rtLevel;
    rp.color[0].base_slice = rtSlice;
    rp.color[0].slice_count = 1u;
    rp.color[0].load_action = isPartial ? NVMTL_LOAD_LOAD : NVMTL_LOAD_DONT_CARE;
    nvmtl_emit_render_pass_begin(hw, pb, &rp);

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
    pipe.color_count = 1u;
    pipe.blend[0].write_mask = 0xfu;
    nvmtl_emit_render_pipeline(hw, pb, &pipe);

    NVMTLRasterState rs {};
    rs.cull_mode = NVMTL_CULL_NONE;
    rs.front_face = NVMTL_WINDING_CW;
    rs.fill_mode = NVMTL_FILL_SOLID;
    rs.depth_clip = false;
    nvmtl_emit_raster_state(hw, pb, &rs);

    NVMTLDepthStencilStateHW ds {};
    ds.depth_compare = NVMTL_CMP_ALWAYS;
    nvmtl_emit_depth_stencil_state(hw, pb, &ds, 0u, 0u, false, false);

    NVMTLViewport vp {0.0, 0.0, static_cast<double>(dstMipW), static_cast<double>(dstMipH), 0.0, 1.0};
    NVMTLScissorRect sc {dstX, dstY, copyW, copyH};
    nvmtl_emit_viewport(hw, pb, 0u, &vp);
    nvmtl_emit_scissor(hw, pb, 0u, &sc);
    for (uint32_t s = 1u; s < 16u; ++s) {
        nvmtl_emit_scissor_disable(hw, pb, s);
    }

    NVMTLRootCbuf fsCb {};
    fsCb.textures[0] = tmpTic;
    fsCb.base_draw[0] = static_cast<uint32_t>(static_cast<int32_t>(srcX) - static_cast<int32_t>(dstX));
    fsCb.base_draw[1] = static_cast<uint32_t>(static_cast<int32_t>(srcY) - static_cast<int32_t>(dstY));
    NVMTLGpuSlabAlloc cbSlab = [cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    if (cbSlab.valid && cbSlab.cpuPtr) {
        memcpy(cbSlab.cpuPtr, &fsCb, sizeof(fsCb));
        nvmtl_emit_bind_root_cbuf_graphics(hw, pb, cbSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT);
    } else {
        [cmdBuf markPushBufferError];
        return false;
    }
    nvmtl_emit_draw_primitives(hw, pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u);
    if (usingLinearShadow) {
        NVMTLPushBuf *wbPb = [cmdBuf ensurePushSpaceDwords:96u];
        nvmtl_emit_render_to_copy_barrier(hw, wbPb, false);
        emitLinearShadowTextureCopy(hw, cmdBuf, rtTex, dstTex, dstMipW, dstMipH, 0u, 0u, dstLevel, dstSlice);
        nvmtl_emit_copy_barrier(hw, [cmdBuf ensurePushSpaceDwords:24u]);
    }
    return true;
}

static void emitFullscreenDepthResolvePass(NVMTLDevice *dev,
                                           NVMTLCommandBuffer *cmdBuf,
                                           const NVMTLShaderCodeSlice &vs,
                                           const NVMTLShaderCodeSlice &fs,
                                           NVMTLTexture *dstTex,
                                           uint32_t dstLevel,
                                           uint32_t dstSlice,
                                           uint32_t dstW,
                                           uint32_t dstH,
                                           uint32_t srcTicSlot,
                                           uint32_t sampleCount,
                                           uint32_t filterMode,
                                           uint32_t yInvertHeight = 0u) {
    if (!dev || !cmdBuf || !dstTex || !vs.valid || !fs.valid || dstW == 0u || dstH == 0u) {
        return;
    }

    [cmdBuf trackResource:vs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:fs.backingBuffer access:kNVMTLResAccessRead];
    [cmdBuf trackResource:dstTex access:kNVMTLResAccessWrite];

    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:2048u];
    const NVMTLDeviceInfo *hw = dev.hwInfo;
    nvmtl_emit_barrier(hw, pb);

    NVMTLRenderPassDesc rp {};
    rp.render_width = dstW;
    rp.render_height = dstH;
    rp.layer_count = 1u;
    rp.sample_count = 1u;
    rp.color_count = 0u;
    rp.depth_stencil.has_depth = true;
    rp.depth_stencil.has_stencil = false;
    rp.depth_stencil.is_compressed = dstTex.isCompressedVram ? true : false;
    rp.depth_stencil.layout = dstTex.hwLayout;
    rp.depth_stencil.gpu_va = dstTex.textureGpuVa;
    rp.depth_stencil.mip_level = dstLevel;
    rp.depth_stencil.base_slice = dstSlice;
    rp.depth_stencil.slice_count = 1u;
    rp.depth_stencil.depth_load_action = NVMTL_LOAD_DONT_CARE;
    rp.depth_stencil.stencil_load_action = NVMTL_LOAD_DONT_CARE;
    nvmtl_emit_render_pass_begin(hw, pb, &rp);

    NVMTLRenderPipelineHW pipe {};
    pipe.vertex_shader.enabled = true;
    pipe.vertex_shader.hdr_gpu_va = vs.gpuVa;
    pipe.vertex_shader.total_size = vs.totalSize;
    pipe.vertex_shader.num_gprs = vs.numGprs;
    pipe.fragment_shader.enabled = true;
    pipe.fragment_shader.writes_depth = true;
    pipe.fragment_shader.early_fragment_tests = false;
    pipe.fragment_shader.hdr_gpu_va = fs.gpuVa;
    pipe.fragment_shader.total_size = fs.totalSize;
    pipe.fragment_shader.num_gprs = fs.numGprs;
    pipe.rasterization_enabled = true;
    pipe.sample_count = 1u;
    pipe.color_count = 0u;
    nvmtl_emit_render_pipeline(hw, pb, &pipe);

    NVMTLRasterState rs {};
    rs.cull_mode = NVMTL_CULL_NONE;
    rs.front_face = NVMTL_WINDING_CW;
    rs.fill_mode = NVMTL_FILL_SOLID;
    rs.depth_clip = false;
    rs.line_width = 1.0f;
    nvmtl_emit_raster_state(hw, pb, &rs);

    NVMTLDepthStencilStateHW ds {};
    ds.depth_test_enable = true;
    ds.depth_write_enable = true;
    ds.depth_compare = NVMTL_CMP_ALWAYS;
    nvmtl_emit_depth_stencil_state(hw, pb, &ds, 0u, 0u, true, false);

    NVMTLViewport vp {0.0, 0.0, static_cast<double>(dstW), static_cast<double>(dstH), 0.0, 1.0};
    NVMTLScissorRect sc {0u, 0u, dstW, dstH};
    nvmtl_emit_viewport(hw, pb, 0u, &vp);
    nvmtl_emit_scissor(hw, pb, 0u, &sc);
    for (uint32_t s = 1u; s < 16u; ++s) {
        nvmtl_emit_scissor_disable(hw, pb, s);
    }

    NVMTLRootCbuf fsCb {};
    fsCb.textures[0] = srcTicSlot;
    fsCb.base_draw[0] = sampleCount;
    fsCb.base_draw[1] = filterMode;
    fsCb.base_draw[2] = yInvertHeight;
    NVMTLGpuSlabAlloc cbSlab = [cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    if (cbSlab.valid && cbSlab.cpuPtr) {
        memcpy(cbSlab.cpuPtr, &fsCb, sizeof(fsCb));
        nvmtl_emit_bind_root_cbuf_graphics(hw, pb, cbSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT);
    } else {
        [cmdBuf markPushBufferError];
        return;
    }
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

static bool isXrPixelFormat(MTLPixelFormat fmt) {
    const uint64_t v = static_cast<uint64_t>(fmt);
    return v >= 552u && v <= 555u;
}

static uint32_t xrShaderFlagsForFormat(MTLPixelFormat fmt) {
    const uint64_t v = static_cast<uint64_t>(fmt);
    return ((v == 553u || v == 555u) ? 1u : 0u) | ((v == 552u || v == 553u) ? 2u : 0u);
}

static bool emitXrConvertPass(NVMTLDevice *dev,
                              NVMTLCommandBuffer *cmdBuf,
                              NVMTLTexture *srcTex,
                              uint32_t srcLevel,
                              uint32_t srcSlice,
                              NVMTLTexture *dstTex,
                              uint32_t dstLevel,
                              uint32_t dstSlice,
                              bool isPack,
                              uint32_t xrFlags) {
    if (!dev || !cmdBuf || !srcTex || !dstTex || !srcTex.hwLayout || !dstTex.hwLayout) {
        return false;
    }
    NVMTLShaderCodeSlice vs = [dev builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
    NVMTLShaderCodeSlice fs =
        [dev builtinShaderSlice:(isPack ? NVAIR_BUILTIN_XR_PACK_FS : NVAIR_BUILTIN_XR_UNPACK_FS)];
    if (!vs.valid || !fs.valid) {
        return false;
    }
    NVMTLTextureViewDesc view {};
    view.mtl_pixel_format = static_cast<uint64_t>(srcTex.pixelFormat);
    view.view_type = NVMTL_VIEW_2D;
    view.base_level = srcLevel;
    view.num_levels = 1u;
    view.base_array_layer = srcSlice;
    view.array_len = 1u;
    view.swizzle[0] = NVMTL_SWIZZLE_R;
    view.swizzle[1] = NVMTL_SWIZZLE_G;
    view.swizzle[2] = NVMTL_SWIZZLE_B;
    view.swizzle[3] = NVMTL_SWIZZLE_A;
    NVMTLTicDesc tic {};
    if (!nvmtl_texture_pack_tic(dev.hwInfo, srcTex.hwLayout, &view, srcTex.textureGpuVa, &tic)) {
        return false;
    }
    const uint32_t tmpTic = [dev allocTicSlotWithDescriptor:&tic];
    if (tmpTic == 0u) {
        return false;
    }
    [cmdBuf deferFreeTicSlot:tmpTic];
    uint32_t dstW = dstTex.hwLayout->width >> dstLevel;
    uint32_t dstH = dstTex.hwLayout->height >> dstLevel;
    if (dstW == 0u)
        dstW = 1u;
    if (dstH == 0u)
        dstH = 1u;
    [cmdBuf markUsedGraphicsEngine];
    [cmdBuf trackResource:srcTex access:kNVMTLResAccessRead];
    [cmdBuf trackResource:dstTex access:kNVMTLResAccessWrite];
    emitFullscreenBlitPass(dev, cmdBuf, vs, fs, dstTex, dstLevel, dstSlice, dstW, dstH, tmpTic, 0u, xrFlags, 0u);
    return true;
}

struct NVMTLShadowWritebackOp {
    __unsafe_unretained NVMTLTexture *shadowTex;
    __unsafe_unretained NVMTLTexture *dstTex;
    uint32_t colorIndex;
    uint32_t width;
    uint32_t height;
    uint32_t level;
    uint32_t slice;
    uint32_t xrFlags;
    bool isSubRectBacking;
    bool isXrShadow;
    bool forceStore;
};

static bool storeActionWantsStore(MTLStoreAction action) {
    return action == MTLStoreActionStore ||
           action == MTLStoreActionStoreAndMultisampleResolve ||
           action == MTLStoreActionUnknown;
}

static void executeShadowWritebackOps(NVMTLDevice *dev,
                                      NVMTLCommandBuffer *cmdBuf,
                                      const std::vector<NVMTLShadowWritebackOp> &ops,
                                      const MTLStoreAction colorStoreActions[NVMTL_MAX_COLOR_TARGETS]) {
    if (!dev || !cmdBuf || ops.empty()) {
        return;
    }
    const NVMTLDeviceInfo *hw = dev.hwInfo;
    bool emittedBarrier = false;
    for (const NVMTLShadowWritebackOp &op : ops) {
        if (!op.forceStore &&
            (op.colorIndex >= NVMTL_MAX_COLOR_TARGETS || !storeActionWantsStore(colorStoreActions[op.colorIndex]))) {
            continue;
        }
        if (op.isXrShadow) {
            if (!op.shadowTex || !op.dstTex) {
                continue;
            }
            emitXrConvertPass(
                dev, cmdBuf, op.shadowTex, op.level, op.slice, op.dstTex, op.level, op.slice, true, op.xrFlags);
            nvmtl_emit_barrier(hw, [cmdBuf ensurePushSpaceDwords:32u]);
            op.dstTex.rootTexture.xrShadowValid = YES;
            continue;
        }
        if (op.isSubRectBacking) {
            NVMTLTexture *root = op.dstTex ? op.dstTex.rootTexture : nil;
            if (!root || !root.subRectShadowTex) {
                continue;
            }
            if (!emittedBarrier) {
                nvmtl_emit_render_to_copy_barrier(hw, [cmdBuf ensurePushSpaceDwords:32u], false);
                emittedBarrier = true;
            }
            [cmdBuf trackResource:root access:kNVMTLResAccessWrite];
            emitSubRectIOSurfaceCopyOnPushBuf(hw, [cmdBuf ensurePushSpaceDwords:64u], root, true);
            markSubRectIOSurfaceSynced(cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
            continue;
        }
        if (!op.shadowTex || !op.dstTex || op.width == 0u || op.height == 0u) {
            continue;
        }
        if (!emittedBarrier) {
            nvmtl_emit_render_to_copy_barrier(hw, [cmdBuf ensurePushSpaceDwords:32u], false);
            emittedBarrier = true;
        }
        emitLinearShadowTextureCopy(hw, cmdBuf, op.shadowTex, op.dstTex, op.width, op.height, 0u, 0u, op.level, op.slice);
    }
    if (emittedBarrier) {
        NVMTLPushBuf *wbEndPb = [cmdBuf ensurePushSpaceDwords:40u];
        nvmtl_emit_copy_barrier(hw, wbEndPb);
        nvmtl_emit_render_stage_barrier(hw, wbEndPb, 0u, NVMTL_STAGE_BIT_FRAGMENT | NVMTL_STAGE_BIT_VERTEX);
    }
}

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

static void executeResolveOps(NVMTLDevice *dev,
                              NVMTLCommandBuffer *cmdBuf,
                              const std::vector<NVMTLResolveOp> &ops,
                              const MTLStoreAction colorStoreActions[NVMTL_MAX_COLOR_TARGETS],
                              MTLStoreAction depthStoreAction) {
    if (!dev || !cmdBuf || ops.empty()) {
        return;
    }
    NVMTLShaderCodeSlice vs = [dev builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
    if (!vs.valid) {
        return;
    }
    NVMTLShaderCodeSlice colorFs {};
    NVMTLShaderCodeSlice depthFs {};
    for (const NVMTLResolveOp &op : ops) {
        if (op.isDepth) {
            if (!storeActionWantsResolve(depthStoreAction)) {
                continue;
            }
            if (!depthFs.valid) {
                depthFs = [dev builtinShaderSlice:NVAIR_BUILTIN_MSAA_DEPTH_RESOLVE_FS];
            }
            if (!depthFs.valid) {
                continue;
            }
        } else {
            if (op.colorIndex >= NVMTL_MAX_COLOR_TARGETS ||
                !storeActionWantsResolve(colorStoreActions[op.colorIndex])) {
                continue;
            }
            if (!colorFs.valid) {
                colorFs = [dev builtinShaderSlice:NVAIR_BUILTIN_MSAA_RESOLVE_FS];
            }
            if (!colorFs.valid) {
                continue;
            }
        }

        const NVMTLTextureLayout *srcLay = op.srcTex.hwLayout;
        const NVMTLTextureLayout *dstLay = op.dstTex.hwLayout;
        if (!srcLay || !dstLay || op.srcTex.textureGpuVa == 0u || op.dstTex.textureGpuVa == 0u) {
            continue;
        }
        const uint32_t slices = op.sliceCount ? op.sliceCount : 1u;
        uint32_t dstW = dstLay->width >> op.dstLevel;
        uint32_t dstH = dstLay->height >> op.dstLevel;
        if (dstW == 0u)
            dstW = 1u;
        if (dstH == 0u)
            dstH = 1u;
        for (uint32_t s = 0u; s < slices; ++s) {
            NVMTLTextureViewDesc view {};
            view.mtl_pixel_format = static_cast<uint64_t>(op.srcTex.pixelFormat);
            view.view_type = NVMTL_VIEW_2D;
            view.base_level = op.srcLevel;
            view.num_levels = 1u;
            view.base_array_layer = op.srcSlice + s;
            view.array_len = 1u;
            view.swizzle[0] = NVMTL_SWIZZLE_R;
            view.swizzle[1] = NVMTL_SWIZZLE_G;
            view.swizzle[2] = NVMTL_SWIZZLE_B;
            view.swizzle[3] = NVMTL_SWIZZLE_A;
            NVMTLTicDesc tic {};
            if (!nvmtl_texture_pack_tic(dev.hwInfo, srcLay, &view, op.srcTex.textureGpuVa, &tic)) {
                continue;
            }
            uint32_t tmpTic = [dev allocTicSlotWithDescriptor:&tic];
            if (tmpTic == 0u) {
                continue;
            }
            [cmdBuf deferFreeTicSlot:tmpTic];
            if (op.isDepth) {
                emitFullscreenDepthResolvePass(dev,
                                               cmdBuf,
                                               vs,
                                               depthFs,
                                               op.dstTex,
                                               op.dstLevel,
                                               op.dstSlice + s,
                                               dstW,
                                               dstH,
                                               tmpTic,
                                               static_cast<uint32_t>(op.srcTex.sampleCount),
                                               op.depthFilter,
                                               op.yInvert ? dstH : 0u);
            } else {
                emitFullscreenBlitPass(dev,
                                       cmdBuf,
                                       vs,
                                       colorFs,
                                       op.dstTex,
                                       op.dstLevel,
                                       op.dstSlice + s,
                                       dstW,
                                       dstH,
                                       tmpTic,
                                       0u,
                                       static_cast<uint32_t>(op.srcTex.sampleCount),
                                       op.yInvert ? dstH : 0u);
            }
        }
        NVMTLTexture *dstRoot = op.dstTex.rootTexture;
        if (dstRoot && dstRoot.subRectShadowTex) {
            NVMTLPushBuf *wbPb = [cmdBuf ensurePushSpaceDwords:96u];
            nvmtl_emit_render_to_copy_barrier(dev.hwInfo, wbPb, false);
            [cmdBuf trackResource:dstRoot access:kNVMTLResAccessWrite];
            emitSubRectIOSurfaceCopyOnPushBuf(dev.hwInfo, wbPb, dstRoot, true);
            nvmtl_emit_copy_barrier(dev.hwInfo, wbPb);
            nvmtl_emit_render_stage_barrier(dev.hwInfo, wbPb, 0u, NVMTL_STAGE_BIT_FRAGMENT | NVMTL_STAGE_BIT_VERTEX);
            markSubRectIOSurfaceSynced(cmdBuf, dstRoot, dstRoot.surfaceRef ? IOSurfaceGetSeed(dstRoot.surfaceRef) : 0u);
        } else if (dstRoot && dstRoot.surfaceRef) {
            [cmdBuf invalidateSubRectBackingForRoot:dstRoot];
        }
        if (dstRoot && isXrPixelFormat(op.dstTex.pixelFormat)) {
            dstRoot.xrShadowValid = NO;
        }
    }
}

static void prepareRenderPassOnCommandBuffer(NVMTLDevice *dev,
                                             NVMTLCommandBuffer *cmdBuf,
                                             MTLRenderPassDescriptor *descriptor,
                                             NVMTLRenderPassDesc *outRp,
                                             MTLStoreAction outColorStores[NVMTL_MAX_COLOR_TARGETS],
                                             MTLStoreAction *outDepthStore,
                                             MTLStoreAction *outStencilStore,
                                             NSMutableArray **ioResolveTexRefs,
                                             std::vector<NVMTLResolveOp> *outResolveOps,
                                             NSMutableArray **ioShadowTexRefs,
                                             std::vector<NVMTLShadowWritebackOp> *outShadowOps,
                                             NSMutableArray **ioSampleBufRefs,
                                             std::vector<NVMTLEndSampleOp> *outEndSamples,
                                             NVMTLTexture *__strong outColorEffectiveTex[NVMTL_MAX_COLOR_TARGETS] = nullptr,
                                             bool recordHazards = false,
                                             bool checkPrevRender = false,
                                             bool *outHadEntryBarrier = nullptr) {
    memset(outRp, 0, sizeof(*outRp));
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        outColorStores[i] = MTLStoreActionDontCare;
        if (outColorEffectiveTex) {
            outColorEffectiveTex[i] = nil;
        }
    }
    *outDepthStore = MTLStoreActionDontCare;
    *outStencilStore = MTLStoreActionDontCare;

    uint32_t width = static_cast<uint32_t>(descriptor.renderTargetWidth);
    uint32_t height = static_cast<uint32_t>(descriptor.renderTargetHeight);
    const bool autoWidth = (width == 0u);
    const bool autoHeight = (height == 0u);
    const uint32_t layerCount =
        descriptor.renderTargetArrayLength ? static_cast<uint32_t>(descriptor.renderTargetArrayLength) : 1u;
    uint32_t maxColor = 0u;

    MTLRenderPassColorAttachmentDescriptorArray *colorArr = descriptor.colorAttachments;
    MTLRenderPassColorAttachmentDescriptor *cachedColorAtt[NVMTL_MAX_COLOR_TARGETS] {};
    id cachedColorRaw[NVMTL_MAX_COLOR_TARGETS] {};
    MTLRenderPassDepthAttachmentDescriptor *datt = descriptor.depthAttachment;
    MTLRenderPassStencilAttachmentDescriptor *satt = descriptor.stencilAttachment;
    id<MTLTexture> dsTex = datt.texture ? datt.texture : satt.texture;
    __unsafe_unretained id unwrappedDs = nvmtlUnwrapProxyUnretained(dsTex);
    bool passHasBlockLinear = (unwrappedDs && [unwrappedDs isKindOfClass:[NVMTLTexture class]]);
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = colorArr ? colorArr[i] : nil;
        cachedColorAtt[i] = att;
        id rawAtt = (att && att.texture) ? nvmtlUnwrapProxyUnretained(att.texture) : nil;
        cachedColorRaw[i] = rawAtt;
        if (!passHasBlockLinear && rawAtt && [rawAtt isKindOfClass:[NVMTLTexture class]]) {
            const NVMTLTextureLayout *lay = static_cast<NVMTLTexture *>(rawAtt).hwLayout;
            if (lay && !lay->is_linear) {
                passHasBlockLinear = true;
            }
        }
    }

    MTLRenderPassSampleBufferAttachmentDescriptorArray *cachedSba = nil;
    if ([dev hasCounterSampleBuffers] && [descriptor respondsToSelector:@selector(sampleBufferAttachments)]) {
        cachedSba = descriptor.sampleBufferAttachments;
    }
    if (recordHazards) {
        NVMTLPendingRtKey curWritten[10u] {};
        uint32_t curWrittenCount = 0u;
        BOOL curUnknown = (descriptor.visibilityResultBuffer != nil || [cmdBuf hasAnyResidencySets]) ? YES : NO;
        auto recordAtt = [&](MTLRenderPassAttachmentDescriptor *att, __unsafe_unretained id raw) {
            if (!att) {
                return;
            }
            if (att.resolveTexture != nil) {
                curUnknown = YES;
            }
            if (!raw) {
                return;
            }
            if (![raw isKindOfClass:[NVMTLTexture class]]) {
                curUnknown = YES;
                return;
            }
            NVMTLTexture *tex = static_cast<NVMTLTexture *>(raw);
            NVMTLTexture *root = tex.rootTexture;
            const BOOL zeroSid = (root.surfaceRef != nullptr && IOSurfaceGetID(root.surfaceRef) == 0u);
            const BOOL isUserHeapTex = (root.parentHeap != nil && !root.isPooledTexture);
            if (root.usesLinearShadow || root.subRectShadowTex || (root.hwLayout && root.hwLayout->is_linear) ||
                isXrPixelFormat(tex.pixelFormat) || root.backingBuffer || isUserHeapTex || zeroSid) {
                curUnknown = YES;
                return;
            }
            const uint64_t key = nvmtlSubRectBackingKey(root);
            if (key == 0ull || curWrittenCount >= 10u) {
                curUnknown = YES;
                return;
            }
            const uint32_t lvl = static_cast<uint32_t>(att.level + tex.ticBaseLevel);
            const uint32_t slc = (tex.textureType == MTLTextureType3D)
                                     ? static_cast<uint32_t>(att.depthPlane)
                                     : static_cast<uint32_t>(att.slice + tex.ticBaseSlice);
            curWritten[curWrittenCount++] = {key,
                                             static_cast<uint32_t>(tex.pixelFormat),
                                             static_cast<uint16_t>(lvl > UINT16_MAX ? UINT16_MAX : lvl),
                                             static_cast<uint16_t>(slc > UINT16_MAX ? UINT16_MAX : slc)};
        };
        for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
            recordAtt(cachedColorAtt[i], cachedColorRaw[i]);
        }
        __unsafe_unretained id dattRaw = (datt && datt.texture) ? nvmtlUnwrapProxyUnretained(datt.texture) : nil;
        __unsafe_unretained id sattRaw = (satt && satt.texture) ? nvmtlUnwrapProxyUnretained(satt.texture) : nil;
        recordAtt(datt, dattRaw);
        recordAtt(satt, sattRaw);
        if (!curUnknown && cachedSba) {
            for (NSUInteger i = 0u; i < 4u; ++i) {
                if (cachedSba[i].sampleBuffer != nil) {
                    curUnknown = YES;
                    break;
                }
            }
        }
        const BOOL emitted = [cmdBuf beginRenderPassWithWrittenKeys:curWritten
                                                              count:curWrittenCount
                                                            unknown:curUnknown
                                                    checkPrevRender:checkPrevRender ? YES : NO];
        if (emitted && outHadEntryBarrier) {
            *outHadEntryBarrier = true;
        }
    }
    bool didPreCopyShadow = false;

    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = cachedColorAtt[i];
        id unwrappedTex = cachedColorRaw[i];
        if (!att || !unwrappedTex) {
            continue;
        }
        [cmdBuf trackResource:unwrappedTex];
        outColorStores[i] = att.storeAction;
        if ([unwrappedTex isKindOfClass:[NVMTLTexture class]]) {
            NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(unwrappedTex);
            NVMTLTexture *rtTex = nvTex;
            uint32_t rtLevel = static_cast<uint32_t>(att.level + nvTex.ticBaseLevel);
            if (rtLevel > 0u) {
                [nvTex markExplicitHigherMipWritten];
            }
            uint32_t rtSlice = (nvTex.textureType == MTLTextureType3D)
                                   ? static_cast<uint32_t>(att.depthPlane)
                                   : static_cast<uint32_t>(att.slice + nvTex.ticBaseSlice);
            uint32_t attMipW = static_cast<uint32_t>(nvTex.width >> att.level);
            uint32_t attMipH = static_cast<uint32_t>(nvTex.height >> att.level);
            if (attMipW == 0u)
                attMipW = 1u;
            if (attMipH == 0u)
                attMipH = 1u;
            const bool needsShadowPreserve = (att.loadAction == MTLLoadActionLoad) ||
                                             (att.loadAction == MTLLoadActionDontCare);
            if (outShadowOps && isXrPixelFormat(nvTex.pixelFormat)) {
                NVMTLTexture *root = nvTex.rootTexture;
                const bool hasSubRect = (root && root.subRectShadowTex != nil);
                if (hasSubRect) {
                    [cmdBuf retainDriverObject:root];
                    if (ioShadowTexRefs) {
                        if (!*ioShadowTexRefs) {
                            *ioShadowTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
                        }
                        [*ioShadowTexRefs addObject:root];
                    }
                    uint32_t curSeed = 0u;
                    const bool needsPull = subRectIOSurfaceNeedsPull(cmdBuf, root, &curSeed);
                    if (needsShadowPreserve && needsPull) {
                        NVMTLPushBuf *pullPb = [cmdBuf ensurePushSpaceDwords:96u];
                        emitSubRectIOSurfaceCopyOnPushBuf(dev.hwInfo, pullPb, root, false);
                        nvmtl_emit_copy_barrier(dev.hwInfo, pullPb);
                        markSubRectIOSurfaceSynced(cmdBuf, root, curSeed);
                        didPreCopyShadow = true;
                    } else if (!needsShadowPreserve) {
                        markSubRectIOSurfaceSynced(cmdBuf, root, curSeed);
                    }
                }
                NVMTLTexture *xrShadow = [root ensureXrFloatShadowTexture];
                if (xrShadow) {
                    [cmdBuf trackResource:xrShadow access:kNVMTLResAccessReadWrite];
                    [cmdBuf retainDriverObject:xrShadow];
                    if (ioShadowTexRefs) {
                        if (!*ioShadowTexRefs) {
                            *ioShadowTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
                        }
                        [*ioShadowTexRefs addObject:nvTex];
                        [*ioShadowTexRefs addObject:xrShadow];
                    }
                    const uint32_t xrFlags = xrShaderFlagsForFormat(nvTex.pixelFormat);
                    if (needsShadowPreserve) {
                        emitXrConvertPass(
                            dev, cmdBuf, root, rtLevel, rtSlice, xrShadow, rtLevel, rtSlice, false, xrFlags);
                        nvmtl_emit_barrier(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:32u]);
                        didPreCopyShadow = true;
                    }
                    root.xrShadowValid = YES;
                    NVMTLShadowWritebackOp wbOp {};
                    wbOp.shadowTex = xrShadow;
                    wbOp.dstTex = root;
                    wbOp.colorIndex = i;
                    wbOp.level = rtLevel;
                    wbOp.slice = rtSlice;
                    wbOp.xrFlags = xrFlags;
                    wbOp.isXrShadow = true;
                    outShadowOps->push_back(wbOp);
                    if (hasSubRect) {
                        NVMTLShadowWritebackOp subWb {};
                        subWb.dstTex = root;
                        subWb.colorIndex = i;
                        subWb.isSubRectBacking = true;
                        outShadowOps->push_back(subWb);
                    }
                    rtTex = xrShadow;
                }
            } else if (outShadowOps && colorAttachmentNeedsLinearShadow(nvTex, passHasBlockLinear)) {
                NVMTLTexture *shadow = [nvTex ensureAlignedRenderTargetShadowTexture];
                if (shadow) {
                    [cmdBuf trackResource:shadow access:kNVMTLResAccessReadWrite];
                    [cmdBuf retainDriverObject:shadow];
                    if (ioShadowTexRefs) {
                        if (!*ioShadowTexRefs) {
                            *ioShadowTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
                        }
                        [*ioShadowTexRefs addObject:nvTex];
                        [*ioShadowTexRefs addObject:shadow];
                    }
                    const NVMTLTextureLayout *shLay = shadow.hwLayout;
                    const uint32_t copyW = shLay ? shLay->width : static_cast<uint32_t>(nvTex.width);
                    const uint32_t copyH = shLay ? shLay->height : static_cast<uint32_t>(nvTex.height);
                    if (needsShadowPreserve) {
                        emitLinearShadowTextureCopy(dev.hwInfo, cmdBuf, nvTex, shadow, copyW, copyH, rtLevel, rtSlice, 0u, 0u);
                        didPreCopyShadow = true;
                    }
                    NVMTLShadowWritebackOp wbOp {};
                    wbOp.shadowTex = shadow;
                    wbOp.dstTex = nvTex;
                    wbOp.colorIndex = i;
                    wbOp.width = copyW;
                    wbOp.height = copyH;
                    wbOp.level = rtLevel;
                    wbOp.slice = rtSlice;
                    outShadowOps->push_back(wbOp);
                    rtTex = shadow;
                    rtLevel = 0u;
                    rtSlice = 0u;
                }
            } else if (outShadowOps && nvTex.rootTexture.subRectShadowTex) {
                NVMTLTexture *root = nvTex.rootTexture;
                [cmdBuf retainDriverObject:root];
                if (ioShadowTexRefs) {
                    if (!*ioShadowTexRefs) {
                        *ioShadowTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
                    }
                    [*ioShadowTexRefs addObject:root];
                }
                uint32_t curSeed = 0u;
                const bool needsPull = subRectIOSurfaceNeedsPull(cmdBuf, root, &curSeed);
                if (needsShadowPreserve && needsPull) {
                    emitSubRectIOSurfaceCopyOnPushBuf(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:64u], root, false);
                    markSubRectIOSurfaceSynced(cmdBuf, root, curSeed);
                    didPreCopyShadow = true;
                } else if (!needsShadowPreserve) {
                    // Full-extent Clear initializes the entire shadow target; mark synced so mid-pass
                    // sampling never clobbers the live render target with stale backing data.
                    markSubRectIOSurfaceSynced(cmdBuf, root, curSeed);
                }
                NVMTLShadowWritebackOp wbOp {};
                wbOp.dstTex = root;
                wbOp.colorIndex = i;
                wbOp.isSubRectBacking = true;
                outShadowOps->push_back(wbOp);
            } else if (nvTex.rootTexture.surfaceRef) {
                [cmdBuf invalidateSubRectBackingForRoot:nvTex.rootTexture];
            }
            if (outColorEffectiveTex) {
                outColorEffectiveTex[i] = rtTex;
            }
            NVMTLColorAttachmentHW *dst = &outRp->color[i];
            dst->enabled = true;
            dst->is_compressed = rtTex.isCompressedVram ? true : false;
            dst->layout = rtTex.hwLayout;
            dst->gpu_va = rtTex.textureGpuVa;
            dst->mip_level = rtLevel;
            dst->base_slice = rtSlice;
            dst->slice_count = layerCount;
            dst->clear_width = attMipW;
            dst->clear_height = attMipH;
            dst->load_action = toHwLoadAction(att.loadAction);
            dst->clear_color[0] = att.clearColor.red;
            dst->clear_color[1] = att.clearColor.green;
            dst->clear_color[2] = att.clearColor.blue;
            dst->clear_color[3] = att.clearColor.alpha;
            maxColor = i + 1u;
            uint32_t mipW = static_cast<uint32_t>(nvTex.width >> att.level);
            uint32_t mipH = static_cast<uint32_t>(nvTex.height >> att.level);
            if (mipW == 0u)
                mipW = 1u;
            if (mipH == 0u)
                mipH = 1u;
            if (autoWidth && (width == 0u || mipW < width))
                width = mipW;
            if (autoHeight && (height == 0u || mipH < height))
                height = mipH;
            if (outRp->sample_count == 0u)
                outRp->sample_count = static_cast<uint32_t>(nvTex.sampleCount);

            id unwrappedRes = nvmtlUnwrapProxy(att.resolveTexture);
            if (unwrappedRes &&
                [unwrappedRes isKindOfClass:[NVMTLTexture class]] &&
                nvTex.sampleCount > 1u) {
                NVMTLTexture *resTex = static_cast<NVMTLTexture *>(unwrappedRes);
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
            }
        }
    }

    if (datt) {
        *outDepthStore = datt.storeAction;
    }
    if (satt) {
        *outStencilStore = satt.storeAction;
    }
    if (unwrappedDs && [unwrappedDs isKindOfClass:[NVMTLTexture class]]) {
        [cmdBuf trackResource:unwrappedDs];
        NVMTLTexture *nvDs = static_cast<NVMTLTexture *>(unwrappedDs);
        const NSUInteger dsLevel = datt.texture ? datt.level : satt.level;
        const NSUInteger dsSlice = datt.texture ? datt.slice : satt.slice;
        outRp->depth_stencil.has_depth = (datt && datt.texture != nil);
        outRp->depth_stencil.has_stencil = (satt && satt.texture != nil);
        outRp->depth_stencil.is_compressed = nvDs.isCompressedVram ? true : false;
        outRp->depth_stencil.layout = nvDs.hwLayout;
        outRp->depth_stencil.gpu_va = nvDs.textureGpuVa;
        outRp->depth_stencil.mip_level = static_cast<uint32_t>(dsLevel + nvDs.ticBaseLevel);
        outRp->depth_stencil.base_slice = static_cast<uint32_t>(dsSlice + nvDs.ticBaseSlice);
        outRp->depth_stencil.slice_count = layerCount;
        id unwrappedSt = (datt && datt.texture && satt && satt.texture &&
                          (datt.texture != satt.texture || datt.slice != satt.slice || datt.level != satt.level))
                             ? nvmtlUnwrapProxy(satt.texture)
                             : nil;
        if (unwrappedSt && [unwrappedSt isKindOfClass:[NVMTLTexture class]]) {
            NVMTLTexture *nvSt = static_cast<NVMTLTexture *>(unwrappedSt);
            [cmdBuf trackResource:nvSt];
            outRp->depth_stencil.stencil_is_compressed = nvSt.isCompressedVram ? true : false;
            outRp->depth_stencil.stencil_layout = nvSt.hwLayout;
            outRp->depth_stencil.stencil_gpu_va = nvSt.textureGpuVa;
            outRp->depth_stencil.stencil_mip_level = static_cast<uint32_t>(satt.level + nvSt.ticBaseLevel);
            outRp->depth_stencil.stencil_base_slice = static_cast<uint32_t>(satt.slice + nvSt.ticBaseSlice);
        }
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
        outRp->depth_stencil.clear_width = mipW;
        outRp->depth_stencil.clear_height = mipH;
        if (autoWidth && (width == 0u || mipW < width))
            width = mipW;
        if (autoHeight && (height == 0u || mipH < height))
            height = mipH;
        if (outRp->sample_count == 0u)
            outRp->sample_count = static_cast<uint32_t>(nvDs.sampleCount);

        id unwrappedDepthRes = (datt && datt.texture && datt.resolveTexture) ? nvmtlUnwrapProxy(datt.resolveTexture) : nil;
        if (unwrappedDepthRes &&
            [unwrappedDepthRes isKindOfClass:[NVMTLTexture class]] &&
            nvDs.sampleCount > 1u) {
            NVMTLTexture *resTex = static_cast<NVMTLTexture *>(unwrappedDepthRes);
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
        }
    }

    if (descriptor.visibilityResultBuffer) {
        [cmdBuf trackResource:descriptor.visibilityResultBuffer];
    }

    outRp->render_width = width ? width : 1u;
    outRp->render_height = height ? height : 1u;
    outRp->layer_count = layerCount;
    outRp->sample_count = outRp->sample_count ? outRp->sample_count : 1u;
    outRp->color_count = maxColor;

    if ([descriptor respondsToSelector:@selector(getSamplePositions:count:)]) {
        const NSUInteger programmedCount = [descriptor getSamplePositions:nullptr count:0u];
        if (programmedCount > 0u && programmedCount <= 8u) {
            MTLSamplePosition customPos[8] {};
            const NSUInteger posCount = [descriptor getSamplePositions:customPos count:programmedCount];
            if (posCount > 0u) {
                outRp->has_custom_sample_positions = true;
                for (uint32_t si = 0u; si < 8u; ++si) {
                    if (si < posCount) {
                        int px = static_cast<int>(lroundf(customPos[si].x * 16.0f));
                        int py = static_cast<int>(lroundf(customPos[si].y * 16.0f));
                        if (px < 0)
                            px = 0;
                        else if (px > 15)
                            px = 15;
                        if (py < 0)
                            py = 0;
                        else if (py > 15)
                            py = 15;
                        outRp->sample_pos_x[si] = static_cast<uint8_t>(px);
                        outRp->sample_pos_y[si] = static_cast<uint8_t>(py);
                    } else {
                        outRp->sample_pos_x[si] = 8u;
                        outRp->sample_pos_y[si] = 8u;
                    }
                }
            }
        }
    }

    if (didPreCopyShadow) {
        NVMTLPushBuf *syncPb = [cmdBuf ensurePushSpaceDwords:48u];
        nvmtl_emit_copy_barrier(dev.hwInfo, syncPb);
        nvmtl_emit_copy_to_render_barrier(dev.hwInfo, syncPb, true);
    }

    const size_t needDw =
        360u + static_cast<size_t>(maxColor) * 24u + static_cast<size_t>(layerCount) * (static_cast<size_t>(maxColor) + 2u) * 6u;
    NVMTLPushBuf *pb = [cmdBuf ensurePushSpaceDwords:needDw];
    nvmtl_emit_render_pass_begin(dev.hwInfo, pb, outRp);
    if ([dev statisticsCountersEnabled]) {
        nvmtl_emit_statistics_enable_3d(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:8u], true);
    }

    if (cachedSba) {
        MTLRenderPassSampleBufferAttachmentDescriptorArray *sba = cachedSba;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLRenderPassSampleBufferAttachmentDescriptor *sa = sba[i];
            id unwrappedSb = sa ? nvmtlUnwrapProxy(sa.sampleBuffer) : nil;
            if (!unwrappedSb || ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
                continue;
            }
            NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
            [cmdBuf trackResource:csb];
            if (!*ioSampleBufRefs) {
                *ioSampleBufRefs = [[NSMutableArray alloc] initWithCapacity:4];
            }
            [*ioSampleBufRefs addObject:csb];
            auto emitStart = [&](NSUInteger idx) {
                if (idx != MTLCounterDontSample && idx < csb.sampleCount) {
                    if (csb.isStatistic) {
                        uint64_t va = csb.backingGpuVa + static_cast<uint64_t>(idx) * 128ull;
                        nvmtl_emit_statistics_3d(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:48u], va, true);
                    } else {
                        uint64_t va = csb.backingGpuVa + static_cast<uint64_t>(idx) * 16ull;
                        nvmtl_emit_timestamp_3d(dev.hwInfo, [cmdBuf ensurePushSpaceDwords:16u], va, true);
                    }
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
}

static constexpr size_t kDetachedPushBytes = 64u * 1024u;

static void packCustomSamplePositions(const NVMTLRenderPassDesc &rp, BOOL *outHasCustom, uint32_t outLocs[4]) {
    if (!outHasCustom || !outLocs) {
        return;
    }
    *outHasCustom = rp.has_custom_sample_positions ? YES : NO;
    if (!rp.has_custom_sample_positions) {
        outLocs[0] = 0x88888888u;
        outLocs[1] = 0x88888888u;
        outLocs[2] = 0x88888888u;
        outLocs[3] = 0x88888888u;
        return;
    }
    outLocs[0] = (static_cast<uint32_t>((rp.sample_pos_y[0] << 4) | rp.sample_pos_x[0]) << 0u) |
                 (static_cast<uint32_t>((rp.sample_pos_y[1] << 4) | rp.sample_pos_x[1]) << 8u) |
                 (static_cast<uint32_t>((rp.sample_pos_y[2] << 4) | rp.sample_pos_x[2]) << 16u) |
                 (static_cast<uint32_t>((rp.sample_pos_y[3] << 4) | rp.sample_pos_x[3]) << 24u);
    outLocs[1] = (static_cast<uint32_t>((rp.sample_pos_y[4] << 4) | rp.sample_pos_x[4]) << 0u) |
                 (static_cast<uint32_t>((rp.sample_pos_y[5] << 4) | rp.sample_pos_x[5]) << 8u) |
                 (static_cast<uint32_t>((rp.sample_pos_y[6] << 4) | rp.sample_pos_x[6]) << 16u) |
                 (static_cast<uint32_t>((rp.sample_pos_y[7] << 4) | rp.sample_pos_x[7]) << 24u);
    outLocs[2] = 0x88888888u;
    outLocs[3] = 0x88888888u;
}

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

template <typename Allocate>
static NVMTLCbufBinding resolveHwCbuf(const NVMTLDeviceInfo *hwInfo,
                                      uint64_t zeroPageGpuVa,
                                      NVMTLPushBuf *pb,
                                      const NVMTLRootCbuf &root,
                                      uint32_t slot,
                                      uint32_t required,
                                      Allocate allocate,
                                      bool &didCopy,
                                      bool preCopyIsCompute = false,
                                      bool needPreCopyBarrier = true) {
    const uint64_t va = slot < NV_ROOT_CBUF_MAX_BUFFERS ? root.buffers[slot] : 0ull;
    const uint32_t len = slot < NV_ROOT_CBUF_MAX_BUFFERS ? root.buffer_sizes[slot] : 0u;
    if (va && len) {
        const uint32_t directSize = nvmtl_cbuf_binding_size(hwInfo, va, len);
        if (directSize && len >= required) {
            return {va, directSize};
        }

        // Reflection bounds every promoted load, including the last dynamically indexed element.
        // For unresolved raw GPUVAs (sentinel length 256 MiB) with unknown dynamic span, stay inside
        // the current 4 KiB page so Copy Engine DMA never crosses into an unmapped page (XID 31).
        const uint32_t pageRem = 4096u - static_cast<uint32_t>(va & 4095ull);
        const uint32_t fallbackSpan = (len == 0x10000000u) ? (pageRem ? pageRem : 4096u) : len;
        const uint32_t span = required ? required : fallbackSpan;
        const uint32_t bounded = span > NV_HW_CBUF_MAX_BYTES ? NV_HW_CBUF_MAX_BYTES : span;
        const uint32_t copyBytes = len < bounded ? len : bounded;
        const uint32_t allocBytes = (bounded + 255u) & ~255u;
        NVMTLGpuSlabAlloc tmp = allocate(allocBytes);
        if (tmp.valid && tmp.gpuVa && pb && (tmp.cpuPtr || allocBytes == copyBytes)) {
            if (allocBytes > copyBytes) {
                memset(static_cast<uint8_t *>(tmp.cpuPtr) + copyBytes, 0, allocBytes - copyBytes);
            }
            if (needPreCopyBarrier && (preCopyIsCompute || !didCopy)) {
                // Ensure prior 3D/Compute writes to the source buffer finish before Copy Engine reads it.
                if (preCopyIsCompute) {
                    nvmtl_emit_compute_barrier_scoped(hwInfo, pb, true, true, false, false);
                } else {
                    nvmtl_emit_render_to_copy_barrier(hwInfo, pb, true);
                }
            }
            if (nvmtl_emit_copy_buffer(hwInfo, pb, va, tmp.gpuVa, copyBytes)) {
                didCopy = true;
                return {tmp.gpuVa, allocBytes};
            }
        }
    }
    const uint32_t size = required >= 4096u ? 4096u : (required + 255u) & ~255u;
    return {zeroPageGpuVa, size ? size : 256u};
}

@implementation NVMTLRenderCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    const NVMTLDeviceInfo *_hwInfo;
    uint64_t _zeroPageGpuVa;
    BOOL _isDetached;
    BOOL _detachedEnded;
    BOOL _detachedMerged;
    BOOL _detOverflowError;
    BOOL _hasCustomSampleLocs;
    uint32_t _customSampleLocs[4];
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

    NVMTLRenderPipelineState *_basePipeline;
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
    uint32_t _objTgLengths[NV_ROOT_CBUF_MAX_TG_BUFFERS];
    uint64_t _meshBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _meshBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    __unsafe_unretained id _vsBufObjs[NV_ROOT_CBUF_MAX_BUFFERS];
    __unsafe_unretained id _fsBufObjs[NV_ROOT_CBUF_MAX_BUFFERS];
    __unsafe_unretained id _objBufObjs[NV_ROOT_CBUF_MAX_BUFFERS];
    __unsafe_unretained id _meshBufObjs[NV_ROOT_CBUF_MAX_BUFFERS];
    __unsafe_unretained id _vsTexObjs[NV_ROOT_CBUF_MAX_TEXTURES];
    __unsafe_unretained id _fsTexObjs[NV_ROOT_CBUF_MAX_TEXTURES];
    __unsafe_unretained id _objTexObjs[NV_ROOT_CBUF_MAX_TEXTURES];
    __unsafe_unretained id _meshTexObjs[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t _vsAttrStrideOverride[NVMTL_MAX_VERTEX_STREAMS];
    uint32_t _vsStreamDirtyMask;
    uint32_t _vsHwCbufDirtyMask;
    uint32_t _fsHwCbufDirtyMask;
    uint32_t _vsCbufPendingMask;
    uint32_t _fsCbufPendingMask;
    bool _vsBaseDrawPending;
    id<MTLBuffer> _lastIndexBuf;
    __unsafe_unretained id _lastIndexBufRaw;
    uint64_t _lastIndexBufBaseVa;
    uint64_t _lastIndexBufLen;
    uint32_t _lastIndexBufSegGen;
    uint64_t _fragAliasesRtMask[2];
    uint64_t _vertAliasesRtMask[2];
    uint8_t _fsAliasRtAttach[NV_ROOT_CBUF_MAX_TEXTURES];
    uint8_t _vsAliasRtAttach[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t _fsOrigTexTic[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t _vsOrigTexTic[NV_ROOT_CBUF_MAX_TEXTURES];
    uint64_t _fsSnapOverrideMask[2];
    uint64_t _vsSnapOverrideMask[2];
    NVMTLTexture *_rtSnapTex[NVMTL_MAX_COLOR_TARGETS];
    bool _rtSnapFromCmdBuf[NVMTL_MAX_COLOR_TARGETS];
    bool _rtSnapFromCmdBufCache[NVMTL_MAX_COLOR_TARGETS];
    bool _rtSnapValid[NVMTL_MAX_COLOR_TARGETS];
    bool _rtSnapHasFullBase[NVMTL_MAX_COLOR_TARGETS];
    bool _rtSnapFullDirty[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _rtSnapDirtyCount[NVMTL_MAX_COLOR_TARGETS];
    NVMTLRtSnapRect _rtSnapDirtyRects[NVMTL_MAX_COLOR_TARGETS][kNVMTLRtSnapMaxRects];
    uint8_t _rtSnapWroteMask;
    bool _flushed3dToL2;
    bool _flushedForCompute;
    bool _rtSnapMipsCopied[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _rtSnapViewTic[NVMTL_MAX_COLOR_TARGETS];
    MTLPixelFormat _rtSnapViewFmt[NVMTL_MAX_COLOR_TARGETS];
    MTLTextureType _rtSnapViewType[NVMTL_MAX_COLOR_TARGETS];
    NSUInteger _rtSnapViewLvls[NVMTL_MAX_COLOR_TARGETS];
    MTLTextureSwizzleChannels _rtSnapViewSwiz[NVMTL_MAX_COLOR_TARGETS];
    NSUInteger _rtSnapViewW[NVMTL_MAX_COLOR_TARGETS];
    NSUInteger _rtSnapViewH[NVMTL_MAX_COLOR_TARGETS];
    NSMutableArray *_rtSnapViewRefs;
    uint64_t _fragAliasesLinearShadowMask[2];
    uint64_t _vertAliasesLinearShadowMask[2];
    uint8_t _fsAliasLinearShadowAttach[NV_ROOT_CBUF_MAX_TEXTURES];
    uint8_t _vsAliasLinearShadowAttach[NV_ROOT_CBUF_MAX_TEXTURES];
    uint64_t _fragAliasesSubRectShadowMask[2];
    uint64_t _vertAliasesSubRectShadowMask[2];
    uint8_t _fsAliasSubRectAttach[NV_ROOT_CBUF_MAX_TEXTURES];
    uint8_t _vsAliasSubRectAttach[NV_ROOT_CBUF_MAX_TEXTURES];
    bool _detHasStorageWrite;
    bool _detUsedComputeEngine;
    bool _detInvalidateRtSnapshots;
    bool _hasDrawnAny;
    uint8_t _colorSnapDirtyMask;
    uint8_t _colorShadowDirtyMask;
    uint8_t _colorBarrierDirtyMask;
    bool _sampleStateDirty;
    bool _hasDepth;
    bool _hasStencil;
    bool _nullBufferBindsEnabled;
    uint32_t _rasterDirtyMask;
    uint16_t _cbufAlign;
    bool _canonicalRasterDirty;
    bool _bufAlignDirty;
    bool _dsDirty;
    bool _vsCbufDirty;
    bool _fsCbufDirty;
    bool _objCbufDirty;
    bool _meshCbufDirty;
    uint32_t _frontStencilRef;
    uint32_t _backStencilRef;
    uint32_t _drawId;
    uint64_t _lastVsCbVa;
    uint64_t _lastFsCbVa;
    uint64_t _lastObjCbVa;
    uint64_t _lastMeshCbVa;
    uint64_t _visBufVa;
    uint64_t _visBufLen;
    bool _visActive;
    bool _hadPassStorageWrite;
    uint64_t _visOffset;
    MTLStoreAction _colorStoreActions[NVMTL_MAX_COLOR_TARGETS];
    MTLStoreAction _depthStoreAction;
    MTLStoreAction _stencilStoreAction;
    NVMTLTexture *_colorAttachTex[NVMTL_MAX_COLOR_TARGETS];
    NVMTLTexture *_colorAttachEffectiveTex[NVMTL_MAX_COLOR_TARGETS];
    __unsafe_unretained NVMTLTexture *_colorAttachRoot[NVMTL_MAX_COLOR_TARGETS];
    uint64_t _colorAttachVa[NVMTL_MAX_COLOR_TARGETS];
    IOSurfaceID _colorAttachSurfId[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachSurfPlane[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachMask;
    uint32_t _colorAttachLevel[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachSlice[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachTrueLevel[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachTrueSlice[NVMTL_MAX_COLOR_TARGETS];
    std::vector<std::tuple<uint64_t, const void *, uint32_t>> _detPulledSubRectRoots;
    NVMTLTexture *_depthAttachTex;
    uint32_t _depthAttachLevel;
    uint32_t _depthAttachSlice;
    uint32_t _depthResolveFilter;
    uint32_t _rpLayerCount;
    NSMutableArray *_resolveTexRefs;
    std::vector<NVMTLResolveOp> _resolveOps;
    NSMutableArray *_shadowTexRefs;
    std::vector<NVMTLShadowWritebackOp> _shadowOps;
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
        _rasterDirtyMask |= NVMTL_RASTER_BIT_OPENGL_MODE;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if ((_viewportValidMask & (1u << i)) != 0u) {
                _viewports[i].opengl_mode = wantGlMode;
                nvmtl_emit_viewport(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], i, &_viewports[i]);
            }
        }
    }
    if (_hw3d.raster.point_coord_lower_left != wantPointLl) {
        _hw3d.raster.point_coord_lower_left = wantPointLl;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_POINT_COORD;
    }
    if (_hw3d.raster.primitive_restart_enable != wantPrimEn ||
        _hw3d.raster.primitive_restart_index != wantPrimIdx ||
        (!_hw3d.pipeline_is_mesh && _hw3d.hw_prim_restart_disabled_by_mesh)) {
        _hw3d.raster.primitive_restart_enable = wantPrimEn;
        _hw3d.raster.primitive_restart_index = wantPrimIdx;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_PRIM_RESTART;
    }
    _canonicalRasterDirty = false;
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
    _cbufAlign = (_nvDevice.hwInfo && _nvDevice.hwInfo->sm >= 75u) ? 64u : 256u;
    _rasterDirtyMask = NVMTL_RASTER_ALL;
    _canonicalRasterDirty = true;
    _bufAlignDirty = true;
    _depthStencil = nil;
    _dsDirty = true;
    _vsCbufDirty = true;
    _fsCbufDirty = true;
    _objCbufDirty = true;
    _meshCbufDirty = true;
    _emittedHwPipe = nullptr;
    _lastVsCbVa = 0u;
    _lastFsCbVa = 0u;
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
    memset(_vsBufObjs, 0, sizeof(_vsBufObjs));
    memset(_fsBufObjs, 0, sizeof(_fsBufObjs));
    memset(_objBufObjs, 0, sizeof(_objBufObjs));
    memset(_meshBufObjs, 0, sizeof(_meshBufObjs));
    memset(_vsTexObjs, 0, sizeof(_vsTexObjs));
    memset(_fsTexObjs, 0, sizeof(_fsTexObjs));
    memset(_objTexObjs, 0, sizeof(_objTexObjs));
    memset(_meshTexObjs, 0, sizeof(_meshTexObjs));
    for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_STREAMS; ++i) {
        _vsAttrStrideOverride[i] = 0xffffffffu;
    }
    _vsStreamDirtyMask = 0u;
    _vsHwCbufDirtyMask = 0u;
    _fsHwCbufDirtyMask = 0u;
    _vsCbufPendingMask = 0u;
    _fsCbufPendingMask = 0u;
    _vsBaseDrawPending = false;
    _lastIndexBuf = nil;
    _lastIndexBufRaw = nil;
    _lastIndexBufBaseVa = 0u;
    _lastIndexBufLen = 0u;
    _lastIndexBufSegGen = 0u;
    _fragAliasesRtMask[0] = 0ull;
    _fragAliasesRtMask[1] = 0ull;
    _vertAliasesRtMask[0] = 0ull;
    _vertAliasesRtMask[1] = 0ull;
    memset(_fsAliasRtAttach, 0xff, sizeof(_fsAliasRtAttach));
    memset(_vsAliasRtAttach, 0xff, sizeof(_vsAliasRtAttach));
    memset(_fsOrigTexTic, 0, sizeof(_fsOrigTexTic));
    memset(_vsOrigTexTic, 0, sizeof(_vsOrigTexTic));
    _fsSnapOverrideMask[0] = 0ull;
    _fsSnapOverrideMask[1] = 0ull;
    _vsSnapOverrideMask[0] = 0ull;
    _vsSnapOverrideMask[1] = 0ull;
    memset(_rtSnapFromCmdBuf, 0, sizeof(_rtSnapFromCmdBuf));
    memset(_rtSnapFromCmdBufCache, 0, sizeof(_rtSnapFromCmdBufCache));
    memset(_rtSnapValid, 0, sizeof(_rtSnapValid));
    memset(_rtSnapHasFullBase, 0, sizeof(_rtSnapHasFullBase));
    memset(_rtSnapFullDirty, 1, sizeof(_rtSnapFullDirty));
    memset(_rtSnapDirtyCount, 0, sizeof(_rtSnapDirtyCount));
    _rtSnapWroteMask = 0u;
    _flushed3dToL2 = false;
    _flushedForCompute = false;
    memset(_rtSnapMipsCopied, 0, sizeof(_rtSnapMipsCopied));
    memset(_rtSnapViewTic, 0, sizeof(_rtSnapViewTic));
    _fragAliasesLinearShadowMask[0] = 0ull;
    _fragAliasesLinearShadowMask[1] = 0ull;
    _vertAliasesLinearShadowMask[0] = 0ull;
    _vertAliasesLinearShadowMask[1] = 0ull;
    memset(_fsAliasLinearShadowAttach, 0xff, sizeof(_fsAliasLinearShadowAttach));
    memset(_vsAliasLinearShadowAttach, 0xff, sizeof(_vsAliasLinearShadowAttach));
    _fragAliasesSubRectShadowMask[0] = 0ull;
    _fragAliasesSubRectShadowMask[1] = 0ull;
    _vertAliasesSubRectShadowMask[0] = 0ull;
    _vertAliasesSubRectShadowMask[1] = 0ull;
    memset(_fsAliasSubRectAttach, 0xff, sizeof(_fsAliasSubRectAttach));
    memset(_vsAliasSubRectAttach, 0xff, sizeof(_vsAliasSubRectAttach));
    _detHasStorageWrite = false;
    _detUsedComputeEngine = false;
    _detInvalidateRtSnapshots = false;
    _hasDrawnAny = false;
    _colorSnapDirtyMask = 0u;
    _colorShadowDirtyMask = 0u;
    _colorBarrierDirtyMask = 0u;
    _sampleStateDirty = true;

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:96u];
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
    // Reset scissor slots 1..15 to disabled so a prior multi-scissor pass cannot leak active HW scissors.
    for (uint32_t s = 1u; s < 16u; ++s) {
        nvmtl_emit_scissor_disable(_nvDevice.hwInfo, pb, s);
    }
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

- (void)trackRes:(nullable __unsafe_unretained id)resource access:(uint32_t)access {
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
    _lastIndexBuf = nil;
    _lastIndexBufRaw = nil;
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
    return [self initWithCommandBuffer:commandBuffer descriptor:descriptor hadEntryBarrier:NO];
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor
                               hadEntryBarrier:(BOOL)hadEntryBarrier {
    return [self initWithCommandBuffer:commandBuffer
                            descriptor:descriptor
                       hadEntryBarrier:hadEntryBarrier
                         recordHazards:NO
                       checkPrevRender:NO];
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor
                               hadEntryBarrier:(BOOL)hadEntryBarrier
                                 recordHazards:(BOOL)recordHazards
                               checkPrevRender:(BOOL)checkPrevRender {
    if (!commandBuffer || !descriptor) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer descriptor:descriptor];
    if (!self) {
        return nil;
    }

    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    _hwInfo = _nvDevice.hwInfo;
    _zeroPageGpuVa = _nvDevice.zeroPageGpuVa;
    _isDetached = NO;

    NVMTLRenderPassDesc rp {};
    NSMutableArray *resolveRefs = nil;
    NSMutableArray *shadowRefs = nil;
    NSMutableArray *sampleRefs = nil;
    bool lazyEntryBarrier = hadEntryBarrier ? true : false;
    prepareRenderPassOnCommandBuffer(_nvDevice,
                                     _cmdBuf,
                                     descriptor,
                                     &rp,
                                     _colorStoreActions,
                                     &_depthStoreAction,
                                     &_stencilStoreAction,
                                     &resolveRefs,
                                     &_resolveOps,
                                     &shadowRefs,
                                     &_shadowOps,
                                     &sampleRefs,
                                     &_endSampleOps,
                                     _colorAttachEffectiveTex,
                                     recordHazards ? true : false,
                                     checkPrevRender ? true : false,
                                     &lazyEntryBarrier);
    hadEntryBarrier = lazyEntryBarrier ? YES : NO;
    _resolveTexRefs = resolveRefs;
    _shadowTexRefs = shadowRefs;
    _sampleBufRefs = sampleRefs;
    _rpLayerCount = rp.layer_count ? rp.layer_count : 1u;
    uint8_t clearedColorMask = 0u;
    _colorAttachMask = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        __unsafe_unretained id rawAtt = att ? nvmtlUnwrapProxyUnretained(att.texture) : nil;
        if (rawAtt && [rawAtt isKindOfClass:[NVMTLTexture class]]) {
            _colorAttachTex[i] = static_cast<NVMTLTexture *>(rawAtt);
            if (!_colorAttachEffectiveTex[i]) {
                _colorAttachEffectiveTex[i] = _colorAttachTex[i];
            }
            NVMTLTexture *attRoot = _colorAttachTex[i].rootTexture;
            _colorAttachRoot[i] = attRoot;
            _colorAttachVa[i] = attRoot.textureGpuVa;
            _colorAttachSurfId[i] = attRoot.surfaceRef ? IOSurfaceGetID(attRoot.surfaceRef) : 0u;
            _colorAttachSurfPlane[i] = attRoot.surfaceRef ? static_cast<uint32_t>([attRoot iosurfacePlane]) : 0u;
            _colorAttachMask |= (1u << i);
            _colorAttachLevel[i] = rp.color[i].mip_level;
            _colorAttachSlice[i] = rp.color[i].base_slice;
            _colorAttachTrueLevel[i] = static_cast<uint32_t>(att.level + _colorAttachTex[i].ticBaseLevel);
            _colorAttachTrueSlice[i] = (_colorAttachTex[i].textureType == MTLTextureType3D)
                                           ? static_cast<uint32_t>(att.depthPlane)
                                           : static_cast<uint32_t>(att.slice + _colorAttachTex[i].ticBaseSlice);
            if (rp.color[i].enabled && rp.color[i].load_action == NVMTL_LOAD_CLEAR) {
                clearedColorMask |= static_cast<uint8_t>(1u << i);
            }
        }
    }
    MTLRenderPassDepthAttachmentDescriptor *datt = descriptor.depthAttachment;
    __unsafe_unretained id rawDatt = datt ? nvmtlUnwrapProxyUnretained(datt.texture) : nil;
    if (rawDatt && [rawDatt isKindOfClass:[NVMTLTexture class]]) {
        _depthAttachTex = static_cast<NVMTLTexture *>(rawDatt);
        _depthAttachLevel = rp.depth_stencil.mip_level;
        _depthAttachSlice = rp.depth_stencil.base_slice;
        _depthResolveFilter = toHwDepthResolveFilter(datt.depthResolveFilter);
    }
    packCustomSamplePositions(rp, &_hasCustomSampleLocs, _customSampleLocs);
    readRenderPassOpenGLFlags(descriptor, &_hw3d.pass_opengl_mode, &_hw3d.pass_point_coord_y_flip);

    [self initCommonStateWithRenderWidth:rp.render_width
                            renderHeight:rp.render_height
                                hasDepth:rp.depth_stencil.has_depth ? YES : NO
                              hasStencil:rp.depth_stencil.has_stencil ? YES : NO
                        visibilityBuffer:descriptor.visibilityResultBuffer];
    _colorSnapDirtyMask = clearedColorMask;
    _colorShadowDirtyMask = clearedColorMask;
    _colorBarrierDirtyMask = clearedColorMask;
    bool hasShadowAttach = false;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        if ((_colorAttachMask & (1u << i)) == 0u) {
            continue;
        }
        const bool isShadow = (_colorAttachEffectiveTex[i] != _colorAttachTex[i]);
        if (isShadow) {
            hasShadowAttach = true;
            [_cmdBuf invalidateRtSnapshotsForTexture:_colorAttachEffectiveTex[i]];
        }
        if (rp.color[i].enabled && rp.color[i].load_action == NVMTL_LOAD_LOAD && !isShadow) {
            _rtSnapFullDirty[i] = false;
            _rtSnapDirtyCount[i] = 0u;
        } else {
            _rtSnapFullDirty[i] = true;
            _rtSnapDirtyCount[i] = 0u;
            _rtSnapWroteMask |= static_cast<uint8_t>(1u << i);
        }
    }
    const bool cleanEntry = (hadEntryBarrier && clearedColorMask == 0u && !hasShadowAttach);
    _flushed3dToL2 = cleanEntry;
    _flushedForCompute = cleanEntry;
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
                            hasCustomSampleLocs:(BOOL)hasCustomSampleLocs
                               customSampleLocs:(nullable const uint32_t *)customSampleLocs
                                 colorAttachTex:(NVMTLTexture *const _Nullable *_Nullable)colorAttachTex
                        colorAttachEffectiveTex:(NVMTLTexture *const _Nullable *_Nullable)colorAttachEffectiveTex
                               colorAttachLevel:(nullable const uint32_t *)colorAttachLevel
                               colorAttachSlice:(nullable const uint32_t *)colorAttachSlice
                           colorAttachTrueLevel:(nullable const uint32_t *)colorAttachTrueLevel
                           colorAttachTrueSlice:(nullable const uint32_t *)colorAttachTrueSlice
                       initialColorClearBarrier:(BOOL)initialColorClearBarrier {
    if (!device) {
        return nil;
    }
    self = [super init];
    if (!self) {
        return nil;
    }

    _cmdBuf = nil;
    _nvDevice = device;
    _hwInfo = device.hwInfo;
    _zeroPageGpuVa = device.zeroPageGpuVa;
    _isDetached = YES;
    _detachedEnded = NO;
    _detachedMerged = NO;
    _hasCustomSampleLocs = hasCustomSampleLocs;
    if (hasCustomSampleLocs && customSampleLocs) {
        memcpy(_customSampleLocs, customSampleLocs, sizeof(_customSampleLocs));
    } else {
        _customSampleLocs[0] = 0x88888888u;
        _customSampleLocs[1] = 0x88888888u;
        _customSampleLocs[2] = 0x88888888u;
        _customSampleLocs[3] = 0x88888888u;
    }
    _rpLayerCount = 1u;
    _colorAttachMask = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        _colorAttachTex[i] = colorAttachTex ? colorAttachTex[i] : nil;
        _colorAttachEffectiveTex[i] =
            (colorAttachEffectiveTex && colorAttachEffectiveTex[i]) ? colorAttachEffectiveTex[i] : _colorAttachTex[i];
        _colorAttachLevel[i] = colorAttachLevel ? colorAttachLevel[i] : 0u;
        _colorAttachSlice[i] = colorAttachSlice ? colorAttachSlice[i] : 0u;
        _colorAttachTrueLevel[i] = colorAttachTrueLevel ? colorAttachTrueLevel[i] : 0u;
        _colorAttachTrueSlice[i] = colorAttachTrueSlice ? colorAttachTrueSlice[i] : 0u;
        if (_colorAttachTex[i]) {
            NVMTLTexture *attRoot = _colorAttachTex[i].rootTexture;
            _colorAttachRoot[i] = attRoot;
            _colorAttachVa[i] = attRoot.textureGpuVa;
            _colorAttachSurfId[i] = attRoot.surfaceRef ? IOSurfaceGetID(attRoot.surfaceRef) : 0u;
            _colorAttachSurfPlane[i] = attRoot.surfaceRef ? static_cast<uint32_t>([attRoot iosurfacePlane]) : 0u;
            _colorAttachMask |= (1u << i);
        }
    }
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
                            renderHeight:(renderHeight ? renderHeight : 1u)
                                hasDepth:hasDepth
                              hasStencil:hasStencil
                        visibilityBuffer:visibilityBuffer];
    const uint8_t initMask = initialColorClearBarrier ? static_cast<uint8_t>(_colorAttachMask) : 0u;
    _colorSnapDirtyMask = initMask;
    _colorShadowDirtyMask = initMask;
    _colorBarrierDirtyMask = initMask;
    return self;
}

- (BOOL)subRectNeedsPull:(NVMTLTexture *)root outSeed:(uint32_t *)outSeed {
    if (!root || !root.subRectShadowTex) {
        return NO;
    }
    if (_cmdBuf) {
        return [_cmdBuf subRectNeedsPullForRoot:root outSeed:outSeed];
    }
    const uint32_t curSeed = root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u;
    if (outSeed) {
        *outSeed = curSeed;
    }
    const uint64_t bKey = nvmtlSubRectBackingKey(root);
    const void *rPtr = (__bridge const void *)root;
    for (const auto &entry : _detPulledSubRectRoots) {
        if (std::get<0>(entry) == bKey && std::get<1>(entry) == rPtr) {
            return (std::get<2>(entry) != curSeed) ? YES : NO;
        }
    }
    return YES;
}

- (void)markSubRectSynced:(NVMTLTexture *)root seed:(uint32_t)seed {
    if (!root || !root.subRectShadowTex) {
        return;
    }
    if (_cmdBuf) {
        [_cmdBuf markSubRectSyncedForRoot:root seed:seed];
        return;
    }
    root.subRectShadowSynced = YES;
    root.subRectLastSeed = seed;
    const uint64_t bKey = nvmtlSubRectBackingKey(root);
    const void *rPtr = (__bridge const void *)root;
    bool updated = false;
    for (auto it = _detPulledSubRectRoots.begin(); it != _detPulledSubRectRoots.end();) {
        if (std::get<0>(*it) == bKey && std::get<1>(*it) != rPtr) {
            it = _detPulledSubRectRoots.erase(it);
            continue;
        }
        if (std::get<0>(*it) == bKey && std::get<1>(*it) == rPtr) {
            std::get<2>(*it) = seed;
            updated = true;
        }
        ++it;
    }
    if (!updated) {
        _detPulledSubRectRoots.emplace_back(bKey, rPtr, seed);
    }
}

- (void)handleStorageWriteTexture:(nullable id)texObj {
    if (!texObj) {
        return;
    }
    [self trackRes:texObj access:kNVMTLResAccessWrite];
    if (![texObj isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texObj);
    NVMTLTexture *root = nvTex.rootTexture;
    if (!root) {
        return;
    }
    if (isXrPixelFormat(nvTex.pixelFormat)) {
        root.xrShadowValid = NO;
    }
    if (root.subRectShadowTex) {
        uint32_t curSeed = 0u;
        if ([self subRectNeedsPull:root outSeed:&curSeed]) {
            NVMTLPushBuf *pullPb = [self pushBufEnsureDwords:112u];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, root, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
            nvmtl_emit_render_stage_barrier(
                _nvDevice.hwInfo, pullPb, 0u, NVMTL_STAGE_BIT_FRAGMENT | NVMTL_STAGE_BIT_VERTEX);
            [self markSubRectSynced:root seed:curSeed];
        } else {
            [self markSubRectSynced:root seed:(root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u)];
        }
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf retainDriverObject:root];
        } else {
            [self trackRes:root access:kNVMTLResAccessReadWrite];
        }
        if (!_shadowTexRefs) {
            _shadowTexRefs = [[NSMutableArray alloc] initWithCapacity:4];
        }
        if (![_shadowTexRefs containsObject:root]) {
            [_shadowTexRefs addObject:root];
        }
        bool found = false;
        for (NVMTLShadowWritebackOp &existing : _shadowOps) {
            if (existing.isSubRectBacking && existing.dstTex == root) {
                existing.forceStore = true;
                found = true;
                break;
            }
        }
        if (!found) {
            NVMTLShadowWritebackOp wbOp {};
            wbOp.dstTex = root;
            wbOp.colorIndex = NVMTL_MAX_COLOR_TARGETS;
            wbOp.isSubRectBacking = true;
            wbOp.forceStore = true;
            _shadowOps.push_back(wbOp);
        }
    } else if (root.surfaceRef && !_isDetached && _cmdBuf) {
        [_cmdBuf invalidateSubRectBackingForRoot:root];
    }
}

- (void)syncSubRectAliasWithAttach:(uint32_t)c sampledTex:(NVMTLTexture *)nvTex dstStages:(uint32_t)dstStages {
    if (c >= NVMTL_MAX_COLOR_TARGETS || !_colorAttachTex[c] || !nvTex) {
        return;
    }
    NVMTLTexture *rtRoot = _colorAttachTex[c].rootTexture;
    NVMTLTexture *nvRoot = nvTex.rootTexture;
    if (!rtRoot || !nvRoot || rtRoot == nvRoot) {
        return;
    }
    nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
    if (rtRoot.subRectShadowTex) {
        [self trackRes:rtRoot access:kNVMTLResAccessWrite];
        NVMTLPushBuf *wbPb = [self pushBufEnsureDwords:96u];
        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, rtRoot, true);
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf invalidateSubRectBackingForRoot:rtRoot];
        }
        [self markSubRectSynced:rtRoot seed:(rtRoot.surfaceRef ? IOSurfaceGetSeed(rtRoot.surfaceRef) : 0u)];
    }
    if (nvRoot.subRectShadowTex) {
        [self trackRes:nvRoot access:kNVMTLResAccessReadWrite];
        NVMTLPushBuf *pullPb = [self pushBufEnsureDwords:96u];
        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, nvRoot, false);
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
        [self markSubRectSynced:nvRoot seed:(nvRoot.surfaceRef ? IOSurfaceGetSeed(nvRoot.surfaceRef) : 0u)];
    }
    nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], 0u, dstStages);
}

- (nullable NVMTLTexture *)ensureRtSelfSampleSnapshotForAttach:(uint32_t)c
                                                        width:(uint32_t)w
                                                       height:(uint32_t)h
                                                       slices:(uint32_t)slices
                                                    mipLevels:(uint32_t)mipLevels
                                             needStorageWrite:(BOOL)needStorageWrite {
    if (c >= NVMTL_MAX_COLOR_TARGETS || !_colorAttachEffectiveTex[c] || w == 0u || h == 0u || slices == 0u) {
        return nil;
    }
    if (mipLevels == 0u) {
        mipLevels = 1u;
    }
    NVMTLTexture *eff = _colorAttachEffectiveTex[c];
    NVMTLTexture *existing = _rtSnapTex[c];
    if (existing && existing.width == w && existing.height == h &&
        existing.arrayLength == slices && existing.mipmapLevelCount == mipLevels &&
        existing.pixelFormat == eff.pixelFormat &&
        (!needStorageWrite || (existing.usage & MTLTextureUsageShaderWrite) != 0u)) {
        return existing;
    }
    NVMTLTexture *snap = nil;
    bool fromCmdBuf = false;
    bool fromCmdBufCache = false;
    bool cachedHasFullBase = false;
    bool cachedFullDirty = true;
    NVMTLRtSnapRect cachedRects[kNVMTLRtSnapMaxRects] {};
    uint32_t cachedCount = 0u;
    const NVMTLTextureLayout *effLay = eff.hwLayout;
    const bool isLinearShadow = (eff != _colorAttachTex[c] && !isXrPixelFormat(_colorAttachTex[c].pixelFormat));
    const uint32_t effLvl = isLinearShadow ? 0u : _colorAttachLevel[c];
    const uint32_t effSlice = isLinearShadow ? 0u : _colorAttachSlice[c];
    const uint32_t rtW = effLay ? std::max<uint32_t>(1u, effLay->width >> effLvl) : 0u;
    const uint32_t rtH = effLay ? std::max<uint32_t>(1u, effLay->height >> effLvl) : 0u;
    if (slices == 1u && mipLevels == 1u && !_isDetached && _cmdBuf && effLay && !effLay->is_linear &&
        !eff.isCompressedVram && eff == _colorAttachTex[c] && w == rtW && h == rtH &&
        eff.rootTexture.buffer == nil && !eff.rootTexture.isAliasable) {
        snap = [_cmdBuf checkoutCachedRtSnapshotForEffective:eff
                                                       level:effLvl
                                                       slice:effSlice
                                                       width:w
                                                      height:h
                                                   mipLevels:mipLevels
                                            needStorageWrite:needStorageWrite
                                              outHasFullBase:&cachedHasFullBase
                                                outFullDirty:&cachedFullDirty
                                               outDirtyRects:cachedRects
                                               outDirtyCount:&cachedCount];
        if (snap) {
            fromCmdBuf = true;
            fromCmdBufCache = true;
        }
    }
    if (!snap && slices == 1u && !_isDetached && _cmdBuf) {
        snap = [_cmdBuf acquireExactCopyStagingTextureForSource:eff
                                                          width:w
                                                         height:h
                                                      mipLevels:mipLevels
                                               needStorageWrite:needStorageWrite];
        fromCmdBuf = (snap != nil);
    }
    if (!snap) {
        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
        desc.pixelFormat = eff.pixelFormat;
        desc.width = w;
        desc.height = h;
        desc.depth = 1u;
        desc.mipmapLevelCount = mipLevels;
        desc.arrayLength = slices;
        desc.sampleCount = 1u;
        desc.textureType = (slices > 1u) ? MTLTextureType2DArray : MTLTextureType2D;
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView |
                     (needStorageWrite ? MTLTextureUsageShaderWrite : 0u);
        id<MTLTexture> raw = [_nvDevice newTextureWithDescriptor:desc];
        if (!raw || ![raw isKindOfClass:[NVMTLTexture class]]) {
            return nil;
        }
        snap = static_cast<NVMTLTexture *>(raw);
        [self trackRes:snap access:kNVMTLResAccessReadWrite];
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf retainDriverObject:snap];
        }
    }
    _rtSnapTex[c] = snap;
    _rtSnapFromCmdBuf[c] = fromCmdBuf;
    _rtSnapFromCmdBufCache[c] = fromCmdBufCache;
    if (fromCmdBufCache && cachedHasFullBase) {
        // Merge prior-encoder dirty state with any writes already recorded in this encoder.
        _rtSnapHasFullBase[c] = true;
        if (cachedFullDirty) {
            _rtSnapFullDirty[c] = true;
            _rtSnapDirtyCount[c] = 0u;
        } else {
            for (uint32_t ri = 0u; ri < cachedCount; ++ri) {
                nvmtlRtSnapAddDirtyRect(_rtSnapDirtyRects[c], &_rtSnapDirtyCount[c], &_rtSnapFullDirty[c],
                                        cachedRects[ri].x0, cachedRects[ri].y0,
                                        cachedRects[ri].x1, cachedRects[ri].y1, rtW, rtH);
            }
        }
        _rtSnapValid[c] = (!_rtSnapFullDirty[c] && _rtSnapDirtyCount[c] == 0u);
    } else {
        _rtSnapValid[c] = false;
        _rtSnapHasFullBase[c] = false;
        _rtSnapFullDirty[c] = true;
        _rtSnapDirtyCount[c] = 0u;
    }
    _rtSnapMipsCopied[c] = false;
    _rtSnapViewTic[c] = 0u;
    return snap;
}

- (BOOL)emitComputeCopy2DFromTex:(NVMTLTexture *)srcTex
                        srcLevel:(uint32_t)srcLevel
                        srcSlice:(uint32_t)srcSlice
                           toTex:(NVMTLTexture *)dstTex
                        dstLevel:(uint32_t)dstLevel
                        dstSlice:(uint32_t)dstSlice
                           width:(uint32_t)width
                          height:(uint32_t)height {
    if (!srcTex || !dstTex || !srcTex.hwLayout || !dstTex.hwLayout ||
        srcTex.textureGpuVa == 0u || dstTex.textureGpuVa == 0u || width == 0u || height == 0u ||
        _isDetached || !_cmdBuf) {
        return NO;
    }
    uint64_t linearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(srcTex.pixelFormat));
    if (linearFmt == 1u) {
        // A8Unorm shares 8-bit storage layout with R8Unorm (SUST.P supports R8_UNORM).
        linearFmt = 10u;
    }
    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup_for_device(_nvDevice.hwInfo, linearFmt, &fi) ||
        fi.is_depth || fi.is_stencil || fi.is_compressed) {
        return NO;
    }
    const NVAirBuiltinShader kind = fi.is_integer
                                        ? (isSignedIntMtlFormat(linearFmt) ? NVAIR_BUILTIN_TEX_COPY_2D_I32_CS
                                                                           : NVAIR_BUILTIN_TEX_COPY_2D_U32_CS)
                                        : NVAIR_BUILTIN_TEX_COPY_2D_F32_CS;
    const NVAirShaderResult *res = [_nvDevice builtinTexCopy2dResultForKind:kind];
    NVMTLShaderCodeSlice slice = [_nvDevice builtinShaderSlice:kind];
    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    if (!res || !slice.valid || qmdBytes == 0u) {
        return NO;
    }

    NVMTLTextureViewDesc sView {};
    sView.mtl_pixel_format = linearFmt;
    sView.view_type = NVMTL_VIEW_2D;
    sView.storage_access = false;
    sView.base_level = srcLevel;
    sView.num_levels = 1u;
    sView.base_array_layer = srcSlice;
    sView.array_len = 1u;
    sView.swizzle[0] = NVMTL_SWIZZLE_R;
    sView.swizzle[1] = NVMTL_SWIZZLE_G;
    sView.swizzle[2] = NVMTL_SWIZZLE_B;
    sView.swizzle[3] = NVMTL_SWIZZLE_A;
    NVMTLTicDesc sTic {};
    if (!nvmtl_texture_pack_tic(_nvDevice.hwInfo, srcTex.hwLayout, &sView, srcTex.textureGpuVa, &sTic)) {
        return NO;
    }

    NVMTLTextureViewDesc dView = sView;
    dView.storage_access = true;
    dView.base_level = dstLevel;
    dView.base_array_layer = dstSlice;
    NVMTLTicDesc dTic {};
    if (!nvmtl_texture_pack_tic(_nvDevice.hwInfo, dstTex.hwLayout, &dView, dstTex.textureGpuVa, &dTic)) {
        return NO;
    }

    const uint32_t tmpSrcTic = [_nvDevice allocTicSlotWithDescriptor:&sTic];
    if (tmpSrcTic == 0u) {
        return NO;
    }
    const uint32_t tmpDstTic = [_nvDevice allocTicSlotWithDescriptor:&dTic];
    if (tmpDstTic == 0u) {
        [_cmdBuf deferFreeTicSlot:tmpSrcTic];
        return NO;
    }
    [_cmdBuf deferFreeTicSlot:tmpSrcTic];
    [_cmdBuf deferFreeTicSlot:tmpDstTic];

    const uint32_t gx = (width + 15u) >> 4;
    const uint32_t gy = (height + 15u) >> 4;
    NVMTLGpuSlabAlloc cbSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    NVMTLGpuSlabAlloc qmdSlab = [self allocTempBytes:qmdBytes align:256u];
    if (!cbSlab.valid || !cbSlab.cpuPtr || !qmdSlab.valid || !qmdSlab.cpuPtr) {
        return NO;
    }

    NVMTLRootCbuf cb {};
    cb.textures[0] = tmpSrcTic;
    cb.textures[1] =
        (linearFmt == MTLPixelFormatBGR10A2Unorm) ? (tmpDstTic | NV_TEXTURE_HANDLE_SWAP_STORE_RB) : tmpDstTic;
    cb.base_draw[0] = width;
    cb.base_draw[1] = height;
    cb.grid_groups[0] = gx;
    cb.grid_groups[1] = gy;
    cb.grid_groups[2] = 1u;
    cb.tg_threads[0] = 16u;
    cb.tg_threads[1] = 16u;
    cb.tg_threads[2] = 1u;
    memcpy(cbSlab.cpuPtr, &cb, sizeof(cb));

    NVAirQmdDesc qd {};
    qd.program_addr = slice.gpuVa;
    qd.smem_size = res->smem_size;
    qd.grid_size[0] = gx;
    qd.grid_size[1] = gy;
    qd.grid_size[2] = 1u;
    qd.local_size[0] = 16u;
    qd.local_size[1] = 16u;
    qd.local_size[2] = 1u;
    qd.num_cbufs = 1u;
    qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    qd.cbufs[0].addr = cbSlab.gpuVa;
    if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, qmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
        return NO;
    }

    [_cmdBuf markUsedComputeEngine];
    [self trackRes:slice.backingBuffer access:kNVMTLResAccessRead];
    [self requireSlm:res->slm_size crs:res->crs_size];
    nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], qmdSlab.gpuVa);
    return YES;
}

static inline NVMTLSwizzle encToHwSwizzle(MTLTextureSwizzle sw) {
    switch (sw) {
    case MTLTextureSwizzleZero: return NVMTL_SWIZZLE_ZERO;
    case MTLTextureSwizzleOne: return NVMTL_SWIZZLE_ONE;
    case MTLTextureSwizzleRed: return NVMTL_SWIZZLE_R;
    case MTLTextureSwizzleGreen: return NVMTL_SWIZZLE_G;
    case MTLTextureSwizzleBlue: return NVMTL_SWIZZLE_B;
    case MTLTextureSwizzleAlpha: return NVMTL_SWIZZLE_A;
    default: return NVMTL_SWIZZLE_R;
    }
}

static inline bool layoutsShareMip0BlTiling(const NVMTLTextureLayout *a, const NVMTLTextureLayout *b) {
    return a && b && !a->is_linear && !b->is_linear &&
           a->levels[0].y_log2 == b->levels[0].y_log2 &&
           a->levels[0].z_log2 == b->levels[0].z_log2 &&
           a->levels[0].row_stride_bytes == b->levels[0].row_stride_bytes &&
           a->levels[0].gob_type == b->levels[0].gob_type &&
           nvmtl_texture_level_bw_gob_kind(a, 0u) == nvmtl_texture_level_bw_gob_kind(b, 0u);
}

- (uint32_t)snapshotTicForAttach:(uint32_t)c sampledTex:(NVMTLTexture *)nvTex {
    NVMTLTexture *snap = (c < NVMTL_MAX_COLOR_TARGETS) ? _rtSnapTex[c] : nil;
    if (!snap || !nvTex) {
        return 0u;
    }
    const NSUInteger wantLevels =
        std::min<NSUInteger>(nvTex.mipmapLevelCount ? nvTex.mipmapLevelCount : 1u, snap.mipmapLevelCount);
    const bool sameFmt = (nvTex.pixelFormat == snap.pixelFormat);
    const bool sameSwiz = swizzleChannelsEqual(nvTex.ticSwizzle, snap.ticSwizzle);
    const bool sameType = (nvTex.textureType == snap.textureType);
    const bool sameLvls = (wantLevels == snap.mipmapLevelCount);
    const bool sameDims = (nvTex.width == snap.width && nvTex.height == snap.height);
    if (sameFmt && sameSwiz && sameType && sameLvls && sameDims) {
        return resolveTextureHandle(static_cast<id<MTLTexture>>(snap));
    }
    const MTLTextureType wantType = (snap.arrayLength > 1u &&
                                     (nvTex.textureType == MTLTextureType2DArray ||
                                      nvTex.textureType == MTLTextureTypeCube ||
                                      nvTex.textureType == MTLTextureTypeCubeArray))
                                        ? MTLTextureType2DArray
                                        : MTLTextureType2D;
    const NSUInteger wantSlices = (wantType == MTLTextureType2DArray) ? snap.arrayLength : 1u;
    const NSUInteger effLvls = wantLevels ? wantLevels : 1u;
    if (_rtSnapViewTic[c] != 0u &&
        _rtSnapViewFmt[c] == nvTex.pixelFormat &&
        _rtSnapViewType[c] == wantType &&
        _rtSnapViewLvls[c] == effLvls &&
        _rtSnapViewW[c] == nvTex.width &&
        _rtSnapViewH[c] == nvTex.height &&
        swizzleChannelsEqual(_rtSnapViewSwiz[c], nvTex.ticSwizzle)) {
        return _rtSnapViewTic[c];
    }
    if (!sameDims) {
        if (nvTex.width > snap.width || nvTex.height > snap.height || wantType != MTLTextureType2D ||
            nvTex.ticBaseLevel != 0u || !layoutsShareMip0BlTiling(nvTex.hwLayout, snap.hwLayout)) {
            return resolveTextureHandle(static_cast<id<MTLTexture>>(snap));
        }
        NVMTLTextureViewDesc view {};
        view.mtl_pixel_format = static_cast<uint64_t>(nvTex.pixelFormat);
        view.view_type = NVMTL_VIEW_2D;
        view.storage_access = false;
        view.base_level = 0u;
        view.num_levels = 1u;
        view.base_array_layer = 0u;
        view.array_len = 1u;
        view.swizzle[0] = encToHwSwizzle(nvTex.ticSwizzle.red);
        view.swizzle[1] = encToHwSwizzle(nvTex.ticSwizzle.green);
        view.swizzle[2] = encToHwSwizzle(nvTex.ticSwizzle.blue);
        view.swizzle[3] = encToHwSwizzle(nvTex.ticSwizzle.alpha);
        NVMTLTicDesc tic {};
        if (!nvmtl_texture_pack_tic(_nvDevice.hwInfo, nvTex.hwLayout, &view, snap.textureGpuVa, &tic)) {
            return resolveTextureHandle(static_cast<id<MTLTexture>>(snap));
        }
        const uint32_t tmpTic = [_nvDevice allocTicSlotWithDescriptor:&tic];
        if (tmpTic == 0u) {
            return resolveTextureHandle(static_cast<id<MTLTexture>>(snap));
        }
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf deferFreeTicSlot:tmpTic];
        } else if (_isDetached) {
            _detFreeTics.push_back(tmpTic);
        }
        _rtSnapViewTic[c] = tmpTic;
        _rtSnapViewFmt[c] = nvTex.pixelFormat;
        _rtSnapViewType[c] = wantType;
        _rtSnapViewLvls[c] = 1u;
        _rtSnapViewW[c] = nvTex.width;
        _rtSnapViewH[c] = nvTex.height;
        _rtSnapViewSwiz[c] = nvTex.ticSwizzle;
        return tmpTic;
    }
    id<MTLTexture> view = [snap newTextureViewWithPixelFormat:nvTex.pixelFormat
                                                  textureType:wantType
                                                       levels:NSMakeRange(0u, effLvls)
                                                       slices:NSMakeRange(0u, wantSlices)
                                                      swizzle:nvTex.ticSwizzle];
    if (!view) {
        return resolveTextureHandle(static_cast<id<MTLTexture>>(snap));
    }
    [self trackRes:view access:kNVMTLResAccessRead];
    if (!_rtSnapViewRefs) {
        _rtSnapViewRefs = [[NSMutableArray alloc] initWithCapacity:4];
    }
    [_rtSnapViewRefs addObject:view];
    // Keep the snapshot view (and its TIC slot) alive until the command buffer finishes on GPU;
    // endEncoding releases _rtSnapViewRefs before commit, which would otherwise free the TIC early.
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf retainDriverObject:view];
    } else if (_isDetached) {
        if (!_detachedResources) {
            _detachedResources = [[NSMutableArray alloc] initWithCapacity:8];
        }
        [_detachedResources addObject:view];
    }
    const uint32_t tic = resolveTextureHandle(view);
    _rtSnapViewTic[c] = tic;
    _rtSnapViewFmt[c] = nvTex.pixelFormat;
    _rtSnapViewType[c] = wantType;
    _rtSnapViewLvls[c] = effLvls;
    _rtSnapViewW[c] = nvTex.width;
    _rtSnapViewH[c] = nvTex.height;
    _rtSnapViewSwiz[c] = nvTex.ticSwizzle;
    return tic;
}

static inline bool nvmtlAllowDirectSamePixelSelfSample() {
    static bool enabled = true;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = std::getenv("NVMTL_DIRECT_SAME_PIXEL_SELF_SAMPLE");
        if (env && env[0] == '0' && env[1] == '\0') {
            enabled = false;
        }
    });
    return enabled;
}

static inline bool nvmtlSameColorTexelFormat(MTLPixelFormat a, MTLPixelFormat b) {
    if (a == b) {
        return true;
    }
    if ((a == MTLPixelFormatBGRA8Unorm && b == MTLPixelFormatBGRA8Unorm_sRGB) ||
        (a == MTLPixelFormatBGRA8Unorm_sRGB && b == MTLPixelFormatBGRA8Unorm)) {
        return true;
    }
    if ((a == MTLPixelFormatRGBA8Unorm && b == MTLPixelFormatRGBA8Unorm_sRGB) ||
        (a == MTLPixelFormatRGBA8Unorm_sRGB && b == MTLPixelFormatRGBA8Unorm)) {
        return true;
    }
    return false;
}

- (BOOL)prepareWritableRtSelfSampleSnapshotsIsMesh:(BOOL)isMesh {
    const uint64_t anyAlias = _fragAliasesRtMask[0] | _fragAliasesRtMask[1] |
                              (isMesh ? 0ull : (_vertAliasesRtMask[0] | _vertAliasesRtMask[1]));
    const uint64_t anyOverride = _fsSnapOverrideMask[0] | _fsSnapOverrideMask[1] |
                                 (isMesh ? 0ull : (_vsSnapOverrideMask[0] | _vsSnapOverrideMask[1]));
    if (anyAlias == 0ull && anyOverride == 0ull) {
        return NO;
    }

    const NVMTLRenderPipelineHW *hwPipe = _pipeline ? _pipeline.hwPipeline : nullptr;
    const uint32_t rtLayers = _rpLayerCount ? _rpLayerCount : 1u;
    uint32_t wantSnapMips[NVMTL_MAX_COLOR_TARGETS] {};
    uint32_t wantSnapW[NVMTL_MAX_COLOR_TARGETS] {};
    uint32_t wantSnapH[NVMTL_MAX_COLOR_TARGETS] {};
    NVMTLTexture *wantSnapSrc[NVMTL_MAX_COLOR_TARGETS] {};
    auto needsSelfSnap = [&](uint32_t c, id texObj, bool allowSamePixelDirect) -> bool {
        if (!hwPipe || !hwPipe->rasterization_enabled || c >= NVMTL_MAX_COLOR_TARGETS ||
            c >= hwPipe->color_count || hwPipe->blend[c].write_mask == 0u ||
            !_colorAttachTex[c] || !_colorAttachEffectiveTex[c] ||
            !texObj || ![texObj isKindOfClass:[NVMTLTexture class]]) {
            return false;
        }
        NVMTLTexture *eff = _colorAttachEffectiveTex[c];
        if (eff.sampleCount > 1u || !eff.hwLayout || eff.hwLayout->dim != NVMTL_TEX_DIM_2D) {
            return false;
        }
        if (eff.isCompressedVram && (_isDetached || !_cmdBuf)) {
            return false;
        }
        NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texObj);
        NVMTLTexture *nvRoot = nvTex.rootTexture;
        const uint64_t nvVa = nvRoot.textureGpuVa;
        const IOSurfaceID nvSid = nvRoot.surfaceRef ? IOSurfaceGetID(nvRoot.surfaceRef) : 0u;
        const uint32_t nvPlane = nvRoot.surfaceRef ? static_cast<uint32_t>([nvRoot iosurfacePlane]) : 0u;
        const bool sameBacking = (nvRoot == _colorAttachRoot[c]) ||
                                 (nvRoot == eff.rootTexture) ||
                                 (nvVa != 0u && nvVa == _colorAttachVa[c]) ||
                                 (nvSid != 0u && nvSid == _colorAttachSurfId[c] && nvPlane == _colorAttachSurfPlane[c] &&
                                  nvRoot.subRectShadowTex == nil &&
                                  _colorAttachRoot[c].subRectShadowTex == nil);
        if (!sameBacking) {
            return false;
        }
        const bool isLinearShadow = (eff != _colorAttachTex[c] && !isXrPixelFormat(_colorAttachTex[c].pixelFormat));
        const uint32_t rtLvl = isLinearShadow ? 0u : _colorAttachTrueLevel[c];
        const uint32_t sBaseLvl = nvTex.ticBaseLevel;
        const uint32_t sLvls = nvTex.mipmapLevelCount ? static_cast<uint32_t>(nvTex.mipmapLevelCount) : 1u;
        // Snapshot when sampling the exact destination mip (sBaseLvl == rtLvl), either single-mip
        // or multi-mip rooted at mip 0; never clobber a pyramid pass writing mip > 0 while sampling mip 0.
        if (sBaseLvl != rtLvl || (sLvls != 1u && rtLvl != 0u)) {
            return false;
        }
        const uint32_t effLvl = isLinearShadow ? 0u : _colorAttachLevel[c];
        const uint32_t rtW = std::max<uint32_t>(1u, eff.hwLayout->width >> effLvl);
        const uint32_t rtH = std::max<uint32_t>(1u, eff.hwLayout->height >> effLvl);
        const uint32_t sW = static_cast<uint32_t>(nvTex.width);
        const uint32_t sH = static_cast<uint32_t>(nvTex.height);
        uint32_t targetW = wantSnapW[c] ? wantSnapW[c] : rtW;
        uint32_t targetH = wantSnapH[c] ? wantSnapH[c] : rtH;
        NVMTLTexture *srcCandidate = wantSnapSrc[c] ? wantSnapSrc[c] : eff;
        if (sW != rtW || sH != rtH) {
            // Direct block-linear sub-rect IOSurface views share the same root VA and mip-0 tiling;
            // snapshot nested views so self-sampling passes cannot race on live VRAM.
            const bool compatSubRect =
                !isLinearShadow && !eff.isCompressedVram && effLvl == 0u && sBaseLvl == 0u &&
                sLvls == 1u && rtLayers == 1u && layoutsShareMip0BlTiling(nvTex.hwLayout, eff.hwLayout) &&
                ((sW <= targetW && sH <= targetH) || (sW >= targetW && sH >= targetH));
            if (!compatSubRect) {
                return false;
            }
            if (sW > targetW || sH > targetH) {
                targetW = sW;
                targetH = sH;
                srcCandidate = nvTex;
            }
        }
        if (_colorAttachTex[c].textureType != MTLTextureType3D) {
            const uint32_t rtSlice = isLinearShadow ? 0u : _colorAttachTrueSlice[c];
            const uint32_t sFaces =
                (nvTex.textureType == MTLTextureTypeCube || nvTex.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
            const uint32_t sBaseSlice = nvTex.ticBaseSlice;
            const uint32_t sSlices = (nvTex.arrayLength ? static_cast<uint32_t>(nvTex.arrayLength) : 1u) * sFaces;
            if (rtSlice >= sBaseSlice + sSlices || sBaseSlice >= rtSlice + rtLayers) {
                return false;
            }
            if (allowSamePixelDirect && !isLinearShadow && eff == _colorAttachTex[c] && !eff.isCompressedVram &&
                eff.sampleCount == 1u && eff.textureType == MTLTextureType2D &&
                nvTex.textureType == MTLTextureType2D && !eff.hwLayout->is_linear && nvTex.hwLayout &&
                !nvTex.hwLayout->is_linear && nvTex.textureGpuVa != 0u && nvTex.textureGpuVa == eff.textureGpuVa &&
                nvTex.rootTexture.subRectShadowTex == nil && _colorAttachRoot[c].subRectShadowTex == nil &&
                nvmtlSameColorTexelFormat(nvTex.pixelFormat, eff.pixelFormat) && rtLayers == 1u && sW == rtW &&
                sH == rtH && sBaseLvl == rtLvl && sLvls == 1u && sBaseSlice == rtSlice && sSlices == 1u) {
                // Fragment shader only fetches this exact texel via 2D txf(frag_pos.xy, 0);
                // skip the RT snapshot copy and rely on the render-stage barrier below.
                if (_isDetached || !_flushed3dToL2) {
                    _colorBarrierDirtyMask |= static_cast<uint8_t>(1u << c);
                }
                return false;
            }
        }
        const uint32_t availMips = eff.hwLayout->mip_levels ? eff.hwLayout->mip_levels : 1u;
        const uint32_t cappedLvls = std::min<uint32_t>(sLvls, availMips);
        if (cappedLvls > wantSnapMips[c]) {
            wantSnapMips[c] = cappedLvls;
        }
        wantSnapW[c] = targetW;
        wantSnapH[c] = targetH;
        wantSnapSrc[c] = srcCandidate;
        return true;
    };

    uint64_t wantFsMask[2] = {0ull, 0ull};
    uint64_t wantVsMask[2] = {0ull, 0ull};
    uint8_t snapAttachMask = 0u;
    uint32_t dstStages = 0u;

    const uint64_t *fsReadMask = _pipeline ? _pipeline.fsReadTexMask : nullptr;
    const uint64_t *fsSamePixelMask =
        (_pipeline && nvmtlAllowDirectSamePixelSelfSample()) ? _pipeline.fsSamePixelTexMask : nullptr;
    const uint64_t *vsReadMask = _pipeline ? _pipeline.vsReadTexMask : nullptr;
    for (uint32_t w = 0u; w < 2u; ++w) {
        uint64_t fm = _fragAliasesRtMask[w] & (fsReadMask ? fsReadMask[w] : ~0ull);
        while (fm != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(fm));
            fm &= fm - 1ull;
            const uint32_t idx = (w << 6) | bit;
            const uint8_t c = _fsAliasRtAttach[idx];
            const bool allowDirect = fsSamePixelMask && ((fsSamePixelMask[w] & (1ull << bit)) != 0ull);
            if (needsSelfSnap(c, _fsTexObjs[idx], allowDirect)) {
                wantFsMask[w] |= (1ull << bit);
                snapAttachMask |= static_cast<uint8_t>(1u << c);
                dstStages |= NVMTL_STAGE_BIT_FRAGMENT;
            }
        }
        if (!isMesh) {
            uint64_t vm = _vertAliasesRtMask[w] & (vsReadMask ? vsReadMask[w] : ~0ull);
            while (vm != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(vm));
                vm &= vm - 1ull;
                const uint32_t idx = (w << 6) | bit;
                const uint8_t c = _vsAliasRtAttach[idx];
                if (needsSelfSnap(c, _vsTexObjs[idx], false)) {
                    wantVsMask[w] |= (1ull << bit);
                    snapAttachMask |= static_cast<uint8_t>(1u << c);
                    dstStages |= NVMTL_STAGE_BIT_VERTEX;
                }
            }
        }
    }

    // Restore any previously overridden slots that no longer alias a writable RT (e.g. writeMask == 0).
    for (uint32_t w = 0u; w < 2u; ++w) {
        uint64_t dropFs = _fsSnapOverrideMask[w] & ~wantFsMask[w];
        while (dropFs != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(dropFs));
            dropFs &= dropFs - 1ull;
            const uint32_t idx = (w << 6) | bit;
            if (_fsCbuf.textures[idx] != _fsOrigTexTic[idx]) {
                _fsCbuf.textures[idx] = _fsOrigTexTic[idx];
                _fsCbufDirty = true;
            }
            _fsSnapOverrideMask[w] &= ~(1ull << bit);
        }
        if (!isMesh) {
            uint64_t dropVs = _vsSnapOverrideMask[w] & ~wantVsMask[w];
            while (dropVs != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(dropVs));
                dropVs &= dropVs - 1ull;
                const uint32_t idx = (w << 6) | bit;
                if (_vsCbuf.textures[idx] != _vsOrigTexTic[idx]) {
                    _vsCbuf.textures[idx] = _vsOrigTexTic[idx];
                    _vsCbufDirty = true;
                }
                _vsSnapOverrideMask[w] &= ~(1ull << bit);
            }
        }
    }

    if (snapAttachMask == 0u) {
        return NO;
    }

    bool emittedCopyBarrier = false;
    bool emittedComputeBarrier = false;
    bool didCeCopy = false;
    bool didComputeCopy = false;
    uint8_t copiedMask = 0u;
    for (uint32_t c = 0u; c < NVMTL_MAX_COLOR_TARGETS; ++c) {
        if ((snapAttachMask & (1u << c)) == 0u) {
            continue;
        }
        NVMTLTexture *eff = _colorAttachEffectiveTex[c];
        const NVMTLTextureLayout *effLay = eff.hwLayout;
        const bool isLinearShadow = (eff != _colorAttachTex[c] && !isXrPixelFormat(_colorAttachTex[c].pixelFormat));
        const uint32_t effLvl = isLinearShadow ? 0u : _colorAttachLevel[c];
        const uint32_t effSlice = isLinearShadow ? 0u : _colorAttachSlice[c];
        uint32_t rtW = effLay->width >> effLvl;
        uint32_t rtH = effLay->height >> effLvl;
        if (rtW == 0u)
            rtW = 1u;
        if (rtH == 0u)
            rtH = 1u;
        const uint32_t snapW = wantSnapW[c] ? wantSnapW[c] : rtW;
        const uint32_t snapH = wantSnapH[c] ? wantSnapH[c] : rtH;
        NVMTLTexture *fullSrc = (wantSnapSrc[c] && (snapW > rtW || snapH > rtH)) ? wantSnapSrc[c] : eff;
        const uint32_t snapMips = (fullSrc != eff) ? 1u : (wantSnapMips[c] ? wantSnapMips[c] : 1u);
        const bool isFastComputeFmt =
            (eff.pixelFormat == MTLPixelFormatBGRA8Unorm || eff.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB ||
             eff.pixelFormat == MTLPixelFormatRGBA8Unorm || eff.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB ||
             eff.pixelFormat == MTLPixelFormatRGBA16Float);
        const bool preferComputeFull =
            !eff.isCompressedVram && fullSrc == eff && !effLay->is_linear && snapMips == 1u && rtLayers == 1u &&
            !_isDetached && _cmdBuf && isFastComputeFmt &&
            (static_cast<uint64_t>(snapW) * static_cast<uint64_t>(snapH) >= 262144ull);
        const bool useCompute = eff.isCompressedVram ? true : false;
        NVMTLTexture *snap = [self ensureRtSelfSampleSnapshotForAttach:c
                                                                 width:snapW
                                                                height:snapH
                                                                slices:rtLayers
                                                             mipLevels:snapMips
                                                      needStorageWrite:(useCompute || preferComputeFull) ? YES : NO];
        if (!snap || !snap.hwLayout || snap.textureGpuVa == 0u) {
            continue;
        }
        const bool dirty = (!_rtSnapValid[c] || _rtSnapFullDirty[c] || _rtSnapDirtyCount[c] > 0u ||
                            (_colorSnapDirtyMask & (1u << c)) != 0u);
        if (dirty) {
            const bool needFull =
                (!_rtSnapHasFullBase[c] || _rtSnapFullDirty[c] || snapMips > 1u || useCompute || (fullSrc != eff));
            if (!needFull) {
                if (_rtSnapDirtyCount[c] > 0u) {
                    if (!emittedCopyBarrier &&
                        (_isDetached || !_flushed3dToL2 || (_colorBarrierDirtyMask & (1u << c)) != 0u)) {
                        nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
                        emittedCopyBarrier = true;
                        _flushed3dToL2 = true;
                    }
                    for (uint32_t ri = 0u; ri < _rtSnapDirtyCount[c]; ++ri) {
                        const uint32_t dx0 = std::min<uint32_t>(_rtSnapDirtyRects[c][ri].x0, rtW);
                        const uint32_t dy0 = std::min<uint32_t>(_rtSnapDirtyRects[c][ri].y0, rtH);
                        const uint32_t dx1 = std::min<uint32_t>(_rtSnapDirtyRects[c][ri].x1, rtW);
                        const uint32_t dy1 = std::min<uint32_t>(_rtSnapDirtyRects[c][ri].y1, rtH);
                        if (dx0 >= dx1 || dy0 >= dy1) {
                            continue;
                        }
                        NVMTLCopySurface s {};
                        s.is_buffer = false;
                        s.gpu_va = eff.textureGpuVa;
                        s.layout = effLay;
                        s.mip_level = effLvl;
                        s.slice = effSlice;
                        s.x = dx0;
                        s.y = dy0;
                        s.aspect = NVMTL_COPY_ASPECT_ALL;

                        NVMTLCopySurface d {};
                        d.is_buffer = false;
                        d.gpu_va = snap.textureGpuVa;
                        d.layout = snap.hwLayout;
                        d.mip_level = 0u;
                        d.slice = 0u;
                        d.x = dx0;
                        d.y = dy0;
                        d.aspect = NVMTL_COPY_ASPECT_ALL;

                        NVMTLPushBuf *cPb = [self pushBufEnsureDwords:(static_cast<size_t>(rtLayers) * 40u + 32u)];
                        nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, dx1 - dx0, dy1 - dy0, rtLayers);
                        didCeCopy = true;
                        copiedMask |= static_cast<uint8_t>(1u << c);
                    }
                } else {
                    _colorSnapDirtyMask &= static_cast<uint8_t>(~(1u << c));
                }
                _rtSnapValid[c] = true;
                _rtSnapDirtyCount[c] = 0u;
                continue;
            }
            const bool tryCompute = useCompute || (preferComputeFull && !snap.hwLayout->is_linear &&
                                                   (snap.usage & MTLTextureUsageShaderWrite) != 0u);
            const bool needSnapBarrier =
                tryCompute
                    ? (!emittedComputeBarrier &&
                       (_isDetached || !_flushedForCompute || (_colorBarrierDirtyMask & (1u << c)) != 0u))
                    : (!emittedCopyBarrier &&
                       (_isDetached || !_flushed3dToL2 || (_colorBarrierDirtyMask & (1u << c)) != 0u));
            if (needSnapBarrier) {
                if (tryCompute) {
                    nvmtl_emit_render_to_compute_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
                    emittedComputeBarrier = true;
                    emittedCopyBarrier = true;
                    _flushedForCompute = true;
                } else {
                    nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
                    emittedCopyBarrier = true;
                }
                _flushed3dToL2 = true;
            }
            const uint32_t copyMips = snapMips;
            bool ok = false;
            if (tryCompute) {
                ok = true;
                for (uint32_t m = 0u; m < copyMips && ok; ++m) {
                    const uint32_t mw = std::max<uint32_t>(1u, rtW >> m);
                    const uint32_t mh = std::max<uint32_t>(1u, rtH >> m);
                    for (uint32_t z = 0u; z < rtLayers && ok; ++z) {
                        ok = [self emitComputeCopy2DFromTex:eff
                                                   srcLevel:effLvl + m
                                                   srcSlice:effSlice + z
                                                      toTex:snap
                                                   dstLevel:m
                                                   dstSlice:z
                                                      width:mw
                                                     height:mh]
                                 ? true
                                 : false;
                    }
                }
                if (ok) {
                    didComputeCopy = true;
                    _flushedForCompute = false;
                    _flushed3dToL2 = false;
                }
            }
            if (!ok && !useCompute) {
                const NVMTLTextureLayout *fullSrcLay = fullSrc.hwLayout ? fullSrc.hwLayout : effLay;
                const uint32_t fullSrcLvl = (fullSrc != eff) ? 0u : effLvl;
                const uint32_t fullSrcSlice = (fullSrc != eff) ? 0u : effSlice;
                for (uint32_t m = 0u; m < copyMips; ++m) {
                    const uint32_t mw = std::max<uint32_t>(1u, snapW >> m);
                    const uint32_t mh = std::max<uint32_t>(1u, snapH >> m);
                    NVMTLCopySurface s {};
                    s.is_buffer = false;
                    s.gpu_va = fullSrc.textureGpuVa;
                    s.layout = fullSrcLay;
                    s.mip_level = fullSrcLvl + m;
                    s.slice = fullSrcSlice;
                    s.aspect = NVMTL_COPY_ASPECT_ALL;

                    NVMTLCopySurface d {};
                    d.is_buffer = false;
                    d.gpu_va = snap.textureGpuVa;
                    d.layout = snap.hwLayout;
                    d.mip_level = m;
                    d.slice = 0u;
                    d.aspect = NVMTL_COPY_ASPECT_ALL;

                    NVMTLPushBuf *cPb = [self pushBufEnsureDwords:(static_cast<size_t>(rtLayers) * 40u + 32u)];
                    nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, mw, mh, rtLayers);
                }
                didCeCopy = true;
                ok = true;
            }
            if (!ok && useCompute) {
                if (!_isDetached && _cmdBuf) {
                    [_cmdBuf markPushBufferError];
                }
            }
            if (ok) {
                _rtSnapValid[c] = true;
                _rtSnapHasFullBase[c] = true;
                _rtSnapFullDirty[c] = false;
                _rtSnapDirtyCount[c] = 0u;
                if (copyMips >= snapMips) {
                    _rtSnapMipsCopied[c] = true;
                }
                copiedMask |= static_cast<uint8_t>(1u << c);
            }
        }
    }

    if (didCeCopy || didComputeCopy) {
        NVMTLPushBuf *syncPb = [self pushBufEnsureDwords:64u];
        if (didCeCopy) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
        }
        if (didComputeCopy) {
            nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, syncPb, true, true, false, false);
        }
        // Prior 3D RT writes were already flushed before the copy; only invalidate 3D data/tex caches.
        (void)dstStages;
        nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, syncPb, false);
        _flushed3dToL2 = true;
        if (didComputeCopy && !didCeCopy) {
            _flushedForCompute = true;
        }
        _colorSnapDirtyMask &= static_cast<uint8_t>(~copiedMask);
        _colorBarrierDirtyMask &= static_cast<uint8_t>(~copiedMask);
    }

    for (uint32_t w = 0u; w < 2u; ++w) {
        uint64_t fm = wantFsMask[w];
        while (fm != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(fm));
            fm &= fm - 1ull;
            const uint32_t idx = (w << 6) | bit;
            const uint8_t c = _fsAliasRtAttach[idx];
            if (c < NVMTL_MAX_COLOR_TARGETS && _rtSnapTex[c] && _fsTexObjs[idx] &&
                [_fsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                const uint32_t snapTic =
                    [self snapshotTicForAttach:c sampledTex:static_cast<NVMTLTexture *>(_fsTexObjs[idx])];
                if (snapTic != 0u) {
                    if (_fsCbuf.textures[idx] != snapTic) {
                        _fsCbuf.textures[idx] = snapTic;
                        _fsCbufDirty = true;
                    }
                    _fsSnapOverrideMask[w] |= (1ull << bit);
                }
            }
        }
        if (!isMesh) {
            uint64_t vm = wantVsMask[w];
            while (vm != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(vm));
                vm &= vm - 1ull;
                const uint32_t idx = (w << 6) | bit;
                const uint8_t c = _vsAliasRtAttach[idx];
                if (c < NVMTL_MAX_COLOR_TARGETS && _rtSnapTex[c] && _vsTexObjs[idx] &&
                    [_vsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                    const uint32_t snapTic =
                        [self snapshotTicForAttach:c sampledTex:static_cast<NVMTLTexture *>(_vsTexObjs[idx])];
                    if (snapTic != 0u) {
                        if (_vsCbuf.textures[idx] != snapTic) {
                            _vsCbuf.textures[idx] = snapTic;
                            _vsCbufDirty = true;
                        }
                        _vsSnapOverrideMask[w] |= (1ull << bit);
                    }
                }
            }
        }
    }
    return (didCeCopy || didComputeCopy) ? YES : NO;
}

- (void)mergeIntoCommandBuffer:(NVMTLCommandBuffer *)commandBuffer {
    if (!_isDetached || _detachedMerged || !commandBuffer) {
        return;
    }
    if (!_detachedEnded) {
        [self endEncoding];
    }
    _detachedMerged = YES;
    if (_detHasStorageWrite) {
        [commandBuffer markRenderStorageWrite];
    }
    if (_detUsedComputeEngine) {
        [commandBuffer markUsedComputeEngine];
        [commandBuffer flushPendingRenderBarrierIfNeeded];
        [commandBuffer markPendingRenderHazardUnknown];
    }
    if (_detInvalidateRtSnapshots) {
        [commandBuffer invalidateAllRtSnapshots];
    }
    if (_detOverflowError) {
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
    if (!_shadowOps.empty()) {
        executeShadowWritebackOps(_nvDevice, commandBuffer, _shadowOps, _colorStoreActions);
        _shadowOps.clear();
    }
    [_shadowTexRefs removeAllObjects];
    _shadowTexRefs = nil;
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

- (void)bindStageHwCbufs:(const NVMTLStageHwCbufs *)hwCbufs
            fromRootCbuf:(const NVMTLRootCbuf *)rootCbuf
          slotFilterMask:(uint32_t)slotFilterMask
               stageMask:(uint32_t)stageMask
                 pushBuf:(NVMTLPushBuf *)pb
       outNeedConstInval:(bool *)outNeedConstInval {
    if (!hwCbufs || !rootCbuf || !pb || hwCbufs->num_cbufs == 0u || slotFilterMask == 0u) {
        return;
    }
    const uint32_t n = hwCbufs->num_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : hwCbufs->num_cbufs;
    NVMTLCbufBinding bindings[NV_MAX_HW_CBUFS] {};
    uint32_t bindIndices[NV_MAX_HW_CBUFS] {};
    uint32_t bindCount = 0u;
    bool didCopy = false;
    auto allocate = [&](uint32_t bytes) { return [self allocTempBytes:bytes align:256u]; };
    const NVMTLDeviceInfo *hwInfo = _hwInfo;
    const uint64_t zeroPageGpuVa = _zeroPageGpuVa;
    for (uint32_t k = 0u; k < n; ++k) {
        const uint32_t slot = hwCbufs->slots[k];
        if (slot < 32u && (slotFilterMask & (1u << slot)) == 0u) {
            continue;
        }
        const bool needPreCopyBarrier =
            (_isDetached || (!_flushed3dToL2 && _hasDrawnAny) || (_cmdBuf && [_cmdBuf hasPendingRenderStorageWrite]));
        bindings[bindCount] = resolveHwCbuf(hwInfo,
                                            zeroPageGpuVa,
                                            pb,
                                            *rootCbuf,
                                            slot,
                                            hwCbufs->max_bytes[k],
                                            allocate,
                                            didCopy,
                                            false,
                                            needPreCopyBarrier);
        bindIndices[bindCount] = 1u + k;
        ++bindCount;
    }
    if (bindCount == 0u) {
        return;
    }
    if (didCopy) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_cbuf_copy_sync(_nvDevice.hwInfo, pb);
    }
    const bool emitInval = (!didCopy && outNeedConstInval == nullptr);
    for (uint32_t i = 0u; i < bindCount; ++i) {
        nvmtl_emit_bind_cbuf_graphics(_nvDevice.hwInfo,
                                      pb,
                                      bindIndices[i],
                                      bindings[i].va,
                                      bindings[i].size,
                                      stageMask,
                                      emitInval && (i + 1u == bindCount));
    }
    if (outNeedConstInval != nullptr) {
        *outNeedConstInval |= !didCopy;
    }
}

- (void)bindStageHwCbufs:(const NVMTLStageHwCbufs *)hwCbufs
            fromRootCbuf:(const NVMTLRootCbuf *)rootCbuf
          slotFilterMask:(uint32_t)slotFilterMask
               stageMask:(uint32_t)stageMask
                 pushBuf:(NVMTLPushBuf *)pb {
    [self bindStageHwCbufs:hwCbufs
              fromRootCbuf:rootCbuf
            slotFilterMask:slotFilterMask
                 stageMask:stageMask
                   pushBuf:pb
         outNeedConstInval:nullptr];
}

- (void)bindStageHwCbufs:(const NVMTLStageHwCbufs *)hwCbufs
            fromRootCbuf:(const NVMTLRootCbuf *)rootCbuf
               stageMask:(uint32_t)stageMask
                 pushBuf:(NVMTLPushBuf *)pb
       outNeedConstInval:(bool *)outNeedConstInval {
    [self bindStageHwCbufs:hwCbufs
              fromRootCbuf:rootCbuf
            slotFilterMask:0xffffffffu
                 stageMask:stageMask
                   pushBuf:pb
         outNeedConstInval:outNeedConstInval];
}

- (void)bindStageHwCbufs:(const NVMTLStageHwCbufs *)hwCbufs
            fromRootCbuf:(const NVMTLRootCbuf *)rootCbuf
               stageMask:(uint32_t)stageMask
                 pushBuf:(NVMTLPushBuf *)pb {
    [self bindStageHwCbufs:hwCbufs
              fromRootCbuf:rootCbuf
            slotFilterMask:0xffffffffu
                 stageMask:stageMask
                   pushBuf:pb];
}

- (void)failRootAllocation {
    if (_isDetached) {
        _detOverflowError = YES;
    } else {
        [_cmdBuf markPushBufferError];
    }
}

- (void)flushDrawStateWithBaseVertex:(int32_t)baseVertex baseInstance:(uint32_t)baseInstance {
    if (__builtin_expect(_bufAlignDirty, 0)) {
        _bufAlignDirty = false;
        if (_basePipeline && !_basePipeline.isMeshPipeline) {
            uint8_t reqAlign = 0u;
            uint32_t vm = _basePipeline.vsActiveBufMask;
            while (vm != 0u) {
                const uint32_t i = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                const uint64_t va = _vsCbuf.buffers[i];
                if ((va & 15ull) != 0ull) {
                    const uint8_t a = ((va & 3ull) != 0ull) ? 1u : 4u;
                    if (reqAlign == 0u || a < reqAlign) {
                        reqAlign = a;
                    }
                }
            }
            uint32_t fm = _basePipeline.fsActiveBufMask;
            while (fm != 0u) {
                const uint32_t i = static_cast<uint32_t>(__builtin_ctz(fm));
                fm &= fm - 1u;
                const uint64_t va = _fsCbuf.buffers[i];
                if ((va & 15ull) != 0ull) {
                    const uint8_t a = ((va & 3ull) != 0ull) ? 1u : 4u;
                    if (reqAlign == 0u || a < reqAlign) {
                        reqAlign = a;
                    }
                }
            }
            NVMTLRenderPipelineState *wantPipe =
                (reqAlign != 0u) ? [_basePipeline unalignedVariantForMaxBufferAlign:reqAlign] : _basePipeline;
            if (wantPipe && wantPipe != _pipeline) {
                [self applyActiveRenderPipeline:wantPipe];
            }
        }
    }
    if (_pipeline) {
        [self requireSlm:_pipeline.maxSlmBytesPerLane crs:_pipeline.maxCrsBytesPerWarp];
    }
    NVMTLPushBuf *pb = [self pushBufEnsureDwords:2048u];
    if (_pipeline && _pipeline.hasStorageWrites) {
        _hadPassStorageWrite = true;
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf markRenderStorageWrite];
        } else if (_isDetached) {
            _detHasStorageWrite = true;
        }
        uint32_t bm = _pipeline.vsWriteBufMask;
        while (bm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            if (_vsBufObjs[i]) {
                [self trackRes:_vsBufObjs[i] access:kNVMTLResAccessWrite];
            }
        }
        bm = _pipeline.fsWriteBufMask;
        while (bm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            if (_fsBufObjs[i]) {
                [self trackRes:_fsBufObjs[i] access:kNVMTLResAccessWrite];
            }
        }
        const uint64_t *vtm = _pipeline.vsWriteTexMask;
        const uint64_t *ftm = _pipeline.fsWriteTexMask;
        bool handledTexWrite = false;
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t m = vtm[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1ull;
                const uint32_t idx = (w << 6) | bit;
                if (_vsTexObjs[idx]) {
                    [self handleStorageWriteTexture:_vsTexObjs[idx]];
                    handledTexWrite = true;
                }
            }
            m = ftm[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1ull;
                const uint32_t idx = (w << 6) | bit;
                if (_fsTexObjs[idx]) {
                    [self handleStorageWriteTexture:_fsTexObjs[idx]];
                    handledTexWrite = true;
                }
            }
        }
        if (handledTexWrite) {
            pb = [self pushBufEnsureDwords:2048u];
        }
    }
    uint8_t flushedShadowMask = 0u;
    if (_colorShadowDirtyMask != 0u) {
        const bool hasLinAlias = ((_fragAliasesLinearShadowMask[0] | _fragAliasesLinearShadowMask[1] |
                                   _vertAliasesLinearShadowMask[0] | _vertAliasesLinearShadowMask[1]) != 0ull);
        if (hasLinAlias) {
            uint8_t flushedMask = 0u;
            uint32_t dstStages = 0u;
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t fm = _fragAliasesLinearShadowMask[w];
                if (fm != 0ull)
                    dstStages |= NVMTL_STAGE_BIT_FRAGMENT;
                while (fm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                    fm &= fm - 1ull;
                    const uint8_t c = _fsAliasLinearShadowAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << c)) != 0u)
                        flushedMask |= static_cast<uint8_t>(1u << c);
                }
                uint64_t vm = _vertAliasesLinearShadowMask[w];
                if (vm != 0ull)
                    dstStages |= NVMTL_STAGE_BIT_VERTEX;
                while (vm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(vm));
                    vm &= vm - 1ull;
                    const uint8_t c = _vsAliasLinearShadowAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << c)) != 0u)
                        flushedMask |= static_cast<uint8_t>(1u << c);
                }
            }
            if (flushedMask != 0u) {
                nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, pb, false);
                for (uint32_t c = 0u; c < NVMTL_MAX_COLOR_TARGETS; ++c) {
                    if ((flushedMask & (1u << c)) == 0u || !_colorAttachTex[c] || !_colorAttachEffectiveTex[c] ||
                        _colorAttachEffectiveTex[c] == _colorAttachTex[c]) {
                        continue;
                    }
                    NVMTLTexture *sh = _colorAttachEffectiveTex[c];
                    const NVMTLTextureLayout *shLay = sh.hwLayout;
                    const uint32_t w = shLay ? shLay->width : static_cast<uint32_t>(_colorAttachTex[c].width);
                    const uint32_t h = shLay ? shLay->height : static_cast<uint32_t>(_colorAttachTex[c].height);
                    emitLinearShadowTextureCopyOnPushBuf(_nvDevice.hwInfo,
                                                         [self pushBufEnsureDwords:96u],
                                                         sh,
                                                         _colorAttachTex[c],
                                                         w,
                                                         h,
                                                         0u,
                                                         0u,
                                                         _colorAttachTrueLevel[c],
                                                         _colorAttachTrueSlice[c]);
                    if (!_isDetached && _cmdBuf && _colorAttachTex[c].rootTexture) {
                        [_cmdBuf invalidateSubRectBackingForRoot:_colorAttachTex[c].rootTexture];
                    }
                }
                NVMTLPushBuf *syncPb = [self pushBufEnsureDwords:48u];
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
                nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, syncPb, 0u, dstStages);
                pb = [self pushBufEnsureDwords:2048u];
                flushedShadowMask |= flushedMask;
            }
        }
        const bool hasSubRectAlias = ((_fragAliasesSubRectShadowMask[0] | _fragAliasesSubRectShadowMask[1] |
                                       _vertAliasesSubRectShadowMask[0] | _vertAliasesSubRectShadowMask[1]) != 0ull);
        if (hasSubRectAlias) {
            uint8_t syncedMask = 0u;
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t fm = _fragAliasesSubRectShadowMask[w];
                while (fm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                    fm &= fm - 1ull;
                    const uint8_t c = _fsAliasSubRectAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << c)) != 0u && _fsTexObjs[idx] &&
                        [_fsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                        [self syncSubRectAliasWithAttach:c
                                              sampledTex:static_cast<NVMTLTexture *>(_fsTexObjs[idx])
                                               dstStages:NVMTL_STAGE_BIT_FRAGMENT];
                        syncedMask |= static_cast<uint8_t>(1u << c);
                    }
                }
                uint64_t vm = _vertAliasesSubRectShadowMask[w];
                while (vm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(vm));
                    vm &= vm - 1ull;
                    const uint8_t c = _vsAliasSubRectAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << c)) != 0u && _vsTexObjs[idx] &&
                        [_vsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                        [self syncSubRectAliasWithAttach:c
                                              sampledTex:static_cast<NVMTLTexture *>(_vsTexObjs[idx])
                                               dstStages:NVMTL_STAGE_BIT_VERTEX];
                        syncedMask |= static_cast<uint8_t>(1u << c);
                    }
                }
            }
            if (syncedMask != 0u) {
                pb = [self pushBufEnsureDwords:2048u];
                flushedShadowMask |= syncedMask;
            }
        }
        if (flushedShadowMask != 0u) {
            _colorShadowDirtyMask &= static_cast<uint8_t>(~flushedShadowMask);
            _colorBarrierDirtyMask &= static_cast<uint8_t>(~flushedShadowMask);
        }
    }
    if (__builtin_expect((_fragAliasesRtMask[0] | _fragAliasesRtMask[1] | _vertAliasesRtMask[0] | _vertAliasesRtMask[1] |
                          _fsSnapOverrideMask[0] | _fsSnapOverrideMask[1] | _vsSnapOverrideMask[0] | _vsSnapOverrideMask[1]) !=
                             0ull,
                         0)) {
        if ([self prepareWritableRtSelfSampleSnapshotsIsMesh:NO]) {
            pb = [self pushBufEnsureDwords:2048u];
        }
    }
    if (_colorBarrierDirtyMask != 0u) {
        uint8_t needBarrierMask = 0u;
        uint32_t dstStages = 0u;
        const uint64_t *fsReadMask = _pipeline ? _pipeline.fsReadTexMask : nullptr;
        const uint64_t *vsReadMask = _pipeline ? _pipeline.vsReadTexMask : nullptr;
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t fm = _fragAliasesRtMask[w] & (fsReadMask ? fsReadMask[w] : ~0ull);
            while (fm != 0ull) {
                const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                fm &= fm - 1ull;
                const uint8_t c = _fsAliasRtAttach[idx];
                if (c < NVMTL_MAX_COLOR_TARGETS && (_colorBarrierDirtyMask & (1u << c)) != 0u) {
                    needBarrierMask |= static_cast<uint8_t>(1u << c);
                    dstStages |= NVMTL_STAGE_BIT_FRAGMENT;
                }
            }
            uint64_t vm = _vertAliasesRtMask[w] & (vsReadMask ? vsReadMask[w] : ~0ull);
            while (vm != 0ull) {
                const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(vm));
                vm &= vm - 1ull;
                const uint8_t c = _vsAliasRtAttach[idx];
                if (c < NVMTL_MAX_COLOR_TARGETS && (_colorBarrierDirtyMask & (1u << c)) != 0u) {
                    needBarrierMask |= static_cast<uint8_t>(1u << c);
                    dstStages |= NVMTL_STAGE_BIT_VERTEX;
                }
            }
        }
        if (needBarrierMask != 0u) {
            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, pb, NVMTL_STAGE_BIT_FRAGMENT, dstStages);
            _colorBarrierDirtyMask &= static_cast<uint8_t>(~needBarrierMask);
            if (_colorBarrierDirtyMask == 0u) {
                _flushed3dToL2 = true;
            }
        }
    }
    if (__builtin_expect(_canonicalRasterDirty, 0)) {
        [self syncCanonicalRasterState];
    }
    if (_rasterDirtyMask != 0u) {
        nvmtl_emit_raster_state_masked(_nvDevice.hwInfo, pb, &_hw3d.raster, _rasterDirtyMask);
        _rasterDirtyMask = 0u;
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
        nvmtl_emit_depth_stencil_state(
            _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil);
        _dsDirty = false;
    }
    if (_vsStreamDirtyMask != 0u && _pipeline) {
        const NVMTLRenderPipelineHW *hwPipe = _pipeline.hwPipeline;
        uint32_t mask = _vsStreamDirtyMask & ((1u << NVMTL_MAX_VERTEX_STREAMS) - 1u);
        while (mask != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(mask));
            mask &= mask - 1u;
            const NVMTLVertexStreamLayoutHW &sl = hwPipe->vertex_streams[i];
            if (sl.enabled) {
                const bool bound = (_vsBufBaseVa[i] != 0u || _vsCbuf.buffer_sizes[i] != 0u);
                const uint32_t effStride =
                    (sl.dynamic_stride && _vsAttrStrideOverride[i] != 0xffffffffu) ? _vsAttrStrideOverride[i] : sl.stride;
                nvmtl_emit_vertex_buffer(_nvDevice.hwInfo,
                                         pb,
                                         i,
                                         bound ? _vsCbuf.buffers[i] : 0ull,
                                         bound ? _vsCbuf.buffer_sizes[i] : 0u,
                                         effStride,
                                         sl.per_instance,
                                         sl.divisor);
            }
        }
        _vsStreamDirtyMask = 0u;
    }

    const uint32_t bv = static_cast<uint32_t>(baseVertex);
    if (_vsCbuf.base_draw[0] != bv || _vsCbuf.base_draw[1] != baseInstance) {
        _vsCbuf.base_draw[0] = bv;
        _vsCbuf.base_draw[1] = baseInstance;
        if (!_pipeline || _pipeline.vsUsesBaseDraw) {
            _vsCbufDirty = true;
        } else {
            _vsBaseDrawPending = true;
        }
    }
    _vsCbuf.base_draw[2] = _drawId;
    _vsCbuf.base_draw[3] = 0u;
    _fsCbuf.base_draw[2] = _drawId;
    ++_drawId;

    if (__builtin_expect(_sampleStateDirty, 0)) {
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
        const uint32_t sc = _pipeline ? _pipeline.hwPipeline->sample_count : 1u;
        uint32_t wantLocs[4] {0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
        if (_hasCustomSampleLocs) {
            memcpy(wantLocs, _customSampleLocs, sizeof(wantLocs));
        } else if (sc == 2u) {
            wantLocs[0] = 0x8888cc44u;
        } else if (sc == 4u) {
            wantLocs[0] = 0xeaa26e26u;
        } else if (sc >= 8u) {
            wantLocs[0] = 0x359db759u;
            wantLocs[1] = 0x1ffbc1d3u;
        }
        if (memcmp(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks)) != 0 ||
            memcmp(_fsCbuf.sample_locs, wantLocs, sizeof(wantLocs)) != 0) {
            memcpy(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks));
            memcpy(_fsCbuf.sample_locs, wantLocs, sizeof(wantLocs));
            _fsCbufDirty = true;
        }
        _sampleStateDirty = false;
    }

    bool needConstInval = false;
    if (_vsCbufDirty || _lastVsCbVa == 0u) {
        NVMTLGpuSlabAlloc vsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        if (vsSlab.valid && vsSlab.cpuPtr) {
            memcpy(vsSlab.cpuPtr, &_vsCbuf, sizeof(_vsCbuf));
            _lastVsCbVa = vsSlab.gpuVa;
            nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, vsSlab.gpuVa, NVMTL_STAGE_BIT_VERTEX);
        } else {
            [self failRootAllocation];
            return;
        }
        _vsCbufDirty = false;
        _vsCbufPendingMask = 0u;
        _vsBaseDrawPending = false;
    }
    if (_vsHwCbufDirtyMask != 0u && _pipeline) {
        [self bindStageHwCbufs:_pipeline.vsHwCbufs
                  fromRootCbuf:&_vsCbuf
                slotFilterMask:_vsHwCbufDirtyMask
                     stageMask:NVMTL_STAGE_BIT_VERTEX
                       pushBuf:pb
             outNeedConstInval:&needConstInval];
        _vsHwCbufDirtyMask = 0u;
    }

    if (_fsCbufDirty || _lastFsCbVa == 0u) {
        NVMTLGpuSlabAlloc fsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        if (fsSlab.valid && fsSlab.cpuPtr) {
            memcpy(fsSlab.cpuPtr, &_fsCbuf, sizeof(_fsCbuf));
            _lastFsCbVa = fsSlab.gpuVa;
            nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, fsSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT);
        } else {
            [self failRootAllocation];
            return;
        }
        _fsCbufDirty = false;
        _fsCbufPendingMask = 0u;
    }
    if (_fsHwCbufDirtyMask != 0u && _pipeline) {
        [self bindStageHwCbufs:_pipeline.fsHwCbufs
                  fromRootCbuf:&_fsCbuf
                slotFilterMask:_fsHwCbufDirtyMask
                     stageMask:NVMTL_STAGE_BIT_FRAGMENT
                       pushBuf:pb
             outNeedConstInval:&needConstInval];
        _fsHwCbufDirtyMask = 0u;
    }
    if (needConstInval) {
        nvmtl_emit_invalidate_const_graphics(_nvDevice.hwInfo, pb);
    }
    _hasDrawnAny = true;
    [self markColorAttachmentsDirtyForCurrentDraw];
}

- (void)markColorAttachmentsDirtyForCurrentDraw {
    const uint8_t allColorBits = static_cast<uint8_t>(_colorAttachMask);
    _flushed3dToL2 = false;
    _flushedForCompute = false;
    if (allColorBits == 0u) {
        return;
    }
    const NVMTLRenderPipelineHW *hwPipe = _pipeline ? _pipeline.hwPipeline : nullptr;
    const bool hasTexWrite =
        _pipeline && _pipeline.hasStorageWrites &&
        ((_pipeline.fsWriteTexMask[0] | _pipeline.fsWriteTexMask[1] | _pipeline.vsWriteTexMask[0] |
          _pipeline.vsWriteTexMask[1] | _pipeline.objWriteTexMask[0] | _pipeline.objWriteTexMask[1] |
          _pipeline.meshWriteTexMask[0] | _pipeline.meshWriteTexMask[1]) != 0ull);
    if (hasTexWrite && !_isDetached && _cmdBuf) {
        [_cmdBuf invalidateAllRtSnapshots];
    }
    const bool trackCbCache = (!_isDetached && _cmdBuf && [_cmdBuf hasCachedRtSnapshots]) ? true : false;
    const bool singleScissor = (_scissorValidMask == 1u) && !hasTexWrite;
    const uint32_t sx0 = _scissors[0].x;
    const uint32_t sy0 = _scissors[0].y;
    const uint64_t ex = static_cast<uint64_t>(sx0) + _scissors[0].width;
    const uint64_t ey = static_cast<uint64_t>(sy0) + _scissors[0].height;
    const uint32_t sx1 = (ex > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(ex);
    const uint32_t sy1 = (ey > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(ey);

    uint32_t m = _colorAttachMask;
    while (m != 0u) {
        const uint32_t c = static_cast<uint32_t>(__builtin_ctz(m));
        m &= m - 1u;
        if (c >= NVMTL_MAX_COLOR_TARGETS) {
            continue;
        }
        const uint8_t bit = static_cast<uint8_t>(1u << c);
        if (hasTexWrite || !hwPipe) {
            _colorShadowDirtyMask |= bit;
            _colorBarrierDirtyMask |= bit;
            _colorSnapDirtyMask |= bit;
            _rtSnapWroteMask |= bit;
            _rtSnapValid[c] = false;
            _rtSnapFullDirty[c] = true;
            _rtSnapDirtyCount[c] = 0u;
            continue;
        }
        if (!hwPipe->rasterization_enabled || c >= hwPipe->color_count || hwPipe->blend[c].write_mask == 0u) {
            continue;
        }
        _colorShadowDirtyMask |= bit;
        _colorBarrierDirtyMask |= bit;
        _colorSnapDirtyMask |= bit;
        _rtSnapWroteMask |= bit;
        _rtSnapValid[c] = false;
        if (!_rtSnapTex[c] && !trackCbCache) {
            continue;
        }
        if (!singleScissor) {
            _rtSnapFullDirty[c] = true;
            _rtSnapDirtyCount[c] = 0u;
        } else if (!_rtSnapFullDirty[c]) {
            NVMTLTexture *eff = _colorAttachEffectiveTex[c];
            const NVMTLTextureLayout *el = eff ? eff.hwLayout : nullptr;
            const bool isLinSh = (eff != _colorAttachTex[c] && !isXrPixelFormat(_colorAttachTex[c].pixelFormat));
            const uint32_t lvl = isLinSh ? 0u : _colorAttachLevel[c];
            const uint32_t rtW = el ? std::max<uint32_t>(1u, el->width >> lvl) : UINT32_MAX;
            const uint32_t rtH = el ? std::max<uint32_t>(1u, el->height >> lvl) : UINT32_MAX;
            nvmtlRtSnapAddDirtyRect(_rtSnapDirtyRects[c], &_rtSnapDirtyCount[c], &_rtSnapFullDirty[c],
                                    sx0, sy0, sx1, sy1, rtW, rtH);
        }
    }
}

- (void)flushMeshDrawStateWithGrid:(MTLSize)gridGroups
                       gridThreads:(MTLSize)gridThreads
                             objTg:(MTLSize)objTg
                            meshTg:(MTLSize)meshTg {
    if (!_pipeline || !_pipeline.isMeshPipeline) {
        return;
    }

    NVMTLBuffer *extraBuf = nil;
    const NVMTLRenderPipelineHW *hwPipe = [_pipeline hwPipelineForObjectThreads:objTg
                                                                    meshThreads:meshTg
                                                                 outExtraBuffer:&extraBuf];
    [self trackRes:extraBuf access:kNVMTLResAccessRead];
    [self requireSlm:_pipeline.maxSlmBytesPerLane crs:_pipeline.maxCrsBytesPerWarp];

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:512u];
    if (_pipeline && _pipeline.hasStorageWrites) {
        _hadPassStorageWrite = true;
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf markRenderStorageWrite];
        } else if (_isDetached) {
            _detHasStorageWrite = true;
        }
        uint32_t bm = _pipeline.objWriteBufMask;
        while (bm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            if (_objBufObjs[i]) {
                [self trackRes:_objBufObjs[i] access:kNVMTLResAccessWrite];
            }
        }
        bm = _pipeline.meshWriteBufMask;
        while (bm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            if (_meshBufObjs[i]) {
                [self trackRes:_meshBufObjs[i] access:kNVMTLResAccessWrite];
            }
        }
        bm = _pipeline.fsWriteBufMask;
        while (bm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(bm));
            bm &= bm - 1u;
            if (_fsBufObjs[i]) {
                [self trackRes:_fsBufObjs[i] access:kNVMTLResAccessWrite];
            }
        }
        const uint64_t *otm = _pipeline.objWriteTexMask;
        const uint64_t *mtm = _pipeline.meshWriteTexMask;
        const uint64_t *ftm = _pipeline.fsWriteTexMask;
        bool handledTexWrite = false;
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t m = otm[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1ull;
                const uint32_t idx = (w << 6) | bit;
                if (_objTexObjs[idx]) {
                    [self handleStorageWriteTexture:_objTexObjs[idx]];
                    handledTexWrite = true;
                }
            }
            m = mtm[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1ull;
                const uint32_t idx = (w << 6) | bit;
                if (_meshTexObjs[idx]) {
                    [self handleStorageWriteTexture:_meshTexObjs[idx]];
                    handledTexWrite = true;
                }
            }
            m = ftm[w];
            while (m != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1ull;
                const uint32_t idx = (w << 6) | bit;
                if (_fsTexObjs[idx]) {
                    [self handleStorageWriteTexture:_fsTexObjs[idx]];
                    handledTexWrite = true;
                }
            }
        }
        if (handledTexWrite) {
            pb = [self pushBufEnsureDwords:512u];
        }
    }
    uint8_t flushedShadowMask = 0u;
    if (_colorShadowDirtyMask != 0u) {
        const bool hasLinAlias = ((_fragAliasesLinearShadowMask[0] | _fragAliasesLinearShadowMask[1]) != 0ull);
        if (hasLinAlias) {
            uint8_t flushedMask = 0u;
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t fm = _fragAliasesLinearShadowMask[w];
                while (fm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                    fm &= fm - 1ull;
                    const uint8_t c = _fsAliasLinearShadowAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << c)) != 0u)
                        flushedMask |= static_cast<uint8_t>(1u << c);
                }
            }
            if (flushedMask != 0u) {
                nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, pb, false);
                for (uint32_t c = 0u; c < NVMTL_MAX_COLOR_TARGETS; ++c) {
                    if ((flushedMask & (1u << c)) == 0u || !_colorAttachTex[c] || !_colorAttachEffectiveTex[c] ||
                        _colorAttachEffectiveTex[c] == _colorAttachTex[c]) {
                        continue;
                    }
                    NVMTLTexture *sh = _colorAttachEffectiveTex[c];
                    const NVMTLTextureLayout *shLay = sh.hwLayout;
                    const uint32_t w = shLay ? shLay->width : static_cast<uint32_t>(_colorAttachTex[c].width);
                    const uint32_t h = shLay ? shLay->height : static_cast<uint32_t>(_colorAttachTex[c].height);
                    emitLinearShadowTextureCopyOnPushBuf(_nvDevice.hwInfo,
                                                         [self pushBufEnsureDwords:96u],
                                                         sh,
                                                         _colorAttachTex[c],
                                                         w,
                                                         h,
                                                         0u,
                                                         0u,
                                                         _colorAttachTrueLevel[c],
                                                         _colorAttachTrueSlice[c]);
                    if (!_isDetached && _cmdBuf && _colorAttachTex[c].rootTexture) {
                        [_cmdBuf invalidateSubRectBackingForRoot:_colorAttachTex[c].rootTexture];
                    }
                }
                NVMTLPushBuf *syncPb = [self pushBufEnsureDwords:48u];
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
                nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, syncPb, 0u, NVMTL_STAGE_BIT_FRAGMENT);
                pb = [self pushBufEnsureDwords:2048u];
                flushedShadowMask |= flushedMask;
            }
        }
        const bool hasSubRectAlias = ((_fragAliasesSubRectShadowMask[0] | _fragAliasesSubRectShadowMask[1]) != 0ull);
        if (hasSubRectAlias) {
            uint8_t syncedMask = 0u;
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t fm = _fragAliasesSubRectShadowMask[w];
                while (fm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                    fm &= fm - 1ull;
                    const uint8_t c = _fsAliasSubRectAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << c)) != 0u && _fsTexObjs[idx] &&
                        [_fsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                        [self syncSubRectAliasWithAttach:c
                                              sampledTex:static_cast<NVMTLTexture *>(_fsTexObjs[idx])
                                               dstStages:NVMTL_STAGE_BIT_FRAGMENT];
                        syncedMask |= static_cast<uint8_t>(1u << c);
                    }
                }
            }
            if (syncedMask != 0u) {
                pb = [self pushBufEnsureDwords:2048u];
                flushedShadowMask |= syncedMask;
            }
        }
        if (flushedShadowMask != 0u) {
            _colorShadowDirtyMask &= static_cast<uint8_t>(~flushedShadowMask);
            _colorBarrierDirtyMask &= static_cast<uint8_t>(~flushedShadowMask);
        }
    }
    if ([self prepareWritableRtSelfSampleSnapshotsIsMesh:YES]) {
        pb = [self pushBufEnsureDwords:2048u];
    }
    if (_colorBarrierDirtyMask != 0u && (_fragAliasesRtMask[0] | _fragAliasesRtMask[1]) != 0ull) {
        uint8_t needBarrierMask = 0u;
        const uint64_t *fsReadMask = _pipeline ? _pipeline.fsReadTexMask : nullptr;
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t fm = _fragAliasesRtMask[w] & (fsReadMask ? fsReadMask[w] : ~0ull);
            while (fm != 0ull) {
                const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                fm &= fm - 1ull;
                const uint8_t c = _fsAliasRtAttach[idx];
                if (c < NVMTL_MAX_COLOR_TARGETS && (_colorBarrierDirtyMask & (1u << c)) != 0u) {
                    needBarrierMask |= static_cast<uint8_t>(1u << c);
                }
            }
        }
        if (needBarrierMask != 0u) {
            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, pb, NVMTL_STAGE_BIT_FRAGMENT, NVMTL_STAGE_BIT_FRAGMENT);
            _colorBarrierDirtyMask &= static_cast<uint8_t>(~needBarrierMask);
            if (_colorBarrierDirtyMask == 0u) {
                _flushed3dToL2 = true;
            }
        }
    }
    if (hwPipe != _emittedHwPipe) {
        NVMTLRenderPipelineHW effPipe = *hwPipe;
        if (_hw3d.pass_opengl_mode) {
            effPipe.opengl_mode = true;
        }
        nvmtl_emit_render_pipeline(_nvDevice.hwInfo, pb, &effPipe);
        _hw3d.hw_prim_restart_disabled_by_mesh = true;
        _emittedHwPipe = hwPipe;
        _objCbuf.rodata_va = hwPipe->object_shader.rodata_gpu_va;
        _meshCbuf.rodata_va = hwPipe->mesh_shader.rodata_gpu_va;
        _fsCbuf.rodata_va = hwPipe->fragment_shader.rodata_gpu_va;
        _objCbufDirty = true;
        _meshCbufDirty = true;
        _fsCbufDirty = true;
    }
    [self syncCanonicalRasterState];
    if (_rasterDirtyMask != 0u) {
        nvmtl_emit_raster_state_masked(_nvDevice.hwInfo, pb, &_hw3d.raster, _rasterDirtyMask);
        _rasterDirtyMask = 0u;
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
        nvmtl_emit_depth_stencil_state(
            _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil);
        _dsDirty = false;
    }

    _fsCbuf.base_draw[2] = _drawId;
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
    const uint32_t sc = hwPipe->sample_count;
    uint32_t wantLocs[4] {0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u};
    if (_hasCustomSampleLocs) {
        memcpy(wantLocs, _customSampleLocs, sizeof(wantLocs));
    } else if (sc == 2u) {
        wantLocs[0] = 0x8888cc44u;
    } else if (sc == 4u) {
        wantLocs[0] = 0xeaa26e26u;
    } else if (sc >= 8u) {
        wantLocs[0] = 0x359db759u;
        wantLocs[1] = 0x1ffbc1d3u;
    }
    if (memcmp(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks)) != 0 ||
        memcmp(_fsCbuf.sample_locs, wantLocs, sizeof(wantLocs)) != 0) {
        memcpy(_fsCbuf.sample_masks, wantMasks, sizeof(wantMasks));
        memcpy(_fsCbuf.sample_locs, wantLocs, sizeof(wantLocs));
        _fsCbufDirty = true;
    }

    uint32_t tgCursor = (hwPipe->object_shader.smem_size + 15u) & ~15u;
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_TG_BUFFERS; ++i) {
        if (_objCbuf.tg_offsets[i] != tgCursor) {
            _objCbuf.tg_offsets[i] = tgCursor;
            _objCbufDirty = true;
        }
        if (_objTgLengths[i] > 0u) {
            tgCursor = (tgCursor + _objTgLengths[i] + 15u) & ~15u;
        }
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

    bool needConstInval = false;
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

        if (_objCbufDirty || _lastObjCbVa == 0u) {
            NVMTLGpuSlabAlloc objSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
            if (objSlab.valid && objSlab.cpuPtr) {
                memcpy(objSlab.cpuPtr, &_objCbuf, sizeof(_objCbuf));
                _lastObjCbVa = objSlab.gpuVa;
                nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, _lastObjCbVa, NVMTL_STAGE_BIT_OBJECT);
            } else {
                [self failRootAllocation];
                return;
            }
            [self bindStageHwCbufs:_pipeline.objHwCbufs
                      fromRootCbuf:&_objCbuf
                         stageMask:NVMTL_STAGE_BIT_OBJECT
                           pushBuf:pb
                 outNeedConstInval:&needConstInval];
            _objCbufDirty = false;
        }

        if (_meshCbufDirty || _lastMeshCbVa == 0u) {
            NVMTLGpuSlabAlloc meshSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
            if (meshSlab.valid && meshSlab.cpuPtr) {
                memcpy(meshSlab.cpuPtr, &_meshCbuf, sizeof(_meshCbuf));
                _lastMeshCbVa = meshSlab.gpuVa;
                nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, _lastMeshCbVa, NVMTL_STAGE_BIT_MESH);
            } else {
                [self failRootAllocation];
                return;
            }
            [self bindStageHwCbufs:_pipeline.meshHwCbufs
                      fromRootCbuf:&_meshCbuf
                         stageMask:NVMTL_STAGE_BIT_MESH
                           pushBuf:pb
                 outNeedConstInval:&needConstInval];
            _meshCbufDirty = false;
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

        if (_meshCbufDirty || _lastMeshCbVa == 0u) {
            NVMTLGpuSlabAlloc meshSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
            if (meshSlab.valid && meshSlab.cpuPtr) {
                memcpy(meshSlab.cpuPtr, &_meshCbuf, sizeof(_meshCbuf));
                _lastObjCbVa = meshSlab.gpuVa;
                _lastMeshCbVa = meshSlab.gpuVa;
                nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, _lastMeshCbVa, NVMTL_STAGE_BIT_OBJECT);
            } else {
                [self failRootAllocation];
                return;
            }
            [self bindStageHwCbufs:_pipeline.meshHwCbufs
                      fromRootCbuf:&_meshCbuf
                         stageMask:NVMTL_STAGE_BIT_OBJECT
                           pushBuf:pb
                 outNeedConstInval:&needConstInval];
            _meshCbufDirty = false;
        }
    }

    if (_fsCbufDirty || _lastFsCbVa == 0u) {
        NVMTLGpuSlabAlloc fsSlab = [self allocTempBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        if (fsSlab.valid && fsSlab.cpuPtr) {
            memcpy(fsSlab.cpuPtr, &_fsCbuf, sizeof(_fsCbuf));
            _lastFsCbVa = fsSlab.gpuVa;
            nvmtl_emit_bind_root_cbuf_graphics(_nvDevice.hwInfo, pb, fsSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT);
        } else {
            [self failRootAllocation];
            return;
        }
        _fsCbufDirty = false;
        _fsCbufPendingMask = 0u;
    }
    if (_fsHwCbufDirtyMask != 0u && _pipeline) {
        [self bindStageHwCbufs:_pipeline.fsHwCbufs
                  fromRootCbuf:&_fsCbuf
                slotFilterMask:_fsHwCbufDirtyMask
                     stageMask:NVMTL_STAGE_BIT_FRAGMENT
                       pushBuf:pb
             outNeedConstInval:&needConstInval];
        _fsHwCbufDirtyMask = 0u;
    }
    if (needConstInval) {
        nvmtl_emit_invalidate_const_graphics(_nvDevice.hwInfo, pb);
    }
    _hasDrawnAny = true;
    [self markColorAttachmentsDirtyForCurrentDraw];
}

- (void)applyActiveRenderPipeline:(NVMTLRenderPipelineState *)newPipe {
    _pipeline = newPipe;
    const BOOL isMesh = _pipeline.isMeshPipeline;
    [self trackRes:_pipeline.vertexShaderBuffer access:kNVMTLResAccessRead];
    [self trackRes:_pipeline.fragmentShaderBuffer access:kNVMTLResAccessRead];
    if (isMesh) {
        [self trackRes:_pipeline.objectShaderBuffer access:kNVMTLResAccessRead];
        [self trackRes:_pipeline.meshShaderBuffer access:kNVMTLResAccessRead];
    }
    const uint64_t newVsRodata = _pipeline.hwPipeline->vertex_shader.rodata_gpu_va;
    const uint64_t newFsRodata = _pipeline.hwPipeline->fragment_shader.rodata_gpu_va;
    const uint32_t newVsHwOnly = _pipeline.vsHwCbufs ? _pipeline.vsHwCbufs->hw_cbuf_only_slot_mask : 0u;
    const uint32_t newFsHwOnly = _pipeline.fsHwCbufs ? _pipeline.fsHwCbufs->hw_cbuf_only_slot_mask : 0u;
    const uint32_t newVsNeedMask = _pipeline.hasIndirectArgBuf ? ~newVsHwOnly : _pipeline.vsActiveBufMask;
    if (_vsCbuf.rodata_va != newVsRodata ||
        memcmp(_vsCbuf.inline_samplers, _pipeline.vsInlineSamplers, sizeof(_vsCbuf.inline_samplers)) != 0 ||
        _lastVsCbVa == 0u ||
        (_vsCbufPendingMask & newVsNeedMask) != 0u ||
        (_vsBaseDrawPending && _pipeline.vsUsesBaseDraw)) {
        _vsCbuf.rodata_va = newVsRodata;
        memcpy(_vsCbuf.inline_samplers, _pipeline.vsInlineSamplers, sizeof(_vsCbuf.inline_samplers));
        _vsCbufDirty = true;
    }
    if (_fsCbuf.rodata_va != newFsRodata ||
        memcmp(_fsCbuf.inline_samplers, _pipeline.fsInlineSamplers, sizeof(_fsCbuf.inline_samplers)) != 0 ||
        _lastFsCbVa == 0u ||
        !_hasDrawnAny ||
        (_fsCbufPendingMask & ~newFsHwOnly) != 0u) {
        _fsCbuf.rodata_va = newFsRodata;
        memcpy(_fsCbuf.inline_samplers, _pipeline.fsInlineSamplers, sizeof(_fsCbuf.inline_samplers));
        _fsCbufDirty = true;
    }
    if (isMesh) {
        const uint64_t newObjRodata = _pipeline.hwPipeline->object_shader.rodata_gpu_va;
        const uint64_t newMeshRodata = _pipeline.hwPipeline->mesh_shader.rodata_gpu_va;
        if (_objCbuf.rodata_va != newObjRodata ||
            memcmp(_objCbuf.inline_samplers, _pipeline.objInlineSamplers, sizeof(_objCbuf.inline_samplers)) != 0 ||
            (_pipeline.objHwCbufs && _pipeline.objHwCbufs->num_cbufs > 0u)) {
            _objCbuf.rodata_va = newObjRodata;
            memcpy(_objCbuf.inline_samplers, _pipeline.objInlineSamplers, sizeof(_objCbuf.inline_samplers));
            _objCbufDirty = true;
        }
        if (_meshCbuf.rodata_va != newMeshRodata ||
            memcmp(_meshCbuf.inline_samplers, _pipeline.meshInlineSamplers, sizeof(_meshCbuf.inline_samplers)) != 0 ||
            (_pipeline.meshHwCbufs && _pipeline.meshHwCbufs->num_cbufs > 0u)) {
            _meshCbuf.rodata_va = newMeshRodata;
            memcpy(_meshCbuf.inline_samplers, _pipeline.meshInlineSamplers, sizeof(_meshCbuf.inline_samplers));
            _meshCbufDirty = true;
        }
    }
    _vsHwCbufDirtyMask = (!_pipeline.vsHwCbufs || _pipeline.vsHwCbufs->num_cbufs == 0u) ? 0u : 0xffffffffu;
    _fsHwCbufDirtyMask = (!_pipeline.fsHwCbufs || _pipeline.fsHwCbufs->num_cbufs == 0u) ? 0u : 0xffffffffu;
    _sampleStateDirty = true;
    const NVMTLRenderPipelineHW *hwPipe = _pipeline.hwPipeline;
    _hw3d.pipeline_opengl_mode = hwPipe->opengl_mode;
    _hw3d.pipeline_point_coord_lower_left = hwPipe->point_coord_lower_left;
    _hw3d.pipeline_is_mesh = _pipeline.isMeshPipeline ? true : false;

    if (_hw3d.pass_opengl_mode && !hwPipe->opengl_mode) {
        NVMTLRenderPipelineHW effPipe = *hwPipe;
        effPipe.opengl_mode = true;
        nvmtl_emit_render_pipeline(_nvDevice.hwInfo, [self pushBufEnsureDwords:512u], &effPipe);
    } else {
        nvmtl_emit_render_pipeline(_nvDevice.hwInfo, [self pushBufEnsureDwords:512u], hwPipe);
    }
    if (_hw3d.pipeline_is_mesh) {
        _hw3d.hw_prim_restart_disabled_by_mesh = true;
    }
    _emittedHwPipe = hwPipe;
    _vsStreamDirtyMask = 0x7fffffffu;
    _bufAlignDirty = true;
    _canonicalRasterDirty = true;

    [self syncCanonicalRasterState];
    if (_hw3d.raster.dynamic_logic_op_override) {
        _rasterDirtyMask |= NVMTL_RASTER_BIT_LOGIC_OP;
    }
    const bool wantDsWriteDis = hwPipe->depth_stencil_write_disabled;
    if (_hw3d.ds_write_disabled != wantDsWriteDis) {
        _hw3d.ds_write_disabled = wantDsWriteDis;
        _dsDirty = true;
    }
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    id unwrapped = nvmtlUnwrapProxy(pipelineState);
    if (!unwrapped || ![unwrapped isKindOfClass:[NVMTLRenderPipelineState class]]) {
        return;
    }
    NVMTLRenderPipelineState *newPipe = static_cast<NVMTLRenderPipelineState *>(unwrapped);
    if (newPipe == _basePipeline && newPipe == _pipeline &&
        (newPipe.isMeshPipeline || _emittedHwPipe == newPipe.hwPipeline)) {
        return;
    }
    _basePipeline = newPipe;
    [self applyActiveRenderPipeline:newPipe];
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
    uint16_t extra = static_cast<uint16_t>(_scissorValidMask & ~1u);
    if (extra != 0u) {
        NVMTLPushBuf *dpb = [self pushBufEnsureDwords:128u];
        for (uint32_t i = 1u; i < 16u; ++i) {
            if ((extra & (1u << i)) != 0u) {
                nvmtl_emit_scissor_disable(_nvDevice.hwInfo, dpb, i);
            }
        }
        _scissorValidMask &= 1u;
    }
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
    const NSUInteger clamped = count < 16u ? count : 16u;
    for (NSUInteger i = 0u; i < clamped; ++i) {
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
    for (NSUInteger i = clamped; i < 16u; ++i) {
        const uint16_t bit = static_cast<uint16_t>(1u << i);
        if ((_scissorValidMask & bit) != 0u) {
            _scissorValidMask &= static_cast<uint16_t>(~bit);
            nvmtl_emit_scissor_disable(_nvDevice.hwInfo, [self pushBufEnsureDwords:8u], static_cast<uint32_t>(i));
        }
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
        _rasterDirtyMask |= NVMTL_RASTER_BIT_FILL_MODE;
    }
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    const NVMTLWinding winding =
        (frontFacingWinding == MTLWindingCounterClockwise) ? NVMTL_WINDING_CCW : NVMTL_WINDING_CW;
    if (_hw3d.raster.front_face != winding) {
        _hw3d.raster.front_face = winding;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_FRONT_FACE;
    }
}

- (void)setProvokingVertexMode:(NSUInteger)mode {
    const bool useLast = (mode != 0u);
    if (_hw3d.raster.provoking_vertex_last != useLast) {
        _hw3d.raster.provoking_vertex_last = useLast;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_PROVOKING_VERTEX;
    }
}

- (void)setDepthCleared {}
- (void)setStencilCleared {}

- (void)setCullMode:(MTLCullMode)cullMode {
    NVMTLCullMode mode = NVMTL_CULL_NONE;
    if (cullMode == MTLCullModeFront) {
        mode = NVMTL_CULL_FRONT;
    } else if (cullMode == MTLCullModeBack) {
        mode = NVMTL_CULL_BACK;
    }
    if (_hw3d.raster.cull_mode != mode) {
        _hw3d.raster.cull_mode = mode;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_CULL_MODE;
    }
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    const bool clip = (depthClipMode == MTLDepthClipModeClip);
    if (_hw3d.raster.depth_clip != clip) {
        _hw3d.raster.depth_clip = clip;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_DEPTH_CLIP;
    }
}

- (void)setClipMode:(NSUInteger)clipMode {
    [self setDepthClipMode:static_cast<MTLDepthClipMode>(clipMode)];
}

- (void)setLogicOperationEnabled:(BOOL)enabled {
    const bool en = enabled ? true : false;
    if (!_hw3d.raster.dynamic_logic_op_override || _hw3d.raster.dynamic_logic_op_enable != en) {
        _hw3d.raster.dynamic_logic_op_override = true;
        _hw3d.raster.dynamic_logic_op_enable = en;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_LOGIC_OP;
    }
}

- (void)setLogicOperation:(NSUInteger)logicOp {
    const uint8_t op = static_cast<uint8_t>(logicOp & 0xfu);
    if (!_hw3d.raster.dynamic_logic_op_override || _hw3d.raster.dynamic_logic_op != op) {
        _hw3d.raster.dynamic_logic_op_override = true;
        _hw3d.raster.dynamic_logic_op = op;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_LOGIC_OP;
    }
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    if (memcmp(&_hw3d.raster.depth_bias, &depthBias, sizeof(float)) != 0 ||
        memcmp(&_hw3d.raster.depth_slope_scale, &slopeScale, sizeof(float)) != 0 ||
        memcmp(&_hw3d.raster.depth_bias_clamp, &clamp, sizeof(float)) != 0) {
        _hw3d.raster.depth_bias = depthBias;
        _hw3d.raster.depth_slope_scale = slopeScale;
        _hw3d.raster.depth_bias_clamp = clamp;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_DEPTH_BIAS;
    }
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    const float bc[4] {red, green, blue, alpha};
    if (memcmp(_hw3d.raster.blend_color, bc, sizeof(bc)) != 0) {
        memcpy(_hw3d.raster.blend_color, bc, sizeof(bc));
        _rasterDirtyMask |= NVMTL_RASTER_BIT_BLEND_COLOR;
    }
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    id unwrapped = nvmtlUnwrapProxy(depthStencilState);
    if (!unwrapped) {
        if (_depthStencil != nil) {
            _depthStencil = nil;
            _dsDirty = true;
        }
        return;
    }
    if ([unwrapped isKindOfClass:[NVMTLDepthStencilState class]]) {
        NVMTLDepthStencilState *ds = static_cast<NVMTLDepthStencilState *>(unwrapped);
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

- (void)setVertexBuffer:(nullable __unsafe_unretained id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    __unsafe_unretained id<MTLBuffer> rawBuf = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxyUnretained(buffer));
    const uint64_t baseVa = (rawBuf && (__builtin_expect(object_getClass(rawBuf) == gNVMTLBufClass, 1) ||
                                        [rawBuf respondsToSelector:@selector(gpuAddress)]))
                                ? rawBuf.gpuAddress
                                : 0u;
    const uint64_t totalLen = rawBuf ? static_cast<uint64_t>(rawBuf.length) : 0u;
    [self trackRes:rawBuf access:kNVMTLResAccessRead];
    _vsBufObjs[index] = rawBuf;
    const bool prevBound = (_vsBufBaseVa[index] != 0u || _vsCbuf.buffer_sizes[index] != 0u);
    _vsBufBaseVa[index] = baseVa;
    _vsBufLen[index] = totalLen;

    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    if (_vsCbuf.buffers[index] != va || _vsCbuf.buffer_sizes[index] != len32 || (baseVa == 0u && prevBound)) {
        const uint32_t bit = 1u << index;
        _vsCbuf.buffers[index] = va;
        _vsCbuf.buffer_sizes[index] = len32;
        _vsHwCbufDirtyMask |= bit;
        const bool vsNeedsRoot =
            !_pipeline || _pipeline.isMeshPipeline ||
            (_pipeline.hasIndirectArgBuf ? (_pipeline.vsHwCbufs->hw_cbuf_only_slot_mask & bit) == 0u
                                         : (_pipeline.vsActiveBufMask & bit) != 0u);
        if (vsNeedsRoot) {
            _vsCbufDirty = true;
        } else {
            _vsCbufPendingMask |= bit;
        }
        _vsStreamDirtyMask |= bit;
        if (!_basePipeline || _basePipeline.isMeshPipeline || (_basePipeline.vsActiveBufMask & bit) != 0u) {
            _bufAlignDirty = true;
        }
    }
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (index < NVMTL_MAX_VERTEX_STREAMS) {
        const uint32_t s = (stride == NSUIntegerMax) ? 0xffffffffu : static_cast<uint32_t>(stride);
        if (_vsAttrStrideOverride[index] != s) {
            _vsAttrStrideOverride[index] = s;
            _vsStreamDirtyMask |= (1u << index);
        }
    }
    [self setVertexBuffer:buffer offset:offset atIndex:index];
}

- (void)setVertexBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
                 offsets:(const NSUInteger *_Nonnull)offsets
        attributeStrides:(const NSUInteger *_Nonnull)strides
               withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexBuffer:buffers[i]
                       offset:offsets[i]
              attributeStride:(strides ? strides[i] : NSUIntegerMax)
                      atIndex:range.location + i];
    }
}

- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (index < NVMTL_MAX_VERTEX_STREAMS) {
        const uint32_t s = (stride == NSUIntegerMax) ? 0xffffffffu : static_cast<uint32_t>(stride);
        if (_vsAttrStrideOverride[index] != s) {
            _vsAttrStrideOverride[index] = s;
            _vsStreamDirtyMask |= (1u << index);
        }
    }
    [self setVertexBufferOffset:offset atIndex:index];
}

- (void)setVertexBytes:(const void *)bytes
                length:(NSUInteger)length
       attributeStride:(NSUInteger)stride
               atIndex:(NSUInteger)index {
    if (index < NVMTL_MAX_VERTEX_STREAMS) {
        const uint32_t s = (stride == NSUIntegerMax) ? 0xffffffffu : static_cast<uint32_t>(stride);
        if (_vsAttrStrideOverride[index] != s) {
            _vsAttrStrideOverride[index] = s;
            _vsStreamDirtyMask |= (1u << index);
        }
    }
    [self setVertexBytes:bytes length:length atIndex:index];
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
        const uint32_t bit = 1u << index;
        _vsCbuf.buffers[index] = va;
        _vsCbuf.buffer_sizes[index] = len32;
        _vsHwCbufDirtyMask |= bit;
        const bool vsNeedsRoot =
            !_pipeline || _pipeline.isMeshPipeline ||
            (_pipeline.hasIndirectArgBuf ? (_pipeline.vsHwCbufs->hw_cbuf_only_slot_mask & bit) == 0u
                                         : (_pipeline.vsActiveBufMask & bit) != 0u);
        if (vsNeedsRoot) {
            _vsCbufDirty = true;
        } else {
            _vsCbufPendingMask |= bit;
        }
        _vsStreamDirtyMask |= bit;
        if (!_basePipeline || _basePipeline.isMeshPipeline || (_basePipeline.vsActiveBufMask & bit) != 0u) {
            _bufAlignDirty = true;
        }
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
    const NSUInteger align = _cbufAlign;
    const NSUInteger allocLen = (length + (align - 1u)) & ~(align - 1u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:align];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _vsBufObjs[index] = nil;
    _vsBufBaseVa[index] = 0u;
    _vsBufLen[index] = 0u;
    memcpy(slab.cpuPtr, bytes, length);
    const uint32_t bit = 1u << index;
    if ((_vsCbuf.buffers[index] & 15ull) != 0ull &&
        (!_basePipeline || _basePipeline.isMeshPipeline || (_basePipeline.vsActiveBufMask & bit) != 0u)) {
        _bufAlignDirty = true;
    }
    _vsCbuf.buffers[index] = slab.gpuVa;
    _vsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _vsHwCbufDirtyMask |= bit;
    const bool vsNeedsRoot =
        !_pipeline || _pipeline.isMeshPipeline ||
        (_pipeline.hasIndirectArgBuf ? (_pipeline.vsHwCbufs->hw_cbuf_only_slot_mask & bit) == 0u
                                     : (_pipeline.vsActiveBufMask & bit) != 0u);
    if (vsNeedsRoot) {
        _vsCbufDirty = true;
    } else {
        _vsCbufPendingMask |= bit;
    }
    _vsStreamDirtyMask |= bit;
}

- (void)setVertexTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    if (!_isDetached && _cmdBuf && texture && [_cmdBuf noteAndFlushRenderReadTexture:texture]) {
        _flushed3dToL2 = true;
    }
    [self trackRes:texture access:kNVMTLResAccessRead];
    _vsTexObjs[index] = texture;
    bool aliasesRt = false;
    uint8_t aliasRtAttach = 0xffu;
    id<MTLTexture> effectiveTex = texture;
    uint8_t aliasLinearAttach = 0xffu;
    uint8_t aliasSubRectAttach = 0xffu;
    bool didSubRectAliasSync = false;
    if (texture && [texture isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texture);
        NVMTLTexture *root = nvTex.rootTexture;
        uint32_t rtMask = _colorAttachMask;
        if (rtMask) {
            const uint64_t va = root.textureGpuVa;
            const IOSurfaceID sid = root.surfaceRef ? IOSurfaceGetID(root.surfaceRef) : 0u;
            const uint32_t splane = root.surfaceRef ? static_cast<uint32_t>([root iosurfacePlane]) : 0u;
            while (rtMask) {
                const uint32_t c = static_cast<uint32_t>(__builtin_ctz(rtMask));
                rtMask &= rtMask - 1u;
                if (root == _colorAttachRoot[c] || (va != 0u && va == _colorAttachVa[c]) ||
                    (sid != 0u && sid == _colorAttachSurfId[c] && splane == _colorAttachSurfPlane[c])) {
                aliasesRt = true;
                aliasRtAttach = static_cast<uint8_t>(c);
                if (_colorAttachEffectiveTex[c] && _colorAttachEffectiveTex[c] != _colorAttachTex[c]) {
                    if ((nvTex.pixelFormat == _colorAttachEffectiveTex[c].pixelFormat ||
                         isXrPixelFormat(nvTex.pixelFormat)) &&
                        nvTex.ticBaseLevel == 0u &&
                        nvTex.ticBaseSlice == 0u &&
                        nvTex.width == _colorAttachEffectiveTex[c].width &&
                        nvTex.height == _colorAttachEffectiveTex[c].height &&
                        swizzleChannelsEqual(nvTex.ticSwizzle, _colorAttachEffectiveTex[c].ticSwizzle)) {
                        effectiveTex = static_cast<id<MTLTexture>>(_colorAttachEffectiveTex[c]);
                        [self trackRes:effectiveTex access:kNVMTLResAccessRead];
                    } else if (!isXrPixelFormat(_colorAttachTex[c].pixelFormat)) {
                        aliasLinearAttach = static_cast<uint8_t>(c);
                        if (root != _colorAttachTex[c].rootTexture && root.subRectShadowTex != nil) {
                            aliasSubRectAttach = static_cast<uint8_t>(c);
                        }
                        if ((_colorShadowDirtyMask & (1u << c)) != 0u) {
                            NVMTLTexture *sh = _colorAttachEffectiveTex[c];
                            const NVMTLTextureLayout *shLay = sh.hwLayout;
                            const uint32_t w = shLay ? shLay->width : static_cast<uint32_t>(_colorAttachTex[c].width);
                            const uint32_t h = shLay ? shLay->height : static_cast<uint32_t>(_colorAttachTex[c].height);
                            nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
                            emitLinearShadowTextureCopyOnPushBuf(_nvDevice.hwInfo,
                                                                 [self pushBufEnsureDwords:96u],
                                                                 sh,
                                                                 _colorAttachTex[c],
                                                                 w,
                                                                 h,
                                                                 0u,
                                                                 0u,
                                                                 _colorAttachTrueLevel[c],
                                                                 _colorAttachTrueSlice[c]);
                            if (!_isDetached && _cmdBuf && _colorAttachTex[c].rootTexture) {
                                [_cmdBuf invalidateSubRectBackingForRoot:_colorAttachTex[c].rootTexture];
                            }
                            NVMTLPushBuf *syncPb = [self pushBufEnsureDwords:40u];
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
                            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, syncPb, 0u, NVMTL_STAGE_BIT_VERTEX);
                            _colorShadowDirtyMask &= static_cast<uint8_t>(~(1u << c));
                            _colorBarrierDirtyMask &= static_cast<uint8_t>(~(1u << c));
                        }
                    }
                } else if (root != _colorAttachTex[c].rootTexture &&
                           (_colorAttachTex[c].rootTexture.subRectShadowTex != nil ||
                            root.subRectShadowTex != nil)) {
                    // Defer writeback+pull to flushDrawState so multiple subRect wrappers sharing
                    // the same IOSurface all sync before _colorShadowDirtyMask is cleared.
                    aliasSubRectAttach = static_cast<uint8_t>(c);
                }
                if ((_colorBarrierDirtyMask & (1u << c)) != 0u) {
                    nvmtl_emit_render_stage_barrier(
                        _nvDevice.hwInfo, [self pushBufEnsureDwords:32u], 0u, NVMTL_STAGE_BIT_VERTEX);
                    _colorBarrierDirtyMask &= static_cast<uint8_t>(~(1u << c));
                    _flushed3dToL2 = true;
                    if (!_isDetached && _cmdBuf) {
                        [_cmdBuf clearPendingRenderHazardState];
                    }
                }
                break;
                }
            }
        }
        if (effectiveTex == texture && isXrPixelFormat(nvTex.pixelFormat)) {
            effectiveTex = resolveXrShadowTextureForView(nvTex, _cmdBuf);
            if (effectiveTex != texture) {
                [self trackRes:effectiveTex access:kNVMTLResAccessRead];
            }
        }
        uint32_t curSeed = 0u;
        bool isActiveRtRoot = false;
        if (aliasesRt && root.subRectShadowTex) {
            for (uint32_t m = _colorAttachMask; m != 0u; m &= m - 1u) {
                if (root == _colorAttachRoot[__builtin_ctz(m)]) {
                    isActiveRtRoot = true;
                    break;
                }
            }
        }
        const bool deferSubRectSync =
            (aliasSubRectAttach < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << aliasSubRectAttach)) != 0u);
        if (!didSubRectAliasSync && !deferSubRectSync && !isActiveRtRoot && root.subRectShadowTex &&
            [self subRectNeedsPull:root outSeed:&curSeed]) {
            NVMTLPushBuf *pb = [self pushBufEnsureDwords:96u];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pb, root, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, pb, 0u, NVMTL_STAGE_BIT_VERTEX);
            [self markSubRectSynced:root seed:curSeed];
        }
    }
    const uint64_t vsAliasBit = 1ull << (index & 63u);
    _vsAliasRtAttach[index] = aliasRtAttach;
    if (aliasesRt) {
        _vertAliasesRtMask[index >> 6] |= vsAliasBit;
    } else {
        _vertAliasesRtMask[index >> 6] &= ~vsAliasBit;
    }
    _vsSnapOverrideMask[index >> 6] &= ~vsAliasBit;
    _vsAliasLinearShadowAttach[index] = aliasLinearAttach;
    if (aliasLinearAttach < NVMTL_MAX_COLOR_TARGETS) {
        _vertAliasesLinearShadowMask[index >> 6] |= vsAliasBit;
    } else {
        _vertAliasesLinearShadowMask[index >> 6] &= ~vsAliasBit;
    }
    _vsAliasSubRectAttach[index] = aliasSubRectAttach;
    if (aliasSubRectAttach < NVMTL_MAX_COLOR_TARGETS) {
        _vertAliasesSubRectShadowMask[index >> 6] |= vsAliasBit;
    } else {
        _vertAliasesSubRectShadowMask[index >> 6] &= ~vsAliasBit;
    }
    const uint32_t tic = resolveTextureHandle(effectiveTex);
    _vsOrigTexTic[index] = tic;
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

- (void)setVertexTexture:(nullable id<MTLTexture>)texture
          atTextureIndex:(NSUInteger)textureIndex
            samplerState:(nullable id<MTLSamplerState>)sampler
          atSamplerIndex:(NSUInteger)samplerIndex {
    [self setVertexTexture:texture atIndex:textureIndex];
    [self setVertexSamplerState:sampler atIndex:samplerIndex];
}

- (void)keepSampler:(nullable id<MTLSamplerState>)sampler {
    sampler = static_cast<id<MTLSamplerState>>(nvmtlUnwrapProxy(sampler));
    if (!_isDetached)
        [_cmdBuf keepSampler:sampler];
    else if (sampler && _detachedResources.lastObject != sampler)
        [_detachedResources addObject:sampler];
}

- (uint32_t)bindSampler:(nullable id<MTLSamplerState>)sampler {
    sampler = static_cast<id<MTLSamplerState>>(nvmtlUnwrapProxy(sampler));
    [self keepSampler:sampler];
    return resolveSamplerHandle(sampler);
}

- (uint32_t)bindSampler:(nullable id<MTLSamplerState>)sampler lodMin:(float)lo lodMax:(float)hi {
    sampler = static_cast<id<MTLSamplerState>>(nvmtlUnwrapProxy(sampler));
    [self keepSampler:sampler];
    uint32_t slot;
    uint32_t handle = [_nvDevice resolveClampedSamplerHandle:sampler lodMinClamp:lo lodMaxClamp:hi transientSlot:&slot];
    if (sampler && !handle)
        [self failRootAllocation];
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
    buffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
    [self trackRes:buffer access:kNVMTLResAccessRead];
    _fsBufObjs[index] = buffer;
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
        _fsHwCbufDirtyMask |= (1u << index);
        if (!(_pipeline && (_pipeline.fsHwCbufs->hw_cbuf_only_slot_mask & (1u << index)) != 0u)) {
            _fsCbufDirty = true;
        } else {
            _fsCbufPendingMask |= (1u << index);
        }
        _bufAlignDirty = true;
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
        _fsHwCbufDirtyMask |= (1u << index);
        if (!(_pipeline && (_pipeline.fsHwCbufs->hw_cbuf_only_slot_mask & (1u << index)) != 0u)) {
            _fsCbufDirty = true;
        } else {
            _fsCbufPendingMask |= (1u << index);
        }
        _bufAlignDirty = true;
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
    const NSUInteger align = _cbufAlign;
    const NSUInteger allocLen = (length + (align - 1u)) & ~(align - 1u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:align];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _fsBufObjs[index] = nil;
    _fsBufBaseVa[index] = 0u;
    _fsBufLen[index] = 0u;
    if (allocLen > length && allocLen <= 256u) {
        uint8_t staged[256];
        memcpy(staged, bytes, length);
        memset(staged + length, 0, allocLen - length);
        memcpy(slab.cpuPtr, staged, allocLen);
    } else {
        memcpy(slab.cpuPtr, bytes, length);
        if (allocLen > length) {
            memset(static_cast<uint8_t *>(slab.cpuPtr) + length, 0, allocLen - length);
        }
    }
    if ((_fsCbuf.buffers[index] & 15ull) != 0ull) {
        _bufAlignDirty = true;
    }
    _fsCbuf.buffers[index] = slab.gpuVa;
    _fsCbuf.buffer_sizes[index] = static_cast<uint32_t>(allocLen);
    _fsHwCbufDirtyMask |= (1u << index);
    if (!(_pipeline && (_pipeline.fsHwCbufs->hw_cbuf_only_slot_mask & (1u << index)) != 0u)) {
        _fsCbufDirty = true;
    } else {
        _fsCbufPendingMask |= (1u << index);
    }
}

- (void)setFragmentTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    if (!_isDetached && _cmdBuf && texture && [_cmdBuf noteAndFlushRenderReadTexture:texture]) {
        _flushed3dToL2 = true;
    }
    [self trackRes:texture access:kNVMTLResAccessRead];
    _fsTexObjs[index] = texture;
    bool aliasesRt = false;
    uint8_t aliasRtAttach = 0xffu;
    id<MTLTexture> effectiveTex = texture;
    uint8_t aliasLinearAttach = 0xffu;
    uint8_t aliasSubRectAttach = 0xffu;
    bool didSubRectAliasSync = false;
    if (texture && [texture isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texture);
        NVMTLTexture *root = nvTex.rootTexture;
        uint32_t rtMask = _colorAttachMask;
        if (rtMask) {
            const uint64_t va = root.textureGpuVa;
            const IOSurfaceID sid = root.surfaceRef ? IOSurfaceGetID(root.surfaceRef) : 0u;
            const uint32_t splane = root.surfaceRef ? static_cast<uint32_t>([root iosurfacePlane]) : 0u;
            while (rtMask) {
                const uint32_t c = static_cast<uint32_t>(__builtin_ctz(rtMask));
                rtMask &= rtMask - 1u;
                if (root == _colorAttachRoot[c] || (va != 0u && va == _colorAttachVa[c]) ||
                    (sid != 0u && sid == _colorAttachSurfId[c] && splane == _colorAttachSurfPlane[c])) {
                aliasesRt = true;
                aliasRtAttach = static_cast<uint8_t>(c);
                if (_colorAttachEffectiveTex[c] && _colorAttachEffectiveTex[c] != _colorAttachTex[c]) {
                    if ((nvTex.pixelFormat == _colorAttachEffectiveTex[c].pixelFormat ||
                         isXrPixelFormat(nvTex.pixelFormat)) &&
                        nvTex.ticBaseLevel == 0u &&
                        nvTex.ticBaseSlice == 0u &&
                        nvTex.width == _colorAttachEffectiveTex[c].width &&
                        nvTex.height == _colorAttachEffectiveTex[c].height &&
                        swizzleChannelsEqual(nvTex.ticSwizzle, _colorAttachEffectiveTex[c].ticSwizzle)) {
                        effectiveTex = static_cast<id<MTLTexture>>(_colorAttachEffectiveTex[c]);
                        [self trackRes:effectiveTex access:kNVMTLResAccessRead];
                    } else if (!isXrPixelFormat(_colorAttachTex[c].pixelFormat)) {
                        // Different-format view (e.g. sRGB vs Unorm) sampling a live linear-shadow RT:
                        // flush shadow -> backing when dirty AND before subsequent draws so the view reads fresh pixels.
                        aliasLinearAttach = static_cast<uint8_t>(c);
                        if (root != _colorAttachTex[c].rootTexture && root.subRectShadowTex != nil) {
                            aliasSubRectAttach = static_cast<uint8_t>(c);
                        }
                        if ((_colorShadowDirtyMask & (1u << c)) != 0u) {
                            NVMTLTexture *sh = _colorAttachEffectiveTex[c];
                            const NVMTLTextureLayout *shLay = sh.hwLayout;
                            const uint32_t w = shLay ? shLay->width : static_cast<uint32_t>(_colorAttachTex[c].width);
                            const uint32_t h = shLay ? shLay->height : static_cast<uint32_t>(_colorAttachTex[c].height);
                            nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
                            emitLinearShadowTextureCopyOnPushBuf(_nvDevice.hwInfo,
                                                                 [self pushBufEnsureDwords:96u],
                                                                 sh,
                                                                 _colorAttachTex[c],
                                                                 w,
                                                                 h,
                                                                 0u,
                                                                 0u,
                                                                 _colorAttachTrueLevel[c],
                                                                 _colorAttachTrueSlice[c]);
                            if (!_isDetached && _cmdBuf && _colorAttachTex[c].rootTexture) {
                                [_cmdBuf invalidateSubRectBackingForRoot:_colorAttachTex[c].rootTexture];
                            }
                            NVMTLPushBuf *syncPb = [self pushBufEnsureDwords:40u];
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
                            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, syncPb, 0u, NVMTL_STAGE_BIT_FRAGMENT);
                            _colorShadowDirtyMask &= static_cast<uint8_t>(~(1u << c));
                            _colorBarrierDirtyMask &= static_cast<uint8_t>(~(1u << c));
                        }
                    }
                } else if (root != _colorAttachTex[c].rootTexture &&
                           (_colorAttachTex[c].rootTexture.subRectShadowTex != nil ||
                            root.subRectShadowTex != nil)) {
                    // Defer writeback+pull to flushDrawState so multiple subRect wrappers sharing
                    // the same IOSurface all sync before _colorShadowDirtyMask is cleared.
                    aliasSubRectAttach = static_cast<uint8_t>(c);
                }
                break;
                }
            }
        }
        if (effectiveTex == texture && isXrPixelFormat(nvTex.pixelFormat)) {
            effectiveTex = resolveXrShadowTextureForView(nvTex, _cmdBuf);
            if (effectiveTex != texture) {
                [self trackRes:effectiveTex access:kNVMTLResAccessRead];
            }
        }
        uint32_t curSeed = 0u;
        bool isActiveRtRoot = false;
        if (aliasesRt && root.subRectShadowTex) {
            for (uint32_t m = _colorAttachMask; m != 0u; m &= m - 1u) {
                if (root == _colorAttachRoot[__builtin_ctz(m)]) {
                    isActiveRtRoot = true;
                    break;
                }
            }
        }
        const bool deferSubRectSync =
            (aliasSubRectAttach < NVMTL_MAX_COLOR_TARGETS && (_colorShadowDirtyMask & (1u << aliasSubRectAttach)) != 0u);
        if (!didSubRectAliasSync && !deferSubRectSync && !isActiveRtRoot && root.subRectShadowTex &&
            [self subRectNeedsPull:root outSeed:&curSeed]) {
            NVMTLPushBuf *pb = [self pushBufEnsureDwords:96u];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pb, root, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, pb, 0u, NVMTL_STAGE_BIT_FRAGMENT);
            [self markSubRectSynced:root seed:curSeed];
        }
    }
    const uint64_t aliasBit = 1ull << (index & 63u);
    _fsAliasRtAttach[index] = aliasRtAttach;
    if (aliasesRt) {
        _fragAliasesRtMask[index >> 6] |= aliasBit;
    } else {
        _fragAliasesRtMask[index >> 6] &= ~aliasBit;
    }
    _fsSnapOverrideMask[index >> 6] &= ~aliasBit;
    _fsAliasLinearShadowAttach[index] = aliasLinearAttach;
    if (aliasLinearAttach < NVMTL_MAX_COLOR_TARGETS) {
        _fragAliasesLinearShadowMask[index >> 6] |= aliasBit;
    } else {
        _fragAliasesLinearShadowMask[index >> 6] &= ~aliasBit;
    }
    _fsAliasSubRectAttach[index] = aliasSubRectAttach;
    if (aliasSubRectAttach < NVMTL_MAX_COLOR_TARGETS) {
        _fragAliasesSubRectShadowMask[index >> 6] |= aliasBit;
    } else {
        _fragAliasesSubRectShadowMask[index >> 6] &= ~aliasBit;
    }
    const uint32_t tic = resolveTextureHandle(effectiveTex);
    _fsOrigTexTic[index] = tic;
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
    if (!_pipeline || _pipeline.isMeshPipeline || vertexCount == 0u || instanceCount == 0u) {
        return;
    }
    [self flushDrawStateWithBaseVertex:static_cast<int32_t>(vertexStart)
                          baseInstance:static_cast<uint32_t>(baseInstance)];
    nvmtl_emit_draw_primitives(_nvDevice.hwInfo,
                               [self activePushBuf],
                               toHwPrimitiveType(primitiveType),
                               static_cast<uint32_t>(vertexStart),
                               static_cast<uint32_t>(vertexCount),
                               static_cast<uint32_t>(instanceCount),
                               static_cast<uint32_t>(baseInstance));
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
                  indexBuffer:(__unsafe_unretained id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (!_pipeline || _pipeline.isMeshPipeline || indexCount == 0u || instanceCount == 0u || !indexBuffer) {
        return;
    }
    uint64_t baseVa = 0u;
    uint64_t totalLen = 0u;
    if (__builtin_expect((__bridge const void *)indexBuffer == (__bridge const void *)_lastIndexBuf, 1)) {
        if (!_isDetached && _cmdBuf) {
            const uint32_t gen = _cmdBuf->_segmentGen;
            if (__builtin_expect(gen == 0u || gen != _lastIndexBufSegGen, 0)) {
                [_cmdBuf trackResource:_lastIndexBufRaw access:kNVMTLResAccessRead];
                _lastIndexBufSegGen = _cmdBuf->_segmentGen;
            }
        }
        baseVa = _lastIndexBufBaseVa;
        totalLen = _lastIndexBufLen;
    } else {
        id<MTLBuffer> strongIdx = indexBuffer;
        __unsafe_unretained id<MTLBuffer> unwrapped =
            static_cast<id<MTLBuffer>>(nvmtlUnwrapProxyUnretained(strongIdx));
        if (!unwrapped) {
            return;
        }
        [self trackRes:unwrapped access:kNVMTLResAccessRead];
        baseVa = (__builtin_expect(object_getClass(unwrapped) == gNVMTLBufClass, 1) ||
                  [unwrapped respondsToSelector:@selector(gpuAddress)])
                     ? unwrapped.gpuAddress
                     : 0u;
        totalLen = static_cast<uint64_t>(unwrapped.length);
        if (baseVa != 0u && totalLen != 0u) {
            _lastIndexBuf = strongIdx;
            _lastIndexBufRaw = unwrapped;
            _lastIndexBufBaseVa = baseVa;
            _lastIndexBufLen = totalLen;
            _lastIndexBufSegGen = (!_isDetached && _cmdBuf) ? _cmdBuf->_segmentGen : 0u;
        }
    }
    const uint64_t idxVa = baseVa ? (baseVa + static_cast<uint64_t>(indexBufferOffset)) : 0u;
    const uint64_t idxSz = (totalLen > indexBufferOffset) ? (totalLen - indexBufferOffset) : 0u;
    if (idxVa == 0u || idxSz == 0u) {
        return;
    }

    const uint32_t wantRestartIdx = (indexType == MTLIndexTypeUInt16) ? 0xffffu : 0xffffffffu;
    if (!_hw3d.indexed_prim_restart_valid || _hw3d.indexed_prim_restart_index != wantRestartIdx) {
        _hw3d.indexed_prim_restart_valid = true;
        _hw3d.indexed_prim_restart_index = wantRestartIdx;
        _canonicalRasterDirty = true;
    }
    [self flushDrawStateWithBaseVertex:static_cast<int32_t>(baseVertex)
                          baseInstance:static_cast<uint32_t>(baseInstance)];
    nvmtl_emit_draw_indexed(_nvDevice.hwInfo,
                            [self activePushBuf],
                            toHwPrimitiveType(primitiveType),
                            idxVa,
                            idxSz,
                            (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
                            static_cast<uint32_t>(indexCount),
                            static_cast<uint32_t>(instanceCount),
                            static_cast<int32_t>(baseVertex),
                            static_cast<uint32_t>(baseInstance));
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
    buffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
    [self trackRes:buffer access:kNVMTLResAccessRead];
    _objBufObjs[index] = buffer;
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
    const NSUInteger align = _cbufAlign;
    const NSUInteger allocLen = (length + (align - 1u)) & ~(align - 1u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:align];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _objBufObjs[index] = nil;
    _objBufBaseVa[index] = 0u;
    _objBufLen[index] = 0u;
    memcpy(slab.cpuPtr, bytes, length);
    _objCbuf.buffers[index] = slab.gpuVa;
    _objCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _objCbufDirty = true;
}

- (void)setObjectTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    if (!_isDetached && _cmdBuf && texture && [_cmdBuf noteAndFlushRenderReadTexture:texture]) {
        _flushed3dToL2 = true;
    }
    [self trackRes:texture access:kNVMTLResAccessRead];
    _objTexObjs[index] = texture;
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
    _objTgLengths[index] = static_cast<uint32_t>(length);
    _objCbufDirty = true;
}

- (void)setMeshBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    buffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
    [self trackRes:buffer access:kNVMTLResAccessRead];
    _meshBufObjs[index] = buffer;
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
    const NSUInteger align = _cbufAlign;
    const NSUInteger allocLen = (length + (align - 1u)) & ~(align - 1u);
    NVMTLGpuSlabAlloc slab = [self allocTempBytes:allocLen align:align];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    _meshBufObjs[index] = nil;
    _meshBufBaseVa[index] = 0u;
    _meshBufLen[index] = 0u;
    memcpy(slab.cpuPtr, bytes, length);
    _meshCbuf.buffers[index] = slab.gpuVa;
    _meshCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _meshCbufDirty = true;
}

- (void)setMeshTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    if (!_isDetached && _cmdBuf && texture && [_cmdBuf noteAndFlushRenderReadTexture:texture]) {
        _flushed3dToL2 = true;
    }
    [self trackRes:texture access:kNVMTLResAccessRead];
    _meshTexObjs[index] = texture;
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
    [self flushMeshDrawStateWithGrid:threadgroupsPerGrid
                         gridThreads:MTLSizeMake(0u, 0u, 0u)
                               objTg:threadsPerObjectThreadgroup
                              meshTg:threadsPerMeshThreadgroup];
    nvmtl_emit_draw_mesh(_nvDevice.hwInfo,
                         [self activePushBuf],
                         static_cast<uint32_t>(threadgroupsPerGrid.width),
                         static_cast<uint32_t>(threadgroupsPerGrid.height),
                         static_cast<uint32_t>(threadgroupsPerGrid.depth));
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (void)drawMeshThreads:(MTLSize)threadsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    if (threadsPerGrid.width == 0u || threadsPerGrid.height == 0u || threadsPerGrid.depth == 0u) {
        return;
    }
    MTLSize firstTg =
        (_pipeline && _pipeline.hasObjectShader) ? threadsPerObjectThreadgroup : threadsPerMeshThreadgroup;
    NSUInteger tw = firstTg.width ? firstTg.width : 1u;
    NSUInteger th = firstTg.height ? firstTg.height : 1u;
    NSUInteger td = firstTg.depth ? firstTg.depth : 1u;
    MTLSize groups = MTLSizeMake((threadsPerGrid.width + tw - 1u) / tw,
                                 (threadsPerGrid.height + th - 1u) / th,
                                 (threadsPerGrid.depth + td - 1u) / td);
    [self flushMeshDrawStateWithGrid:groups
                         gridThreads:threadsPerGrid
                               objTg:threadsPerObjectThreadgroup
                              meshTg:threadsPerMeshThreadgroup];
    nvmtl_emit_draw_mesh(_nvDevice.hwInfo,
                         [self activePushBuf],
                         static_cast<uint32_t>(groups.width),
                         static_cast<uint32_t>(groups.height),
                         static_cast<uint32_t>(groups.depth));
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    [self trackRes:indirectBuffer access:kNVMTLResAccessRead];
    uint64_t indVa = resolveBufferGpuVa(indirectBuffer, indirectBufferOffset);
    if (indVa == 0u) {
        return;
    }
    // Each indirect draw mutates its CB0 via MME LOAD_CONSTANT_BUFFER; give every call a private CB0 slab.
    _objCbufDirty = true;
    [self flushMeshDrawStateWithGrid:MTLSizeMake(1u, 1u, 1u)
                         gridThreads:MTLSizeMake(0u, 0u, 0u)
                               objTg:threadsPerObjectThreadgroup
                              meshTg:threadsPerMeshThreadgroup];
    nvmtl_emit_draw_mesh_indirect(_nvDevice.hwInfo, [self activePushBuf], indVa, _lastObjCbVa);
    _objCbufDirty = true;
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
          indirectBuffer:(id<MTLBuffer>)indirectBuffer
    indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_pipeline || _pipeline.isMeshPipeline || !indirectBuffer) {
        return;
    }
    indirectBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(indirectBuffer));
    [self trackRes:indirectBuffer access:kNVMTLResAccessRead];
    uint64_t indVa = resolveBufferGpuVa(indirectBuffer, indirectBufferOffset);
    if (indVa == 0u) {
        return;
    }
    _vsCbufDirty = true;
    [self flushDrawStateWithBaseVertex:0 baseInstance:0u];
    nvmtl_emit_draw_indirect(
        _nvDevice.hwInfo, [self activePushBuf], toHwPrimitiveType(primitiveType), indVa, _lastVsCbVa);
    _vsCbufDirty = true;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_pipeline || _pipeline.isMeshPipeline || !indexBuffer || !indirectBuffer) {
        return;
    }
    indexBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(indexBuffer));
    indirectBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(indirectBuffer));
    [self trackRes:indexBuffer access:kNVMTLResAccessRead];
    [self trackRes:indirectBuffer access:kNVMTLResAccessRead];
    uint64_t idxVa = resolveBufferGpuVa(indexBuffer, indexBufferOffset);
    uint64_t idxLen =
        (indexBuffer && indexBuffer.length > indexBufferOffset) ? (indexBuffer.length - indexBufferOffset) : 0u;
    uint64_t indVa = resolveBufferGpuVa(indirectBuffer, indirectBufferOffset);
    if (idxVa == 0u || idxLen == 0u || indVa == 0u) {
        return;
    }
    const uint32_t wantRestartIdx = (indexType == MTLIndexTypeUInt16) ? 0xffffu : 0xffffffffu;
    if (!_hw3d.indexed_prim_restart_valid || _hw3d.indexed_prim_restart_index != wantRestartIdx) {
        _hw3d.indexed_prim_restart_valid = true;
        _hw3d.indexed_prim_restart_index = wantRestartIdx;
        _canonicalRasterDirty = true;
    }
    _vsCbufDirty = true;
    [self flushDrawStateWithBaseVertex:0 baseInstance:0u];
    nvmtl_emit_draw_indexed_indirect(_nvDevice.hwInfo,
                                     [self activePushBuf],
                                     toHwPrimitiveType(primitiveType),
                                     idxVa,
                                     idxLen,
                                     (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
                                     indVa,
                                     _lastVsCbVa);
    _vsCbufDirty = true;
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
        _rasterDirtyMask |= NVMTL_RASTER_BIT_LINE_WIDTH;
    }
}

- (void)setPointSize:(float)size {
    const float ps = (size > 0.0f) ? size : 1.0f;
    if (memcmp(&_hw3d.raster.point_size, &ps, sizeof(float)) != 0) {
        _hw3d.raster.point_size = ps;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_POINT_SIZE;
    }
}

- (void)setViewportTransformEnabled:(BOOL)enabled {
    const bool disable = !enabled;
    if (_hw3d.raster.viewport_transform_disable != disable) {
        _hw3d.raster.viewport_transform_disable = disable;
        _rasterDirtyMask |= NVMTL_RASTER_BIT_VIEWPORT_XFORM;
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
        _rasterDirtyMask |= NVMTL_RASTER_BIT_DEPTH_BOUNDS;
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
    for (auto it = _resolveOps.begin(); it != _resolveOps.end();) {
        if (!it->isDepth && it->colorIndex == static_cast<uint32_t>(index)) {
            it = _resolveOps.erase(it);
        } else {
            ++it;
        }
    }
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    NVMTLTexture *srcTex = _colorAttachTex[index];
    if (!texture || ![texture isKindOfClass:[NVMTLTexture class]] || !srcTex || srcTex.sampleCount <= 1u) {
        return;
    }
    NVMTLTexture *resTex = static_cast<NVMTLTexture *>(texture);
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
    (void)depthPlane;
    for (auto it = _resolveOps.begin(); it != _resolveOps.end();) {
        if (it->isDepth) {
            it = _resolveOps.erase(it);
        } else {
            ++it;
        }
    }
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    NVMTLTexture *srcTex = _depthAttachTex;
    if (!texture || ![texture isKindOfClass:[NVMTLTexture class]] || !srcTex || srcTex.sampleCount <= 1u) {
        return;
    }
    NVMTLTexture *resTex = static_cast<NVMTLTexture *>(texture);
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
    (void)texture;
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
    id unwrappedSb = nvmtlUnwrapProxy(sampleBuffer);
    if (!unwrappedSb || ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
    if (sampleIndex >= csb.sampleCount || csb.backingGpuVa == 0u) {
        return;
    }
    [self trackRes:csb];
    if (csb.isStatistic) {
        uint64_t reportVa = csb.backingGpuVa + static_cast<uint64_t>(sampleIndex) * 128ull;
        nvmtl_emit_statistics_3d(_nvDevice.hwInfo, [self pushBufEnsureDwords:48u], reportVa, barrier ? true : false);
    } else {
        uint64_t reportVa = csb.backingGpuVa + static_cast<uint64_t>(sampleIndex) * 16ull;
        nvmtl_emit_timestamp_3d(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], reportVa, barrier ? true : false);
    }
}

- (void)nvApplyRawBufferVa:(uint64_t)gpuVa
                    length:(uint32_t)len
           attributeStride:(NSUInteger)stride
                   atIndex:(NSUInteger)index
                     stage:(MTLRenderStages)stage {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint64_t resolvedOff = 0u;
    uint64_t resolvedRem = 0u;
    id resolvedRes = gpuVa ? [_nvDevice resolveResourceForGpuVa:gpuVa outOffset:&resolvedOff outRemainingLength:&resolvedRem]
                           : nil;
    [self nvApplyResolvedBufferVa:gpuVa
                 resolvedResource:resolvedRes
                   resolvedOffset:resolvedOff
                resolvedRemaining:resolvedRem
                           length:len
                  attributeStride:stride
                          atIndex:index
                            stage:stage];
}

- (void)nvApplyResolvedBufferVa:(uint64_t)gpuVa
               resolvedResource:(nullable id)resolvedRes
                 resolvedOffset:(uint64_t)resolvedOff
              resolvedRemaining:(uint64_t)resolvedRem
                         length:(uint32_t)len
                attributeStride:(NSUInteger)stride
                        atIndex:(NSUInteger)index
                          stage:(MTLRenderStages)stage {
    (void)resolvedOff;
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (resolvedRes) {
        [self trackRes:resolvedRes access:kNVMTLResAccessRead];
    }
    uint32_t effLen = 0u;
    if (gpuVa != 0u) {
        if (len > 0u) {
            const uint64_t clamped = (resolvedRem > 0u && len > resolvedRem) ? resolvedRem : static_cast<uint64_t>(len);
            effLen = clamped > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(clamped);
        } else if (resolvedRem > 0u) {
            effLen = resolvedRem > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(resolvedRem);
        } else {
            effLen = 0x10000000u;
        }
    }
    const uint64_t va = gpuVa ? gpuVa : _nvDevice.zeroPageGpuVa;
    if (stage & MTLRenderStageVertex) {
        if (index < NVMTL_MAX_VERTEX_STREAMS) {
            const uint32_t s = (stride == NSUIntegerMax) ? 0xffffffffu : static_cast<uint32_t>(stride);
            if (_vsAttrStrideOverride[index] != s) {
                _vsAttrStrideOverride[index] = s;
                _vsStreamDirtyMask |= (1u << index);
            }
        }
        _vsBufObjs[index] = resolvedRes;
        _vsBufBaseVa[index] = gpuVa;
        _vsBufLen[index] = effLen;
        if (_vsCbuf.buffers[index] != va || _vsCbuf.buffer_sizes[index] != effLen) {
            _vsCbuf.buffers[index] = va;
            _vsCbuf.buffer_sizes[index] = effLen;
            _vsHwCbufDirtyMask |= (1u << index);
            _vsCbufDirty = true;
            _vsStreamDirtyMask |= (1u << index);
            _bufAlignDirty = true;
        }
    }
    if (stage & MTLRenderStageFragment) {
        _fsBufObjs[index] = resolvedRes;
        _fsBufBaseVa[index] = gpuVa;
        _fsBufLen[index] = effLen;
        if (_fsCbuf.buffers[index] != va || _fsCbuf.buffer_sizes[index] != effLen) {
            _fsCbuf.buffers[index] = va;
            _fsCbuf.buffer_sizes[index] = effLen;
            _fsHwCbufDirtyMask |= (1u << index);
            _fsCbufDirty = true;
            _bufAlignDirty = true;
        }
    }
    if (stage & MTLRenderStageObject) {
        _objBufObjs[index] = resolvedRes;
        _objBufBaseVa[index] = gpuVa;
        _objBufLen[index] = effLen;
        if (_objCbuf.buffers[index] != va || _objCbuf.buffer_sizes[index] != effLen) {
            _objCbuf.buffers[index] = va;
            _objCbuf.buffer_sizes[index] = effLen;
            _objCbufDirty = true;
            _bufAlignDirty = true;
        }
    }
    if (stage & MTLRenderStageMesh) {
        _meshBufObjs[index] = resolvedRes;
        _meshBufBaseVa[index] = gpuVa;
        _meshBufLen[index] = effLen;
        if (_meshCbuf.buffers[index] != va || _meshCbuf.buffer_sizes[index] != effLen) {
            _meshCbuf.buffers[index] = va;
            _meshCbuf.buffer_sizes[index] = effLen;
            _meshCbufDirty = true;
            _bufAlignDirty = true;
        }
    }
}

- (void)nvApplyRawTextureHandle:(uint32_t)ticHandle atIndex:(NSUInteger)index stage:(MTLRenderStages)stage {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    NVMTLTexture *resolvedTex = (ticHandle != 0u && _nvDevice) ? [_nvDevice resolveTextureForTicHandle:ticHandle] : nil;
    if (resolvedTex != nil) {
        id<MTLTexture> texObj = static_cast<id<MTLTexture>>(resolvedTex);
        if (stage & MTLRenderStageVertex) {
            [self setVertexTexture:texObj atIndex:index];
        }
        if (stage & MTLRenderStageFragment) {
            [self setFragmentTexture:texObj atIndex:index];
        }
        if (stage & MTLRenderStageObject) {
            [self setObjectTexture:texObj atIndex:index];
        }
        if (stage & MTLRenderStageMesh) {
            [self setMeshTexture:texObj atIndex:index];
        }
        return;
    }
    if (ticHandle != 0u && !_isDetached && _cmdBuf) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
    }
    const uint64_t aliasBit = 1ull << (index & 63u);
    if (stage & MTLRenderStageVertex) {
        _vsTexObjs[index] = nil;
        _vsAliasRtAttach[index] = 0xffu;
        _vertAliasesRtMask[index >> 6] &= ~aliasBit;
        _vsSnapOverrideMask[index >> 6] &= ~aliasBit;
        _vsAliasLinearShadowAttach[index] = 0xffu;
        _vertAliasesLinearShadowMask[index >> 6] &= ~aliasBit;
        _vsAliasSubRectAttach[index] = 0xffu;
        _vertAliasesSubRectShadowMask[index >> 6] &= ~aliasBit;
        _vsOrigTexTic[index] = ticHandle;
        if (_vsCbuf.textures[index] != ticHandle) {
            _vsCbuf.textures[index] = ticHandle;
            _vsCbufDirty = true;
        }
    }
    if (stage & MTLRenderStageFragment) {
        _fsTexObjs[index] = nil;
        _fsAliasRtAttach[index] = 0xffu;
        _fragAliasesRtMask[index >> 6] &= ~aliasBit;
        _fsSnapOverrideMask[index >> 6] &= ~aliasBit;
        _fsAliasLinearShadowAttach[index] = 0xffu;
        _fragAliasesLinearShadowMask[index >> 6] &= ~aliasBit;
        _fsAliasSubRectAttach[index] = 0xffu;
        _fragAliasesSubRectShadowMask[index >> 6] &= ~aliasBit;
        _fsOrigTexTic[index] = ticHandle;
        if (_fsCbuf.textures[index] != ticHandle) {
            _fsCbuf.textures[index] = ticHandle;
            _fsCbufDirty = true;
        }
    }
    if (stage & MTLRenderStageObject) {
        _objTexObjs[index] = nil;
        if (_objCbuf.textures[index] != ticHandle) {
            _objCbuf.textures[index] = ticHandle;
            _objCbufDirty = true;
        }
    }
    if (stage & MTLRenderStageMesh) {
        _meshTexObjs[index] = nil;
        if (_meshCbuf.textures[index] != ticHandle) {
            _meshCbuf.textures[index] = ticHandle;
            _meshCbufDirty = true;
        }
    }
}

- (void)nvApplyRawSamplerHandle:(uint32_t)tscHandle atIndex:(NSUInteger)index stage:(MTLRenderStages)stage {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    if ((stage & MTLRenderStageVertex) && _vsCbuf.samplers[index] != tscHandle) {
        _vsCbuf.samplers[index] = tscHandle;
        _vsCbufDirty = true;
    }
    if ((stage & MTLRenderStageFragment) && _fsCbuf.samplers[index] != tscHandle) {
        _fsCbuf.samplers[index] = tscHandle;
        _fsCbufDirty = true;
    }
    if ((stage & MTLRenderStageObject) && _objCbuf.samplers[index] != tscHandle) {
        _objCbuf.samplers[index] = tscHandle;
        _objCbufDirty = true;
    }
    if ((stage & MTLRenderStageMesh) && _meshCbuf.samplers[index] != tscHandle) {
        _meshCbuf.samplers[index] = tscHandle;
        _meshCbufDirty = true;
    }
}

- (void)nvDrawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                     indexCount:(NSUInteger)indexCount
                      indexType:(MTLIndexType)indexType
                  indexBufferVa:(uint64_t)idxVa
              indexBufferLength:(NSUInteger)idxLen
                  instanceCount:(NSUInteger)instanceCount
                     baseVertex:(NSInteger)baseVertex
                   baseInstance:(NSUInteger)baseInstance {
    if (!_pipeline || _pipeline.isMeshPipeline || indexCount == 0u || instanceCount == 0u || idxVa == 0u || idxLen == 0u) {
        return;
    }
    id idxRes = [_nvDevice resolveResourceForGpuVa:idxVa outOffset:nullptr outRemainingLength:nullptr];
    if (idxRes) {
        [self trackRes:idxRes access:kNVMTLResAccessRead];
    }
    const uint32_t wantRestartIdx = (indexType == MTLIndexTypeUInt16) ? 0xffffu : 0xffffffffu;
    if (!_hw3d.indexed_prim_restart_valid || _hw3d.indexed_prim_restart_index != wantRestartIdx) {
        _hw3d.indexed_prim_restart_valid = true;
        _hw3d.indexed_prim_restart_index = wantRestartIdx;
        _canonicalRasterDirty = true;
    }
    [self flushDrawStateWithBaseVertex:static_cast<int32_t>(baseVertex)
                          baseInstance:static_cast<uint32_t>(baseInstance)];
    nvmtl_emit_draw_indexed(_nvDevice.hwInfo,
                            [self activePushBuf],
                            toHwPrimitiveType(primitiveType),
                            idxVa,
                            static_cast<uint64_t>(idxLen),
                            (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
                            static_cast<uint32_t>(indexCount),
                            static_cast<uint32_t>(instanceCount),
                            static_cast<int32_t>(baseVertex),
                            static_cast<uint32_t>(baseInstance));
}

- (void)nvDrawPrimitives:(MTLPrimitiveType)primitiveType indirectBufferVa:(uint64_t)indVa {
    if (!_pipeline || _pipeline.isMeshPipeline || indVa == 0u) {
        return;
    }
    id indRes = [_nvDevice resolveResourceForGpuVa:indVa outOffset:nullptr outRemainingLength:nullptr];
    if (indRes) {
        [self trackRes:indRes access:kNVMTLResAccessRead];
    }
    _vsCbufDirty = true;
    [self flushDrawStateWithBaseVertex:0 baseInstance:0u];
    nvmtl_emit_draw_indirect(
        _nvDevice.hwInfo, [self activePushBuf], toHwPrimitiveType(primitiveType), indVa, _lastVsCbVa);
    _vsCbufDirty = true;
}

- (void)nvDrawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                      indexType:(MTLIndexType)indexType
                  indexBufferVa:(uint64_t)idxVa
              indexBufferLength:(NSUInteger)idxLen
               indirectBufferVa:(uint64_t)indVa {
    if (!_pipeline || _pipeline.isMeshPipeline || idxVa == 0u || idxLen == 0u || indVa == 0u) {
        return;
    }
    id idxRes = [_nvDevice resolveResourceForGpuVa:idxVa outOffset:nullptr outRemainingLength:nullptr];
    if (idxRes) {
        [self trackRes:idxRes access:kNVMTLResAccessRead];
    }
    id indRes = [_nvDevice resolveResourceForGpuVa:indVa outOffset:nullptr outRemainingLength:nullptr];
    if (indRes) {
        [self trackRes:indRes access:kNVMTLResAccessRead];
    }
    const uint32_t wantRestartIdx = (indexType == MTLIndexTypeUInt16) ? 0xffffu : 0xffffffffu;
    if (!_hw3d.indexed_prim_restart_valid || _hw3d.indexed_prim_restart_index != wantRestartIdx) {
        _hw3d.indexed_prim_restart_valid = true;
        _hw3d.indexed_prim_restart_index = wantRestartIdx;
        _canonicalRasterDirty = true;
    }
    _vsCbufDirty = true;
    [self flushDrawStateWithBaseVertex:0 baseInstance:0u];
    nvmtl_emit_draw_indexed_indirect(_nvDevice.hwInfo,
                                     [self activePushBuf],
                                     toHwPrimitiveType(primitiveType),
                                     idxVa,
                                     static_cast<uint64_t>(idxLen),
                                     (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
                                     indVa,
                                     _lastVsCbVa);
    _vsCbufDirty = true;
}

- (void)nvDrawMeshThreadgroupsWithIndirectBufferVa:(uint64_t)indVa
                       threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                         threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    if (indVa == 0u) {
        return;
    }
    id indRes = [_nvDevice resolveResourceForGpuVa:indVa outOffset:nullptr outRemainingLength:nullptr];
    if (indRes) {
        [self trackRes:indRes access:kNVMTLResAccessRead];
    }
    _objCbufDirty = true;
    [self flushMeshDrawStateWithGrid:MTLSizeMake(1u, 1u, 1u)
                         gridThreads:MTLSizeMake(0u, 0u, 0u)
                               objTg:threadsPerObjectThreadgroup
                              meshTg:threadsPerMeshThreadgroup];
    nvmtl_emit_draw_mesh_indirect(_nvDevice.hwInfo, [self activePushBuf], indVa, _lastObjCbVa);
    _objCbufDirty = true;
    _hw3d.hw_prim_restart_disabled_by_mesh = true;
}

- (void)nvSampleTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier {
    if (reportVa == 0u) {
        return;
    }
    if (res) {
        [self trackRes:res access:kNVMTLResAccessWrite];
    }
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
    if (!indirectCommandBuffer || ![indirectCommandBuffer isKindOfClass:[NVMTLIndirectCommandBuffer class]]) {
        return;
    }
    NVMTLIndirectCommandBuffer *icb = static_cast<NVMTLIndirectCommandBuffer *>(indirectCommandBuffer);
    [self trackRes:icb access:kNVMTLResAccessRead];
    if (indirectRangeBuffer) {
        [self trackRes:indirectRangeBuffer access:kNVMTLResAccessRead];
    }

    const NSUInteger maxCmds = icb.maxCommandCount;
    if (maxCmds == 0u || icb.backingGpuVa == 0u) {
        return;
    }
    NSUInteger maxRange = indirectRangeBuffer ? maxCmds : directLength;
    if (!indirectRangeBuffer && directLocation >= maxCmds) {
        return;
    }
    if (!indirectRangeBuffer && directLocation + maxRange > maxCmds) {
        maxRange = maxCmds - directLocation;
    }
    if (maxRange == 0u) {
        return;
    }

    const NVAirShaderResult *prepRes = [_nvDevice builtinIcbRenderPrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_ICB_RENDER_PREP_CS];
    if (!prepRes || !prepSlice.valid) {
        return;
    }
    [self trackRes:prepSlice.backingBuffer access:kNVMTLResAccessRead];
    for (NVMTLBuffer *s in [_nvDevice persistentTemplateSlabs]) {
        [self trackRes:s access:kNVMTLResAccessRead];
    }
    for (NVMTLBuffer *s in [_nvDevice shaderSlabsSnapshot]) {
        [self trackRes:s access:kNVMTLResAccessRead];
    }

    NVMTLPushBuf *pb = [self pushBufEnsureDwords:256u];
    [self syncCanonicalRasterState];
    if (_rasterDirtyMask != 0u) {
        nvmtl_emit_raster_state_masked(_nvDevice.hwInfo, pb, &_hw3d.raster, _rasterDirtyMask);
        _rasterDirtyMask = 0u;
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
        nvmtl_emit_depth_stencil_state(
            _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil);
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
                const uint32_t effStride =
                    (sl.dynamic_stride && _vsAttrStrideOverride[i] != 0xffffffffu) ? _vsAttrStrideOverride[i] : sl.stride;
                nvmtl_emit_vertex_buffer(_nvDevice.hwInfo,
                                         pb,
                                         i,
                                         bound ? _vsCbuf.buffers[i] : 0ull,
                                         bound ? _vsCbuf.buffer_sizes[i] : 0u,
                                         effStride,
                                         sl.per_instance,
                                         sl.divisor);
            }
        }
        _vsStreamDirtyMask = 0u;
    }

    const BOOL inheritPipe = icb.icbDescriptor.inheritPipelineState;
    const BOOL inheritBufs = icb.icbDescriptor.inheritBuffers;
    BOOL switchedToNoHwCbufPipe = NO;
    NVMTLRenderPipelineState *icbPipe = _pipeline;
    if (inheritPipe && _pipeline) {
        const BOOL hasHwCbufs = (_pipeline.vsHwCbufs->num_cbufs > 0u || _pipeline.fsHwCbufs->num_cbufs > 0u);
        if (hasHwCbufs) {
            if (!inheritBufs) {
                icbPipe = [_pipeline icbNoHwCbufPipeline];
                if (icbPipe && icbPipe != _pipeline) {
                    [self trackRes:icbPipe.vertexShaderBuffer access:kNVMTLResAccessRead];
                    [self trackRes:icbPipe.fragmentShaderBuffer access:kNVMTLResAccessRead];
                    nvmtl_emit_render_pipeline(_nvDevice.hwInfo, [self pushBufEnsureDwords:512u], icbPipe.hwPipeline);
                    switchedToNoHwCbufPipe = YES;
                }
            } else {
                NVMTLPushBuf *cbPb = [self pushBufEnsureDwords:256u];
                [self bindStageHwCbufs:_pipeline.vsHwCbufs
                          fromRootCbuf:&_vsCbuf
                             stageMask:NVMTL_STAGE_BIT_VERTEX
                               pushBuf:cbPb];
                [self bindStageHwCbufs:_pipeline.fsHwCbufs
                          fromRootCbuf:&_fsCbuf
                             stageMask:NVMTL_STAGE_BIT_FRAGMENT
                               pushBuf:cbPb];
            }
        }
    }
    const uint32_t slotPushDwords = inheritPipe ? NV_ICB_RENDER_PUSH_INHERIT_DW : NV_ICB_RENDER_PUSH_SWITCH_DW;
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
    if (!defVsSlab.valid ||
        !defFsSlab.valid ||
        !outPushSlab.valid ||
        !outVsPool.valid ||
        !outFsPool.valid ||
        !paramsSlab.valid ||
        !prepCbSlab.valid ||
        !prepQmdSlab.valid) {
        return;
    }

    memcpy(defVsSlab.cpuPtr, &_vsCbuf, sizeof(_vsCbuf));
    memcpy(defFsSlab.cpuPtr, &_fsCbuf, sizeof(_fsCbuf));

    NVAirIcbRenderPrepParams params {};
    params.icb_va = icb.backingGpuVa;
    params.indirect_range_va =
        indirectRangeBuffer ? resolveBufferGpuVa(indirectRangeBuffer, indirectBufferOffset) : 0ull;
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
    params.slot_push_dwords = slotPushDwords;
    nvmtl_icb_fill_render_hw_words(_nvDevice.hwInfo, &params);
    memcpy(paramsSlab.cpuPtr, &params, sizeof(params));

    NVMTLRootCbuf prepCb {};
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
        return;
    }

    uint32_t reqSlm = prepRes->slm_size;
    uint32_t reqCrs = prepRes->crs_size;
    if (icb.maxSlmBytesPerLane > reqSlm)
        reqSlm = icb.maxSlmBytesPerLane;
    if (icb.maxCrsBytesPerWarp > reqCrs)
        reqCrs = icb.maxCrsBytesPerWarp;
    if (inheritPipe && _pipeline) {
        if (_pipeline.maxSlmBytesPerLane > reqSlm)
            reqSlm = _pipeline.maxSlmBytesPerLane;
        if (_pipeline.maxCrsBytesPerWarp > reqCrs)
            reqCrs = _pipeline.maxCrsBytesPerWarp;
    }
    [self requireSlm:reqSlm crs:reqCrs];
    _hadPassStorageWrite = true;
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf markUsedComputeEngine];
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
    } else if (_isDetached) {
        _detHasStorageWrite = true;
        _detUsedComputeEngine = true;
        _detInvalidateRtSnapshots = true;
    }
    pb = [self pushBufEnsureDwords:40u];
    nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, prepQmdSlab.gpuVa);
    nvmtl_emit_indirect_push_barrier(_nvDevice.hwInfo, pb);
    [self appendIndirectPush:outPushSlab.gpuVa dwords:static_cast<uint32_t>(totalPushDwords) syncWait:YES];

    _vsCbufDirty = true;
    _fsCbufDirty = true;
    const uint8_t allColorBits = static_cast<uint8_t>(_colorAttachMask);
    _colorSnapDirtyMask |= allColorBits;
    _colorShadowDirtyMask |= allColorBits;
    _colorBarrierDirtyMask |= allColorBits;
    _rtSnapWroteMask |= allColorBits;
    _flushed3dToL2 = false;
    _flushedForCompute = false;
    memset(_rtSnapValid, 0, sizeof(_rtSnapValid));
    memset(_rtSnapFullDirty, 1, sizeof(_rtSnapFullDirty));
    memset(_rtSnapDirtyCount, 0, sizeof(_rtSnapDirtyCount));
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf invalidateAllRtSnapshots];
    }
    if (!inheritPipe || switchedToNoHwCbufPipe) {
        _emittedHwPipe = nullptr;
        _vsStreamDirtyMask = 0x7fffffffu;
    }
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
        if ((usage & MTLResourceUsageWrite) != 0u) {
            [_cmdBuf markRenderStorageWrite];
        }
    } else if (_isDetached && (usage & MTLResourceUsageWrite) != 0u) {
        _hadPassStorageWrite = true;
        _detHasStorageWrite = true;
    }
    [self trackRes:resource access:toResAccessFromUsage(usage)];
}

- (void)useResources:(const id<MTLResource> _Nonnull *_Nonnull)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    if (!resources) {
        return;
    }
    if (!_isDetached && _cmdBuf && count > 0u) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
        if ((usage & MTLResourceUsageWrite) != 0u) {
            [_cmdBuf markRenderStorageWrite];
        }
    } else if (_isDetached && count > 0u && (usage & MTLResourceUsageWrite) != 0u) {
        _hadPassStorageWrite = true;
        _detHasStorageWrite = true;
    }
    const uint32_t acc = toResAccessFromUsage(usage);
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackRes:resources[i] access:acc];
    }
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages {
    (void)stages;
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
        if ((usage & MTLResourceUsageWrite) != 0u) {
            [_cmdBuf markRenderStorageWrite];
        }
    } else if (_isDetached && (usage & MTLResourceUsageWrite) != 0u) {
        _hadPassStorageWrite = true;
        _detHasStorageWrite = true;
    }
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
    if (!_isDetached && _cmdBuf && count > 0u) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
        if ((usage & MTLResourceUsageWrite) != 0u) {
            [_cmdBuf markRenderStorageWrite];
        }
    } else if (_isDetached && count > 0u && (usage & MTLResourceUsageWrite) != 0u) {
        _hadPassStorageWrite = true;
        _detHasStorageWrite = true;
    }
    const uint32_t acc = toResAccessFromUsage(usage);
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackRes:resources[i] access:acc];
    }
}

- (void)useHeap:(id<MTLHeap>)heap {
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
    }
    [self trackHeapRes:heap];
}

- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages {
    (void)stages;
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
    }
    [self trackHeapRes:heap];
}

- (void)useHeaps:(const id<MTLHeap> _Nonnull *_Nonnull)heaps count:(NSUInteger)count {
    if (!heaps) {
        return;
    }
    if (!_isDetached && _cmdBuf && count > 0u) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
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
    if (!_isDetached && _cmdBuf && count > 0u) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
        [_cmdBuf markPendingRenderHazardUnknown];
    }
    for (NSUInteger i = 0u; i < count; ++i) {
        [self trackHeapRes:heaps[i]];
    }
}

- (void)flushActiveRenderShadowsForBarrier {
    if (_colorShadowDirtyMask == 0u) {
        return;
    }
    uint8_t linearMask = 0u;
    uint8_t subRectMask = 0u;
    uint32_t rtMask = _colorAttachMask & _colorShadowDirtyMask;
    while (rtMask) {
        const uint32_t c = static_cast<uint32_t>(__builtin_ctz(rtMask));
        rtMask &= rtMask - 1u;
        if (!_colorAttachTex[c]) {
            continue;
        }
        if (_colorAttachEffectiveTex[c] && _colorAttachEffectiveTex[c] != _colorAttachTex[c] &&
            !isXrPixelFormat(_colorAttachTex[c].pixelFormat)) {
            linearMask |= static_cast<uint8_t>(1u << c);
        } else if (_colorAttachTex[c].rootTexture.subRectShadowTex &&
                   !isXrPixelFormat(_colorAttachTex[c].pixelFormat)) {
            subRectMask |= static_cast<uint8_t>(1u << c);
        }
    }
    if (linearMask == 0u && subRectMask == 0u) {
        return;
    }
    nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u], false);
    for (uint32_t c = 0u; c < NVMTL_MAX_COLOR_TARGETS; ++c) {
        if ((linearMask & (1u << c)) != 0u) {
            NVMTLTexture *sh = _colorAttachEffectiveTex[c];
            const NVMTLTextureLayout *shLay = sh.hwLayout;
            const uint32_t w = shLay ? shLay->width : static_cast<uint32_t>(_colorAttachTex[c].width);
            const uint32_t h = shLay ? shLay->height : static_cast<uint32_t>(_colorAttachTex[c].height);
            emitLinearShadowTextureCopyOnPushBuf(_nvDevice.hwInfo,
                                                 [self pushBufEnsureDwords:96u],
                                                 sh,
                                                 _colorAttachTex[c],
                                                 w,
                                                 h,
                                                 0u,
                                                 0u,
                                                 _colorAttachTrueLevel[c],
                                                 _colorAttachTrueSlice[c]);
            if (!_isDetached && _cmdBuf && _colorAttachTex[c].rootTexture) {
                [_cmdBuf invalidateSubRectBackingForRoot:_colorAttachTex[c].rootTexture];
            }
        } else if ((subRectMask & (1u << c)) != 0u) {
            NVMTLTexture *rtRoot = _colorAttachTex[c].rootTexture;
            if (rtRoot && rtRoot.subRectShadowTex) {
                [self trackRes:rtRoot access:kNVMTLResAccessWrite];
                emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, [self pushBufEnsureDwords:96u], rtRoot, true);
                if (!_isDetached && _cmdBuf) {
                    [_cmdBuf invalidateSubRectBackingForRoot:rtRoot];
                }
                [self markSubRectSynced:rtRoot seed:(rtRoot.surfaceRef ? IOSurfaceGetSeed(rtRoot.surfaceRef) : 0u)];
            }
        }
    }
    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:32u]);
    const uint8_t flushedMask = static_cast<uint8_t>(linearMask | subRectMask);
    if (flushedMask != 0u) {
        const uint64_t anySub = _fragAliasesSubRectShadowMask[0] | _fragAliasesSubRectShadowMask[1] |
                                _vertAliasesSubRectShadowMask[0] | _vertAliasesSubRectShadowMask[1];
        if (anySub != 0ull) {
            for (uint32_t w = 0u; w < 2u; ++w) {
                uint64_t fm = _fragAliasesSubRectShadowMask[w];
                while (fm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(fm));
                    fm &= fm - 1ull;
                    const uint8_t c = _fsAliasSubRectAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (flushedMask & (1u << c)) != 0u && _fsTexObjs[idx] &&
                        [_fsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                        NVMTLTexture *nvRoot = static_cast<NVMTLTexture *>(_fsTexObjs[idx]).rootTexture;
                        if (nvRoot && nvRoot.subRectShadowTex && nvRoot != _colorAttachTex[c].rootTexture) {
                            [self trackRes:nvRoot access:kNVMTLResAccessReadWrite];
                            NVMTLPushBuf *pullPb = [self pushBufEnsureDwords:96u];
                            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, nvRoot, false);
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
                            [self markSubRectSynced:nvRoot
                                               seed:(nvRoot.surfaceRef ? IOSurfaceGetSeed(nvRoot.surfaceRef) : 0u)];
                        }
                    }
                }
                uint64_t vm = _vertAliasesSubRectShadowMask[w];
                while (vm != 0ull) {
                    const uint32_t idx = (w << 6) | static_cast<uint32_t>(__builtin_ctzll(vm));
                    vm &= vm - 1ull;
                    const uint8_t c = _vsAliasSubRectAttach[idx];
                    if (c < NVMTL_MAX_COLOR_TARGETS && (flushedMask & (1u << c)) != 0u && _vsTexObjs[idx] &&
                        [_vsTexObjs[idx] isKindOfClass:[NVMTLTexture class]]) {
                        NVMTLTexture *nvRoot = static_cast<NVMTLTexture *>(_vsTexObjs[idx]).rootTexture;
                        if (nvRoot && nvRoot.subRectShadowTex && nvRoot != _colorAttachTex[c].rootTexture) {
                            [self trackRes:nvRoot access:kNVMTLResAccessReadWrite];
                            NVMTLPushBuf *pullPb = [self pushBufEnsureDwords:96u];
                            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, nvRoot, false);
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
                            [self markSubRectSynced:nvRoot
                                               seed:(nvRoot.surfaceRef ? IOSurfaceGetSeed(nvRoot.surfaceRef) : 0u)];
                        }
                    }
                }
            }
        }
    }
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before {
    const bool hasImgScope = ((scope & (MTLBarrierScopeRenderTargets | MTLBarrierScopeTextures)) != 0u);
    const uint32_t hwAfter = toHwRenderStageMask(after);
    const bool flushesFrag = (hwAfter == 0u || (hwAfter & NVMTL_STAGE_BIT_FRAGMENT) != 0u);
    if (hasImgScope && _colorShadowDirtyMask != 0u) {
        [self flushActiveRenderShadowsForBarrier];
        _flushed3dToL2 = false;
    }
    if (!(!_isDetached && _flushed3dToL2 && !_hasDrawnAny && _colorBarrierDirtyMask == 0u &&
          _colorShadowDirtyMask == 0u)) {
        const bool needShaderFlush = ((scope & MTLBarrierScopeBuffers) != 0u) || _hadPassStorageWrite || _isDetached ||
                                     (_cmdBuf && [_cmdBuf hasPendingRenderStorageWrite]);
        if (flushesFrag && !needShaderFlush) {
            nvmtl_emit_render_to_render_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], false);
        } else {
            nvmtl_emit_render_stage_barrier(
                _nvDevice.hwInfo, [self pushBufEnsureDwords:16u], hwAfter, toHwRenderStageMask(before));
            if (flushesFrag) {
                _hadPassStorageWrite = false;
                if (!_isDetached && _cmdBuf) {
                    [_cmdBuf clearPendingRenderStorageWrite];
                }
            }
        }
        if (flushesFrag) {
            _flushed3dToL2 = true;
            if (!_isDetached && _cmdBuf) {
                [_cmdBuf clearPendingRenderHazardState];
            }
        }
    }
    if (hasImgScope && flushesFrag) {
        // Preserve _rtSnapDirtyRects/_rtSnapFullDirty/_rtSnapValid: a barrier only flushes
        // prior writes to L2 without modifying additional RT pixels.
        _colorShadowDirtyMask = 0u;
        _colorBarrierDirtyMask = 0u;
    }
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
    if (_colorShadowDirtyMask != 0u) {
        [self flushActiveRenderShadowsForBarrier];
    }
    const uint32_t hwAfter = toHwRenderStageMask(after);
    nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], hwAfter, toHwRenderStageMask(before));
    if (hwAfter == 0u || (hwAfter & NVMTL_STAGE_BIT_FRAGMENT) != 0u) {
        _flushed3dToL2 = true;
        _hadPassStorageWrite = false;
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf clearPendingRenderStorageWrite];
            [_cmdBuf clearPendingRenderHazardState];
        }
    }
    _colorShadowDirtyMask = 0u;
    _colorBarrierDirtyMask = 0u;
}

- (void)textureBarrier {
    if (_colorShadowDirtyMask != 0u) {
        [self flushActiveRenderShadowsForBarrier];
    }
    const bool needShaderFlush =
        _hadPassStorageWrite || _isDetached || (_cmdBuf && [_cmdBuf hasPendingRenderStorageWrite]);
    nvmtl_emit_render_to_render_barrier(_nvDevice.hwInfo, [self pushBufEnsureDwords:16u], needShaderFlush);
    _flushed3dToL2 = true;
    if (needShaderFlush) {
        _hadPassStorageWrite = false;
        if (!_isDetached && _cmdBuf) {
            [_cmdBuf clearPendingRenderStorageWrite];
        }
    }
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf clearPendingRenderHazardState];
    }
    _colorShadowDirtyMask = 0u;
    _colorBarrierDirtyMask = 0u;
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
    if (!_isDetached && _cmdBuf) {
        if (hwStages == 0u || (hwStages & NVMTL_STAGE_BIT_FRAGMENT) != 0u) {
            [_cmdBuf clearPendingRenderHazardState];
        } else {
            [_cmdBuf flushPendingRenderBarrierIfNeeded];
        }
    }
}

- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {
    if (!_isDetached && _cmdBuf) {
        [_cmdBuf flushPendingRenderBarrierIfNeeded];
    }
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
        _basePipeline = nil;
        _pipeline = nil;
        _depthStencil = nil;
        _lastIndexBuf = nil;
        _lastIndexBufRaw = nil;
        _lastIndexBufBaseVa = 0u;
        _lastIndexBufLen = 0u;
        _lastIndexBufSegGen = 0u;
        return;
    }
    for (const NVMTLEndSampleOp &op : _endSampleOps) {
        if (op.sampleBuffer.isStatistic) {
            uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 128ull;
            nvmtl_emit_statistics_3d(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:48u], va, true);
        } else {
            uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
            nvmtl_emit_timestamp_3d(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
        }
    }
    _endSampleOps.clear();
    for (const NVMTLResolveOp &op : _resolveOps) {
        [_cmdBuf invalidateRtSnapshotsForTexture:op.dstTex];
    }
    if (!_resolveOps.empty()) {
        executeResolveOps(_nvDevice, _cmdBuf, _resolveOps, _colorStoreActions, _depthStoreAction);
        _resolveOps.clear();
    }
    for (const NVMTLShadowWritebackOp &op : _shadowOps) {
        [_cmdBuf invalidateRtSnapshotsForTexture:op.dstTex];
        [_cmdBuf invalidateRtSnapshotsForTexture:op.shadowTex];
    }
    if (!_shadowOps.empty()) {
        executeShadowWritebackOps(_nvDevice, _cmdBuf, _shadowOps, _colorStoreActions);
        _shadowOps.clear();
    }
    [super endEncoding];
    [_cmdBuf didEndCommandEncoder];
    const uint32_t rtLayers = _rpLayerCount ? _rpLayerCount : 1u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        NVMTLTexture *att = _colorAttachTex[i];
        NVMTLTexture *eff = _colorAttachEffectiveTex[i];
        const bool isLinSh = (eff && att && eff != att && !isXrPixelFormat(att.pixelFormat));
        const uint32_t effLvl = isLinSh ? 0u : _colorAttachLevel[i];
        const uint32_t effSlice = isLinSh ? 0u : _colorAttachSlice[i];
        const NVMTLTextureLayout *el = eff ? eff.hwLayout : nullptr;
        const uint32_t rtW = el ? std::max<uint32_t>(1u, el->width >> effLvl) : 0u;
        const uint32_t rtH = el ? std::max<uint32_t>(1u, el->height >> effLvl) : 0u;
        const bool wrote = ((_rtSnapWroteMask & (1u << i)) != 0u);
        const bool dontCareStore = (_colorStoreActions[i] == MTLStoreActionDontCare);
        if (_rtSnapTex[i] && _rtSnapFromCmdBuf[i] && !_isDetached && _cmdBuf) {
            const bool canCache =
                _rtSnapFromCmdBufCache[i] ||
                (eff && att && eff == att && rtLayers == 1u && el && !el->is_linear &&
                 !eff.isCompressedVram && eff.rootTexture.buffer == nil && !eff.rootTexture.isAliasable &&
                 _rtSnapHasFullBase[i] && _rtSnapTex[i].mipmapLevelCount == 1u &&
                 _rtSnapTex[i].width == rtW && _rtSnapTex[i].height == rtH && !dontCareStore);
            if (canCache) {
                [_cmdBuf returnCachedRtSnapshot:_rtSnapTex[i]
                                   forEffective:eff
                                         attach:att
                                          level:effLvl
                                          slice:effSlice
                                            rtW:rtW
                                            rtH:rtH
                                      mipLevels:static_cast<uint32_t>(_rtSnapTex[i].mipmapLevelCount)
                                    hasFullBase:(_rtSnapHasFullBase[i] && !dontCareStore) ? YES : NO
                                      fullDirty:(_rtSnapFullDirty[i] || dontCareStore) ? YES : NO
                                     dirtyRects:_rtSnapDirtyRects[i]
                                     dirtyCount:_rtSnapDirtyCount[i]
                                       wroteAny:wrote ? YES : NO];
            } else {
                [_cmdBuf releaseExactCopyStagingTexture:_rtSnapTex[i]];
                if ((wrote || dontCareStore) && [_cmdBuf hasCachedRtSnapshots]) {
                    [_cmdBuf noteRtWriteForEffective:eff
                                              attach:att
                                               level:effLvl
                                               slice:effSlice
                                                 rtW:rtW
                                                 rtH:rtH
                                           fullDirty:(_rtSnapFullDirty[i] || dontCareStore) ? YES : NO
                                          dirtyRects:_rtSnapDirtyRects[i]
                                          dirtyCount:_rtSnapDirtyCount[i]];
                }
            }
        } else if ((_colorAttachMask & (1u << i)) != 0u && (wrote || dontCareStore) && !_isDetached && _cmdBuf &&
                   [_cmdBuf hasCachedRtSnapshots]) {
            [_cmdBuf noteRtWriteForEffective:eff
                                      attach:att
                                       level:effLvl
                                       slice:effSlice
                                         rtW:rtW
                                         rtH:rtH
                                   fullDirty:(_rtSnapFullDirty[i] || dontCareStore) ? YES : NO
                                  dirtyRects:_rtSnapDirtyRects[i]
                                  dirtyCount:_rtSnapDirtyCount[i]];
        }
        _colorAttachTex[i] = nil;
        _colorAttachEffectiveTex[i] = nil;
        _rtSnapTex[i] = nil;
        _rtSnapFromCmdBuf[i] = false;
        _rtSnapFromCmdBufCache[i] = false;
        _rtSnapValid[i] = false;
        _rtSnapDirtyCount[i] = 0u;
        _rtSnapMipsCopied[i] = false;
        _rtSnapViewTic[i] = 0u;
    }
    [_rtSnapViewRefs removeAllObjects];
    _rtSnapViewRefs = nil;
    _detPulledSubRectRoots.clear();
    _depthAttachTex = nil;
    _basePipeline = nil;
    _pipeline = nil;
    _depthStencil = nil;
    _lastIndexBuf = nil;
    _lastIndexBufRaw = nil;
    _lastIndexBufBaseVa = 0u;
    _lastIndexBufLen = 0u;
    _lastIndexBufSegGen = 0u;
    [_resolveTexRefs removeAllObjects];
    _resolveTexRefs = nil;
    [_shadowTexRefs removeAllObjects];
    _shadowTexRefs = nil;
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
    BOOL _hasCustomSampleLocs;
    uint32_t _customSampleLocs[4];
    bool _passOpenGLMode;
    bool _passPointCoordYFlip;
    id<MTLBuffer> _visBuffer;
    MTLStoreAction _colorStoreActions[NVMTL_MAX_COLOR_TARGETS];
    MTLStoreAction _depthStoreAction;
    MTLStoreAction _stencilStoreAction;
    NSMutableArray *_resolveTexRefs;
    std::vector<NVMTLResolveOp> _resolveOps;
    NSMutableArray *_shadowTexRefs;
    std::vector<NVMTLShadowWritebackOp> _shadowOps;
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
    NVMTLTexture *_colorAttachTex[NVMTL_MAX_COLOR_TARGETS];
    NVMTLTexture *_colorAttachEffectiveTex[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachLevel[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachSlice[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachTrueLevel[NVMTL_MAX_COLOR_TARGETS];
    uint32_t _colorAttachTrueSlice[NVMTL_MAX_COLOR_TARGETS];
    BOOL _passHadColorClear;
    NSUInteger _subEncoderCount;
}

- (id)device {
    return _nvDevice;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                          renderPassDescriptor:(MTLRenderPassDescriptor *)descriptor {
    if (!commandBuffer || !descriptor) {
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

    NVMTLRenderPassDesc rp {};
    NSMutableArray *resolveRefs = nil;
    NSMutableArray *shadowRefs = nil;
    NSMutableArray *sampleRefs = nil;
    prepareRenderPassOnCommandBuffer(_nvDevice,
                                     _cmdBuf,
                                     descriptor,
                                     &rp,
                                     _colorStoreActions,
                                     &_depthStoreAction,
                                     &_stencilStoreAction,
                                     &resolveRefs,
                                     &_resolveOps,
                                     &shadowRefs,
                                     &_shadowOps,
                                     &sampleRefs,
                                     &_endSampleOps,
                                     _colorAttachEffectiveTex);
    _resolveTexRefs = resolveRefs;
    _shadowTexRefs = shadowRefs;
    _sampleBufRefs = sampleRefs;
    _renderWidth = rp.render_width;
    _renderHeight = rp.render_height;
    _hasDepth = rp.depth_stencil.has_depth ? YES : NO;
    _hasStencil = rp.depth_stencil.has_stencil ? YES : NO;
    _passHadColorClear = NO;
    _subEncoderCount = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        id rawAtt = att ? nvmtlUnwrapProxy(att.texture) : nil;
        _colorAttachLevel[i] = 0u;
        _colorAttachSlice[i] = 0u;
        _colorAttachTrueLevel[i] = 0u;
        _colorAttachTrueSlice[i] = 0u;
        if (rawAtt && [rawAtt isKindOfClass:[NVMTLTexture class]]) {
            NVMTLTexture *nvAtt = static_cast<NVMTLTexture *>(rawAtt);
            _colorAttachTex[i] = nvAtt;
            if (!_colorAttachEffectiveTex[i]) {
                _colorAttachEffectiveTex[i] = nvAtt;
            }
            const bool isShadow = (_colorAttachEffectiveTex[i] != nvAtt);
            const uint32_t trueLvl = static_cast<uint32_t>(att.level + nvAtt.ticBaseLevel);
            const uint32_t trueSlice = (nvAtt.textureType == MTLTextureType3D)
                                           ? static_cast<uint32_t>(att.depthPlane)
                                           : static_cast<uint32_t>(att.slice + nvAtt.ticBaseSlice);
            _colorAttachTrueLevel[i] = trueLvl;
            _colorAttachTrueSlice[i] = trueSlice;
            _colorAttachLevel[i] = isShadow ? 0u : trueLvl;
            _colorAttachSlice[i] = isShadow ? 0u : trueSlice;
            if (rp.color[i].enabled && rp.color[i].load_action == NVMTL_LOAD_CLEAR) {
                _passHadColorClear = YES;
            }
        }
    }
    packCustomSamplePositions(rp, &_hasCustomSampleLocs, _customSampleLocs);
    readRenderPassOpenGLFlags(descriptor, &_passOpenGLMode, &_passPointCoordYFlip);
    // Flush render pass setup so sub-encoder GPFIFO chunks follow it in order.
    [_cmdBuf flushPushBufferToGpfifoWithSync:NO];
    return self;
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoder {
    NSUInteger subIdx = 0u;
    {
        std::lock_guard<std::mutex> guard(_lock);
        subIdx = _subEncoderCount++;
    }
    NVMTLRenderCommandEncoder *sub =
        [[NVMTLRenderCommandEncoder alloc] initDetachedWithDevice:_nvDevice
                                                      renderWidth:_renderWidth
                                                     renderHeight:_renderHeight
                                                         hasDepth:_hasDepth
                                                       hasStencil:_hasStencil
                                                 visibilityBuffer:_visBuffer
                                                       openGLMode:_passOpenGLMode ? YES : NO
                                                  pointCoordYFlip:_passPointCoordYFlip ? YES : NO
                                              hasCustomSampleLocs:_hasCustomSampleLocs
                                                 customSampleLocs:_customSampleLocs
                                                   colorAttachTex:_colorAttachTex
                                          colorAttachEffectiveTex:_colorAttachEffectiveTex
                                                 colorAttachLevel:_colorAttachLevel
                                                 colorAttachSlice:_colorAttachSlice
                                             colorAttachTrueLevel:_colorAttachTrueLevel
                                             colorAttachTrueSlice:_colorAttachTrueSlice
                                         initialColorClearBarrier:(_passHadColorClear || subIdx > 0u) ? YES : NO];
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
        if (op.sampleBuffer.isStatistic) {
            uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 128ull;
            nvmtl_emit_statistics_3d(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:48u], va, true);
        } else {
            uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
            nvmtl_emit_timestamp_3d(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
        }
    }
    _endSampleOps.clear();
    if (!_resolveOps.empty()) {
        executeResolveOps(_nvDevice, _cmdBuf, _resolveOps, _colorStoreActions, _depthStoreAction);
        _resolveOps.clear();
    }
    if (!_shadowOps.empty()) {
        executeShadowWritebackOps(_nvDevice, _cmdBuf, _shadowOps, _colorStoreActions);
        _shadowOps.clear();
    }
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        _colorAttachTex[i] = nil;
        _colorAttachEffectiveTex[i] = nil;
    }
    [super endEncoding];
    [_cmdBuf didEndCommandEncoder];
    _visBuffer = nil;
    [_resolveTexRefs removeAllObjects];
    _resolveTexRefs = nil;
    [_shadowTexRefs removeAllObjects];
    _shadowTexRefs = nil;
    [_sampleBufRefs removeAllObjects];
    _sampleBufRefs = nil;
    _cmdBuf = nil;
}

@end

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

static void combineThreadgroups(MTLSize &groups,
                                MTLSize &threads,
                                MTLSize grid,
                                const NVAirShaderResult *res,
                                uint32_t tpcs,
                                NSUInteger maxThreads) {
    if (!res ||
        (res->reflection.can_pair_threadgroups & 1u) == 0u ||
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

static void splitLargeThreadgroups(MTLSize &groups,
                                   MTLSize &threads,
                                   MTLSize grid,
                                   const NVAirShaderResult *res,
                                   BOOL isOpenCL) {
    static const bool sEnabled = []() {
        const char *e = getenv("NVMTL_TG_RESHAPE");
        return !(e != nullptr && e[0] == '0');
    }();
    if (!sEnabled || isOpenCL || !res ||
        (res->reflection.can_pair_threadgroups & 2u) == 0u ||
        res->reflection.has_fixed_workgroup_size ||
        res->smem_size ||
        res->smem_scratch_per_thread ||
        res->num_control_barriers) {
        return;
    }
    // Surgically reshape multi-megapixel 2D high-GPR 16x16 Metal dispatches (<=32 warps/SM)
    // to 16x8 (128 threads) to raise CTA-per-SM concurrency and hide texture/memory latency,
    // without touching OpenCL kernels (Video Filter), smaller 2D CNN grids (Super Resolution /
    // Face Tracking / Background Blur), or 1D dispatches (Particle Physics).
    const uint32_t maxWarps = res->max_warps_per_sm ? res->max_warps_per_sm : 48u;
    const bool multiMpHighGpr16x16 =
        (threads.width == 16u && threads.height == 16u && threads.depth == 1u &&
         maxWarps <= 32u &&
         grid.width >= 1024u && grid.height >= 1024u &&
         static_cast<uint64_t>(grid.width) * static_cast<uint64_t>(grid.height) >= 2097152ull);
    if (!multiMpHighGpr16x16 || res->reflection.num_bindings > NVAIR_MAX_BINDINGS) {
        return;
    }
    for (uint32_t i = 0u; i < res->reflection.num_bindings; ++i) {
        if (res->reflection.bindings[i].kind == NVAIR_BINDING_THREADGROUP) {
            return;
        }
    }
    auto groupsFor = [](NSUInteger n, NSUInteger size) -> NSUInteger { return n ? (n - 1u) / size + 1u : 0u; };
    if (groupsFor(grid.height, 8u) > UINT16_MAX) {
        return;
    }
    threads.height = 8u;
    groups = MTLSizeMake(groupsFor(grid.width, threads.width),
                         groupsFor(grid.height, threads.height),
                         groupsFor(grid.depth, threads.depth));
}

static bool validIndirectRange(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger size) {
    return (offset & 3u) == 0u && offset <= buffer.length && size <= buffer.length - offset;
}

static bool layoutThreadgroupMemory(const NVAirShaderResult *res,
                                    NSUInteger threads,
                                    uint32_t mask,
                                    const NSUInteger *lengths,
                                    NSUInteger limit,
                                    uint32_t &previousMask,
                                    NVMTLRootCbuf &root,
                                    uint32_t &bytes,
                                    bool &cbufDirty) {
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
        const uint32_t nextOff = length ? static_cast<uint32_t>(cursor) : 0u;
        if (root.tg_offsets[i] != nextOff) {
            root.tg_offsets[i] = nextOff;
            cbufDirty = true;
        }
        cursor += (length + 15u) & ~15ull;
    }
    if (cursor > limit || cursor > UINT32_MAX) {
        return false;
    }
    previousMask = mask;
    bytes = static_cast<uint32_t>(cursor);
    return true;
}

static uint8_t openclWriteFmtCode(MTLPixelFormat pf) {
    switch (pf) {
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRGBA32Float:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
            return NVAIR_CL_IMG_FMT_PASSTHROUGH;
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatA8Unorm:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatBGRA8Unorm:
            return NVAIR_CL_IMG_FMT_UNORM8;
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatRGBA16Unorm:
            return NVAIR_CL_IMG_FMT_UNORM16;
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRGBA16Float:
            return NVAIR_CL_IMG_FMT_HALF;
        default:
            // Keep RG* (shared by CL_RG and CL_RA) and all other formats generic.
            return NVAIR_CL_IMG_FMT_GENERIC;
    }
}

@implementation NVMTLComputeCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    NVMTLComputePipelineState *_pipeline;
    MTLDispatchType _dispatchType;
    NVMTLRootCbuf _cbuf;
    __strong id<MTLBuffer> _csBufObjs[NV_ROOT_CBUF_MAX_BUFFERS];
    NSUInteger _csBufOffsets[NV_ROOT_CBUF_MAX_BUFFERS];
    __strong id<MTLTexture> _csTexObjs[NV_ROOT_CBUF_MAX_TEXTURES];
    uint64_t _csBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t _csBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    NSUInteger _tgMemLengths[NV_ROOT_CBUF_MAX_TG_BUFFERS];
    uint8_t _nvcKP[528];
    uint32_t _nvcKPLen;
    uint8_t _nvcCP[272];
    uint32_t _nvcCPLen;
    uint32_t _clDispatchInline[4];
    bool _clDispatchInlineValid;
    BOOL _nvcIn;
    uint32_t _boundBufMask;
    uint32_t _rawVaBufMask;
    uint64_t _boundTexMask[2];
    NVMTLRangeSet _explicitReadBufRanges;
    NVMTLRangeSet _explicitWriteBufRanges;
    NVMTLRangeSet _explicitReadTexRanges;
    NVMTLRangeSet _explicitWriteTexRanges;
    bool _hasExplicitRanges;
    bool _explicitUnknownWrite;
    bool _hasRawVaBinds;
    bool _nullBufferBindsEnabled;
    uint32_t _tgOffsetMask;
    bool _invalidBindings;
    bool _cbufDirty;
    uint32_t _dirtyBufSlotsMask;
    uint64_t _lastCbGpuVa;
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
    NSMutableArray<NVMTLTexture *> *_subRectWritebacks;
}

- (MTLDispatchType)dispatchType {
    return _dispatchType;
}

- (void)resetHazardTracking {
    [_cmdBuf resetComputeHazardState];
}

- (NVMTLDevice *)nvConvDevice {
    return _nvDevice;
}
- (NVMTLCommandBuffer *)nvConvCommandBuffer {
    return _cmdBuf;
}
- (nullable NVMTLComputePipelineState *)nvConvPipeline {
    return _pipeline;
}
- (void)nvConvSetPipeline:(nullable NVMTLComputePipelineState *)pipeline {
    if (pipeline) {
        [self setComputePipelineState:static_cast<id<MTLComputePipelineState>>(pipeline)];
    } else {
        _pipeline = nil;
    }
}
- (nullable id<MTLBuffer>)nvConvBufferAtIndex:(uint32_t)index outOffset:(nullable NSUInteger *)outOffset {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return nil;
    }
    if (outOffset) {
        *outOffset = _csBufOffsets[index];
    }
    return _csBufObjs[index];
}
- (const uint8_t *)nvConvKpBytes {
    return _nvcKP;
}
- (uint32_t)nvConvKpLen {
    return _nvcKPLen;
}
- (const uint8_t *)nvConvCpBytes {
    return _nvcCP;
}
- (uint32_t)nvConvCpLen {
    return _nvcCPLen;
}
- (BOOL)nvConvIn {
    return _nvcIn;
}
- (void)setNvConvIn:(BOOL)inFlight {
    _nvcIn = inFlight;
}
- (void)nvConvSaveSlot:(uint32_t)index into:(NVMTLConvSavedSlot *)outSlot {
    if (!outSlot || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    outSlot->buf = _csBufObjs[index];
    outSlot->offset = _csBufOffsets[index];
    outSlot->baseVa = _csBufBaseVa[index];
    outSlot->bufLen = _csBufLen[index];
    outSlot->cbufVa = _cbuf.buffers[index];
    outSlot->cbufSize = _cbuf.buffer_sizes[index];
    outSlot->bound = (_boundBufMask & (1u << index)) != 0u;
    outSlot->rawVa = (_rawVaBufMask & (1u << index)) != 0u;
}
- (void)nvConvRestoreSlot:(uint32_t)index from:(const NVMTLConvSavedSlot *)inSlot {
    if (!inSlot || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    _csBufObjs[index] = inSlot->buf;
    _csBufOffsets[index] = inSlot->offset;
    _csBufBaseVa[index] = inSlot->baseVa;
    _csBufLen[index] = inSlot->bufLen;
    if (inSlot->bound) {
        _boundBufMask |= (1u << index);
    } else {
        _boundBufMask &= ~(1u << index);
    }
    if (inSlot->rawVa) {
        _rawVaBufMask |= (1u << index);
    } else {
        _rawVaBufMask &= ~(1u << index);
    }
    if (index == NVAIR_CL_DISPATCH_SLOT) {
        _clDispatchInlineValid = false;
    }
    _cbuf.buffers[index] = inSlot->cbufVa;
    _cbuf.buffer_sizes[index] = inSlot->cbufSize;
    _dirtyBufSlotsMask |= (1u << index);
    _cbufDirty = true;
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
    _hasRawVaBinds = false;
    _nullBufferBindsEnabled = false;
    _tgOffsetMask = 0u;
    _invalidBindings = false;
    _cbufDirty = true;
    _dirtyBufSlotsMask = 0u;
    _lastCbGpuVa = 0u;
    _boundBufMask = 0u;
    _rawVaBufMask = 0u;
    _boundTexMask[0] = 0ull;
    _boundTexMask[1] = 0ull;
    memset(&_cbuf, 0, sizeof(_cbuf));
    initRootCbufNullBuffers(_cbuf, _nvDevice.zeroPageGpuVa);
    memset(_csBufOffsets, 0, sizeof(_csBufOffsets));
    memset(_csBufBaseVa, 0, sizeof(_csBufBaseVa));
    memset(_csBufLen, 0, sizeof(_csBufLen));
    memset(_tgMemLengths, 0, sizeof(_tgMemLengths));
    _nvcKPLen = 0u;
    _nvcCPLen = 0u;
    _clDispatchInlineValid = false;
    _nvcIn = NO;
    return self;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(nullable MTLComputePassDescriptor *)descriptor {
    MTLDispatchType dt = descriptor ? descriptor.dispatchType : MTLDispatchTypeSerial;
    self = [self initWithCommandBuffer:commandBuffer dispatchType:dt];
    if (!self) {
        return nil;
    }
    if (descriptor && [commandBuffer.nvDevice hasCounterSampleBuffers] &&
        [descriptor respondsToSelector:@selector(sampleBufferAttachments)]) {
        MTLComputePassSampleBufferAttachmentDescriptorArray *sba = descriptor.sampleBufferAttachments;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLComputePassSampleBufferAttachmentDescriptor *sa = sba[i];
            id unwrappedSb = sa ? nvmtlUnwrapProxy(sa.sampleBuffer) : nil;
            if (!unwrappedSb || ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
                continue;
            }
            NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
            if (csb.isStatistic) {
                continue;
            }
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
    id unwrapped = nvmtlUnwrapProxy(state);
    if (unwrapped && [unwrapped isKindOfClass:[NVMTLComputePipelineState class]]) {
        NVMTLComputePipelineState *newPipe = static_cast<NVMTLComputePipelineState *>(unwrapped);
        if (newPipe == _pipeline) {
            return;
        }
        _pipeline = newPipe;
        [_cmdBuf trackResource:_pipeline.shaderBuffer access:kNVMTLResAccessRead];
        if (memcmp(_cbuf.inline_samplers, _pipeline.inlineSamplers, sizeof(_cbuf.inline_samplers)) != 0) {
            memcpy(_cbuf.inline_samplers, _pipeline.inlineSamplers, sizeof(_cbuf.inline_samplers));
            _cbufDirty = true;
        }
        const NVMTLComputeBindingSummary *sum = _pipeline.bindingSummary;
        const uint32_t hwOnly = sum ? sum->hwCbufOnlySlotMask : 0u;
        if ((_dirtyBufSlotsMask & ~hwOnly) != 0u) {
            _cbufDirty = true;
        }
    }
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (index == NVAIR_CL_DISPATCH_SLOT) {
        _clDispatchInlineValid = false;
    }
    if (index == 23u) {
        _nvcKPLen = 0u;
    } else if (index == 29u) {
        _nvcCPLen = 0u;
    }
    buffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
    uint64_t baseVa = 0u;
    uint64_t totalLen = 0u;
    if (buffer != nil && buffer == _csBufObjs[index] && (_rawVaBufMask & (1u << index)) == 0u) {
        _csBufOffsets[index] = offset;
        baseVa = _csBufBaseVa[index];
        totalLen = _csBufLen[index];
    } else {
        _csBufObjs[index] = buffer;
        _csBufOffsets[index] = buffer ? offset : 0u;
        _rawVaBufMask &= ~(1u << index);
        if (buffer) {
            _boundBufMask |= (1u << index);
        } else {
            _boundBufMask &= ~(1u << index);
        }
        baseVa = resolveBufferGpuVa(buffer, 0u);
        totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
        _csBufBaseVa[index] = baseVa;
        _csBufLen[index] = totalLen;
    }

    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    if (_cbuf.buffers[index] != va || _cbuf.buffer_sizes[index] != len32) {
        _cbuf.buffers[index] = va;
        _cbuf.buffer_sizes[index] = len32;
        _dirtyBufSlotsMask |= (1u << index);
        const NVMTLComputeBindingSummary *sum = _pipeline ? _pipeline.bindingSummary : nullptr;
        if (!sum || (sum->hwCbufOnlySlotMask & (1u << index)) == 0u) {
            _cbufDirty = true;
        }
    }
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (index == NVAIR_CL_DISPATCH_SLOT) {
        _clDispatchInlineValid = false;
    }
    if (index == 23u) {
        _nvcKPLen = 0u;
    } else if (index == 29u) {
        _nvcCPLen = 0u;
    }
    _csBufOffsets[index] = offset;
    const uint64_t baseVa = _csBufBaseVa[index];
    const uint64_t totalLen = _csBufLen[index];
    const uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : _nvDevice.zeroPageGpuVa;
    const uint64_t len = (baseVa && totalLen > offset) ? (totalLen - offset) : 0u;
    const uint32_t len32 = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    if (_cbuf.buffers[index] != va || _cbuf.buffer_sizes[index] != len32) {
        _cbuf.buffers[index] = va;
        _cbuf.buffer_sizes[index] = len32;
        _dirtyBufSlotsMask |= (1u << index);
        const NVMTLComputeBindingSummary *sum = _pipeline ? _pipeline.bindingSummary : nullptr;
        if (!sum || (sum->hwCbufOnlySlotMask & (1u << index)) == 0u) {
            _cbufDirty = true;
        }
    }
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
    }
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer
           offset:(NSUInteger)offset
  attributeStride:(NSUInteger)stride
          atIndex:(NSUInteger)index {
    (void)stride;
    [self setBuffer:buffer offset:offset atIndex:index];
}

- (void)setBuffers:(const id<MTLBuffer> _Nullable *_Nonnull)buffers
           offsets:(const NSUInteger *_Nonnull)offsets
  attributeStrides:(const NSUInteger *_Nonnull)strides
         withRange:(NSRange)range {
    (void)strides;
    [self setBuffers:buffers offsets:offsets withRange:range];
}

- (void)setBufferOffset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    (void)stride;
    [self setBufferOffset:offset atIndex:index];
}

- (void)setBytes:(const void *)bytes
          length:(NSUInteger)length
 attributeStride:(NSUInteger)stride
         atIndex:(NSUInteger)index {
    (void)stride;
    [self setBytes:bytes length:length atIndex:index];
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
    const NSUInteger align =
        (_nvDevice.hwInfo && _nvDevice.hwInfo->sm >= 75u) ? 64u : 256u;
    const NSUInteger allocLen = (length + (align - 1u)) & ~(align - 1u);
    NVMTLGpuSlabAlloc slab = [_cmdBuf allocTransientBytes:allocLen align:align];
    if (!slab.valid || !slab.cpuPtr || !slab.gpuVa || slab.size < length) {
        _invalidBindings = true;
        [_cmdBuf markComputePipelineError];
        return;
    }
    _csBufObjs[index] = nil;
    _csBufOffsets[index] = 0u;
    _boundBufMask &= ~(1u << index);
    _rawVaBufMask &= ~(1u << index);
    _csBufBaseVa[index] = 0u;
    _csBufLen[index] = 0u;
    if (index == NVAIR_CL_DISPATCH_SLOT) {
        if (length >= sizeof(_clDispatchInline)) {
            memcpy(_clDispatchInline, bytes, sizeof(_clDispatchInline));
            _clDispatchInlineValid = true;
        } else {
            _clDispatchInlineValid = false;
        }
    }
    if (index == 23u) {
        if (length <= sizeof(_nvcKP)) {
            memcpy(_nvcKP, bytes, length);
            _nvcKPLen = static_cast<uint32_t>(length);
        } else {
            _nvcKPLen = 0u;
        }
    } else if (index == 29u) {
        if (length == sizeof(_nvcCP) || length == 144u) {
            memcpy(_nvcCP, bytes, length);
            _nvcCPLen = static_cast<uint32_t>(length);
        } else {
            _nvcCPLen = 0u;
        }
    }
    memcpy(slab.cpuPtr, bytes, length);
    _cbuf.buffers[index] = slab.gpuVa;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _dirtyBufSlotsMask |= (1u << index);
    const NVMTLComputeBindingSummary *sum = _pipeline ? _pipeline.bindingSummary : nullptr;
    if (!sum || (sum->hwCbufOnlySlotMask & (1u << index)) == 0u) {
        _cbufDirty = true;
    }
}

- (void)populateHwCbufsOnQmd:(NVAirQmdDesc *)qd forResult:(const NVAirShaderResult *)res pushBuf:(NVMTLPushBuf *)pb {
    if (!qd || !res || res->reflection.num_hw_cbufs == 0u) {
        return;
    }
    const uint32_t n = res->reflection.num_hw_cbufs > NV_MAX_HW_CBUFS ? NV_MAX_HW_CBUFS : res->reflection.num_hw_cbufs;
    NVMTLComputeHazardState *hz = [_cmdBuf computeHazardState];
    bool didCopy = false;
    bool didPreCopyBarrier = false;
    auto allocate = [&](uint32_t bytes) { return [_cmdBuf allocTransientBytes:bytes align:256u]; };
    for (uint32_t k = 0u; k < n && qd->num_cbufs < 8u; ++k) {
        const uint32_t slot = res->reflection.hw_cbuf_slots[k];
        const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
        const uint64_t va = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? _cbuf.buffers[slot] : 0ull;
        const uint32_t len = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? _cbuf.buffer_sizes[slot] : 0u;
        bool needPreBarrier = false;
        if (!didPreCopyBarrier && hz && hz->hasDispatched && va && len) {
            const uint32_t fallbackSpan = (len == 0x10000000u) ? 4096u : len;
            const uint32_t span = req ? req : fallbackSpan;
            const uint32_t bounded = span > NV_HW_CBUF_MAX_BYTES ? NV_HW_CBUF_MAX_BYTES : span;
            const uint32_t copyBytes = len < bounded ? len : bounded;
            const NVMTLVaRange r {va, va + copyBytes};
            needPreBarrier = hz->anyUnknownWrite ||
                             hz->writtenBufRanges.overlapsSpan(&r, 1u) ||
                             hz->writtenTexRanges.overlapsSpan(&r, 1u);
        }
        const bool wasDidCopy = didCopy;
        const NVMTLCbufBinding binding = resolveHwCbuf(
            _nvDevice.hwInfo, _nvDevice.zeroPageGpuVa, pb, _cbuf, slot, req, allocate, didCopy, true, needPreBarrier);
        if (didCopy && needPreBarrier && (!wasDidCopy || needPreBarrier)) {
            didPreCopyBarrier = true;
        }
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
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    id<MTLTexture> effectiveTex = texture;
    bool isXr = false;
    if (texture && [texture isKindOfClass:[NVMTLTexture class]]) {
        NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texture);
        if (isXrPixelFormat(nvTex.pixelFormat)) {
            isXr = true;
            effectiveTex = resolveXrShadowTextureForView(nvTex, _cmdBuf);
        }
    }
    if (!isXr && effectiveTex != nil && effectiveTex == _csTexObjs[index]) {
        return;
    }
    _csTexObjs[index] = effectiveTex;
    if (effectiveTex) {
        _boundTexMask[index >> 6] |= (1ull << (index & 63u));
    } else {
        _boundTexMask[index >> 6] &= ~(1ull << (index & 63u));
    }
    const uint32_t tic = resolveTextureHandle(effectiveTex);
    if (_cbuf.textures[index] != tic) {
        _cbuf.textures[index] = tic;
        _cbufDirty = true;
    }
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
    sampler = static_cast<id<MTLSamplerState>>(nvmtlUnwrapProxy(sampler));
    [_cmdBuf keepSampler:sampler];
    const uint32_t h = resolveSamplerHandle(sampler);
    if (_cbuf.samplers[index] != h) {
        _cbuf.samplers[index] = h;
        _cbufDirty = true;
    }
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
    sampler = static_cast<id<MTLSamplerState>>(nvmtlUnwrapProxy(sampler));
    [_cmdBuf keepSampler:sampler];
    uint32_t slot;
    const uint32_t h = [_nvDevice resolveClampedSamplerHandle:sampler
                                                  lodMinClamp:lodMinClamp
                                                  lodMaxClamp:lodMaxClamp
                                                transientSlot:&slot];
    if (sampler && !h)
        [_cmdBuf markPushBufferError];
    if (slot)
        [_cmdBuf deferFreeTscSlot:slot];
    if (_cbuf.samplers[index] != h) {
        _cbuf.samplers[index] = h;
        _cbufDirty = true;
    }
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
    if (_tgMemLengths[index] != length) {
        _tgMemLengths[index] = length;
        _cbufDirty = true;
    }
}

- (BOOL)computeHasUnwrittenRoOverlap:(const NVMTLComputeBindingSummary *)baseSum {
    const uint32_t uroMask = baseSum ? baseSum->unwrittenRoBufMask : 0u;
    if (__builtin_expect(uroMask == 0u, 1)) {
        return NO;
    }
    if (baseSum->numBindings == 0u || _explicitUnknownWrite || _hasRawVaBinds || baseSum->hasIndirectArgBuf) {
        return YES;
    }
    const uint64_t zeroVa = _nvDevice.zeroPageGpuVa;
    NVMTLVaRange roRanges[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t nRo = 0u;
    uint32_t rmask = uroMask & _boundBufMask;
    while (rmask != 0u) {
        const uint32_t i = static_cast<uint32_t>(__builtin_ctz(rmask));
        rmask &= rmask - 1u;
        const uint64_t va = _cbuf.buffers[i];
        const uint64_t sz = _cbuf.buffer_sizes[i];
        if (va == 0ull || (va == zeroVa && sz == 0ull)) {
            continue;
        }
        if (sz == 0ull || va + sz < va) {
            return YES;
        }
        const NVMTLVaRange r {va, va + sz};
        if (_explicitWriteBufRanges.overlapsSpan(&r, 1u) || _explicitWriteTexRanges.overlapsSpan(&r, 1u)) {
            return YES;
        }
        roRanges[nRo++] = r;
    }
    if (nRo == 0u) {
        return NO;
    }
    uint32_t wmask = (_boundBufMask & baseSum->activeBufMask) & ~uroMask;
    while (wmask != 0u) {
        const uint32_t j = static_cast<uint32_t>(__builtin_ctz(wmask));
        wmask &= wmask - 1u;
        if ((baseSum->bufAcc[j] & kNVMTLResAccessWrite) == 0u) {
            continue;
        }
        const uint64_t va = _cbuf.buffers[j];
        const uint64_t sz = _cbuf.buffer_sizes[j];
        if (va == 0ull || (va == zeroVa && sz == 0ull)) {
            continue;
        }
        if (sz == 0ull || va + sz < va) {
            return YES;
        }
        const uint64_t end = va + sz;
        for (uint32_t k = 0u; k < nRo; ++k) {
            if (va < roRanges[k].end && roRanges[k].start < end) {
                return YES;
            }
        }
    }
    static Class sClsTex = [NVMTLTexture class];
    for (uint32_t word = 0u; word < 2u; ++word) {
        uint64_t tmask = _boundTexMask[word] & baseSum->activeTexMask[word];
        while (tmask != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(tmask));
            tmask &= tmask - 1ull;
            const uint32_t t = (word << 6) | bit;
            if ((baseSum->texAcc[t] & kNVMTLResAccessWrite) == 0u) {
                continue;
            }
            id<MTLTexture> tex = _csTexObjs[t];
            if (tex && [tex isKindOfClass:sClsTex]) {
                NVMTLTexture *root = static_cast<NVMTLTexture *>(tex).rootTexture;
                if (root && root.backingBuffer) {
                    const uint64_t bva = root.backingBuffer.gpuAddress;
                    const uint64_t bsz = root.backingBuffer.length;
                    if (bva != 0ull && bsz != 0ull && bva + bsz >= bva) {
                        const uint64_t bend = bva + bsz;
                        for (uint32_t k = 0u; k < nRo; ++k) {
                            if (bva < roRanges[k].end && roRanges[k].start < bend) {
                                return YES;
                            }
                        }
                    } else if (bva != 0ull) {
                        return YES;
                    }
                }
            }
        }
    }
    return NO;
}

- (void)dispatchGridGroups:(MTLSize)groups gridThreads:(MTLSize)gridThreads threadsPerGroup:(MTLSize)threadsPerGroup {
    if (_invalidBindings || !_pipeline || !groups.width || !groups.height || !groups.depth) {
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
    } else if (requested == 256u && threadsPerGroup.depth == 1u) {
        splitLargeThreadgroups(groups, threadsPerGroup, gridThreads, base, _pipeline.isOpenCL);
    }
    const NVMTLDispatchPlan plan(gridThreads, threadsPerGroup, groups);
    const NSUInteger totalTgThreads = threadsPerGroup.width * threadsPerGroup.height * threadsPerGroup.depth;
    const NVMTLComputeBindingSummary *baseSum = _pipeline.bindingSummary;
    uint8_t reqBufAlign = 0u;
    {
        const uint32_t allBufMask = _boundBufMask | _rawVaBufMask;
        uint32_t cm = (baseSum && baseSum->numBindings > 0u)
                          ? (allBufMask & baseSum->activeBufMask & ~baseSum->hwCbufOnlySlotMask)
                          : allBufMask;
        while (cm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(cm));
            cm &= cm - 1u;
            const uint64_t va = _cbuf.buffers[i];
            if ((va & 15ull) != 0ull) {
                const uint8_t a = ((va & 3ull) != 0ull) ? 1u : 4u;
                if (reqBufAlign == 0u || a < reqBufAlign) {
                    reqBufAlign = a;
                }
            }
        }
    }
    const BOOL needDisableUnwrittenRo = [self computeHasUnwrittenRoOverlap:baseSum];
    uint64_t clWriteFmtBits = 0ull;
    BOOL clInlineDispatch = NO;
    if (_pipeline.isOpenCL && baseSum) {
        uint32_t wmask = baseSum->openclWriteImgMask;
        while (wmask != 0u) {
            const uint32_t s = static_cast<uint32_t>(__builtin_ctz(wmask));
            wmask &= wmask - 1u;
            if ((_boundTexMask[0] & (1ull << s)) != 0ull && _csTexObjs[s] != nil) {
                const uint8_t code = openclWriteFmtCode(_csTexObjs[s].pixelFormat);
                clWriteFmtBits |= static_cast<uint64_t>(code) << (s * 4u);
            }
        }
        clInlineDispatch = (_clDispatchInlineValid && baseSum->usesOpenclDispatch) ? YES : NO;
    }
    NVMTLShaderCodeSlice slice {};
    NVMTLBuffer *shBuf = nil;
    const NVMTLComputeBindingSummary *summary = nullptr;
    const NVAirShaderResult *res = [_pipeline airResultForThreadsPerGroup:threadsPerGroup
                                                               nonuniform:plan.needsOrigin()
                                                                  partial:(plan.partial ? YES : NO)
                                                           maxBufferAlign:reqBufAlign
                                                       disableUnwrittenRo:needDisableUnwrittenRo
                                                       openclWriteFmtBits:clWriteFmtBits
                                                     openclInlineDispatch:clInlineDispatch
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
    // Fail closed when bindings are absent, explicit tracking overflowed, raw VA binds are active, or indirect argument buffers may alias.
    bool thisUnknownWrite = (numBindings == 0u || _explicitUnknownWrite || _hasRawVaBinds || hasIndirectArgBuf);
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
                NVMTLTexture *root = nvTex.rootTexture;
                if (root && root.subRectShadowTex) {
                    [_cmdBuf retainDriverObject:root];
                    uint32_t curSeed = 0u;
                    // Always pull before compute access (including write-only), because a compute shader may
                    // write only a partial dirty sub-rect while endEncoding copies the entire shadow back!
                    if (subRectIOSurfaceNeedsPull(_cmdBuf, root, &curSeed)) {
                        [_cmdBuf trackResource:root access:kNVMTLResAccessRead];
                        NVMTLPushBuf *pullPb = [_cmdBuf ensurePushSpaceDwords:96u];
                        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, root, false);
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
                        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pullPb, false, true, true, false);
                        markSubRectIOSurfaceSynced(_cmdBuf, root, curSeed);
                    }
                    if ((acc & kNVMTLResAccessWrite) != 0u) {
                        if (!_subRectWritebacks) {
                            _subRectWritebacks = [[NSMutableArray alloc] initWithCapacity:4];
                        }
                        if (![_subRectWritebacks containsObject:root]) {
                            [_subRectWritebacks addObject:root];
                        }
                        markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
                    }
                } else if (root && root.surfaceRef && (acc & kNVMTLResAccessWrite) != 0u) {
                    [_cmdBuf invalidateSubRectBackingForRoot:root];
                }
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
                if (root && root.subRectBackingGpuVa != 0u && root.subRectBackingGpuVa != va) {
                    const NVMTLTextureLayout *bLay = root.subRectBackingLayout;
                    const uint64_t bSz = (bLay && bLay->size_bytes > 0u) ? bLay->size_bytes : sz;
                    NVMTLVaRange br {root.subRectBackingGpuVa, root.subRectBackingGpuVa + bSz};
                    if ((acc & kNVMTLResAccessWrite) && nCurWriteTexs < NV_ROOT_CBUF_MAX_TEXTURES) {
                        curWriteTexs[nCurWriteTexs++] = br;
                        thisWroteTex = true;
                    }
                    if ((acc & kNVMTLResAccessRead) && nCurReadTexs < NV_ROOT_CBUF_MAX_TEXTURES) {
                        curReadTexs[nCurReadTexs++] = br;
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
                                 smemCursor,
                                 _cbufDirty)) {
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

    const uint32_t gg0 = static_cast<uint32_t>(groups.width);
    const uint32_t gg1 = static_cast<uint32_t>(groups.height);
    const uint32_t gg2 = static_cast<uint32_t>(groups.depth);
    const uint32_t gt0 = static_cast<uint32_t>(gridThreads.width);
    const uint32_t gt1 = static_cast<uint32_t>(gridThreads.height);
    const uint32_t gt2 = static_cast<uint32_t>(gridThreads.depth);
    const uint32_t tg0 = static_cast<uint32_t>(threadsPerGroup.width);
    const uint32_t tg1 = static_cast<uint32_t>(threadsPerGroup.height);
    const uint32_t tg2 = static_cast<uint32_t>(threadsPerGroup.depth);
    if (_pipeline.isOpenCL && _clDispatchInlineValid &&
        memcmp(_cbuf.sample_masks, _clDispatchInline, sizeof(_clDispatchInline)) != 0) {
        memcpy(_cbuf.sample_masks, _clDispatchInline, sizeof(_clDispatchInline));
        _cbufDirty = true;
    }
    if (_cbuf.rodata_va != slice.rodataGpuVa ||
        _cbuf.grid_groups[0] != gg0 || _cbuf.grid_groups[1] != gg1 || _cbuf.grid_groups[2] != gg2 ||
        _cbuf.grid_threads[0] != gt0 || _cbuf.grid_threads[1] != gt1 || _cbuf.grid_threads[2] != gt2 ||
        _cbuf.tg_threads[0] != tg0 || _cbuf.tg_threads[1] != tg1 || _cbuf.tg_threads[2] != tg2 ||
        _cbuf.dispatch_tg[0] != tg0 || _cbuf.dispatch_tg[1] != tg1 || _cbuf.dispatch_tg[2] != tg2 ||
        _cbuf.group_origin[0] != 0u || _cbuf.group_origin[1] != 0u || _cbuf.group_origin[2] != 0u) {
        _cbufDirty = true;
    }

    const uint32_t qmdBytes = _nvDevice.qmdSizeBytes;
    const uint32_t stride = (qmdBytes + 255u) & ~255u;
    const bool dirtyNeedsRoot = (_dirtyBufSlotsMask & ~summary->hwCbufOnlySlotMask) != 0u;
    const bool useAdjustedRoot = hasWritableMsaaTex || plan.needsOrigin();
    const bool canReuseCb = (count == 1u && !useAdjustedRoot && !_cbufDirty && !dirtyNeedsRoot && _lastCbGpuVa != 0u);
    NVMTLGpuSlabAlloc cbSlab {};
    if (!canReuseCb) {
        cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE * count align:256u];
        if (!cbSlab.valid || !cbSlab.cpuPtr || !cbSlab.gpuVa) {
            [_cmdBuf markComputePipelineError];
            return;
        }
    } else {
        cbSlab.gpuVa = _lastCbGpuVa;
        cbSlab.valid = true;
    }
    NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:stride * (count - 1u) + qmdBytes align:256u];
    if (!qmdSlab.valid || !qmdSlab.cpuPtr || !qmdSlab.gpuVa) {
        [_cmdBuf markComputePipelineError];
        return;
    }

    // Assemble all roots in cached memory. The transient slab can be write-combined BAR1.
    NVMTLRootCbuf adjusted;
    NVMTLRootCbuf &root = useAdjustedRoot ? adjusted : _cbuf;
    if (useAdjustedRoot) {
        adjusted = _cbuf;
    }
    if (__builtin_expect(hasWritableMsaaTex, 0)) {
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

    static const bool sGdqEnabled = []() {
        const char *e = getenv("NVMTL_GDQ_DISABLE");
        return !(e != nullptr && e[0] == '1');
    }();
    const bool isQmdV3 = sGdqEnabled && qmdBytes == 256u && _nvDevice.hwInfo &&
                         _nvDevice.hwInfo->cls_compute >= 0xc6c0u && _nvDevice.hwInfo->cls_compute < 0xcbc0u;
    const bool isQmdV5 = sGdqEnabled && qmdBytes == 512u && _nvDevice.hwInfo &&
                         _nvDevice.hwInfo->cls_compute >= 0xcdc0u;
    const bool qmdChainCapable = isQmdV3 || isQmdV5;
    bool hwCbufWillCopy = false;
    if (qmdChainCapable && count == 1u) {
        for (uint32_t k = 0u; k < hwCbufCount; ++k) {
            const uint32_t slot = res->reflection.hw_cbuf_slots[k];
            const uint64_t va = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? _cbuf.buffers[slot] : 0ull;
            const uint32_t len = (slot < NV_ROOT_CBUF_MAX_BUFFERS) ? _cbuf.buffer_sizes[slot] : 0u;
            const uint32_t req = res->reflection.hw_cbuf_max_bytes[k];
            if (va && len && (!nvmtl_cbuf_binding_size(_nvDevice.hwInfo, va, len) || len < req)) {
                hwCbufWillCopy = true;
                break;
            }
        }
    }

    bool chainOnPrevQmd = false;
    bool chainNeedFull = false;
    bool chainInvTex = false;
    bool chainInvConst = false;
    uint32_t savedChainLen = 0u;

    if (hz->hasDispatched && _dispatchType == MTLDispatchTypeSerial) {
        bool rawWawBuf = hz->writtenBufRanges.overlapsSpan(curReadBufs, nCurReadBufs) ||
                         hz->writtenBufRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
                         hz->writtenBufRanges.overlapsSpan(curHwCbufs, nCurHwCbufs);
        bool warBuf = hz->readBufRanges.overlapsSpan(curWriteBufs, nCurWriteBufs);
        bool rawWawTex = hz->writtenTexRanges.overlapsSpan(curReadTexs, nCurReadTexs) ||
                         hz->writtenTexRanges.overlapsSpan(curWriteTexs, nCurWriteTexs);
        bool warTex = hz->readTexRanges.overlapsSpan(curWriteTexs, nCurWriteTexs);
        bool rawWawCross = hz->writtenBufRanges.overlapsSpan(curReadTexs, nCurReadTexs) ||
                           hz->writtenBufRanges.overlapsSpan(curWriteTexs, nCurWriteTexs) ||
                           hz->writtenTexRanges.overlapsSpan(curReadBufs, nCurReadBufs) ||
                           hz->writtenTexRanges.overlapsSpan(curWriteBufs, nCurWriteBufs) ||
                           hz->writtenTexRanges.overlapsSpan(curHwCbufs, nCurHwCbufs);
        bool warCross = hz->readBufRanges.overlapsSpan(curWriteTexs, nCurWriteTexs) ||
                        hz->readTexRanges.overlapsSpan(curWriteBufs, nCurWriteBufs);
        if (__builtin_expect(_hasExplicitRanges, 0)) {
            rawWawBuf = rawWawBuf ||
                        hz->writtenBufRanges.overlapsSet(_explicitReadBufRanges) ||
                        hz->writtenBufRanges.overlapsSet(_explicitWriteBufRanges);
            warBuf = warBuf || hz->readBufRanges.overlapsSet(_explicitWriteBufRanges);
            rawWawTex = rawWawTex ||
                        hz->writtenTexRanges.overlapsSet(_explicitReadTexRanges) ||
                        hz->writtenTexRanges.overlapsSet(_explicitWriteTexRanges);
            warTex = warTex || hz->readTexRanges.overlapsSet(_explicitWriteTexRanges);
            rawWawCross = rawWawCross ||
                          hz->writtenBufRanges.overlapsSet(_explicitReadTexRanges) ||
                          hz->writtenBufRanges.overlapsSet(_explicitWriteTexRanges) ||
                          hz->writtenTexRanges.overlapsSet(_explicitReadBufRanges) ||
                          hz->writtenTexRanges.overlapsSet(_explicitWriteBufRanges);
            warCross = warCross ||
                       hz->readBufRanges.overlapsSet(_explicitWriteTexRanges) ||
                       hz->readTexRanges.overlapsSet(_explicitWriteBufRanges);
        }
        bool needFullBarrier = hz->anyUnknownWrite || thisUnknownWrite || rawWawBuf || rawWawTex || rawWawCross;
        bool needWarWfi = !needFullBarrier && (warBuf || warTex || warCross);
        const bool canChain = qmdChainCapable && count == 1u && !hwCbufWillCopy &&
                              hz->concurrentDispatches == 1u && hz->prevQmdCpuPtr != nullptr &&
                              pb->base == hz->prevQmdPushBase && pb->cur == hz->prevQmdPushCur &&
                              hz->gdqChainLen < 255u;
        static const bool sGdqTex = []() {
            const char *e = getenv("NVMTL_GDQ_TEX");
            return !(e != nullptr && e[0] == '0');
        }();
        if (needFullBarrier) {
            bool invTex = rawWawTex || rawWawCross || hz->anyUnknownWrite || thisUnknownWrite;
            bool invConst = hwCbufDirty || hz->anyUnknownWrite || thisUnknownWrite;
            if (canChain && (!invTex || (sGdqTex && !hz->anyUnknownWrite && !thisUnknownWrite))) {
                chainOnPrevQmd = true;
                chainNeedFull = true;
                chainInvTex = invTex;
                chainInvConst = invConst;
                savedChainLen = hz->gdqChainLen;
            } else {
                nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pb, true, true, invTex, invConst);
                hz->resetAfterBarrier(invTex, invConst);
            }
        } else if (needWarWfi) {
            if (canChain && ((!warTex && !warCross) || sGdqTex)) {
                chainOnPrevQmd = true;
                chainNeedFull = false;
                chainInvTex = false;
                chainInvConst = hwCbufDirty;
                savedChainLen = hz->gdqChainLen;
            } else {
                // Write-after-read only needs prior dispatches to finish reading before overwriting (no L1/L2 flush).
                nvmtl_emit_compute_wfi(_nvDevice.hwInfo, pb, hwCbufDirty);
                hz->readBufRanges.clear();
                hz->readTexRanges.clear();
                hz->clearQmdChain();
                if (hwCbufDirty) {
                    hz->dirtyConstBufRanges.clear();
                    hz->dirtyConstUnknown = false;
                }
            }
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
    uint32_t singleQmdLocal[128];
    const bool keepSingleQmd = (count == 1u && qmdChainCapable && _dispatchType == MTLDispatchTypeSerial);
    static const bool sGdqResEnabled = []() {
        const char *e = getenv("NVMTL_GDQ_RES");
        return e != nullptr && e[0] == '1';
    }();
    static const uint32_t sGdqResCap = []() {
        const char *e = getenv("NVMTL_GDQ_RESCAP");
        const int v = (e && *e) ? atoi(e) : 16;
        return (v > 0 && v <= 64) ? static_cast<uint32_t>(v) : 16u;
    }();
    const bool useResidentQmd = chainOnPrevQmd && keepSingleQmd && sGdqResEnabled &&
                                hz->gdqResCount < sGdqResCap && hz->gdqHeadVa != 0u &&
                                hz->gdqHeadPcasA != 0u && pb->cur >= pb->base + 3 && pb->cur + 3 <= pb->limit;
    // Prepare every immutable root and QMD before publishing any part of the logical dispatch.
    for (size_t i = 0; i < count; ++i) {
        plan.select(i, root, qd);
        if (!canReuseCb) {
            memcpy(static_cast<NVMTLRootCbuf *>(cbSlab.cpuPtr) + i, &root, sizeof(root));
        }
        qd.cbufs[0].addr = cbSlab.gpuVa + i * NV_ROOT_CBUF_TOTAL_SIZE;
        auto *qmd = static_cast<uint8_t *>(qmdSlab.cpuPtr) + i * stride;
        if (keepSingleQmd) {
            if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, singleQmdLocal, qmdBytes) != NVAIR_OK) {
                [_cmdBuf markComputePipelineError];
                return;
            }
            if (chainOnPrevQmd) {
                if (isQmdV5) {
                    // QMD v5.0 (clcdc0qmd.h): dst-side invalidations in dword 14 (bits 474, 475, 477).
                    if (chainInvTex) {
                        singleQmdLocal[14] |= (1u << 26); // INVALIDATE_TEXTURE_DATA_CACHE
                    }
                    if (chainNeedFull) {
                        singleQmdLocal[14] |= (1u << 27); // INVALIDATE_SHADER_DATA_CACHE
                    }
                    if (chainInvConst) {
                        singleQmdLocal[14] |= (1u << 29); // INVALIDATE_SHADER_CONSTANT_CACHE
                    }
                    if (useResidentQmd) {
                        // QMD v5.0 (clcdc0qmd.h): DEPENDENCE_COUNTER = 1 in dword 4 bits [15:0] (bits 143:128).
                        singleQmdLocal[4] = (singleQmdLocal[4] & ~0xffffu) | 1u;
                    }
                } else {
                    // QMD v3.00 (clc6c0qmd.h): dst-side invalidations in dword 5 (bits 188, 189, 191).
                    if (chainInvTex) {
                        singleQmdLocal[5] |= (1u << 28); // INVALIDATE_TEXTURE_DATA_CACHE
                    }
                    if (chainNeedFull) {
                        singleQmdLocal[5] |= (1u << 29); // INVALIDATE_SHADER_DATA_CACHE
                    }
                    if (chainInvConst) {
                        singleQmdLocal[5] |= (1u << 31); // INVALIDATE_SHADER_CONSTANT_CACHE
                    }
                    if (useResidentQmd) {
                        // QMD v3.00 (clc6c0qmd.h): DEPENDENCE_COUNTER = 1 in dword 4 bits [29:14] (bits 142..157).
                        singleQmdLocal[4] = (singleQmdLocal[4] & ~(0xffffu << 14)) | (1u << 14);
                    }
                }
            }
            memcpy(qmd, singleQmdLocal, qmdBytes);
        } else {
            if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, qmd, qmdBytes) != NVAIR_OK) {
                [_cmdBuf markComputePipelineError];
                return;
            }
        }
    }
    if (!canReuseCb && count == 1u && !useAdjustedRoot) {
        _lastCbGpuVa = cbSlab.gpuVa;
        _cbufDirty = false;
        _dirtyBufSlotsMask = 0u;
    }
    if (chainOnPrevQmd) {
        // Patch predecessor QMD to schedule or decrement this QMD directly in SKED hardware.
        const uint32_t qmdVaShifted = static_cast<uint32_t>(qmdSlab.gpuVa >> 8);
        if (useResidentQmd) {
            // Splice resident successor PCAS before the chain head's 3-dword PCAS using pure WC writes (0 uncached reads).
            uint32_t *tail = pb->cur;
            tail[-2] = qmdVaShifted;
            tail[0] = hz->gdqHeadPcasA;
            tail[1] = hz->gdqHeadVa;
            tail[2] = hz->gdqHeadPcasB;
            pb->cur = tail + 3;
            hz->gdqResCount++;
        }
        // Between GPU dispatches inside one CB, SMs communicate through unified L2 (even for SysMem);
        // L1_MEMBAR (3) suffices here while the kernel emits MEM_OP_D sysmem flush at CB end.
        const uint32_t membarType =
            (chainNeedFull || !hz->writtenBufRanges.empty() || !hz->writtenTexRanges.empty() || hz->anyUnknownWrite)
                ? 3u
                : 0u;
        const uint32_t depActionBits = useResidentQmd ? 0x19u : 0x17u;
        auto *prevOut = static_cast<uint32_t *>(hz->prevQmdCpuPtr);
        if (isQmdV5) {
            // QMD v5.0 (clcdc0qmd.h):
            // dword 10 bits 20:16 = ENABLE(1) | ACTION(3 or 4 << 1) | PREFETCH(1 << 4)
            // dword 12 bits 31:0  = DEPENDENT_QMD0_POINTER (gpuVa >> 8)
            // dword 19 bits 17:16 = CWD_MEMBAR_TYPE
            hz->prevQmdShadow[10] = (hz->prevQmdShadow[10] & ~(0x1fu << 16)) | (depActionBits << 16);
            hz->prevQmdShadow[12] = qmdVaShifted;
            hz->prevQmdShadow[19] = (hz->prevQmdShadow[19] & ~(3u << 16)) | (membarType << 16);
            prevOut[10] = hz->prevQmdShadow[10];
            prevOut[12] = hz->prevQmdShadow[12];
            prevOut[19] = hz->prevQmdShadow[19];
        } else {
            // QMD v3.00 (clc6c0qmd.h):
            // dword 11 bits 17:16 = CWD_MEMBAR_TYPE (3=L1_MEMBAR, 1=SYS_MEMBAR, 0=L1_NONE)
            // dword 15 bits 31:0  = DEPENDENT_QMD0_POINTER (gpuVa >> 8)
            // dword 16 bits 4:0   = ENABLE(1) | ACTION(DECREMENT_DEPENDENCE=4 or INVALIDATE_COPY_SCHEDULE=3 << 1) | PREFETCH(1 << 4)
            hz->prevQmdShadow[11] = (hz->prevQmdShadow[11] & ~(3u << 16)) | (membarType << 16);
            hz->prevQmdShadow[15] = qmdVaShifted;
            hz->prevQmdShadow[16] = (hz->prevQmdShadow[16] & ~0x1fu) | depActionBits;
            prevOut[11] = hz->prevQmdShadow[11];
            prevOut[15] = hz->prevQmdShadow[15];
            prevOut[16] = hz->prevQmdShadow[16];
        }
        // IMPORTANT: Do NOT clear writtenBufRanges/readBufRanges/dirtyConstBufRanges across a SKED QMD chain!
        // Chaining orders B after A in SKED without emitting a pushbuffer WFI, so any future
        // dispatch MUST see the union of all writes/reads in the chain until a real pushbuffer barrier drains it.
        hz->prevQmdCpuPtr = qmdSlab.cpuPtr;
        hz->prevQmdPushBase = pb->base;
        hz->prevQmdPushCur = pb->cur;
        memcpy(hz->prevQmdShadow, singleQmdLocal, qmdBytes);
        hz->concurrentDispatches = 1u;
        hz->gdqChainLen = savedChainLen + 1u;
    } else {
        uint32_t *pcasBefore = pb->cur;
        for (size_t i = 0; i < count; ++i) {
            if (!nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, pb, qmdSlab.gpuVa + i * stride)) {
                [_cmdBuf markComputePipelineError];
                return;
            }
        }
        if (keepSingleQmd) {
            hz->concurrentDispatches++;
            if (hz->concurrentDispatches == 1u) {
                hz->prevQmdCpuPtr = qmdSlab.cpuPtr;
                hz->prevQmdPushBase = pb->base;
                hz->prevQmdPushCur = pb->cur;
                memcpy(hz->prevQmdShadow, singleQmdLocal, qmdBytes);
                hz->gdqChainLen = 0u;
                hz->gdqResCount = 0u;
                if (pb->cur == pcasBefore + 3) {
                    uint32_t pcasA = 0u, pcasB = 0u;
                    if (nvmtl_compute_pcas_words(_nvDevice.hwInfo, &pcasA, &pcasB)) {
                        hz->gdqHeadPcasA = pcasA;
                        hz->gdqHeadPcasB = pcasB;
                        hz->gdqHeadVa = static_cast<uint32_t>(qmdSlab.gpuVa >> 8);
                    } else {
                        hz->gdqHeadPcasA = 0u;
                        hz->gdqHeadPcasB = 0u;
                        hz->gdqHeadVa = 0u;
                    }
                } else {
                    hz->gdqHeadPcasA = 0u;
                    hz->gdqHeadPcasB = 0u;
                    hz->gdqHeadVa = 0u;
                }
            } else {
                hz->prevQmdCpuPtr = nullptr;
                hz->gdqHeadVa = 0u;
            }
        } else {
            hz->clearQmdChain();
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
    if (!_invalidBindings && !_nvcIn && _dispatchType == MTLDispatchTypeSerial &&
        threadgroupsPerGrid.width > 0u && threadgroupsPerGrid.height > 0u && threadgroupsPerGrid.depth > 0u &&
        _nvDevice.hwInfo && _nvDevice.hwInfo->sm >= 75u &&
        _pipeline && _pipeline.nvConvKind != 0u &&
        NVMTLTensorConvTryDispatch(self, threadgroupsPerGrid, threadsPerThreadgroup)) {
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
    indirectBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(indirectBuffer));
    if (!indirectBuffer ||
        !validIndirectRange(indirectBuffer, indirectBufferOffset, sizeof(MTLDispatchThreadgroupsIndirectArguments))) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_cmdBuf trackResource:indirectBuffer access:kNVMTLResAccessRead];
    const uint64_t indVa = resolveBufferGpuVa(indirectBuffer, indirectBufferOffset);
    [self nvDispatchThreadgroupsWithIndirectBufferVa:indVa threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)nvDispatchThreadgroupsWithIndirectBufferVa:(uint64_t)indVa
                             threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_invalidBindings) {
        return;
    }
    const uint32_t totalTgThreads =
        nvair_workgroup_threads(threadsPerThreadgroup.width, threadsPerThreadgroup.height, threadsPerThreadgroup.depth);
    if (!_pipeline || !totalTgThreads || !indVa) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    id indRes = [_nvDevice resolveResourceForGpuVa:indVa outOffset:nullptr outRemainingLength:nullptr];
    if (indRes) {
        [_cmdBuf trackResource:indRes access:kNVMTLResAccessRead];
    }
    uint32_t qmdOff[3] {};
    uint32_t qmdSz[3] {};
    const NVAirShaderResult *prepRes = [_nvDevice builtinIndirectDispatchPrepResult];
    NVMTLShaderCodeSlice prepSlice = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_INDIRECT_DISPATCH_PREP_CS];
    if (!prepRes ||
        !prepSlice.valid ||
        !nvair_qmd_dispatch_size_layout(_nvDevice.airCompiler, qmdOff, qmdSz)) {
        [_cmdBuf markComputePipelineError];
        return;
    }
    [_cmdBuf trackResource:prepSlice.backingBuffer access:kNVMTLResAccessRead];
    uint8_t reqIndBufAlign = 0u;
    {
        const NVMTLComputeBindingSummary *baseSum = _pipeline.bindingSummary;
        const uint32_t allBufMask = _boundBufMask | _rawVaBufMask;
        uint32_t cm = (baseSum && baseSum->numBindings > 0u)
                          ? (allBufMask & baseSum->activeBufMask & ~baseSum->hwCbufOnlySlotMask)
                          : allBufMask;
        while (cm != 0u) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctz(cm));
            cm &= cm - 1u;
            const uint64_t va = _cbuf.buffers[i];
            if ((va & 15ull) != 0ull) {
                const uint8_t a = ((va & 3ull) != 0ull) ? 1u : 4u;
                if (reqIndBufAlign == 0u || a < reqIndBufAlign) {
                    reqIndBufAlign = a;
                }
            }
        }
    }
    const BOOL needIndDisableUnwrittenRo = [self computeHasUnwrittenRoOverlap:_pipeline.bindingSummary];
    NVMTLShaderCodeSlice targetSlice {};
    NVMTLBuffer *targetShBuf = nil;
    const NVMTLComputeBindingSummary *summary = nullptr;
    const NVAirShaderResult *res = [_pipeline airResultForThreadsPerGroup:threadsPerThreadgroup
                                                               nonuniform:NO
                                                                  partial:NO
                                                           maxBufferAlign:reqIndBufAlign
                                                       disableUnwrittenRo:needIndDisableUnwrittenRo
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
        id<MTLTexture> tex = _csTexObjs[i];
        if (!tex) {
            continue;
        }
        [_cmdBuf trackResource:tex access:kNVMTLResAccessReadWrite];
        if ([tex isKindOfClass:[NVMTLTexture class]]) {
            NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(tex);
            NVMTLTexture *root = nvTex.rootTexture;
            if (root && root.subRectShadowTex) {
                [_cmdBuf retainDriverObject:root];
                uint32_t curSeed = 0u;
                if (subRectIOSurfaceNeedsPull(_cmdBuf, root, &curSeed)) {
                    NVMTLPushBuf *pullPb = [_cmdBuf ensurePushSpaceDwords:96u];
                    emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, root, false);
                    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
                    nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pullPb, false, true, true, false);
                    markSubRectIOSurfaceSynced(_cmdBuf, root, curSeed);
                }
                if (!_subRectWritebacks) {
                    _subRectWritebacks = [[NSMutableArray alloc] initWithCapacity:4];
                }
                if (![_subRectWritebacks containsObject:root]) {
                    [_subRectWritebacks addObject:root];
                }
                markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
            } else if (root && root.surfaceRef) {
                [_cmdBuf invalidateSubRectBackingForRoot:root];
            }
            if (root && isXrPixelFormat(nvTex.pixelFormat)) {
                root.xrShadowValid = NO;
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
                                 smemCursor,
                                 _cbufDirty)) {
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
    _cbufDirty = true;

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
        id<MTLTexture> tex = _csTexObjs[i];
        if (!tex) {
            continue;
        }
        [_cmdBuf trackResource:tex access:kNVMTLResAccessReadWrite];
        if ([tex isKindOfClass:[NVMTLTexture class]]) {
            NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(tex);
            NVMTLTexture *root = nvTex.rootTexture;
            if (root && root.subRectShadowTex) {
                [_cmdBuf retainDriverObject:root];
                uint32_t curSeed = 0u;
                if (subRectIOSurfaceNeedsPull(_cmdBuf, root, &curSeed)) {
                    NVMTLPushBuf *pullPb = [_cmdBuf ensurePushSpaceDwords:96u];
                    emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pullPb, root, false);
                    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pullPb);
                    nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, pullPb, false, true, true, false);
                    markSubRectIOSurfaceSynced(_cmdBuf, root, curSeed);
                }
                if (!_subRectWritebacks) {
                    _subRectWritebacks = [[NSMutableArray alloc] initWithCapacity:4];
                }
                if (![_subRectWritebacks containsObject:root]) {
                    [_subRectWritebacks addObject:root];
                }
                markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
            } else if (root && root.surfaceRef) {
                [_cmdBuf invalidateSubRectBackingForRoot:root];
            }
            if (root && isXrPixelFormat(nvTex.pixelFormat)) {
                root.xrShadowValid = NO;
            }
        }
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
    id unwrappedSb = nvmtlUnwrapProxy(sampleBuffer);
    if (!unwrappedSb || ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
    if (sampleIndex >= csb.sampleCount || csb.backingGpuVa == 0u || csb.isStatistic) {
        return;
    }
    [_cmdBuf trackResource:csb];
    uint64_t reportVa = csb.backingGpuVa + static_cast<uint64_t>(sampleIndex) * 16ull;
    nvmtl_emit_timestamp_compute(
        _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], reportVa, barrier ? true : false);
}

- (void)nvApplyRawBufferVa:(uint64_t)gpuVa length:(uint32_t)len atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint64_t resolvedOff = 0u;
    uint64_t resolvedRem = 0u;
    id resolvedRes = gpuVa ? [_nvDevice resolveResourceForGpuVa:gpuVa outOffset:&resolvedOff outRemainingLength:&resolvedRem]
                           : nil;
    [self nvApplyResolvedBufferVa:gpuVa
                 resolvedResource:resolvedRes
                   resolvedOffset:resolvedOff
                resolvedRemaining:resolvedRem
                           length:len
                          atIndex:index];
}

- (void)nvApplyResolvedBufferVa:(uint64_t)gpuVa
               resolvedResource:(nullable id)resolvedRes
                 resolvedOffset:(uint64_t)resolvedOff
              resolvedRemaining:(uint64_t)resolvedRem
                         length:(uint32_t)len
                        atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    if (index == NVAIR_CL_DISPATCH_SLOT) {
        _clDispatchInlineValid = false;
    }
    if (index == 23u) {
        _nvcKPLen = 0u;
    } else if (index == 29u) {
        _nvcCPLen = 0u;
    }
    static Class sClsBuf = [NVMTLBuffer class];

    if (resolvedRes && [resolvedRes isKindOfClass:sClsBuf]) {
        NVMTLBuffer *buf = static_cast<NVMTLBuffer *>(resolvedRes);
        _csBufObjs[index] = static_cast<id<MTLBuffer>>(buf);
        _csBufOffsets[index] = static_cast<NSUInteger>(resolvedOff);
        _boundBufMask |= (1u << index);
        _rawVaBufMask |= (1u << index);
    } else {
        _csBufObjs[index] = nil;
        _csBufOffsets[index] = 0u;
        _boundBufMask &= ~(1u << index);
        if (gpuVa != 0u) {
            _rawVaBufMask |= (1u << index);
            if (resolvedRes) {
                // Resolved to a live NVMTLHeap backing a raw heap GPUVA.
                [_cmdBuf trackResource:resolvedRes access:kNVMTLResAccessReadWrite];
            }
        } else {
            _rawVaBufMask &= ~(1u << index);
        }
    }

    _csBufBaseVa[index] = gpuVa;
    uint32_t effLen = 0u;
    if (gpuVa != 0u) {
        if (len > 0u) {
            const uint64_t clamped = (resolvedRem > 0u && len > resolvedRem) ? resolvedRem : static_cast<uint64_t>(len);
            effLen = (clamped > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(clamped);
        } else if (resolvedRem > 0u) {
            effLen = (resolvedRem > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(resolvedRem);
        } else {
            effLen = 0x10000000u;
        }
    }
    _csBufLen[index] = effLen;
    const uint64_t va = gpuVa ? gpuVa : _nvDevice.zeroPageGpuVa;
    if (_cbuf.buffers[index] != va || _cbuf.buffer_sizes[index] != effLen) {
        _cbuf.buffers[index] = va;
        _cbuf.buffer_sizes[index] = effLen;
        _dirtyBufSlotsMask |= (1u << index);
        _cbufDirty = true;
    }
    // Only mark _hasRawVaBinds (conservative hazard fallback) when the VA did not resolve to a concrete NVMTLBuffer.
    if (gpuVa != 0u && !_csBufObjs[index]) {
        _hasRawVaBinds = true;
    }
}

- (void)nvApplyRawTextureHandle:(uint32_t)ticHandle atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    NVMTLTexture *resolvedTex = (ticHandle != 0u && _nvDevice) ? [_nvDevice resolveTextureForTicHandle:ticHandle] : nil;
    if (resolvedTex != nil) {
        [self setTexture:static_cast<id<MTLTexture>>(resolvedTex) atIndex:index];
        return;
    }
    _csTexObjs[index] = nil;
    _boundTexMask[index >> 6] &= ~(1ull << (index & 63u));
    if (_cbuf.textures[index] != ticHandle) {
        _cbuf.textures[index] = ticHandle;
        _cbufDirty = true;
    }
    if (ticHandle != 0u) {
        _hasRawVaBinds = true;
    }
}

- (void)nvApplyRawSamplerHandle:(uint32_t)tscHandle atIndex:(NSUInteger)index {
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    if (_cbuf.samplers[index] != tscHandle) {
        _cbuf.samplers[index] = tscHandle;
        _cbufDirty = true;
    }
}

- (void)nvSampleTimestampAtVa:(uint64_t)reportVa backingRes:(nullable id)res barrier:(BOOL)barrier {
    if (reportVa == 0u) {
        return;
    }
    if (res) {
        [_cmdBuf trackResource:res access:kNVMTLResAccessWrite];
    }
    nvmtl_emit_timestamp_compute(
        _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], reportVa, barrier ? true : false);
}

- (void)nvBarrierWithFullFlush {
    nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:24u], true, true, true, true);
    [self resetHazardTracking];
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
    if (_subRectWritebacks.count > 0u) {
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:24u], true, true, false, false);
        for (NVMTLTexture *root in _subRectWritebacks) {
            [_cmdBuf trackResource:root access:kNVMTLResAccessWrite];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:64u], root, true);
            markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
        }
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:24u]);
        [_subRectWritebacks removeAllObjects];
        _subRectWritebacks = nil;
    }
    for (uint32_t mask = _boundBufMask; mask != 0u; mask &= mask - 1u) {
        _csBufObjs[__builtin_ctz(mask)] = nil;
    }
    _boundBufMask = 0u;
    _rawVaBufMask = 0u;
    _clDispatchInlineValid = false;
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
    [_cmdBuf didEndCommandEncoder];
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

struct NVMTLBlitVaRange {
    uint64_t start;
    uint64_t end;
};

@implementation NVMTLBlitCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice *_nvDevice;
    NVMTLBlitLastEngine _lastEngine;
    NSMutableArray *_sampleBufRefs;
    std::vector<NVMTLEndSampleOp> _endSampleOps;
    NVMTLBlitVaRange _copyWritten[16];
    uint32_t _copyWrittenCount;
    BOOL _copyUnknownWrite;
    NVMTLBlitVaRange _copyRead[16];
    uint32_t _copyReadCount;
    BOOL _copyUnknownRead;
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
    _copyWrittenCount = 0u;
    _copyUnknownWrite = NO;
    _copyReadCount = 0u;
    _copyUnknownRead = NO;
    if (descriptor && [commandBuffer.nvDevice hasCounterSampleBuffers] &&
        [descriptor respondsToSelector:@selector(sampleBufferAttachments)]) {
        MTLBlitPassSampleBufferAttachmentDescriptorArray *sba = descriptor.sampleBufferAttachments;
        for (NSUInteger i = 0u; i < 4u; ++i) {
            MTLBlitPassSampleBufferAttachmentDescriptor *sa = sba[i];
            id unwrappedSb = sa ? nvmtlUnwrapProxy(sa.sampleBuffer) : nil;
            if (!unwrappedSb || ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
                continue;
            }
            NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
            if (csb.isStatistic) {
                continue;
            }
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

- (void)prepareForCopyOpOnPushBuf:(NVMTLPushBuf *)pb {
    if (_lastEngine == NVMTLBlitLastEngine::Copy) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, pb, false);
    }
    _copyWrittenCount = 0u;
    _copyUnknownWrite = YES;
    _copyReadCount = 0u;
    _copyUnknownRead = YES;
}

- (void)prepareForDisjointCopyOpOnPushBuf:(NVMTLPushBuf *)pb
                                    srcVa:(uint64_t)srcVa
                                    dstVa:(uint64_t)dstVa
                                    bytes:(uint64_t)bytes {
    const uint64_t srcEnd = (srcVa && bytes <= UINT64_MAX - srcVa) ? (srcVa + bytes) : UINT64_MAX;
    const uint64_t dstEnd = (dstVa && bytes <= UINT64_MAX - dstVa) ? (dstVa + bytes) : UINT64_MAX;
    if (_lastEngine == NVMTLBlitLastEngine::Copy) {
        bool hazard = (_copyUnknownWrite != NO) || (_copyWrittenCount >= 16u) ||
                      (dstVa != 0u && (_copyUnknownRead != NO || _copyReadCount >= 16u));
        for (uint32_t i = 0u; !hazard && i < _copyWrittenCount; ++i) {
            const uint64_t ws = _copyWritten[i].start;
            const uint64_t we = _copyWritten[i].end;
            if ((srcVa && srcVa < we && srcEnd > ws) || (dstVa && dstVa < we && dstEnd > ws)) {
                hazard = true;
            }
        }
        for (uint32_t i = 0u; !hazard && dstVa != 0u && i < _copyReadCount; ++i) {
            const uint64_t rs = _copyRead[i].start;
            const uint64_t re = _copyRead[i].end;
            if (dstVa < re && dstEnd > rs) {
                hazard = true;
            }
        }
        if (hazard) {
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            _copyWrittenCount = 0u;
            _copyUnknownWrite = NO;
            _copyReadCount = 0u;
            _copyUnknownRead = NO;
        }
    } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
        _copyWrittenCount = 0u;
        _copyUnknownWrite = NO;
        _copyReadCount = 0u;
        _copyUnknownRead = NO;
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, pb, false);
        _copyWrittenCount = 0u;
        _copyUnknownWrite = NO;
        _copyReadCount = 0u;
        _copyUnknownRead = NO;
    }
    if (_copyWrittenCount < 16u && dstVa != 0u) {
        _copyWritten[_copyWrittenCount++] = {dstVa, dstEnd};
    } else {
        _copyUnknownWrite = YES;
    }
    if (srcVa != 0u) {
        if (_copyReadCount < 16u) {
            _copyRead[_copyReadCount++] = {srcVa, srcEnd};
        } else {
            _copyUnknownRead = YES;
        }
    }
}

- (void)prepareForComputeOpOnPushBuf:(NVMTLPushBuf *)pb {
    [_cmdBuf markUsedComputeEngine];
    if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Copy) {
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
        nvmtl_emit_compute_barrier(_nvDevice.hwInfo, pb);
    } else if (_lastEngine == NVMTLBlitLastEngine::Graphics) {
        nvmtl_emit_render_to_compute_barrier(_nvDevice.hwInfo, pb, false);
    }
    _copyWrittenCount = 0u;
    _copyUnknownWrite = NO;
    _copyReadCount = 0u;
    _copyUnknownRead = NO;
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
    sourceBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(sourceBuffer));
    destinationBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(destinationBuffer));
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
    [self prepareForDisjointCopyOpOnPushBuf:pb srcVa:srcVa dstVa:dstVa bytes:sz64];
    nvmtl_emit_copy_buffer(_nvDevice.hwInfo, pb, srcVa, dstVa, sz64);
    _lastEngine = NVMTLBlitLastEngine::Copy;
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    buffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(buffer));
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
    [self prepareForDisjointCopyOpOnPushBuf:pb srcVa:0ull dstVa:dstVa bytes:sz64];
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
    sourceBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(sourceBuffer));
    destinationTexture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(destinationTexture));
    if (![destinationTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    [_cmdBuf trackResource:sourceBuffer access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:destinationTexture access:kNVMTLResAccessWrite];
    NVMTLTexture *dstTex = static_cast<NVMTLTexture *>(destinationTexture);
    [_cmdBuf invalidateRtSnapshotsForTexture:dstTex];
    // RG8Unorm_sRGB (31) is backed by 4B/px R8G8B8A8_SRGB; stage caller's 2B/px buffer via RG8Unorm.
    if (static_cast<uint64_t>(dstTex.pixelFormat) == 31u && dstTex.hwLayout &&
        dstTex.hwLayout->dim == NVMTL_TEX_DIM_2D && sourceSize.width > 0u && sourceSize.height > 0u) {
        const uint32_t copyW = static_cast<uint32_t>(sourceSize.width);
        const uint32_t copyH = static_cast<uint32_t>(sourceSize.height);
        NVMTLTexture *staging = allocUncompressedStaging2D(_nvDevice, _cmdBuf, 30u /* RG8Unorm */, copyW, copyH);
        if (staging) {
            const uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
            const uint32_t dstLvl = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
            const uint32_t dstBaseSlice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
            for (uint32_t z = 0u; z < totalSlices; ++z) {
                NVMTLCopySurface s {};
                s.is_buffer = true;
                s.gpu_va = resolveBufferGpuVa(sourceBuffer, sourceOffset) +
                           static_cast<uint64_t>(z) * static_cast<uint64_t>(sourceBytesPerImage);
                s.row_stride_bytes = static_cast<uint32_t>(sourceBytesPerRow);
                s.image_stride_bytes = static_cast<uint32_t>(sourceBytesPerImage);
                s.aspect = toHwCopyAspect(options);
                NVMTLCopySurface d {};
                d.is_buffer = false;
                d.gpu_va = staging.textureGpuVa;
                d.layout = staging.hwLayout;
                d.aspect = s.aspect;
                NVMTLPushBuf *cPb = [_cmdBuf ensurePushSpaceDwords:96u];
                if (z == 0u) {
                    [self prepareForCopyOpOnPushBuf:cPb];
                }
                nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, copyW, copyH, 1u);
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, cPb);
                emitSubRectPointCopyPass(_nvDevice,
                                         _cmdBuf,
                                         staging,
                                         0u,
                                         0u,
                                         0u,
                                         0u,
                                         dstTex,
                                         dstLvl,
                                         dstBaseSlice + z,
                                         static_cast<uint32_t>(destinationOrigin.x),
                                         static_cast<uint32_t>(destinationOrigin.y),
                                         copyW,
                                         copyH);
                nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], false);
            }
            if (dstTex.rootTexture.subRectShadowTex) {
                NVMTLTexture *root = dstTex.rootTexture;
                NVMTLPushBuf *wbPb = [_cmdBuf ensurePushSpaceDwords:96u];
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
                emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, root, true);
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
                markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
            } else if (dstTex.rootTexture.surfaceRef) {
                [_cmdBuf invalidateSubRectBackingForRoot:dstTex.rootTexture];
            }
            _lastEngine = NVMTLBlitLastEngine::Graphics;
            return;
        }
    }
    if (_nvDevice.hwInfo->sm < 100u && dstTex.isCompressedVram && dstTex.hwLayout &&
        sourceSize.width > 0u && sourceSize.height > 0u) {
        const uint64_t linearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(dstTex.pixelFormat));
        NVMTLFormatInfo cfi {};
        const bool haveFmt = nvmtl_format_lookup_for_device(_nvDevice.hwInfo, linearFmt, &cfi);
        if (!haveFmt || (!cfi.is_depth && !cfi.is_stencil)) {
            bool ok = false;
            if (haveFmt && dstTex.hwLayout->dim == NVMTL_TEX_DIM_2D && dstTex.sampleCount <= 1u &&
                !cfi.is_compressed && cfi.rt_format != 0u) {
                const uint32_t copyW = static_cast<uint32_t>(sourceSize.width);
                const uint32_t copyH = static_cast<uint32_t>(sourceSize.height);
                NVMTLTexture *staging = allocUncompressedStaging2D(_nvDevice, _cmdBuf, linearFmt, copyW, copyH);
                if (staging) {
                    if (dstTex.rootTexture.subRectShadowTex) {
                        NVMTLTexture *dstRoot = dstTex.rootTexture;
                        const bool fullCover = (destinationOrigin.x == 0u && destinationOrigin.y == 0u &&
                                                sourceSize.width >= dstTex.hwLayout->width &&
                                                sourceSize.height >= dstTex.hwLayout->height);
                        uint32_t curSeed = 0u;
                        if (!fullCover && subRectIOSurfaceNeedsPull(_cmdBuf, dstRoot, &curSeed)) {
                            NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
                            [self prepareForCopyOpOnPushBuf:pPb];
                            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, dstRoot, false);
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
                            _lastEngine = NVMTLBlitLastEngine::Copy;
                            markSubRectIOSurfaceSynced(_cmdBuf, dstRoot, curSeed);
                        }
                    }
                    const uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
                    const uint64_t sliceBytes =
                        sourceBytesPerImage ? static_cast<uint64_t>(sourceBytesPerImage)
                                            : static_cast<uint64_t>(sourceBytesPerRow) * static_cast<uint64_t>(copyH);
                    [_cmdBuf addBlitBytes:sliceBytes * static_cast<uint64_t>(totalSlices)];
                    const uint32_t dstLvl = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
                    const uint32_t dstBaseSlice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
                    ok = true;
                    for (uint32_t z = 0u; z < totalSlices && ok; ++z) {
                        NVMTLCopySurface s {};
                        s.is_buffer = true;
                        s.gpu_va = resolveBufferGpuVa(sourceBuffer, sourceOffset) +
                                   static_cast<uint64_t>(z) * static_cast<uint64_t>(sourceBytesPerImage);
                        s.row_stride_bytes = static_cast<uint32_t>(sourceBytesPerRow);
                        s.image_stride_bytes = static_cast<uint32_t>(sourceBytesPerImage);
                        s.aspect = toHwCopyAspect(options);

                        NVMTLCopySurface d {};
                        d.is_buffer = false;
                        d.gpu_va = staging.textureGpuVa;
                        d.layout = staging.hwLayout;
                        d.aspect = s.aspect;

                        NVMTLPushBuf *cPb = [_cmdBuf ensurePushSpaceDwords:96u];
                        if (z == 0u) {
                            [self prepareForCopyOpOnPushBuf:cPb];
                        }
                        nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, copyW, copyH, 1u);
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, cPb);
                        ok = emitSubRectPointCopyPass(_nvDevice,
                                                      _cmdBuf,
                                                      staging,
                                                      0u,
                                                      0u,
                                                      0u,
                                                      0u,
                                                      dstTex,
                                                      dstLvl,
                                                      dstBaseSlice + z,
                                                      static_cast<uint32_t>(destinationOrigin.x),
                                                      static_cast<uint32_t>(destinationOrigin.y),
                                                      copyW,
                                                      copyH);
                        nvmtl_emit_render_to_copy_barrier(
                            _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], false);
                    }
                    if (ok) {
                        if (dstTex.rootTexture.subRectShadowTex) {
                            NVMTLTexture *root = dstTex.rootTexture;
                            NVMTLPushBuf *wbPb = [_cmdBuf ensurePushSpaceDwords:96u];
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
                            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, root, true);
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
                            markSubRectIOSurfaceSynced(
                                _cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
                        } else if (dstTex.rootTexture.surfaceRef) {
                            [_cmdBuf invalidateSubRectBackingForRoot:dstTex.rootTexture];
                        }
                        _lastEngine = NVMTLBlitLastEngine::Graphics;
                    }
                }
            }
            if (!ok) {
                // Never fall through to raw Copy Engine on SM < 100 compressed color (would corrupt CBC metadata).
                [_cmdBuf markPushBufferError];
            }
            return;
        }
    }
    if (dstTex.rootTexture.subRectShadowTex) {
        NVMTLTexture *dstRoot = dstTex.rootTexture;
        const bool fullCover = (destinationOrigin.x == 0u && destinationOrigin.y == 0u &&
                                dstTex.hwLayout &&
                                sourceSize.width >= dstTex.hwLayout->width &&
                                sourceSize.height >= dstTex.hwLayout->height);
        uint32_t curSeed = 0u;
        if (!fullCover && subRectIOSurfaceNeedsPull(_cmdBuf, dstRoot, &curSeed)) {
            NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
            [self prepareForCopyOpOnPushBuf:pPb];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, dstRoot, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
            _lastEngine = NVMTLBlitLastEngine::Copy;
            markSubRectIOSurfaceSynced(_cmdBuf, dstRoot, curSeed);
        }
    }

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
    uint32_t doneSlices = 0u;
    while (doneSlices < totalSlices) {
        uint32_t batch = totalSlices - doneSlices;
        if (batch > 256u) {
            batch = 256u;
        }
        NVMTLCopySurface s = src;
        NVMTLCopySurface d = dst;
        s.gpu_va += static_cast<uint64_t>(doneSlices) * s.image_stride_bytes;
        if (dstTex.hwLayout && dstTex.hwLayout->dim == NVMTL_TEX_DIM_3D) {
            d.z += doneSlices;
        } else {
            d.slice += doneSlices;
        }
        NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:static_cast<size_t>(batch) * 40u + 24u];
        if (doneSlices == 0u) {
            [self prepareForCopyOpOnPushBuf:pb];
        }
        nvmtl_emit_copy_texture(_nvDevice.hwInfo,
                                pb,
                                &s,
                                &d,
                                static_cast<uint32_t>(sourceSize.width),
                                static_cast<uint32_t>(sourceSize.height),
                                batch);
        _lastEngine = NVMTLBlitLastEngine::Copy;
        doneSlices += batch;
    }
    if (dstTex.rootTexture.subRectShadowTex) {
        NVMTLTexture *root = dstTex.rootTexture;
        NVMTLPushBuf *wbPb = [_cmdBuf ensurePushSpaceDwords:96u];
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, root, true);
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
        markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
    } else if (dstTex.rootTexture.surfaceRef) {
        [_cmdBuf invalidateSubRectBackingForRoot:dstTex.rootTexture];
    }
    if (isXrPixelFormat(dstTex.pixelFormat)) {
        NVMTLTexture *xrShadow = [dstTex.rootTexture ensureXrFloatShadowTexture];
        if (xrShadow) {
            const uint32_t dstLvl = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
            const uint32_t dstBaseSlice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
            const uint32_t xrFlags = xrShaderFlagsForFormat(dstTex.pixelFormat);
            NVMTLPushBuf *xPb = [_cmdBuf ensurePushSpaceDwords:32u];
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, xPb);
            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, xPb, 0u, NVMTL_STAGE_BIT_FRAGMENT);
            for (uint32_t z = 0u; z < totalSlices; ++z) {
                emitXrConvertPass(_nvDevice,
                                  _cmdBuf,
                                  dstTex.rootTexture,
                                  dstLvl,
                                  dstBaseSlice + z,
                                  xrShadow,
                                  dstLvl,
                                  dstBaseSlice + z,
                                  false,
                                  xrFlags);
            }
            nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u]);
            dstTex.rootTexture.xrShadowValid = YES;
            _lastEngine = NVMTLBlitLastEngine::Graphics;
        }
    }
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
    sourceTexture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(sourceTexture));
    destinationBuffer = static_cast<id<MTLBuffer>>(nvmtlUnwrapProxy(destinationBuffer));
    if (![sourceTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    [_cmdBuf trackResource:sourceTexture access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:destinationBuffer access:kNVMTLResAccessWrite];
    NVMTLTexture *srcTex = static_cast<NVMTLTexture *>(sourceTexture);
    {
        NVMTLTexture *root = srcTex.rootTexture;
        uint32_t curSeed = 0u;
        if (subRectIOSurfaceNeedsPull(_cmdBuf, root, &curSeed)) {
            NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
            [self prepareForCopyOpOnPushBuf:pPb];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, root, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
            _lastEngine = NVMTLBlitLastEngine::Copy;
            markSubRectIOSurfaceSynced(_cmdBuf, root, curSeed);
        }
    }
    // RG8Unorm_sRGB (31) is backed by 4B/px R8G8B8A8_SRGB; pack to 2B/px RG8Unorm before buffer copy.
    if (static_cast<uint64_t>(srcTex.pixelFormat) == 31u && srcTex.hwLayout &&
        srcTex.hwLayout->dim == NVMTL_TEX_DIM_2D && sourceSize.width > 0u && sourceSize.height > 0u) {
        const uint32_t copyW = static_cast<uint32_t>(sourceSize.width);
        const uint32_t copyH = static_cast<uint32_t>(sourceSize.height);
        NVMTLTexture *staging = allocUncompressedStaging2D(_nvDevice, _cmdBuf, 30u /* RG8Unorm */, copyW, copyH);
        if (staging) {
            const uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
            if (_lastEngine == NVMTLBlitLastEngine::Copy) {
                NVMTLPushBuf *syncPb = [_cmdBuf ensurePushSpaceDwords:32u];
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
            } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
                nvmtl_emit_compute_barrier_scoped(
                    _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], true, true, true, false);
            }
            const uint32_t srcLvl = static_cast<uint32_t>(sourceLevel + srcTex.ticBaseLevel);
            const uint32_t srcBaseSlice = static_cast<uint32_t>(sourceSlice + srcTex.ticBaseSlice);
            for (uint32_t z = 0u; z < totalSlices; ++z) {
                emitSubRectPointCopyPass(_nvDevice,
                                         _cmdBuf,
                                         srcTex,
                                         srcLvl,
                                         srcBaseSlice + z,
                                         static_cast<uint32_t>(sourceOrigin.x),
                                         static_cast<uint32_t>(sourceOrigin.y),
                                         staging,
                                         0u,
                                         0u,
                                         0u,
                                         0u,
                                         copyW,
                                         copyH);
                NVMTLPushBuf *cPb = [_cmdBuf ensurePushSpaceDwords:96u];
                nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, cPb, false);
                NVMTLCopySurface s {};
                s.is_buffer = false;
                s.gpu_va = staging.textureGpuVa;
                s.layout = staging.hwLayout;
                s.aspect = toHwCopyAspect(options);
                NVMTLCopySurface d {};
                d.is_buffer = true;
                d.gpu_va = resolveBufferGpuVa(destinationBuffer, destinationOffset) +
                           static_cast<uint64_t>(z) * static_cast<uint64_t>(destinationBytesPerImage);
                d.row_stride_bytes = static_cast<uint32_t>(destinationBytesPerRow);
                d.image_stride_bytes = static_cast<uint32_t>(destinationBytesPerImage);
                d.aspect = s.aspect;
                nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, copyW, copyH, 1u);
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, cPb);
            }
            _lastEngine = NVMTLBlitLastEngine::Copy;
            return;
        }
    }
    if (_nvDevice.hwInfo->sm < 100u && srcTex.isCompressedVram && srcTex.hwLayout &&
        sourceSize.width > 0u && sourceSize.height > 0u) {
        const uint64_t linearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(srcTex.pixelFormat));
        NVMTLFormatInfo cfi {};
        const bool haveFmt = nvmtl_format_lookup_for_device(_nvDevice.hwInfo, linearFmt, &cfi);
        if (!haveFmt || (!cfi.is_depth && !cfi.is_stencil)) {
            bool ok = false;
            if (haveFmt && srcTex.hwLayout->dim == NVMTL_TEX_DIM_2D && srcTex.sampleCount <= 1u &&
                !cfi.is_compressed && cfi.rt_format != 0u) {
                const uint32_t copyW = static_cast<uint32_t>(sourceSize.width);
                const uint32_t copyH = static_cast<uint32_t>(sourceSize.height);
                NVMTLTexture *staging = allocUncompressedStaging2D(_nvDevice, _cmdBuf, linearFmt, copyW, copyH);
                if (staging) {
                    const uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
                    const uint64_t sliceBytes =
                        destinationBytesPerImage
                            ? static_cast<uint64_t>(destinationBytesPerImage)
                            : static_cast<uint64_t>(destinationBytesPerRow) * static_cast<uint64_t>(copyH);
                    [_cmdBuf addBlitBytes:sliceBytes * static_cast<uint64_t>(totalSlices)];
                    if (_lastEngine == NVMTLBlitLastEngine::Copy) {
                        NVMTLPushBuf *syncPb = [_cmdBuf ensurePushSpaceDwords:32u];
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
                    } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
                        nvmtl_emit_compute_barrier_scoped(
                            _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], true, true, true, false);
                    }
                    const uint32_t srcLvl = static_cast<uint32_t>(sourceLevel + srcTex.ticBaseLevel);
                    const uint32_t srcBaseSlice = static_cast<uint32_t>(sourceSlice + srcTex.ticBaseSlice);
                    ok = true;
                    for (uint32_t z = 0u; z < totalSlices && ok; ++z) {
                        ok = emitSubRectPointCopyPass(_nvDevice,
                                                      _cmdBuf,
                                                      srcTex,
                                                      srcLvl,
                                                      srcBaseSlice + z,
                                                      static_cast<uint32_t>(sourceOrigin.x),
                                                      static_cast<uint32_t>(sourceOrigin.y),
                                                      staging,
                                                      0u,
                                                      0u,
                                                      0u,
                                                      0u,
                                                      copyW,
                                                      copyH);
                        if (!ok) {
                            break;
                        }
                        NVMTLPushBuf *cPb = [_cmdBuf ensurePushSpaceDwords:96u];
                        nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, cPb, false);

                        NVMTLCopySurface s {};
                        s.is_buffer = false;
                        s.gpu_va = staging.textureGpuVa;
                        s.layout = staging.hwLayout;
                        s.aspect = toHwCopyAspect(options);

                        NVMTLCopySurface d {};
                        d.is_buffer = true;
                        d.gpu_va = resolveBufferGpuVa(destinationBuffer, destinationOffset) +
                                   static_cast<uint64_t>(z) * static_cast<uint64_t>(destinationBytesPerImage);
                        d.row_stride_bytes = static_cast<uint32_t>(destinationBytesPerRow);
                        d.image_stride_bytes = static_cast<uint32_t>(destinationBytesPerImage);
                        d.aspect = s.aspect;

                        nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, copyW, copyH, 1u);
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, cPb);
                    }
                    if (ok) {
                        _lastEngine = NVMTLBlitLastEngine::Copy;
                    }
                }
            }
            if (!ok) {
                [_cmdBuf markPushBufferError];
            }
            return;
        }
    }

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
    uint32_t doneSlices = 0u;
    while (doneSlices < totalSlices) {
        uint32_t batch = totalSlices - doneSlices;
        if (batch > 256u) {
            batch = 256u;
        }
        NVMTLCopySurface s = src;
        NVMTLCopySurface d = dst;
        if (srcTex.hwLayout && srcTex.hwLayout->dim == NVMTL_TEX_DIM_3D) {
            s.z += doneSlices;
        } else {
            s.slice += doneSlices;
        }
        d.gpu_va += static_cast<uint64_t>(doneSlices) * d.image_stride_bytes;
        NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:static_cast<size_t>(batch) * 40u + 24u];
        if (doneSlices == 0u) {
            [self prepareForCopyOpOnPushBuf:pb];
        }
        nvmtl_emit_copy_texture(_nvDevice.hwInfo,
                                pb,
                                &s,
                                &d,
                                static_cast<uint32_t>(sourceSize.width),
                                static_cast<uint32_t>(sourceSize.height),
                                batch);
        _lastEngine = NVMTLBlitLastEngine::Copy;
        doneSlices += batch;
    }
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
    sourceTexture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(sourceTexture));
    destinationTexture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(destinationTexture));
    if (![sourceTexture isKindOfClass:[NVMTLTexture class]] ||
        ![destinationTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    [_cmdBuf trackResource:sourceTexture access:kNVMTLResAccessRead];
    [_cmdBuf trackResource:destinationTexture access:kNVMTLResAccessWrite];
    NVMTLTexture *srcTex = static_cast<NVMTLTexture *>(sourceTexture);
    NVMTLTexture *dstTex = static_cast<NVMTLTexture *>(destinationTexture);
    [_cmdBuf invalidateRtSnapshotsForTexture:dstTex];
    if (_nvDevice.hwInfo->sm < 100u && (srcTex.isCompressedVram || dstTex.isCompressedVram) &&
        srcTex.hwLayout && dstTex.hwLayout && sourceSize.width > 0u && sourceSize.height > 0u) {
        const uint64_t srcLinearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(srcTex.pixelFormat));
        const uint64_t dstLinearFmt = stripSrgbMtlFormat(static_cast<uint64_t>(dstTex.pixelFormat));
        NVMTLFormatInfo sfi {}, dfi {};
        const bool haveSrc = nvmtl_format_lookup_for_device(_nvDevice.hwInfo, srcLinearFmt, &sfi);
        const bool haveDst = nvmtl_format_lookup_for_device(_nvDevice.hwInfo, dstLinearFmt, &dfi);
        const bool srcNeeds3dColor = srcTex.isCompressedVram && (!haveSrc || (!sfi.is_depth && !sfi.is_stencil));
        const bool dstNeeds3dColor = dstTex.isCompressedVram && (!haveDst || (!dfi.is_depth && !dfi.is_stencil));
        if (srcNeeds3dColor || dstNeeds3dColor) {
            bool handled = false;
            const bool canUse3d = haveSrc && haveDst &&
                                  srcTex.hwLayout->dim == NVMTL_TEX_DIM_2D && dstTex.hwLayout->dim == NVMTL_TEX_DIM_2D &&
                                  srcTex.sampleCount <= 1u && dstTex.sampleCount <= 1u &&
                                  !sfi.is_depth && !sfi.is_stencil && !sfi.is_compressed &&
                                  !dfi.is_depth && !dfi.is_stencil && !dfi.is_compressed;
            const uint32_t copyW = static_cast<uint32_t>(sourceSize.width);
            const uint32_t copyH = static_cast<uint32_t>(sourceSize.height);
            const uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
            const uint32_t srcLvl = static_cast<uint32_t>(sourceLevel + srcTex.ticBaseLevel);
            const uint32_t dstLvl = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
            const uint32_t srcBaseSlice = static_cast<uint32_t>(sourceSlice + srcTex.ticBaseSlice);
            const uint32_t dstBaseSlice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
            if (canUse3d) {
                const bool overlappingSelf = (texturesAliasSameBacking(srcTex, dstTex) && srcLvl == dstLvl &&
                                              srcBaseSlice < dstBaseSlice + totalSlices &&
                                              dstBaseSlice < srcBaseSlice + totalSlices);
                // Pull sub-rect IOSurface sources/destinations before 3D copy if needed.
                if (srcTex.rootTexture.subRectShadowTex) {
                    NVMTLTexture *srcRoot = srcTex.rootTexture;
                    uint32_t curSeed = 0u;
                    if (subRectIOSurfaceNeedsPull(_cmdBuf, srcRoot, &curSeed)) {
                        NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
                        [self prepareForCopyOpOnPushBuf:pPb];
                        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, srcRoot, false);
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
                        _lastEngine = NVMTLBlitLastEngine::Copy;
                        markSubRectIOSurfaceSynced(_cmdBuf, srcRoot, curSeed);
                    }
                }
                if (dstTex.rootTexture.subRectShadowTex) {
                    NVMTLTexture *dstRoot = dstTex.rootTexture;
                    const bool fullCover = (destinationOrigin.x == 0u && destinationOrigin.y == 0u &&
                                            copyW >= dstTex.hwLayout->width && copyH >= dstTex.hwLayout->height);
                    uint32_t curSeed = 0u;
                    if (!fullCover && subRectIOSurfaceNeedsPull(_cmdBuf, dstRoot, &curSeed)) {
                        NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
                        [self prepareForCopyOpOnPushBuf:pPb];
                        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, dstRoot, false);
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
                        _lastEngine = NVMTLBlitLastEngine::Copy;
                        markSubRectIOSurfaceSynced(_cmdBuf, dstRoot, curSeed);
                    }
                }
                if (_lastEngine == NVMTLBlitLastEngine::Copy) {
                    NVMTLPushBuf *syncPb = [_cmdBuf ensurePushSpaceDwords:32u];
                    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
                } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
                    nvmtl_emit_compute_barrier_scoped(
                        _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], true, true, true, false);
                }

                if (srcLinearFmt == dstLinearFmt && dfi.rt_format != 0u && !overlappingSelf) {
                    handled = true;
                    for (uint32_t z = 0u; z < totalSlices && handled; ++z) {
                        handled = emitSubRectPointCopyPass(_nvDevice,
                                                           _cmdBuf,
                                                           srcTex,
                                                           srcLvl,
                                                           srcBaseSlice + z,
                                                           static_cast<uint32_t>(sourceOrigin.x),
                                                           static_cast<uint32_t>(sourceOrigin.y),
                                                           dstTex,
                                                           dstLvl,
                                                           dstBaseSlice + z,
                                                           static_cast<uint32_t>(destinationOrigin.x),
                                                           static_cast<uint32_t>(destinationOrigin.y),
                                                           copyW,
                                                           copyH);
                    }
                    if (handled) {
                        nvmtl_emit_render_to_copy_barrier(
                            _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], false);
                        _lastEngine = NVMTLBlitLastEngine::Graphics;
                    }
                } else {
                    // Overlapping self-copy or cross-format same-bpp copy: stage through distinct uncompressed VRAM.
                    NVMTLTexture *stSrc = srcTex.isCompressedVram
                                              ? allocUncompressedStaging2D(_nvDevice, _cmdBuf, srcLinearFmt, copyW, copyH)
                                              : nil;
                    NVMTLTexture *stDst =
                        dstTex.isCompressedVram
                            ? allocUncompressedStaging2D(_nvDevice, _cmdBuf, dstLinearFmt, copyW, copyH, stSrc)
                            : nil;
                    if ((!srcTex.isCompressedVram || stSrc) && (!dstTex.isCompressedVram || stDst)) {
                        handled = true;
                        const bool reverseSlices = (overlappingSelf && srcBaseSlice < dstBaseSlice);
                        for (uint32_t zi = 0u; zi < totalSlices && handled; ++zi) {
                            const uint32_t z = reverseSlices ? (totalSlices - 1u - zi) : zi;
                            if (stSrc) {
                                handled = emitSubRectPointCopyPass(_nvDevice,
                                                                   _cmdBuf,
                                                                   srcTex,
                                                                   srcLvl,
                                                                   srcBaseSlice + z,
                                                                   static_cast<uint32_t>(sourceOrigin.x),
                                                                   static_cast<uint32_t>(sourceOrigin.y),
                                                                   stSrc,
                                                                   0u,
                                                                   0u,
                                                                   0u,
                                                                   0u,
                                                                   copyW,
                                                                   copyH);
                                if (!handled) {
                                    break;
                                }
                                nvmtl_emit_render_to_copy_barrier(
                                    _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], false);
                            }
                            NVMTLCopySurface s {};
                            s.is_buffer = false;
                            s.gpu_va = stSrc ? stSrc.textureGpuVa : srcTex.textureGpuVa;
                            s.layout = stSrc ? stSrc.hwLayout : srcTex.hwLayout;
                            s.mip_level = stSrc ? 0u : srcLvl;
                            s.slice = stSrc ? 0u : (srcBaseSlice + z);
                            s.x = stSrc ? 0u : static_cast<uint32_t>(sourceOrigin.x);
                            s.y = stSrc ? 0u : static_cast<uint32_t>(sourceOrigin.y);
                            s.aspect = toHwCopyAspect(options);

                            NVMTLCopySurface d {};
                            d.is_buffer = false;
                            d.gpu_va = stDst ? stDst.textureGpuVa : dstTex.textureGpuVa;
                            d.layout = stDst ? stDst.hwLayout : dstTex.hwLayout;
                            d.mip_level = stDst ? 0u : dstLvl;
                            d.slice = stDst ? 0u : (dstBaseSlice + z);
                            d.x = stDst ? 0u : static_cast<uint32_t>(destinationOrigin.x);
                            d.y = stDst ? 0u : static_cast<uint32_t>(destinationOrigin.y);
                            d.aspect = s.aspect;

                            NVMTLPushBuf *cPb = [_cmdBuf ensurePushSpaceDwords:96u];
                            nvmtl_emit_copy_texture(_nvDevice.hwInfo, cPb, &s, &d, copyW, copyH, 1u);
                            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, cPb);
                            if (stDst) {
                                handled = emitSubRectPointCopyPass(_nvDevice,
                                                                   _cmdBuf,
                                                                   stDst,
                                                                   0u,
                                                                   0u,
                                                                   0u,
                                                                   0u,
                                                                   dstTex,
                                                                   dstLvl,
                                                                   dstBaseSlice + z,
                                                                   static_cast<uint32_t>(destinationOrigin.x),
                                                                   static_cast<uint32_t>(destinationOrigin.y),
                                                                   copyW,
                                                                   copyH);
                                if (!handled) {
                                    break;
                                }
                                nvmtl_emit_render_to_copy_barrier(
                                    _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], false);
                            }
                        }
                        if (handled) {
                            _lastEngine = stDst ? NVMTLBlitLastEngine::Graphics : NVMTLBlitLastEngine::Copy;
                        }
                    }
                }
            }
            if (handled) {
                if (dstTex.rootTexture.subRectShadowTex) {
                    NVMTLTexture *dstRoot = dstTex.rootTexture;
                    NVMTLPushBuf *wbPb = [_cmdBuf ensurePushSpaceDwords:96u];
                    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
                    emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, dstRoot, true);
                    nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
                    markSubRectIOSurfaceSynced(
                        _cmdBuf, dstRoot, dstRoot.surfaceRef ? IOSurfaceGetSeed(dstRoot.surfaceRef) : 0u);
                } else if (dstTex.rootTexture.surfaceRef) {
                    [_cmdBuf invalidateSubRectBackingForRoot:dstTex.rootTexture];
                }
                if (isXrPixelFormat(dstTex.pixelFormat)) {
                    NVMTLTexture *xrShadow = [dstTex.rootTexture ensureXrFloatShadowTexture];
                    if (xrShadow) {
                        const uint32_t xrFlags = xrShaderFlagsForFormat(dstTex.pixelFormat);
                        NVMTLPushBuf *xPb = [_cmdBuf ensurePushSpaceDwords:32u];
                        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, xPb);
                        nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, xPb, 0u, NVMTL_STAGE_BIT_FRAGMENT);
                        for (uint32_t z = 0u; z < totalSlices; ++z) {
                            emitXrConvertPass(_nvDevice,
                                              _cmdBuf,
                                              dstTex.rootTexture,
                                              dstLvl,
                                              dstBaseSlice + z,
                                              xrShadow,
                                              dstLvl,
                                              dstBaseSlice + z,
                                              false,
                                              xrFlags);
                        }
                        nvmtl_emit_render_to_copy_barrier(
                            _nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u], false);
                        dstTex.rootTexture.xrShadowValid = YES;
                        _lastEngine = NVMTLBlitLastEngine::Graphics;
                    } else {
                        dstTex.rootTexture.xrShadowValid = NO;
                    }
                }
            } else {
                // Never fall through to raw Copy Engine on SM < 100 compressed color.
                [_cmdBuf markPushBufferError];
            }
            return;
        }
    }
    {
        NVMTLTexture *srcRoot = srcTex.rootTexture;
        uint32_t curSeed = 0u;
        if (subRectIOSurfaceNeedsPull(_cmdBuf, srcRoot, &curSeed)) {
            NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
            [self prepareForCopyOpOnPushBuf:pPb];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, srcRoot, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
            _lastEngine = NVMTLBlitLastEngine::Copy;
            markSubRectIOSurfaceSynced(_cmdBuf, srcRoot, curSeed);
        }
    }
    if (dstTex.rootTexture.subRectShadowTex) {
        NVMTLTexture *dstRoot = dstTex.rootTexture;
        const bool fullCover = (destinationOrigin.x == 0u && destinationOrigin.y == 0u &&
                                dstTex.hwLayout &&
                                sourceSize.width >= dstTex.hwLayout->width &&
                                sourceSize.height >= dstTex.hwLayout->height);
        uint32_t curSeed = 0u;
        if (!fullCover && subRectIOSurfaceNeedsPull(_cmdBuf, dstRoot, &curSeed)) {
            NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
            [self prepareForCopyOpOnPushBuf:pPb];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, dstRoot, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
            _lastEngine = NVMTLBlitLastEngine::Copy;
            markSubRectIOSurfaceSynced(_cmdBuf, dstRoot, curSeed);
        }
    }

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

    const size_t dwPerSlice = (srcTex.hwLayout && srcTex.hwLayout->has_separate_stencil) ? 80u : 40u;
    const uint32_t copyW = static_cast<uint32_t>(sourceSize.width);
    const uint32_t copyH = static_cast<uint32_t>(sourceSize.height);
    uint32_t totalSlices = static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u);
    const uint64_t estTexBytes = (srcTex.hwLayout && srcTex.hwLayout->size_bytes > 0u)
                                     ? srcTex.hwLayout->size_bytes
                                     : static_cast<uint64_t>(sourceSize.width) *
                                           static_cast<uint64_t>(sourceSize.height) *
                                           static_cast<uint64_t>(totalSlices) *
                                           4u;
    [_cmdBuf addBlitBytes:estTexBytes];

    const bool sameBacking = texturesAliasSameBacking(srcTex, dstTex);
    const bool srcIs3d = (srcTex.hwLayout && srcTex.hwLayout->dim == NVMTL_TEX_DIM_3D);
    const bool dstIs3d = (dstTex.hwLayout && dstTex.hwLayout->dim == NVMTL_TEX_DIM_3D);
    const uint32_t srcZBase = srcIs3d ? src.z : src.slice;
    const uint32_t dstZBase = dstIs3d ? dst.z : dst.slice;
    const bool zOverlaps = (srcZBase < dstZBase + totalSlices && dstZBase < srcZBase + totalSlices);
    const bool xyOverlaps = (src.x < dst.x + copyW && dst.x < src.x + copyW &&
                             src.y < dst.y + copyH && dst.y < src.y + copyH);
    const bool sameSliceXyOverlap =
        (sameBacking && src.mip_level == dst.mip_level && srcZBase == dstZBase && xyOverlaps &&
         (src.x != dst.x || src.y != dst.y));
    const bool crossSliceOverlap =
        (sameBacking && src.mip_level == dst.mip_level && srcZBase != dstZBase && zOverlaps && xyOverlaps);

    bool handledOverlap = false;
    if (sameSliceXyOverlap && copyW > 0u && copyH > 0u) {
        // Overlapping self-copy within the same slice (e.g. OpenGL glBlitFramebuffer /
        // glCopyTexSubImage2D vertical scroll in Chromium/Steam): Copy Engine scans top-to-bottom
        // and tiles in parallel, so an in-place overlapping copy repeats/clobbers rows.
        // Stage each slice through a temporary uncompressed VRAM texture with copy barriers.
        NVMTLTexture *staging = allocCopyStagingTexture(_nvDevice, _cmdBuf, srcTex, copyW, copyH);
        if (staging && staging.hwLayout && staging.textureGpuVa != 0u) {
            NVMTLCopySurface stSurf {};
            stSurf.is_buffer = false;
            stSurf.gpu_va = staging.textureGpuVa;
            stSurf.layout = staging.hwLayout;
            stSurf.mip_level = 0u;
            stSurf.slice = 0u;
            stSurf.x = 0u;
            stSurf.y = 0u;
            stSurf.z = 0u;
            stSurf.aspect = src.aspect;
            for (uint32_t zi = 0u; zi < totalSlices; ++zi) {
                NVMTLCopySurface s = src;
                NVMTLCopySurface d = dst;
                if (srcIs3d) {
                    s.z += zi;
                } else {
                    s.slice += zi;
                }
                if (dstIs3d) {
                    d.z += zi;
                } else {
                    d.slice += zi;
                }
                NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:(dwPerSlice * 2u + 64u)];
                if (zi == 0u) {
                    [self prepareForCopyOpOnPushBuf:pb];
                }
                nvmtl_emit_copy_texture(_nvDevice.hwInfo, pb, &s, &stSurf, copyW, copyH, 1u);
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
                nvmtl_emit_copy_texture(_nvDevice.hwInfo, pb, &stSurf, &d, copyW, copyH, 1u);
                nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
                _lastEngine = NVMTLBlitLastEngine::Copy;
            }
            handledOverlap = true;
        }
    } else if (crossSliceOverlap) {
        const bool reverseSlices = (srcZBase < dstZBase);
        for (uint32_t zi = 0u; zi < totalSlices; ++zi) {
            const uint32_t z = reverseSlices ? (totalSlices - 1u - zi) : zi;
            NVMTLCopySurface s = src;
            NVMTLCopySurface d = dst;
            if (srcIs3d) {
                s.z += z;
            } else {
                s.slice += z;
            }
            if (dstIs3d) {
                d.z += z;
            } else {
                d.slice += z;
            }
            NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:(dwPerSlice + 48u)];
            if (zi == 0u) {
                [self prepareForCopyOpOnPushBuf:pb];
            }
            nvmtl_emit_copy_texture(_nvDevice.hwInfo, pb, &s, &d, copyW, copyH, 1u);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pb);
            _lastEngine = NVMTLBlitLastEngine::Copy;
        }
        handledOverlap = true;
    }
    if (!handledOverlap) {
        uint32_t doneSlices = 0u;
        while (doneSlices < totalSlices) {
            uint32_t batch = totalSlices - doneSlices;
            if (batch > 128u) {
                batch = 128u;
            }
            NVMTLCopySurface s = src;
            NVMTLCopySurface d = dst;
            if (srcIs3d) {
                s.z += doneSlices;
            } else {
                s.slice += doneSlices;
            }
            if (dstIs3d) {
                d.z += doneSlices;
            } else {
                d.slice += doneSlices;
            }
            NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:static_cast<size_t>(batch) * dwPerSlice + 24u];
            if (doneSlices == 0u) {
                [self prepareForCopyOpOnPushBuf:pb];
            }
            nvmtl_emit_copy_texture(_nvDevice.hwInfo, pb, &s, &d, copyW, copyH, batch);
            _lastEngine = NVMTLBlitLastEngine::Copy;
            doneSlices += batch;
        }
    }
    if (dstTex.rootTexture.subRectShadowTex) {
        NVMTLTexture *dstRoot = dstTex.rootTexture;
        NVMTLPushBuf *wbPb = [_cmdBuf ensurePushSpaceDwords:96u];
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, dstRoot, true);
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
        markSubRectIOSurfaceSynced(_cmdBuf, dstRoot, dstRoot.surfaceRef ? IOSurfaceGetSeed(dstRoot.surfaceRef) : 0u);
    } else if (dstTex.rootTexture.surfaceRef) {
        [_cmdBuf invalidateSubRectBackingForRoot:dstTex.rootTexture];
    }
    if (isXrPixelFormat(dstTex.pixelFormat)) {
        NVMTLTexture *xrShadow = [dstTex.rootTexture ensureXrFloatShadowTexture];
        if (xrShadow) {
            const uint32_t dstLvl = static_cast<uint32_t>(destinationLevel + dstTex.ticBaseLevel);
            const uint32_t dstBaseSlice = static_cast<uint32_t>(destinationSlice + dstTex.ticBaseSlice);
            const uint32_t xrFlags = xrShaderFlagsForFormat(dstTex.pixelFormat);
            NVMTLPushBuf *xPb = [_cmdBuf ensurePushSpaceDwords:32u];
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, xPb);
            nvmtl_emit_render_stage_barrier(_nvDevice.hwInfo, xPb, 0u, NVMTL_STAGE_BIT_FRAGMENT);
            for (uint32_t z = 0u; z < totalSlices; ++z) {
                emitXrConvertPass(_nvDevice,
                                  _cmdBuf,
                                  dstTex.rootTexture,
                                  dstLvl,
                                  dstBaseSlice + z,
                                  xrShadow,
                                  dstLvl,
                                  dstBaseSlice + z,
                                  false,
                                  xrFlags);
            }
            nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:32u]);
            dstTex.rootTexture.xrShadowValid = YES;
            _lastEngine = NVMTLBlitLastEngine::Graphics;
        }
    }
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
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
    if (!texture || ![texture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }

    NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(texture);
    const NVMTLTextureLayout *layout = nvTex.hwLayout;
    const uint32_t viewLevelsCheck =
        nvTex.mipmapLevelCount ? static_cast<uint32_t>(nvTex.mipmapLevelCount) : (layout ? layout->mip_levels : 0u);
    if (!layout ||
        layout->mip_levels <= 1u ||
        viewLevelsCheck <= 1u ||
        layout->sample_count > 1u ||
        nvTex.textureGpuVa == 0u ||
        (layout->dim != NVMTL_TEX_DIM_2D && layout->dim != NVMTL_TEX_DIM_3D)) {
        return;
    }

    NVMTLFormatInfo fi {};
    if (!nvmtl_format_lookup(layout->mtl_pixel_format, &fi) ||
        fi.is_depth ||
        fi.is_stencil ||
        fi.is_compressed ||
        fi.is_integer) {
        return;
    }

    const BOOL is3D = (layout->dim == NVMTL_TEX_DIM_3D);
    NVMTLShaderCodeSlice vs = [_nvDevice builtinShaderSlice:NVAIR_BUILTIN_FULLSCREEN_VS];
    NVMTLShaderCodeSlice fs =
        [_nvDevice builtinShaderSlice:(is3D ? NVAIR_BUILTIN_MIPGEN_3D_FS : NVAIR_BUILTIN_MIPGEN_2D_FS)];
    uint32_t linearSampHandle = (_nvDevice.linearClampTscSlot & 0xfffu) << 20u;
    if (!vs.valid || !fs.valid || linearSampHandle == 0u) {
        return;
    }

    [_cmdBuf markUsedGraphicsEngine];
    [_cmdBuf trackResource:texture access:kNVMTLResAccessReadWrite];
    [_cmdBuf invalidateRtSnapshotsForTexture:nvTex];
    [nvTex markExplicitHigherMipWritten];

    {
        NVMTLTexture *root = nvTex.rootTexture;
        uint32_t curSeed = 0u;
        if (subRectIOSurfaceNeedsPull(_cmdBuf, root, &curSeed)) {
            NVMTLPushBuf *pPb = [_cmdBuf ensurePushSpaceDwords:96u];
            [self prepareForCopyOpOnPushBuf:pPb];
            emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, pPb, root, false);
            nvmtl_emit_copy_barrier(_nvDevice.hwInfo, pPb);
            _lastEngine = NVMTLBlitLastEngine::Copy;
            markSubRectIOSurfaceSynced(_cmdBuf, root, curSeed);
        }
    }

    bool needLevelBarrier = true;
    if (_lastEngine == NVMTLBlitLastEngine::Copy) {
        NVMTLPushBuf *syncPb = [_cmdBuf ensurePushSpaceDwords:24u];
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, syncPb);
        nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, syncPb, false);
        needLevelBarrier = false;
    } else if (_lastEngine == NVMTLBlitLastEngine::Compute) {
        NVMTLPushBuf *syncPb = [_cmdBuf ensurePushSpaceDwords:24u];
        nvmtl_emit_compute_barrier_scoped(_nvDevice.hwInfo, syncPb, true, true, false, false);
        nvmtl_emit_copy_to_render_barrier(_nvDevice.hwInfo, syncPb, false);
        needLevelBarrier = false;
    }

    const uint32_t baseLvl = static_cast<uint32_t>(nvTex.ticBaseLevel);
    const uint32_t baseSlice = static_cast<uint32_t>(nvTex.ticBaseSlice);
    const uint32_t viewLevels = nvTex.mipmapLevelCount ? static_cast<uint32_t>(nvTex.mipmapLevelCount) : layout->mip_levels;
    const uint32_t endLvl = (baseLvl + viewLevels <= layout->mip_levels) ? (baseLvl + viewLevels) : layout->mip_levels;
    const uint32_t mipFaces =
        (nvTex.textureType == MTLTextureTypeCube || nvTex.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    const uint32_t viewSlices =
        nvTex.arrayLength ? (static_cast<uint32_t>(nvTex.arrayLength) * mipFaces) : (layout->array_len ? layout->array_len : 1u);
    const uint32_t maxSlices = layout->array_len ? layout->array_len : 1u;
    const uint32_t endSlice = (baseSlice + viewSlices <= maxSlices) ? (baseSlice + viewSlices) : maxSlices;

    const bool fastMipBatch = !colorAttachmentNeedsLinearShadow(nvTex, false);
    const NVMTLDeviceInfo *hw = _nvDevice.hwInfo;
    bool mipStateEmitted = false;
    if (fastMipBatch) {
        [_cmdBuf trackResource:vs.backingBuffer access:kNVMTLResAccessRead];
        [_cmdBuf trackResource:fs.backingBuffer access:kNVMTLResAccessRead];
    }
    auto emitMipSlice = [&](uint32_t lvl, uint32_t slice, uint32_t dstW, uint32_t dstH,
                            uint32_t srcTic, uint32_t baseDraw0, bool &firstInLevel) {
        if (!fastMipBatch) {
            emitFullscreenBlitPass(
                _nvDevice, _cmdBuf, vs, fs, nvTex, lvl, slice, dstW, dstH, srcTic, linearSampHandle, baseDraw0);
            firstInLevel = false;
            needLevelBarrier = true;
            return;
        }
        NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:2048u];
        if (firstInLevel && needLevelBarrier) {
            nvmtl_emit_render_to_render_barrier(hw, pb, false);
        }
        NVMTLRenderPassDesc rp {};
        rp.render_width = dstW;
        rp.render_height = dstH;
        rp.layer_count = 1u;
        rp.sample_count = 1u;
        rp.color_count = 1u;
        rp.color[0].enabled = true;
        rp.color[0].is_compressed = nvTex.isCompressedVram ? true : false;
        rp.color[0].layout = layout;
        rp.color[0].gpu_va = nvTex.textureGpuVa;
        rp.color[0].mip_level = lvl;
        rp.color[0].base_slice = slice;
        rp.color[0].slice_count = 1u;
        rp.color[0].load_action = NVMTL_LOAD_DONT_CARE;
        nvmtl_emit_render_pass_begin(hw, pb, &rp);
        if (!mipStateEmitted) {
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
            pipe.color_count = 1u;
            pipe.blend[0].write_mask = 0xfu;
            nvmtl_emit_render_pipeline(hw, pb, &pipe);

            NVMTLRasterState rs {};
            rs.cull_mode = NVMTL_CULL_NONE;
            rs.front_face = NVMTL_WINDING_CW;
            rs.fill_mode = NVMTL_FILL_SOLID;
            rs.depth_clip = false;
            nvmtl_emit_raster_state(hw, pb, &rs);

            NVMTLDepthStencilStateHW ds {};
            ds.depth_compare = NVMTL_CMP_ALWAYS;
            nvmtl_emit_depth_stencil_state(hw, pb, &ds, 0u, 0u, false, false);
            for (uint32_t s = 1u; s < 16u; ++s) {
                nvmtl_emit_scissor_disable(hw, pb, s);
            }
            mipStateEmitted = true;
        }
        if (firstInLevel) {
            NVMTLViewport vp {0.0, 0.0, static_cast<double>(dstW), static_cast<double>(dstH), 0.0, 1.0};
            NVMTLScissorRect sc {0u, 0u, dstW, dstH};
            nvmtl_emit_viewport(hw, pb, 0u, &vp);
            nvmtl_emit_scissor(hw, pb, 0u, &sc);
            firstInLevel = false;
        }
        needLevelBarrier = true;
        NVMTLRootCbuf fsCb {};
        fsCb.textures[0] = srcTic;
        fsCb.samplers[0] = linearSampHandle;
        fsCb.base_draw[0] = baseDraw0;
        NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
        if (!cbSlab.valid || !cbSlab.cpuPtr) {
            [_cmdBuf markPushBufferError];
            return;
        }
        memcpy(cbSlab.cpuPtr, &fsCb, sizeof(fsCb));
        nvmtl_emit_bind_root_cbuf_graphics(hw, pb, cbSlab.gpuVa, NVMTL_STAGE_BIT_FRAGMENT);
        nvmtl_emit_draw_primitives(hw, pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u);
    };

    for (uint32_t lvl = baseLvl + 1u; lvl < endLvl; ++lvl) {
        uint32_t dstW = layout->width >> lvl;
        uint32_t dstH = layout->height >> lvl;
        if (dstW == 0u)
            dstW = 1u;
        if (dstH == 0u)
            dstH = 1u;
        bool firstInLevel = true;

        if (is3D) {
            uint32_t dstD = layout->depth >> lvl;
            if (dstD == 0u)
                dstD = 1u;

            NVMTLTextureViewDesc view {};
            view.mtl_pixel_format = layout->mtl_pixel_format;
            view.view_type = NVMTL_VIEW_3D;
            view.base_level = lvl - 1u;
            view.num_levels = 1u;
            view.base_array_layer = 0u;
            view.array_len = 1u;
            view.swizzle[0] = NVMTL_SWIZZLE_R;
            view.swizzle[1] = NVMTL_SWIZZLE_G;
            view.swizzle[2] = NVMTL_SWIZZLE_B;
            view.swizzle[3] = NVMTL_SWIZZLE_A;
            NVMTLTicDesc tic {};
            if (!nvmtl_texture_pack_tic(hw, layout, &view, nvTex.textureGpuVa, &tic)) {
                break;
            }
            uint32_t tmpTic = [_nvDevice allocTicSlotWithDescriptor:&tic];
            if (tmpTic == 0u) {
                break;
            }
            [_cmdBuf deferFreeTicSlot:tmpTic];

            for (uint32_t z = 0u; z < dstD; ++z) {
                float wCoord = (static_cast<float>(z) + 0.5f) / static_cast<float>(dstD);
                uint32_t wBits = 0u;
                memcpy(&wBits, &wCoord, sizeof(wBits));
                emitMipSlice(lvl, z, dstW, dstH, tmpTic, wBits, firstInLevel);
            }
        } else {
            for (uint32_t slice = baseSlice; slice < endSlice; ++slice) {
                NVMTLTextureViewDesc view {};
                view.mtl_pixel_format = layout->mtl_pixel_format;
                view.view_type = NVMTL_VIEW_2D;
                view.base_level = lvl - 1u;
                view.num_levels = 1u;
                view.base_array_layer = slice;
                view.array_len = 1u;
                view.swizzle[0] = NVMTL_SWIZZLE_R;
                view.swizzle[1] = NVMTL_SWIZZLE_G;
                view.swizzle[2] = NVMTL_SWIZZLE_B;
                view.swizzle[3] = NVMTL_SWIZZLE_A;
                NVMTLTicDesc tic {};
                if (!nvmtl_texture_pack_tic(hw, layout, &view, nvTex.textureGpuVa, &tic)) {
                    continue;
                }
                uint32_t tmpTic = [_nvDevice allocTicSlotWithDescriptor:&tic];
                if (tmpTic == 0u) {
                    continue;
                }
                [_cmdBuf deferFreeTicSlot:tmpTic];

                emitMipSlice(lvl, slice, dstW, dstH, tmpTic, 0u, firstInLevel);
            }
        }
    }
    if (isXrPixelFormat(nvTex.pixelFormat)) {
        nvTex.rootTexture.xrShadowValid = NO;
    }
    if (nvTex.rootTexture.subRectShadowTex) {
        NVMTLTexture *root = nvTex.rootTexture;
        NVMTLPushBuf *wbPb = [_cmdBuf ensurePushSpaceDwords:96u];
        nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, wbPb, false);
        emitSubRectIOSurfaceCopyOnPushBuf(_nvDevice.hwInfo, wbPb, root, true);
        nvmtl_emit_copy_barrier(_nvDevice.hwInfo, wbPb);
        markSubRectIOSurfaceSynced(_cmdBuf, root, root.surfaceRef ? IOSurfaceGetSeed(root.surfaceRef) : 0u);
        _lastEngine = NVMTLBlitLastEngine::Copy;
    } else {
        if (nvTex.rootTexture.surfaceRef) {
            [_cmdBuf invalidateSubRectBackingForRoot:nvTex.rootTexture];
        }
        _lastEngine = NVMTLBlitLastEngine::Graphics;
    }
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
    resource = static_cast<id<MTLResource>>(nvmtlUnwrapProxy(resource));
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
            const uint64_t off = buf.parentHeap ? static_cast<uint64_t>(buf.internalHeapOffset) : 0u;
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
                    root.backingBuffer.parentHeap ? static_cast<uint64_t>(root.backingBuffer.internalHeapOffset) : 0u;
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
    texture = static_cast<id<MTLTexture>>(nvmtlUnwrapProxy(texture));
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

    const uint32_t absLevel = static_cast<uint32_t>(level + tex.ticBaseLevel);
    const uint32_t absSlice = static_cast<uint32_t>(slice + tex.ticBaseSlice);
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
        baseOff = (root.backingBuffer.parentHeap ? static_cast<uint64_t>(root.backingBuffer.internalHeapOffset) : 0u) +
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
    id unwrappedSb = nvmtlUnwrapProxy(sampleBuffer);
    if (!unwrappedSb || ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
    if (sampleIndex >= csb.sampleCount || csb.backingGpuVa == 0u || csb.isStatistic) {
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
    id unwrappedSb = nvmtlUnwrapProxy(sampleBuffer);
    if (!unwrappedSb ||
        !destinationBuffer ||
        range.length == 0u ||
        ![unwrappedSb isKindOfClass:[NVMTLCounterSampleBuffer class]]) {
        return;
    }
    NVMTLCounterSampleBuffer *csb = static_cast<NVMTLCounterSampleBuffer *>(unwrappedSb);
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
    if (csb.isStatistic) {
        uint64_t srcVa = csb.backingGpuVa + static_cast<uint64_t>(range.location) * 128ull;
        uint64_t curDst = dstVa;
        NSUInteger rem = range.length;
        nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u]);
        while (rem > 0u) {
            const uint32_t chunk = (rem > 65535u) ? 65535u : static_cast<uint32_t>(rem);
            NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:128u];
            nvmtl_emit_resolve_statistics(_nvDevice.hwInfo, pb, srcVa, curDst, chunk);
            srcVa += static_cast<uint64_t>(chunk) * 128ull;
            curDst += static_cast<uint64_t>(chunk) * 64ull;
            rem -= chunk;
        }
    } else {
        uint64_t srcVa = csb.backingGpuVa + static_cast<uint64_t>(range.location) * 16ull;
        uint64_t curDst = dstVa;
        NSUInteger rem = range.length;
        nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u]);
        while (rem > 0u) {
            const uint32_t chunk = (rem > 65535u) ? 65535u : static_cast<uint32_t>(rem);
            NVMTLPushBuf *pb = [_cmdBuf ensurePushSpaceDwords:24u];
            nvmtl_emit_resolve_timestamps(_nvDevice.hwInfo, pb, srcVa, curDst, chunk);
            srcVa += static_cast<uint64_t>(chunk) * 16ull;
            curDst += static_cast<uint64_t>(chunk) * 8ull;
            rem -= chunk;
        }
    }
    _copyWrittenCount = 0u;
    _copyUnknownWrite = YES;
    _copyReadCount = 0u;
    _copyUnknownRead = YES;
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
        nvmtl_emit_render_to_copy_barrier(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], false);
    }
    for (const NVMTLEndSampleOp &op : _endSampleOps) {
        uint64_t va = op.sampleBuffer.backingGpuVa + static_cast<uint64_t>(op.sampleIndex) * 16ull;
        nvmtl_emit_timestamp_copy(_nvDevice.hwInfo, [_cmdBuf ensurePushSpaceDwords:16u], va, true);
    }
    _endSampleOps.clear();
    [super endEncoding];
    [_cmdBuf didEndCommandEncoder];
    [_sampleBufRefs removeAllObjects];
    _sampleBufRefs = nil;
    _cmdBuf = nil;
}

@end
