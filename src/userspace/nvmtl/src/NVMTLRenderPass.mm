//
// NVMTLRenderPass.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "NVMTLRenderPass.hpp"
#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <cmath>

@protocol NVMTLAttachmentArray
- (id)_descriptorAtIndex:(NSUInteger)index;
@end

static Class attachmentArrayClass(const char *name) {
    Class cls = objc_lookUpClass(name);
    SEL selector = @selector(_descriptorAtIndex:);
    if (![cls instancesRespondToSelector:selector])
        return Nil;
    Method method = class_getInstanceMethod(cls, selector);
    const char *type = method ? method_getTypeEncoding(method) : nullptr;
    // The public array superclass may supply an abstract implementation.
    return type && !strcmp(type, "@24@0:8Q16") && method != class_getInstanceMethod(class_getSuperclass(cls), selector)
               ? cls
               : Nil;
}

static bool readFlag(id object, SEL selector) {
    return [object respondsToSelector:selector] && reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(object, selector);
}

struct NVMTLSubresource {
    NVMTLTexture *texture;
    uint32_t level;
    uint32_t slice;
    uint32_t width;
    uint32_t height;

    bool select(id<MTLTexture> view, NSUInteger mip, NSUInteger arraySlice, NSUInteger depthPlane, uint32_t layers) {
        if (![view isKindOfClass:[NVMTLTexture class]] || mip >= view.mipmapLevelCount) {
            return false;
        }
        texture = static_cast<NVMTLTexture *>(view);
        const NVMTLTextureLayout *layout = texture.hwLayout;
        const uint32_t baseLevel = texture.ticBaseLevel;
        if (!layout ||
            !layout->width ||
            !layout->height ||
            !texture.textureGpuVa ||
            !layout->sample_count ||
            layout->sample_count != view.sampleCount ||
            baseLevel >= layout->mip_levels ||
            mip >= layout->mip_levels - baseLevel ||
            layout->mip_levels > NVMTL_MAX_MIP_LEVELS) {
            return false;
        }
        level = baseLevel + static_cast<uint32_t>(mip);
        const bool volume = view.textureType == MTLTextureType3D;
        const NSUInteger first = volume ? depthPlane : arraySlice;
        const NSUInteger count = volume ? std::max<NSUInteger>(1u, view.depth >> mip) : texture.ticSliceCount;
        const uint32_t available =
            layout->dim == NVMTL_TEX_DIM_3D ? std::max(1u, layout->depth >> level) : layout->array_len;
        const uint32_t baseSlice = texture.ticBaseSlice;
        if ((volume ? arraySlice : depthPlane) ||
            first >= count ||
            layers > count - first ||
            baseSlice >= available ||
            first >= available - baseSlice ||
            layers > available - baseSlice - first) {
            return false;
        }
        slice = baseSlice + static_cast<uint32_t>(first);
        width = std::max(1u, layout->width >> level);
        height = std::max(1u, layout->height >> level);
        return true;
    }

    void bindColor(NVMTLRenderPassDesc &rp, uint32_t index) const {
        auto &dst = rp.color[index];
        dst.enabled = true;
        dst.layout = texture.hwLayout;
        dst.mtl_pixel_format = texture.pixelFormat;
        dst.gpu_va = texture.textureGpuVa;
        dst.mip_level = level;
        dst.base_slice = slice;
        dst.slice_count = rp.layer_count;
        rp.color_count = index + 1u;
    }

    void bindDepthStencil(NVMTLRenderPassDesc &rp, bool stencil) const {
        auto &dst = rp.depth_stencil;
        if (stencil)
            dst.has_stencil = true;
        else
            dst.has_depth = true;
        if (stencil && dst.has_depth) {
            dst.stencil_layout = texture.hwLayout;
            dst.stencil_gpu_va = texture.textureGpuVa;
            dst.stencil_mip_level = level;
            dst.stencil_base_slice = slice;
        } else {
            dst.layout = texture.hwLayout;
            dst.gpu_va = texture.textureGpuVa;
            dst.mip_level = level;
            dst.base_slice = slice;
            dst.slice_count = rp.layer_count;
        }
    }
};

static NVMTLLoadAction toHwLoadAction(MTLLoadAction action) {
    switch (action) {
    case MTLLoadActionLoad:
        return NVMTL_LOAD_LOAD;
    case MTLLoadActionClear:
        return NVMTL_LOAD_CLEAR;
    case MTLLoadActionDontCare:
        return NVMTL_LOAD_DONT_CARE;
    default:
#ifdef DEBUG
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSLog(@"NVMTLDriver unknown load action %#lx", (unsigned long)action);
        });
#endif
        return NVMTL_LOAD_DONT_CARE;
    }
}

std::unique_ptr<NVMTLRenderPass> NVMTLRenderPass::prepare(NVMTLCommandBuffer *cmdBuf,
                                                          MTLRenderPassDescriptor *descriptor) {
    NVMTLDevice *dev = cmdBuf.nvDevice;
    // Bound attachmentless passes by the same limits as NIL texture creation.
    if (!dev ||
        !descriptor ||
        descriptor.renderTargetWidth > NVMTL_MAX_2D_DIMENSION ||
        descriptor.renderTargetHeight > NVMTL_MAX_2D_DIMENSION ||
        descriptor.renderTargetArrayLength > NVMTL_MAX_ARRAY_LAYERS) {
        return nullptr;
    }
    std::unique_ptr<NVMTLRenderPass> pass {new (std::nothrow) NVMTLRenderPass {}};
    if (!pass) {
        [cmdBuf markPushBufferError];
        return nullptr;
    }
    auto &rp = pass->hw;
    rp.layer_count = static_cast<uint32_t>(std::max<NSUInteger>(1u, descriptor.renderTargetArrayLength));
    auto attach = [&](MTLRenderPassAttachmentDescriptor *att, Attachment &slot, NVMTLSubresource &src) {
        if (!src.select(att.texture, att.level, att.slice, att.depthPlane, rp.layer_count) ||
            (rp.sample_count && rp.sample_count != src.texture.sampleCount) ||
            descriptor.renderTargetWidth > src.width ||
            descriptor.renderTargetHeight > src.height) {
            return false;
        }
        rp.sample_count = static_cast<uint32_t>(src.texture.sampleCount);
        rp.render_width = rp.render_width ? std::min(rp.render_width, src.width) : src.width;
        rp.render_height = rp.render_height ? std::min(rp.render_height, src.height) : src.height;
        slot.texture = src.texture;
        slot.store = att.storeAction;
        slot.resolve = ResolveTarget {att.resolveTexture,
                                      att.resolveLevel,
                                      att.resolveSlice,
                                      att.resolveDepthPlane,
                                      readFlag(att, sel_registerName("yInvert")),
                                      false};
        return true;
    };
    auto *colors = descriptor.colorAttachments;
    static Class const passClass = objc_lookUpClass("MTLRenderPassDescriptorInternal");
    static Class const colorClass = attachmentArrayClass("MTLRenderPassColorAttachmentDescriptorArrayInternal");
    const bool internal =
        colorClass && object_getClass(descriptor) == passClass && object_getClass(colors) == colorClass;
    for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att =
            internal ? [(id<NVMTLAttachmentArray>)colors _descriptorAtIndex:i] : colors[i];
        if (!att.texture)
            continue;
        NVMTLSubresource src {};
        if (!attach(att, pass->color[i], src))
            return nullptr;
        src.bindColor(rp, i);
        auto &dst = rp.color[i];
        dst.load_action = toHwLoadAction(att.loadAction);
        const MTLClearColor clear = att.clearColor;
        dst.clear_color[0] = clear.red;
        dst.clear_color[1] = clear.green;
        dst.clear_color[2] = clear.blue;
        dst.clear_color[3] = clear.alpha;
    }
    auto &ds = rp.depth_stencil;
    auto *datt = descriptor.depthAttachment;
    if (datt.texture) {
        NVMTLSubresource src {};
        NVMTLFormatInfo fmt {};
        if (!attach(datt, pass->depth, src) ||
            !nvmtl_format_lookup_for_device(dev.hwInfo, src.texture.pixelFormat, &fmt) ||
            !fmt.is_depth)
            return nullptr;
        src.bindDepthStencil(rp, false);
        ds.depth_load_action = toHwLoadAction(datt.loadAction);
        ds.clear_depth = static_cast<float>(datt.clearDepth);
        pass->depthFilter = datt.depthResolveFilter;
    }
    auto *satt = descriptor.stencilAttachment;
    if (satt.texture) {
        NVMTLSubresource src {};
        NVMTLFormatInfo fmt {};
        if (!attach(satt, pass->stencil, src) ||
            !nvmtl_format_lookup_for_device(dev.hwInfo, src.texture.pixelFormat, &fmt) ||
            !fmt.is_stencil)
            return nullptr;
        src.bindDepthStencil(rp, true);
        ds.stencil_load_action = toHwLoadAction(satt.loadAction);
        ds.clear_stencil = static_cast<uint8_t>(satt.clearStencil);
        pass->stencilFilter = satt.stencilResolveFilter;
    }

    if (descriptor.renderTargetWidth)
        rp.render_width = static_cast<uint32_t>(descriptor.renderTargetWidth);
    if (descriptor.renderTargetHeight)
        rp.render_height = static_cast<uint32_t>(descriptor.renderTargetHeight);
    const NSUInteger sampleCount =
        rp.sample_count ? rp.sample_count : std::max<NSUInteger>(1u, descriptor.defaultRasterSampleCount);
    if (!rp.render_width || !rp.render_height || ![dev supportsSampleCount:sampleCount])
        return nullptr;
    rp.sample_count = static_cast<uint32_t>(sampleCount);
    const NSUInteger count = [descriptor getSamplePositions:nullptr count:0u];
    if (count == sampleCount && count <= 8u) {
        MTLSamplePosition positions[8] {};
        if ([descriptor getSamplePositions:positions count:count] == count) {
            rp.has_custom_sample_positions = true;
            auto quantize = [](float coord) {
                return static_cast<uint8_t>(
                    lroundf(fminf(NVMTL_SAMPLE_GRID - 1, fmaxf(0.0f, coord * float(NVMTL_SAMPLE_GRID)))));
            };
            for (uint32_t i = 0; i < count; ++i) {
                rp.sample_pos_x[i] = quantize(positions[i].x);
                rp.sample_pos_y[i] = quantize(positions[i].y);
            }
        }
    }
    if (!nvmtl_render_pass_is_valid(dev.hwInfo, &rp))
        return nullptr;
    if (nvmtl_render_pass_needs_shadow(&rp)) {
        for (uint32_t i = 0; i < rp.color_count; ++i) {
            const auto &att = rp.color[i];
            if (att.enabled &&
                att.layout->is_linear &&
                !pass->shadows[i].redirect(cmdBuf, rp, i, pass->color[i].texture))
                return nullptr;
        }
    }
    pass->visibilityBuffer = descriptor.visibilityResultBuffer;
    if (@available(macOS 26.0, *)) {
        const auto type = descriptor.visibilityResultType;
        if (type != MTLVisibilityResultTypeReset && type != MTLVisibilityResultTypeAccumulate) {
#ifdef DEBUG
            static dispatch_once_t once;
            dispatch_once(&once, ^{
                NSLog(@"NVMTLDriver unknown visibility result type %#lx", (unsigned long)type);
            });
#endif
            return nullptr;
        }
        pass->accumulateVisibility = type == MTLVisibilityResultTypeAccumulate;
        pass->supportsColorMapping = descriptor.supportColorAttachmentMapping;
    }
    pass->openGLMode = readFlag(descriptor, sel_registerName("openGLModeEnabled"));
    pass->pointCoordYFlip = readFlag(descriptor, sel_registerName("pointCoordYFlipEnabled"));
    MTLRenderPassSampleBufferAttachmentDescriptorArray *buffers = descriptor.sampleBufferAttachments;
    static Class const sampleClass = attachmentArrayClass("MTLRenderPassSampleBufferAttachmentDescriptorArrayInternal");
    const bool peekSamples = sampleClass && object_getClass(buffers) == sampleClass;
    for (NSUInteger i = 0; i < kNVMTLMaxSampleAttachments; ++i) {
        MTLRenderPassSampleBufferAttachmentDescriptor *att =
            peekSamples ? [(id<NVMTLAttachmentArray>)buffers _descriptorAtIndex:i] : buffers[i];
        if (![att.sampleBuffer isKindOfClass:[NVMTLCounterSampleBuffer class]])
            continue;
        SampleAttachment sample {static_cast<NVMTLCounterSampleBuffer *>(att.sampleBuffer),
                                 {att.startOfVertexSampleIndex, att.startOfFragmentSampleIndex},
                                 {att.endOfVertexSampleIndex, att.endOfFragmentSampleIndex}};
        if (!appendCommandRecord(pass->samples, sample)) {
            [cmdBuf markPushBufferError];
            return nullptr;
        }
    }
    return pass;
}

bool NVMTLRenderPass::ColorShadow::redirect(NVMTLCommandBuffer *cmdBuf,
                                            NVMTLRenderPassDesc &rp,
                                            uint32_t index,
                                            NVMTLTexture *__strong &texture) {
    auto &att = rp.color[index];
    linear = texture;
    original.gpu_va = att.gpu_va;
    original.layout = att.layout;
    original.mip_level = att.mip_level;
    original.slice = att.base_slice;
    auto *desc = [[MTLTextureDescriptor alloc] init];
    desc.pixelFormat = texture.pixelFormat;
    desc.width = rp.render_width;
    desc.height = rp.render_height;
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = rp.layer_count;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageRenderTarget;
    texture = [NVMTLTexture newTextureWithDevice:cmdBuf.nvDevice descriptor:desc];
    if (!texture || !texture.hwLayout || texture.hwLayout->is_linear)
        return false;
    tiled = texture;
    [cmdBuf trackInternalResource:texture];
    att.layout = texture.hwLayout;
    att.gpu_va = texture.textureGpuVa;
    att.mip_level = 0;
    att.base_slice = 0;
    return true;
}

bool NVMTLRenderPass::ColorShadow::aliases(id<MTLResource> resource) const {
    auto *root = linear.rootTexture;
    if (resource == linear || resource == root.backingBuffer)
        return true;
    if (![resource isKindOfClass:[NVMTLTexture class]])
        return false;
    auto *other = static_cast<NVMTLTexture *>(resource).rootTexture;
    return root == other ||
           (root.surfaceRef && root.surfaceRef == other.surfaceRef) ||
           (root.backingBuffer && root.backingBuffer == other.backingBuffer);
}

bool NVMTLRenderPass::ColorShadow::copy(NVMTLCommandBuffer *cmdBuf, bool load) const {
    [cmdBuf trackResource:linear access:load ? kNVMTLResAccessRead : kNVMTLResAccessWrite];
    return emitCopy(cmdBuf.nvDevice.hwInfo, load, ^NVMTLPushBuf *(size_t words) {
        return [cmdBuf ensurePushSpaceDwords:words];
    });
}

bool NVMTLRenderPass::ColorShadow::emitCopy(const NVMTLDeviceInfo *dev,
                                            bool load,
                                            NVMTLPushBuf * (^reserve)(size_t)) const {
    NVMTLCopySurface target {};
    target.gpu_va = tiled.textureGpuVa;
    target.layout = tiled.hwLayout;
    const auto *src = load ? &original : &target;
    const auto *dst = load ? &target : &original;
    const auto &layout = *target.layout;
    NVMTLCopyRequirements req {};
    if (!nvmtl_copy_texture_requirements(dev, src, dst, layout.width, layout.height, layout.array_len, &req))
        return false;
    constexpr size_t barrierDwords = 14u + 8u + 14u;
    auto *pb = reserve(req.dwords + barrierDwords);
    return pb &&
           nvmtl_emit_barrier(dev, pb) &&
           nvmtl_emit_copy_texture(dev, pb, src, dst, layout.width, layout.height, layout.array_len) &&
           nvmtl_emit_copy_barrier(dev, pb) &&
           nvmtl_emit_barrier(dev, pb);
}

static bool supportsZcull(const NVMTLRenderPass &pass) {
    const auto &hw = pass.hw;
    const auto &ds = hw.depth_stencil;
    const auto *layout = ds.layout;
    NVMTLTexture *root = pass.depth.texture;
    constexpr auto allowed = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    return ds.has_depth &&
           root &&
           layout &&
           !pass.depth.resolve.texture &&
           (!pass.stencil.texture || pass.stencil.texture == root) &&
           (ds.depth_load_action == NVMTL_LOAD_LOAD ||
            (ds.depth_load_action == NVMTL_LOAD_CLEAR && (ds.clear_depth == 0.f || ds.clear_depth == 1.f))) &&
           hw.sample_count == 1 &&
           hw.layer_count == 1 &&
           !ds.mip_level &&
           !ds.base_slice &&
           hw.render_width == layout->width &&
           hw.render_height == layout->height &&
           !layout->is_linear &&
           layout->mip_levels == 1 &&
           layout->array_len == 1 &&
           root.textureType == MTLTextureType2D &&
           root.rootTexture == root &&
           !root.backingBuffer &&
           !root.parentHeap &&
           !root.surfaceRef &&
           root.isVramBacked &&
           root.storageMode == MTLStorageModePrivate &&
           (root.usage & MTLTextureUsageRenderTarget) &&
           !(root.usage & ~allowed);
}

bool NVMTLRenderPass::begin(NVMTLCommandBuffer *cmdBuf, bool parallel) {
    static constexpr size_t kPassDwords = 312u;
    static constexpr size_t kColorTargetDwords = 24u;
    static constexpr size_t kDepthStencilAspects = 2u;
    static constexpr size_t kClearDwords = 6u;
    const size_t clearDw = hw.layer_count * (hw.color_count + kDepthStencilAspects) * kClearDwords;
    const size_t needDw = kPassDwords + hw.color_count * kColorTargetDwords + clearDw;
    const size_t timestampDw = samples.size() * SampleAttachment::kStageCount * kNVMTLTimestampDwords;
    auto trackAttachment = [&](NVMTLTexture *texture, NVMTLLoadAction load) {
        if (!texture)
            return false;
        uint32_t access = load == NVMTL_LOAD_LOAD ? kNVMTLResAccessReadWrite : kNVMTLResAccessWrite;
        if (texture == depth.texture)
            access |= kNVMTLDepthAttachment;
        [cmdBuf trackResource:texture access:access];
        return [cmdBuf trackCompressedAttachment:texture] != NO;
    };
    for (uint32_t i = 0; i < hw.color_count; ++i)
        hw.color[i].is_compressed = trackAttachment(color[i].texture, hw.color[i].load_action);
    auto &ds = hw.depth_stencil;
    ds.is_compressed = trackAttachment(depth.texture, ds.depth_load_action);
    ds.stencil_is_compressed = trackAttachment(stencil.texture, ds.stencil_load_action);
    if (!ds.has_depth)
        ds.is_compressed = ds.stencil_is_compressed;
    else if (ds.has_stencil && ds.gpu_va == ds.stencil_gpu_va)
        ds.is_compressed &= ds.stencil_is_compressed;
    if (visibilityBuffer)
        [cmdBuf trackResource:visibilityBuffer
                       access:accumulateVisibility ? kNVMTLResAccessReadWrite : kNVMTLResAccessWrite];

    for (const auto &sample : samples)
        [cmdBuf trackResource:sample.buffer access:kNVMTLResAccessWrite];
    auto *target = color[0].texture;
    const bool directClear = !parallel &&
                             hw.color_count == 1 &&
                             target &&
                             !depth.texture &&
                             !stencil.texture &&
                             hw.color[0].load_action == NVMTL_LOAD_CLEAR &&
                             color[0].store == MTLStoreActionStore &&
                             !color[0].resolve.texture &&
                             !visibilityBuffer &&
                             samples.empty() &&
                             target.sampleCount == 1 &&
                             target.rootTexture == target &&
                             !target.backingBuffer &&
                             !target.parentHeap &&
                             !target.surfaceRef &&
                             target.storageMode == MTLStorageModePrivate;
    if (![cmdBuf beginRenderEncodingWithDwords:needDw + timestampDw directClear:directClear])
        return false;
    const NVMTLDeviceInfo *dev = cmdBuf.nvDevice.hwInfo;
    for (uint32_t i = 0; i < hw.color_count; ++i) {
        if (shadows[i].linear && hw.color[i].load_action == NVMTL_LOAD_LOAD && !shadows[i].copy(cmdBuf, true))
            return false;
    }
    if (!nvmtl_emit_render_pass_begin(dev, [cmdBuf ensurePushSpaceDwords:needDw], &hw))
        return false;

    if (dev->zcull.subregionCount) {
        zcullCandidate = !parallel && supportsZcull(*this);
        zcullCandidate = [cmdBuf beginZcullForPass:*this];
    }

    for (const auto &sample : samples) {
        for (NSUInteger index : sample.start) {
            if (index < sample.buffer.sampleCount &&
                !nvmtl_emit_timestamp_3d(dev,
                                         [cmdBuf ensurePushSpaceDwords:kNVMTLTimestampDwords],
                                         sample.buffer.backingGpuVa + index * kNVMTLCounterReportBytes,
                                         true))
                return false;
        }
    }
    return true;
}

void NVMTLRenderPass::ResolveChanges::apply(NVMTLRenderPass &pass) const {
    auto update = [](Attachment &slot, const ResolveTarget &change) {
        if (change.texture || change.removed)
            slot.resolve = change;
    };
    for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i)
        update(pass.color[i], color[i]);
    update(pass.depth, depth);
    update(pass.stencil, stencil);
}

bool NVMTLRenderPass::planStores(const NVMTLDeviceInfo *dev,
                                 NVMTLRenderPassDesc &resolves,
                                 NVMTLDepthStencilAttachmentHW &stencilDst) const {
    resolves.render_width = hw.render_width;
    resolves.render_height = hw.render_height;
    resolves.layer_count = hw.layer_count;
    resolves.sample_count = 1u;
    auto plan = [&](const Attachment &slot, uint32_t srcLevel, uint32_t index) {
        if (!slot.texture)
            return true;
        const bool isDepth = &slot == &depth;
        switch (slot.store) {
        case MTLStoreActionDontCare:
        case MTLStoreActionStore:
            return true;
        case MTLStoreActionCustomSampleDepthStore:
            return isDepth;
        case MTLStoreActionMultisampleResolve:
        case MTLStoreActionStoreAndMultisampleResolve:
            break;
        default:
            return false;
        }
        const auto &target = slot.resolve;
        // A nil setter cancels a pending resolve. An omitted required destination is an error.
        if (target.removed)
            return true;
        NVMTLSubresource dst {};
        const auto *layout = slot.texture.hwLayout;
        NVMTLFormatInfo fmt {};
        if (hw.sample_count <= 1u ||
            !dst.select(target.texture, target.level, target.slice, target.depthPlane, hw.layer_count) ||
            dst.texture.sampleCount != 1u ||
            dst.texture.pixelFormat != slot.texture.pixelFormat ||
            dst.width != std::max(1u, layout->width >> srcLevel) ||
            dst.height != std::max(1u, layout->height >> srcLevel) ||
            !nvmtl_format_lookup_for_device(dev, dst.texture.pixelFormat, &fmt)) {
            return false;
        }
        if (&slot == &stencil) {
            if (!fmt.is_stencil ||
                !fmt.zs_format ||
                stencilFilter > MTLMultisampleStencilResolveFilterDepthResolvedSample ||
                (stencilFilter == MTLMultisampleStencilResolveFilterDepthResolvedSample &&
                 (!depth.texture || depthFilter > MTLMultisampleDepthResolveFilterMax)))
                return false;
            // Stencil and depth resolve in independent passes and may target different images.
            NVMTLRenderPassDesc rp {};
            rp.layer_count = hw.layer_count;
            rp.sample_count = 1u;
            rp.render_width = hw.render_width;
            rp.render_height = hw.render_height;
            dst.bindDepthStencil(rp, true);
            if (!nvmtl_render_pass_is_valid(dev, &rp))
                return false;
            stencilDst = rp.depth_stencil;
        } else if (isDepth) {
            if (!fmt.is_depth || !fmt.zs_format || depthFilter > MTLMultisampleDepthResolveFilterMax)
                return false;
            dst.bindDepthStencil(resolves, false);
        } else {
            // The built-in color shader averages float samples.
            if (!fmt.rt_format || fmt.is_integer || fmt.is_depth || fmt.is_stencil || fmt.is_compressed)
                return false;
            dst.bindColor(resolves, index);
        }
        return true;
    };
    for (uint32_t i = 0; i < hw.color_count; ++i) {
        if (!plan(color[i], hw.color[i].mip_level, i))
            return false;
    }
    return plan(depth, hw.depth_stencil.mip_level, 0u) &&
           plan(stencil,
                hw.depth_stencil.has_depth ? hw.depth_stencil.stencil_mip_level : hw.depth_stencil.mip_level,
                0u) &&
           (!(resolves.color_count || resolves.depth_stencil.has_depth) || nvmtl_render_pass_is_valid(dev, &resolves));
}
