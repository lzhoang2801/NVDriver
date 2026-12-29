//
// NVMTLRenderPass.hpp
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_RENDER_PASS_HPP
#define NVMTL_RENDER_PASS_HPP

#import "nvmtl_internal.hpp"
#include <memory>

static constexpr NSUInteger kNVMTLMaxSampleAttachments = 4u;
static constexpr size_t kNVMTLCounterReportBytes = 4u * sizeof(uint32_t);
static constexpr size_t kNVMTLTimestampDwords = 12u;

struct NVMTLRenderPass {
    struct ResolveTarget {
        id<MTLTexture> texture;
        NSUInteger level;
        NSUInteger slice;
        NSUInteger depthPlane;
        bool yInvert;
        bool removed;
    };

    struct ColorShadow {
        NVMTLTexture *linear;
        NVMTLTexture *tiled;
        NVMTLCopySurface original;

        bool redirect(NVMTLCommandBuffer *cmdBuf,
                      NVMTLRenderPassDesc &rp,
                      uint32_t index,
                      NVMTLTexture * __strong & texture);
        bool aliases(id<MTLResource> resource) const;
        bool copy(NVMTLCommandBuffer *cmdBuf, bool load) const;
        bool emitCopy(const NVMTLDeviceInfo *dev, bool load, NVMTLPushBuf * (^reserve)(size_t)) const;
    };

    struct Attachment {
        NVMTLTexture *texture;
        MTLStoreAction store;
        ResolveTarget resolve;
    };

    struct ResolveChanges {
        ResolveTarget color[NVMTL_MAX_COLOR_TARGETS] {};
        ResolveTarget depth {};
        ResolveTarget stencil {};

        void apply(NVMTLRenderPass &pass) const;
    };

    struct SampleAttachment {
        static constexpr size_t kStageCount = 2u;
        NVMTLCounterSampleBuffer *buffer;
        NSUInteger start[kStageCount];
        NSUInteger end[kStageCount];
    };

    NVMTLRenderPassDesc hw {};
    ColorShadow shadows[NVMTL_MAX_COLOR_TARGETS] {};
    Attachment color[NVMTL_MAX_COLOR_TARGETS] {};
    Attachment depth {};
    Attachment stencil {};
    MTLMultisampleDepthResolveFilter depthFilter {};
    MTLMultisampleStencilResolveFilter stencilFilter {};
    id<MTLBuffer> visibilityBuffer {};
    bool accumulateVisibility {};
    bool supportsColorMapping {};
    bool zcullCandidate {};
    bool openGLMode {};
    bool pointCoordYFlip {};
    std::vector<SampleAttachment> samples;

    static std::unique_ptr<NVMTLRenderPass> prepare(NVMTLCommandBuffer *cmdBuf, MTLRenderPassDescriptor *descriptor);
    bool begin(NVMTLCommandBuffer *cmdBuf, bool parallel);
    bool planStores(const NVMTLDeviceInfo *dev,
                    NVMTLRenderPassDesc &resolves,
                    NVMTLDepthStencilAttachmentHW &stencilDst) const;
};

@interface NVMTLCommandBuffer (Zcull)
- (BOOL)beginZcullForPass:(const NVMTLRenderPass &)pass;
- (void)selectZcullDirection:(BOOL)reverse;
- (void)finishZcullWithStore:(BOOL)store;
@end

#endif
