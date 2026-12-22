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

struct NVMTLRenderPass {
    struct ResolveTarget {
        id<MTLTexture> texture;
        NSUInteger level;
        NSUInteger slice;
        NSUInteger depthPlane;
        bool yInvert;
        bool removed;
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

    struct EndSample {
        NVMTLCounterSampleBuffer *buffer;
        NSUInteger index;
    };

    NVMTLRenderPassDesc hw {};
    Attachment color[NVMTL_MAX_COLOR_TARGETS] {};
    Attachment depth {};
    Attachment stencil {};
    MTLMultisampleDepthResolveFilter depthFilter {};
    id<MTLBuffer> visibilityBuffer {};
    bool openGLMode {};
    bool pointCoordYFlip {};
    std::vector<EndSample> endSamples;

    static std::unique_ptr<NVMTLRenderPass> prepare(NVMTLDevice *dev, MTLRenderPassDescriptor *descriptor);
    bool begin(NVMTLCommandBuffer *cmdBuf, MTLRenderPassDescriptor *descriptor);
    bool planStores(const NVMTLDeviceInfo *dev, NVMTLRenderPassDesc &resolves) const;
};

#endif
