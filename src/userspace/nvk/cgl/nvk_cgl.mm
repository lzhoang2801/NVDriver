//
// nvk_cgl.mm
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

// SPDX-License-Identifier: MIT

#define GL_SILENCE_DEPRECATION 1

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <OpenGL/CGLContext.h>
#import <OpenGL/CGLDevice.h>
#import <OpenGL/OpenGL.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/CATransaction.h>

#include "nvk_cgl.h"
#include "nvk_zink_api.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

extern "C" {
__thread GLIContext g_nvk_cgl_tls_rend = nullptr;
void nvk_cgl_fill_gli_dispatch(GLIFunctionDispatch *disp);
const GLIFunctionDispatch *nvk_cgl_native_dispatch(GLIContext rend);
void nvk_cgl_swap_from_rend(GLIContext rend);
}

static thread_local char tLastError[256] = "";

static void setLastError(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tLastError, sizeof(tLastError), fmt, ap);
    va_end(ap);
}

struct NVKCGLRecord {
    CGLContextObj cgl = nullptr;
    CGLShareGroupObj group = nullptr;
    GLIContext origRend = nullptr;
    GLIFunctionDispatch origDisp {};
    nvk_zink_context_t *zctx = nullptr;
    std::mutex binding;
    std::mutex viewLock;
    CAMetalLayer *layer = nil;
    uint32_t width = 0;
    uint32_t height = 0;
    int swapInterval = 0;

    ~NVKCGLRecord() {
        nvk_zink_context_destroy(zctx);
        CAMetalLayer *attached = layer;
        if (attached)
            dispatch_async(dispatch_get_main_queue(), ^{
                [attached removeFromSuperlayer];
            });
    }
};

using Record = std::shared_ptr<NVKCGLRecord>;
static std::mutex gLock;
static std::mutex gAttachLock;
static std::unordered_map<CGLContextObj, Record> gByCgl;
// Mesa can still have a current context after another thread detaches its CGL dispatch.
static thread_local struct {
    Record rec;
    std::unique_lock<std::mutex> binding;
} tCurrent;

static void queryPixelFormatAttribs(CGLContextObj ctx, nvk_zink_context_desc_t *desc) {
    desc->core_profile = true;
    desc->major_version = 4;
    desc->minor_version = 1;
    desc->depth_bits = 24;
    desc->stencil_bits = 8;
    desc->samples = 1;
    desc->double_buffered = true;

    CGLPixelFormatObj pf = CGLGetPixelFormat(ctx);
    if (pf != nullptr) {
        GLint val = 0;
        if (CGLDescribePixelFormat(pf, 0, kCGLPFAOpenGLProfile, &val) == kCGLNoError) {
            if (val == kCGLOGLPVersion_Legacy) {
                desc->core_profile = false;
                desc->major_version = 2;
                desc->minor_version = 1;
            } else if (val == kCGLOGLPVersion_3_2_Core) {
                desc->core_profile = true;
                desc->major_version = 3;
                desc->minor_version = 2;
            }
        }
        if (CGLDescribePixelFormat(pf, 0, kCGLPFADepthSize, &val) == kCGLNoError)
            desc->depth_bits = val;
        if (CGLDescribePixelFormat(pf, 0, kCGLPFAStencilSize, &val) == kCGLNoError)
            desc->stencil_bits = val;
        if (CGLDescribePixelFormat(pf, 0, kCGLPFADoubleBuffer, &val) == kCGLNoError)
            desc->double_buffered = (val != 0);
        if (CGLDescribePixelFormat(pf, 0, kCGLPFASamples, &val) == kCGLNoError && val > 1)
            desc->samples = val;
    }

    GLint swapInt = 0;
    if (CGLGetParameter(ctx, kCGLCPSwapInterval, &swapInt) == kCGLNoError) {
        desc->swap_interval = swapInt > 0 ? swapInt : 0;
    }
}

static Record lookupByCgl(CGLContextObj ctx) {
    std::lock_guard<std::mutex> lock(gLock);
    auto it = gByCgl.find(ctx);
    return it == gByCgl.end() ? nullptr : it->second;
}

extern "C" bool nvk_cgl_is_attached(CGLContextObj ctx) { return lookupByCgl(ctx) != nullptr; }

extern "C" bool nvk_cgl_is_current(CGLContextObj ctx) { return tCurrent.rec && tCurrent.rec->cgl == ctx; }

static bool makeCurrent(Record rec) {
    if (tCurrent.rec == rec)
        return true;

    // AppKit's backing layer can bind a context already rendering on another thread.
    std::unique_lock<std::mutex> binding;
    if (rec) {
        binding = std::unique_lock<std::mutex>(rec->binding, std::try_to_lock);
        if (!binding)
            rec.reset();
    }
    if (!nvk_zink_context_make_current(rec ? rec->zctx : nullptr)) {
        setLastError("Could not switch Zink context");
        return false;
    }
    tCurrent.binding = std::move(binding);
    tCurrent.rec = rec;
    g_nvk_cgl_tls_rend = rec ? rec->origRend : nullptr;
    return true;
}

// AppKit temporarily binds the native context to update its viewport on the main thread.
extern "C" const GLIFunctionDispatch *nvk_cgl_native_dispatch(GLIContext rend) {
    auto rec = lookupByCgl(CGLGetCurrentContext());
    return rec && rec->origRend == rend ? &rec->origDisp : nullptr;
}

extern "C" void nvk_cgl_swap_from_rend(GLIContext rend) {
    if (tCurrent.rec && tCurrent.rec->origRend == rend)
        nvk_cgl_present(tCurrent.rec->cgl);
}

// AppKit owns the view. Only the rendering thread changes the Mesa drawable.
extern "C" void nvk_cgl_update_view(NSOpenGLContext *context) {
    auto rec = lookupByCgl(context.CGLContextObj);
    if (!rec)
        return;
    if (![NSThread isMainThread]) {
        dispatch_async(dispatch_get_main_queue(), ^{
            nvk_cgl_update_view(context);
        });
        return;
    }

    NSView *view = context.view;
    CAMetalLayer *layer = rec->layer;
    uint32_t width = 0, height = 0;
    if (view) {
        if (!layer) {
            layer = [CAMetalLayer layer];
            layer.framebufferOnly = NO;
            layer.opaque = YES;
            layer.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        }
        NSRect bounds = view.bounds;
        NSRect pixels = [view convertRectToBacking:bounds];
        width = static_cast<uint32_t>(MAX(1.0, pixels.size.width + 0.5));
        height = static_cast<uint32_t>(MAX(1.0, pixels.size.height + 0.5));
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        view.wantsLayer = YES;
        if (layer.superlayer != view.layer)
            [view.layer addSublayer:layer];
        layer.frame = bounds;
        layer.contentsScale = bounds.size.width > 0 ? MAX(1.0, pixels.size.width / bounds.size.width) : 1.0;
        [CATransaction commit];
    } else {
        [layer removeFromSuperlayer];
    }

    std::lock_guard<std::mutex> guard(rec->viewLock);
    rec->layer = layer;
    rec->width = width;
    rec->height = height;
}

static void updateDrawable(NVKCGLRecord &rec) {
    CAMetalLayer *layer;
    uint32_t width, height;
    {
        std::lock_guard<std::mutex> guard(rec.viewLock);
        width = rec.width;
        height = rec.height;
        layer = width ? rec.layer : nil;
    }
    GLint interval = rec.swapInterval;
    if (CGLGetParameter(rec.cgl, kCGLCPSwapInterval, &interval) == kCGLNoError)
        rec.swapInterval = MAX(0, interval);
    nvk_zink_context_set_layer(rec.zctx, (__bridge void *)layer, width, height, rec.swapInterval);
}

extern "C" int nvk_cgl_make_current(CGLContextObj ctx) {
    if (!ctx)
        return makeCurrent(nullptr);
    // Only first attachment needs to serialize with other contexts in the share group.
    std::unique_lock<std::mutex> attach;
    Record rec = lookupByCgl(ctx);
    if (!rec) {
        attach = std::unique_lock<std::mutex>(gAttachLock);
        rec = lookupByCgl(ctx);
    }
    if (rec) {
        if (!makeCurrent(rec))
            return 0;
        if (tCurrent.rec == rec)
            updateDrawable(*rec);
        return 1;
    }

    @autoreleasepool {
        nvk_zink_context_desc_t desc {};
        queryPixelFormatAttribs(ctx, &desc);
        rec = std::make_shared<NVKCGLRecord>();
        rec->group = CGLGetShareGroup(ctx);
        Record peer;
        if (rec->group) {
            std::lock_guard<std::mutex> lock(gLock);
            for (const auto &entry : gByCgl) {
                if (entry.second->group == rec->group) {
                    peer = entry.second;
                    desc.share = peer->zctx;
                    break;
                }
            }
        }
        rec->zctx = nvk_zink_context_create(nullptr, &desc);
        if (!rec->zctx) {
            const char *zerr = nvk_zink_last_error();
            setLastError("nvk_zink_context_create failed: %s", (zerr && zerr[0]) ? zerr : "unknown");
            return 0;
        }

        rec->cgl = ctx;
        rec->origRend = ctx->rend;
        rec->origDisp = ctx->disp;
        rec->swapInterval = desc.swap_interval;

        if (!makeCurrent(rec))
            return 0;
        nvk_cgl_fill_gli_dispatch(&ctx->disp);
        {
            std::lock_guard<std::mutex> lock(gLock);
            gByCgl[ctx] = rec;
        }
        attach.unlock();
        NSOpenGLContext *context = [NSOpenGLContext currentContext];
        if (context.CGLContextObj == ctx) {
            GLint order = -1, opacity = 0;
            CGLSetParameter(ctx, kCGLCPSurfaceOrder, &order);
            CGLSetParameter(ctx, kCGLCPSurfaceOpacity, &opacity);
            nvk_cgl_update_view(context);
            updateDrawable(*rec);
        }
        return 1;
    }
}

extern "C" void *nvk_cgl_get_proc_address(const char *func_name) { return nvk_zink_get_proc_address(func_name); }

extern "C" int nvk_cgl_present(CGLContextObj ctx) {
    if (!nvk_cgl_is_current(ctx))
        return 0;
    auto rec = tCurrent.rec;
    updateDrawable(*rec);
    if (!nvk_zink_context_swap_buffers(rec->zctx)) {
        const char *zerr = nvk_zink_last_error();
        setLastError("swap_buffers failed: %s", (zerr && zerr[0]) ? zerr : "unknown");
        return 0;
    }
    return 1;
}

extern "C" int nvk_cgl_detach(CGLContextObj ctx) {
    if (!ctx)
        return 0;
    Record rec;
    {
        std::lock_guard<std::mutex> lk(gLock);
        auto it = gByCgl.find(ctx);
        if (it == gByCgl.end())
            return 0;
        rec = it->second;
        gByCgl.erase(it);
        ctx->disp = rec->origDisp;
    }
    if (tCurrent.rec == rec)
        makeCurrent(nullptr);
    return 1;
}

extern "C" const char *nvk_cgl_last_error(void) { return tLastError; }
