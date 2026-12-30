//
// nvk_zink_interpose.mm
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

// SPDX-License-Identifier: MIT

#define GL_SILENCE_DEPRECATION 1

#import <Cocoa/Cocoa.h>
#import <OpenGL/OpenGL.h>
#import <objc/runtime.h>
#import <os/log.h>

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <unordered_set>

#include "nvk_cgl.h"

#define DYLD_INTERPOSE(_replacement, _replacee)                                                                        \
    __attribute__((used)) static struct {                                                                              \
        const void *replacement;                                                                                       \
        const void *replacee;                                                                                          \
    } _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) {                                          \
        (const void *)(unsigned long)&_replacement, (const void *)(unsigned long)&_replacee};

static std::mutex gCtxLock;
static std::unordered_set<CGLContextObj> gFailed;
static thread_local bool gInHook = false;

static bool zinkDisabled() {
    const char *v = getenv("NVKZINK_DISABLE");
    return (v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0);
}

static CGLError makeCurrent(CGLContextObj ctx) {
    if (gInHook || zinkDisabled())
        return kCGLNoError;
    gInHook = true;
    bool native = false;
    if (ctx) {
        std::lock_guard<std::mutex> lock(gCtxLock);
        native = gFailed.count(ctx) != 0;
    }
    bool ok = nvk_cgl_make_current(native ? nullptr : ctx);
    if (!ok && ctx && !native && !nvk_cgl_is_attached(ctx)) {
        {
            std::lock_guard<std::mutex> lock(gCtxLock);
            gFailed.insert(ctx);
        }
        os_log_error(OS_LOG_DEFAULT, "NVK-Zink CGL: attach skipped (%{public}s)", nvk_cgl_last_error());
        ok = nvk_cgl_make_current(nullptr);
    }
    gInHook = false;
    return ok ? kCGLNoError : kCGLBadContext;
}

static CGLError my_CGLSetCurrentContext(CGLContextObj ctx) {
    CGLError err = CGLSetCurrentContext(ctx);
    return err == kCGLNoError ? makeCurrent(ctx) : err;
}

static CGLError my_CGLFlushDrawable(CGLContextObj ctx) {
    if (ctx != nullptr && !gInHook && nvk_cgl_is_current(ctx)) {
        gInHook = true;
        const int ok = nvk_cgl_present(ctx);
        gInHook = false;
        return ok ? kCGLNoError : kCGLBadDrawable;
    }
    return CGLFlushDrawable(ctx);
}

static void detachOnLastRelease(CGLContextObj ctx) {
    // Both CGLDestroyContext and CGLReleaseContext drop one reference.
    if (!ctx || gInHook || CGLGetContextRetainCount(ctx) != 1)
        return;
    {
        std::lock_guard<std::mutex> lock(gCtxLock);
        gFailed.erase(ctx);
    }
    gInHook = true;
    nvk_cgl_detach(ctx);
    gInHook = false;
}

static CGLError my_CGLDestroyContext(CGLContextObj ctx) {
    detachOnLastRelease(ctx);
    return CGLDestroyContext(ctx);
}

static void my_CGLReleaseContext(CGLContextObj ctx) {
    detachOnLastRelease(ctx);
    CGLReleaseContext(ctx);
}

static void *my_dlsym(void *handle, const char *symbol) {
    void *sym = dlsym(handle, symbol);
    if (sym != nullptr || symbol == nullptr || gInHook || zinkDisabled()) {
        return sym;
    }
    if (symbol[0] == 'g' && symbol[1] == 'l' && symbol[2] >= 'A' && symbol[2] <= 'Z') {
        gInHook = true;
        if (nvk_cgl_is_current(CGLGetCurrentContext()))
            sym = nvk_cgl_get_proc_address(symbol);
        gInHook = false;
        return sym;
    }
    return nullptr;
}

DYLD_INTERPOSE(my_CGLSetCurrentContext, CGLSetCurrentContext)
DYLD_INTERPOSE(my_CGLFlushDrawable, CGLFlushDrawable)
DYLD_INTERPOSE(my_CGLDestroyContext, CGLDestroyContext)
DYLD_INTERPOSE(my_CGLReleaseContext, CGLReleaseContext)
DYLD_INTERPOSE(my_dlsym, dlsym)

static IMP gOrigMakeCurrent = nullptr;
static IMP gOrigFlushBuffer = nullptr;
static IMP gOrigUpdate = nullptr;
static IMP gOrigSetView = nullptr;

static void swiz_makeCurrentContext(id self, SEL _cmd) {
    const bool nested = gInHook;
    gInHook = true;
    reinterpret_cast<void (*)(id, SEL)>(gOrigMakeCurrent)(self, _cmd);
    gInHook = nested;
    if (nested || zinkDisabled())
        return;
    NSOpenGLContext *nsCtx = static_cast<NSOpenGLContext *>(self);
    if (nsCtx.CGLContextObj != CGLGetCurrentContext())
        return;
    if (makeCurrent(nsCtx.CGLContextObj) != kCGLNoError)
        os_log_error(OS_LOG_DEFAULT, "NVK-Zink CGL: %{public}s", nvk_cgl_last_error());
}

static void swiz_flushBuffer(id self, SEL _cmd) {
    NSOpenGLContext *nsCtx = static_cast<NSOpenGLContext *>(self);
    CGLContextObj cgl = nsCtx.CGLContextObj;
    if (cgl != nullptr && !gInHook && nvk_cgl_is_current(cgl)) {
        gInHook = true;
        const int ok = nvk_cgl_present(cgl);
        gInHook = false;
        if (ok)
            return;
        const char *err = nvk_cgl_last_error();
        os_log_error(OS_LOG_DEFAULT, "NVK-Zink CGL: flushBuffer failed (%{public}s)", err && err[0] ? err : "unknown");
        return;
    }
    reinterpret_cast<void (*)(id, SEL)>(gOrigFlushBuffer)(self, _cmd);
}

static void updateView(NSOpenGLContext *context, dispatch_block_t update) {
    // Keep AppKit's temporary CGL binding out of the rendering thread's Mesa context.
    const bool nested = gInHook;
    gInHook = true;
    update();
    if (!nested)
        nvk_cgl_update_view(context);
    gInHook = nested;
}

static void swiz_update(id self, SEL _cmd) {
    updateView(self, ^{
        reinterpret_cast<void (*)(id, SEL)>(gOrigUpdate)(self, _cmd);
    });
}

static void swiz_setView(id self, SEL _cmd, NSView *view) {
    updateView(self, ^{
        reinterpret_cast<void (*)(id, SEL, NSView *)>(gOrigSetView)(self, _cmd, view);
    });
}

__attribute__((constructor)) static void installNsOpenGLSwizzles() {
    if (zinkDisabled())
        return;
    Class cls = [NSOpenGLContext class];
    if (!cls)
        return;
    if (Method m = class_getInstanceMethod(cls, @selector(makeCurrentContext))) {
        gOrigMakeCurrent = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_makeCurrentContext));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(flushBuffer))) {
        gOrigFlushBuffer = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_flushBuffer));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(update))) {
        gOrigUpdate = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_update));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(setView:))) {
        gOrigSetView = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_setView));
    }
}
