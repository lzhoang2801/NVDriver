//
// nvk_cgl.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

// SPDX-License-Identifier: MIT

#pragma once
#include <OpenGL/OpenGL.h>

#ifdef __OBJC__
@class NSOpenGLContext;
extern "C" __attribute__((visibility("default"))) void nvk_cgl_update_view(NSOpenGLContext *context);
#endif

extern "C" {
__attribute__((visibility("default"))) int nvk_cgl_make_current(CGLContextObj ctx);
__attribute__((visibility("default"))) bool nvk_cgl_is_attached(CGLContextObj ctx);
__attribute__((visibility("default"))) bool nvk_cgl_is_current(CGLContextObj ctx);
__attribute__((visibility("default"))) int nvk_cgl_present(CGLContextObj ctx);
__attribute__((visibility("default"))) int nvk_cgl_detach(CGLContextObj ctx);
__attribute__((visibility("default"))) void *nvk_cgl_get_proc_address(const char *func_name);
__attribute__((visibility("default"))) const char *nvk_cgl_last_error(void);
}
