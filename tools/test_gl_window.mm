//
// test_gl_window.mm
// Real macOS OpenGL 4.1 Core Window + Offscreen FBO test app (AppKit NSWindow + NSOpenGLContext).
//

#define GL_SILENCE_DEPRECATION
#import <Cocoa/Cocoa.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static const char *kVS =
    "#version 410 core\n"
    "layout(location = 0) in vec2 in_pos;\n"
    "layout(location = 1) in vec3 in_col;\n"
    "out vec3 v_col;\n"
    "void main() {\n"
    "    v_col = in_col;\n"
    "    gl_Position = vec4(in_pos, 0.0, 1.0);\n"
    "}\n";

static const char *kFS =
    "#version 410 core\n"
    "in vec3 v_col;\n"
    "out vec4 frag_col;\n"
    "void main() {\n"
    "    frag_col = vec4(v_col, 1.0);\n"
    "}\n";

struct Vert {
    float pos[2];
    float col[3];
};

static GLuint compile_shader(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] {};
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader compile error: %s\n", log);
        return 0;
    }
    return s;
}

static void pump_runloop(double seconds) {
    NSDate *until = [NSDate dateWithTimeIntervalSinceNow:seconds];
    for (;;) {
        NSEvent *ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                         untilDate:until
                                            inMode:NSDefaultRunLoopMode
                                           dequeue:YES];
        if (!ev) break;
        [NSApp sendEvent:ev];
        until = [NSDate dateWithTimeIntervalSinceNow:0.005];
    }
    [NSApp updateWindows];
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        bool interactive = (argc > 1 && strcmp(argv[1], "--stay") == 0);
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        [NSApp finishLaunching];

        NSRect frame = NSMakeRect(200, 200, 512, 512);
        NSWindow *win = [[NSWindow alloc]
            initWithContentRect:frame
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setTitle:@"NVGLDriver Native OpenGL 4.1 Test"];

        NSOpenGLPixelFormatAttribute attrs[] = {
            NSOpenGLPFAOpenGLProfile, NSOpenGLProfileVersion4_1Core,
            NSOpenGLPFAAccelerated,
            NSOpenGLPFADoubleBuffer,
            NSOpenGLPFAColorSize, 24,
            NSOpenGLPFAAlphaSize, 8,
            NSOpenGLPFADepthSize, 24,
            0
        };
        NSOpenGLPixelFormat *pf = [[NSOpenGLPixelFormat alloc] initWithAttributes:attrs];
        if (!pf) {
            fprintf(stderr, "FAIL: NSOpenGLPixelFormat creation failed\n");
            return 1;
        }
        NSOpenGLView *view = [[NSOpenGLView alloc] initWithFrame:NSMakeRect(0, 0, 512, 512) pixelFormat:pf];
        [view setWantsBestResolutionOpenGLSurface:NO];
        [win setContentView:view];
        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];

        // Pump AppKit so the NSWindow backing surface is created and attached to NSOpenGLContext
        pump_runloop(0.05);

        NSOpenGLContext *ctx = [view openGLContext];
        [ctx setView:view];
        [ctx update];
        [ctx makeCurrentContext];

        printf("GL_VENDOR   : %s\n", (const char *)glGetString(GL_VENDOR));
        printf("GL_RENDERER : %s\n", (const char *)glGetString(GL_RENDERER));
        printf("GL_VERSION  : %s\n", (const char *)glGetString(GL_VERSION));
        printf("GLSL_VERSION: %s\n", (const char *)glGetString(GL_SHADING_LANGUAGE_VERSION));
        fflush(stdout);

        GLuint vs = compile_shader(GL_VERTEX_SHADER, kVS);
        GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kFS);
        GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        GLint linked = 0;
        glGetProgramiv(prog, GL_LINK_STATUS, &linked);
        if (!linked) {
            fprintf(stderr, "FAIL: program link failed\n");
            return 1;
        }

        const Vert verts[3] = {
            {{0.0f, 0.75f}, {1.0f, 0.0f, 0.0f}},
            {{-0.75f, -0.75f}, {0.0f, 1.0f, 0.0f}},
            {{0.75f, -0.75f}, {0.0f, 0.0f, 1.0f}},
        };

        GLuint vao = 0, vbo = 0;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Vert), (const void *)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vert), (const void *)(2 * sizeof(float)));

        // --- Test 1: Offscreen FBO Render + Readback ---
        {
            GLuint fbo = 0, tex = 0;
            glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 512, 512, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
            printf("FBO status  : 0x%x (complete=0x%x)\n", status, GL_FRAMEBUFFER_COMPLETE);

            glViewport(0, 0, 512, 512);
            glClearColor(16.0f / 255.0f, 32.0f / 255.0f, 64.0f / 255.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFinish();

            uint8_t bg[4] {}, mid[4] {}, top[4] {};
            glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, bg);
            glReadPixels(256, 256, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mid);
            glReadPixels(256, 420, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, top);
            printf("FBO Readback: bg=(%u,%u,%u,%u) mid=(%u,%u,%u,%u) top=(%u,%u,%u,%u)\n",
                   bg[0], bg[1], bg[2], bg[3],
                   mid[0], mid[1], mid[2], mid[3],
                   top[0], top[1], top[2], top[3]);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDeleteTextures(1, &tex);
            glDeleteFramebuffers(1, &fbo);
        }

        // --- Test 2: Live Window Drawable Render + Readback + Present ---
        auto draw_window = [&]() {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(0, 0, 512, 512);
            glClearColor(16.0f / 255.0f, 32.0f / 255.0f, 64.0f / 255.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFinish();
        };

        draw_window();

        uint8_t px_bg[4] {}, px_mid[4] {}, px_top[4] {};
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_bg);
        glReadPixels(256, 256, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_mid);
        glReadPixels(256, 420, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px_top);
        printf("WIN Readback: bg=(%u,%u,%u,%u) mid=(%u,%u,%u,%u) top=(%u,%u,%u,%u)\n",
               px_bg[0], px_bg[1], px_bg[2], px_bg[3],
               px_mid[0], px_mid[1], px_mid[2], px_mid[3],
               px_top[0], px_top[1], px_top[2], px_top[3]);
        fflush(stdout);

        [ctx flushBuffer];
        pump_runloop(0.05);

        if (interactive) {
            for (int i = 0; i < 180; ++i) {
                pump_runloop(0.016);
                draw_window();
                [ctx flushBuffer];
            }
        }
        return 0;
    }
}
