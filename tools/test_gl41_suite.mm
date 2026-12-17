//
// test_gl41_suite.mm
// End-to-end OpenGL 4.1 Core hardware verification suite on live NVIDIA GPU via NVGLDriver.bundle
// Tests: Uniforms, Indexed Draw, 2D Texture Sampling, Depth Test, Alpha Blending, Control Flow & Discard, Window Present
//

#define GL_SILENCE_DEPRECATION
#import <Cocoa/Cocoa.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static GLuint make_program(const char *vs_src, const char *fs_src) {
    auto comp = [](GLenum type, const char *src) -> GLuint {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024] {};
            glGetShaderInfoLog(s, sizeof(log), nullptr, log);
            fprintf(stderr, "Shader error: %s\n", log);
            return 0;
        }
        return s;
    };
    GLuint vs = comp(GL_VERTEX_SHADER, vs_src);
    GLuint fs = comp(GL_FRAGMENT_SHADER, fs_src);
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] {};
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        fprintf(stderr, "Link error: %s\n", log);
        return 0;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

static bool approx_rgba(const uint8_t px[4], int r, int g, int b, int a, int tol = 4) {
    return abs((int)px[0] - r) <= tol && abs((int)px[1] - g) <= tol &&
           abs((int)px[2] - b) <= tol && abs((int)px[3] - a) <= tol;
}

int main() {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        [NSApp finishLaunching];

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
        NSWindow *win = [[NSWindow alloc]
            initWithContentRect:NSMakeRect(100, 100, 256, 256)
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        NSOpenGLView *view = [[NSOpenGLView alloc] initWithFrame:NSMakeRect(0, 0, 256, 256) pixelFormat:pf];
        [view setWantsBestResolutionOpenGLSurface:NO];
        [win setContentView:view];
        [win makeKeyAndOrderFront:nil];
        NSEvent *ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                         untilDate:[NSDate dateWithTimeIntervalSinceNow:0.05]
                                            inMode:NSDefaultRunLoopMode
                                           dequeue:YES];
        if (ev) [NSApp sendEvent:ev];

        NSOpenGLContext *ctx = [view openGLContext];
        [ctx setView:view];
        [ctx update];
        [ctx makeCurrentContext];

        printf("GL_VENDOR  : %s\n", (const char *)glGetString(GL_VENDOR));
        printf("GL_RENDERER: %s\n", (const char *)glGetString(GL_RENDERER));
        printf("GL_VERSION : %s\n", (const char *)glGetString(GL_VERSION));

        int passed = 0, failed = 0;
        auto check = [&](const char *name, bool ok, const uint8_t px[4]) {
            printf("  [%s] %-36s px=(%u,%u,%u,%u)\n", ok ? "PASS" : "FAIL", name, px[0], px[1], px[2], px[3]);
            if (ok) ++passed; else ++failed;
        };

        // Shared fullscreen quad VAO + VBO + EBO (pos.xyz + uv.xy)
        const float quad_verts[] = {
            -1.0f, -1.0f, 0.0f,  0.0f, 0.0f,
             1.0f, -1.0f, 0.0f,  1.0f, 0.0f,
             1.0f,  1.0f, 0.0f,  1.0f, 1.0f,
            -1.0f,  1.0f, 0.0f,  0.0f, 1.0f,
        };
        const uint16_t quad_idx[] = {0, 1, 2, 0, 2, 3};

        GLuint vao = 0, vbo = 0, ebo = 0;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(quad_verts), quad_verts, GL_STATIC_DRAW);
        glGenBuffers(1, &ebo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(quad_idx), quad_idx, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (const void *)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (const void *)(3 * sizeof(float)));

        glViewport(0, 0, 256, 256);

        // ------------------------------------------------------------------
        // Test 1: Uniforms (mat4 scale + vec4 color) + Indexed DrawElements
        // ------------------------------------------------------------------
        {
            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "uniform mat4 u_mvp;\n"
                "void main() { gl_Position = u_mvp * vec4(a_pos, 1.0); }\n",
                "#version 410 core\n"
                "uniform vec4 u_color;\n"
                "out vec4 o_col;\n"
                "void main() { o_col = u_color; }\n");

            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glUseProgram(prog);
            // Scale quad by 0.5 in X/Y -> center is covered, corner is background
            float mvp[16] = {
                0.5f, 0, 0, 0,
                0, 0.5f, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1,
            };
            glUniformMatrix4fv(glGetUniformLocation(prog, "u_mvp"), 1, GL_FALSE, mvp);
            glUniform4f(glGetUniformLocation(prog, "u_color"), 0.8f, 0.4f, 0.2f, 1.0f);
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();

            uint8_t center[4] {}, corner[4] {};
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, center);
            glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, corner);
            check("Uniform mat4+vec4 + DrawElements (mid)", approx_rgba(center, 204, 102, 51, 255), center);
            check("Uniform mat4+vec4 + DrawElements (bg)", approx_rgba(corner, 0, 0, 0, 255), corner);
            glDeleteProgram(prog);
        }

        // ------------------------------------------------------------------
        // Test 2: 2D Texture Upload + Hardware texture(sampler2D, uv)
        // ------------------------------------------------------------------
        {
            const uint8_t texels[4 * 4] = {
                255,   0,   0, 255,   // (0,0) red
                  0, 255,   0, 255,   // (1,0) green
                  0,   0, 255, 255,   // (0,1) blue
                255, 255,   0, 255,   // (1,1) yellow
            };
            GLuint tex = 0;
            glGenTextures(1, &tex);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);

            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "layout(location=1) in vec2 a_uv;\n"
                "out vec2 v_uv;\n"
                "void main() { v_uv = a_uv; gl_Position = vec4(a_pos, 1.0); }\n",
                "#version 410 core\n"
                "in vec2 v_uv;\n"
                "uniform sampler2D u_tex;\n"
                "out vec4 o_col;\n"
                "void main() { o_col = texture(u_tex, v_uv); }\n");

            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glUniform1i(glGetUniformLocation(prog, "u_tex"), 0);
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();

            uint8_t bl[4] {}, br[4] {}, tl[4] {}, tr[4] {};
            glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, bl);
            glReadPixels(224, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, br);
            glReadPixels(32, 224, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, tl);
            glReadPixels(224, 224, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, tr);
            check("Texture2D sampling BL (red)", approx_rgba(bl, 255, 0, 0, 255, 8), bl);
            check("Texture2D sampling BR (green)", approx_rgba(br, 0, 255, 0, 255, 8), br);
            check("Texture2D sampling TL (blue)", approx_rgba(tl, 0, 0, 255, 255, 8), tl);
            check("Texture2D sampling TR (yellow)", approx_rgba(tr, 255, 255, 0, 255, 8), tr);
            glDeleteProgram(prog);
            glDeleteTextures(1, &tex);
        }

        // ------------------------------------------------------------------
        // Test 3: Hardware Depth Test (GL_DEPTH_TEST + GL_LESS)
        // ------------------------------------------------------------------
        {
            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "uniform float u_z;\n"
                "void main() { gl_Position = vec4(a_pos.xy, u_z, 1.0); }\n",
                "#version 410 core\n"
                "uniform vec4 u_color;\n"
                "out vec4 o_col;\n"
                "void main() { o_col = u_color; }\n");

            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
            glDepthMask(GL_TRUE);
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClearDepth(1.0);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            glUseProgram(prog);
            glBindVertexArray(vao);
            // Draw NEAR green quad at z = -0.5 first
            glUniform1f(glGetUniformLocation(prog, "u_z"), -0.5f);
            glUniform4f(glGetUniformLocation(prog, "u_color"), 0.0f, 1.0f, 0.0f, 1.0f);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            // Draw FAR red quad at z = +0.5 second -> MUST be rejected by depth test!
            glUniform1f(glGetUniformLocation(prog, "u_z"), 0.5f);
            glUniform4f(glGetUniformLocation(prog, "u_color"), 1.0f, 0.0f, 0.0f, 1.0f);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();
            glDisable(GL_DEPTH_TEST);

            uint8_t mid[4] {};
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mid);
            check("Depth test GL_LESS (green wins)", approx_rgba(mid, 0, 255, 0, 255), mid);
            glDeleteProgram(prog);
        }

        // ------------------------------------------------------------------
        // Test 4: Hardware Alpha Blending (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        // ------------------------------------------------------------------
        {
            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "void main() { gl_Position = vec4(a_pos, 1.0); }\n",
                "#version 410 core\n"
                "uniform vec4 u_color;\n"
                "out vec4 o_col;\n"
                "void main() { o_col = u_color; }\n");

            glClearColor(0.0f, 0.0f, 1.0f, 1.0f); // blue background
            glClear(GL_COLOR_BUFFER_BIT);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glUseProgram(prog);
            glUniform4f(glGetUniformLocation(prog, "u_color"), 1.0f, 0.0f, 0.0f, 0.5f); // 50% red
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();
            glDisable(GL_BLEND);

            uint8_t mid[4] {};
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mid);
            check("Alpha blend 50% red over blue", approx_rgba(mid, 128, 0, 128, 191, 8), mid);
            glDeleteProgram(prog);
        }

        // ------------------------------------------------------------------
        // Test 5: Control Flow (if/else + for loop + discard)
        // ------------------------------------------------------------------
        {
            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "layout(location=1) in vec2 a_uv;\n"
                "out vec2 v_uv;\n"
                "void main() { v_uv = a_uv; gl_Position = vec4(a_pos, 1.0); }\n",
                "#version 410 core\n"
                "in vec2 v_uv;\n"
                "out vec4 o_col;\n"
                "void main() {\n"
                "    if (v_uv.x < 0.33) discard;\n"
                "    float r = 0.0;\n"
                "    for (int i = 0; i < 4; ++i) { r += 0.2; }\n"
                "    if (v_uv.x < 0.66) o_col = vec4(r, 0.0, 0.0, 1.0);\n"
                "    else o_col = vec4(0.0, r, 1.0, 1.0);\n"
                "}\n");

            glClearColor(0.2f, 0.2f, 0.2f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();

            uint8_t left[4] {}, mid[4] {}, right[4] {};
            glReadPixels(32, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, left);
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mid);
            glReadPixels(224, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, right);
            check("FS discard preserves bg", approx_rgba(left, 51, 51, 51, 255), left);
            check("FS for-loop + if branch", approx_rgba(mid, 204, 0, 0, 255), mid);
            check("FS for-loop + else branch", approx_rgba(right, 0, 204, 255, 255), right);
            glDeleteProgram(prog);
        }

        // ------------------------------------------------------------------
        // Test 6: Uniform Buffer Object (layout(std140) uniform)
        // ------------------------------------------------------------------
        {
            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "void main() { gl_Position = vec4(a_pos, 1.0); }\n",
                "#version 410 core\n"
                "layout(std140) uniform UBlock {\n"
                "    vec4 c0;\n"
                "    vec4 c1;\n"
                "};\n"
                "out vec4 o_col;\n"
                "void main() { o_col = c0 * 0.5 + c1 * 0.5; }\n");

            const float ubo_data[8] = {
                1.0f, 0.0f, 0.4f, 1.0f,
                0.2f, 0.8f, 0.0f, 1.0f,
            };
            GLuint ubo = 0;
            glGenBuffers(1, &ubo);
            glBindBuffer(GL_UNIFORM_BUFFER, ubo);
            glBufferData(GL_UNIFORM_BUFFER, sizeof(ubo_data), ubo_data, GL_STATIC_DRAW);
            GLuint blk = glGetUniformBlockIndex(prog, "UBlock");
            glUniformBlockBinding(prog, blk, 0);
            glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();

            uint8_t mid[4] {};
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mid);
            // Expected: (0.6, 0.4, 0.2, 1.0) -> (153, 102, 51, 255)
            check("UBO std140 (c0*0.5 + c1*0.5)", approx_rgba(mid, 153, 102, 51, 255), mid);
            glDeleteBuffers(1, &ubo);
            glDeleteProgram(prog);
        }

        // ------------------------------------------------------------------
        // Test 7: Offscreen FBO Render -> glBlitFramebuffer -> Window
        // ------------------------------------------------------------------
        {
            GLuint fbo = 0, ftex = 0;
            glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glGenTextures(1, &ftex);
            glBindTexture(GL_TEXTURE_2D, ftex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 128, 128, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ftex, 0);

            glViewport(0, 0, 128, 128);
            glClearColor(0.25f, 0.75f, 0.50f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glFinish();

            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glBlitFramebuffer(0, 0, 128, 128, 0, 0, 256, 256, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(0, 0, 256, 256);

            uint8_t mid[4] {};
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mid);
            check("glBlitFramebuffer FBO->Window", approx_rgba(mid, 64, 191, 128, 255), mid);
            glDeleteTextures(1, &ftex);
            glDeleteFramebuffers(1, &fbo);
        }

        // ------------------------------------------------------------------
        // Test 8: GL_RGB (3-byte) upload + GL_UNPACK_ALIGNMENT=1 + GL_REPEAT
        // ------------------------------------------------------------------
        {
            const uint8_t rgb_texels[2 * 2 * 3] = {
                255, 128,   0,    // (0,0) orange
                  0, 255, 255,    // (1,0) cyan
                255,   0, 255,    // (0,1) magenta
                128, 255,   0,    // (1,1) lime
            };
            GLuint tex = 0;
            glGenTextures(1, &tex);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 2, 2, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb_texels);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec3 a_pos;\n"
                "layout(location=1) in vec2 a_uv;\n"
                "out vec2 v_uv;\n"
                "void main() { v_uv = a_uv * 2.0; gl_Position = vec4(a_pos, 1.0); }\n",
                "#version 410 core\n"
                "in vec2 v_uv;\n"
                "uniform sampler2D u_tex;\n"
                "out vec4 o_col;\n"
                "void main() { o_col = texture(u_tex, v_uv); }\n");

            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glUniform1i(glGetUniformLocation(prog, "u_tex"), 0);
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();

            // At uv*2 = (1.25, 0.25) -> wraps via GL_REPEAT to (0.25, 0.25) = (0,0) orange!
            uint8_t rep[4] {};
            glReadPixels(160, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rep);
            check("GL_RGB8 + GL_REPEAT wrap (orange)", approx_rgba(rep, 255, 128, 0, 255), rep);
            glDeleteProgram(prog);
            glDeleteTextures(1, &tex);
        }

        // ------------------------------------------------------------------
        // Test 9: Packed GL_UNSIGNED_BYTE norm color + GL_SCISSOR_TEST
        // ------------------------------------------------------------------
        {
            struct PackedVert { float x, y; uint8_t r, g, b, a; };
            const PackedVert pv[4] = {
                {-1, -1, 100, 150, 200, 255},
                { 1, -1, 100, 150, 200, 255},
                { 1,  1, 100, 150, 200, 255},
                {-1,  1, 100, 150, 200, 255},
            };
            GLuint pvao = 0, pvbo = 0;
            glGenVertexArrays(1, &pvao);
            glBindVertexArray(pvao);
            glGenBuffers(1, &pvbo);
            glBindBuffer(GL_ARRAY_BUFFER, pvbo);
            glBufferData(GL_ARRAY_BUFFER, sizeof(pv), pv, GL_STATIC_DRAW);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(PackedVert), (const void *)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(PackedVert), (const void *)8);

            GLuint prog = make_program(
                "#version 410 core\n"
                "layout(location=0) in vec2 a_pos;\n"
                "layout(location=1) in vec4 a_col;\n"
                "out vec4 v_col;\n"
                "void main() { v_col = a_col; gl_Position = vec4(a_pos, 0.0, 1.0); }\n",
                "#version 410 core\n"
                "in vec4 v_col;\n"
                "out vec4 o_col;\n"
                "void main() { o_col = v_col; }\n");

            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glEnable(GL_SCISSOR_TEST);
            glScissor(64, 64, 128, 128);
            glUseProgram(prog);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)0);
            glFinish();
            glDisable(GL_SCISSOR_TEST);

            uint8_t inside[4] {}, outside[4] {};
            glReadPixels(128, 128, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, inside);
            glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, outside);
            check("UByteNorm attrib + Scissor (in)", approx_rgba(inside, 100, 150, 200, 255), inside);
            check("UByteNorm attrib + Scissor (out)", approx_rgba(outside, 0, 0, 0, 255), outside);

            glDeleteProgram(prog);
            glDeleteBuffers(1, &pvbo);
            glDeleteVertexArrays(1, &pvao);
        }

        [ctx flushBuffer];
        printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", passed, failed);
        return (failed == 0) ? 0 : 1;
    }
}
