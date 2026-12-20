//
// test_nvgl_poc.cpp
// End-to-end live verification of Native OpenGL (Apple PPStream -> Mesa NIR -> Mesa NAK ->
// NVMTL HW Encoder -> IOAccelerator C API -> NVGeForce.kext -> NVIDIA GPU) with ZERO Metal.
//

#include "nvgl/nvgl_ioaccel.h"
#include "nvmtl/nvmtl_hw.h"
#include "nvpp2nir/nvpp2nir.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

// Verbatim Apple PPStream captured from macOS 26.7.3 GLEngine / libGLProgrammability for:
//   #version 410 core
//   layout(location = 0) in vec2 in_pos;
//   layout(location = 1) in vec3 in_col;
//   out vec3 v_col;
//   void main() { v_col = in_col; gl_Position = vec4(in_pos, 0.0, 1.0); }
static const uint32_t kApplePPStreamVS[124] = {
    0x00008b31u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x0000003eu, 0x00000000u,
    0x00000005u, 0x00000012u, 0x00000000u, 0x00000000u, 0x00000002u, 0x00000017u, 0x00000001u, 0x00000019u,
    0x00000002u, 0x0000001au, 0x00000000u, 0x0000001cu, 0x00000000u, 0x0000001cu, 0x00000000u, 0x0000001cu,
    0x00000000u, 0x0000001cu, 0x0000000bu, 0x0000001cu, 0x00000000u, 0x0000001cu, 0x00000000u, 0x0000003au,
    0x00000000u, 0x0000003bu, 0x00000001u, 0x0000003cu, 0x00000040u, 0x00000000u, 0x00000080u, 0x00000000u,
    0x00000080u, 0x00000000u, 0x000000c0u, 0x00000000u, 0x000000c0u, 0x00000000u, 0x00007080u, 0x00000011u,
    0x00007040u, 0x00000010u, 0x00000640u, 0x00000000u, 0x000001c0u, 0x00000000u, 0x00001180u, 0x00000048u,
    0x000061c0u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000021u, 0x72471000u, 0x00010000u,
    0x00114800u, 0x00000000u, 0x00000009u, 0x00000011u, 0x72261000u, 0x00000000u, 0x0008a800u, 0x00010000u,
    0x00000009u, 0x00000021u, 0x72471000u, 0x00020000u, 0x00114840u, 0x00010000u, 0x00000009u, 0x00000011u,
    0x72261000u, 0x00040000u, 0x0008a840u, 0x00000000u, 0x00000009u, 0x00000011u, 0x22619000u, 0x00040000u,
    0x0008a880u, 0x00000000u, 0x00000009u, 0x00000031u, 0x72679000u, 0x00030000u, 0x0019c840u, 0x00040000u,
    0x00000009u, 0x00000031u, 0x7267b000u, 0x00000000u, 0x0019c840u, 0x00030000u, 0x00000009u, 0x00000021u,
    0x72473000u, 0x00010000u, 0x00114840u, 0x00020000u, 0x00001348u, 0x00028000u, 0x00000000u, 0x00000000u,
    0x00002200u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x3f800000u, 0x00000000u, 0x00000000u,
};

// Verbatim Apple PPStream captured from macOS 26.7.3 GLEngine / libGLProgrammability for:
//   #version 410 core
//   in vec3 v_col;
//   out vec4 frag_col;
//   void main() { frag_col = vec4(v_col, 1.0); }
static const uint32_t kApplePPStreamFS[100] = {
    0x00008b30u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000100u, 0x00000100u, 0x00000032u, 0x00000000u,
    0x00000003u, 0x00000012u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000015u, 0x00000001u, 0x00000016u,
    0x00000001u, 0x00000017u, 0x00000000u, 0x00000018u, 0x00000000u, 0x00000018u, 0x00000000u, 0x00000018u,
    0x00000001u, 0x00000018u, 0x00000008u, 0x00000019u, 0x00000000u, 0x00000019u, 0x00000000u, 0x0000002eu,
    0x00000000u, 0x0000002fu, 0x00000001u, 0x00000030u, 0x00000080u, 0x00000000u, 0x000000c0u, 0x00000000u,
    0x000000c0u, 0x00000000u, 0x00007080u, 0x00000108u, 0x00000600u, 0x00000000u, 0x000004c0u, 0x00000000u,
    0x0c000000u, 0x00000000u, 0x000061c0u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000021u,
    0x72471000u, 0x00000000u, 0x00114800u, 0x00000000u, 0x00000009u, 0x00000021u, 0x72471000u, 0x00020000u,
    0x00114840u, 0x00000000u, 0x00000009u, 0x00000001u, 0x12609000u, 0x00020000u, 0x00000080u, 0x00000000u,
    0x00000009u, 0x00000031u, 0x72679000u, 0x00010000u, 0x0019c840u, 0x00020000u, 0x00000009u, 0x00000031u,
    0x7267b000u, 0x00000000u, 0x0019c840u, 0x00010000u, 0x00001348u, 0x0001c000u, 0x00000000u, 0x00000000u,
    0x00002200u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x3f800000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

struct Vertex {
    float pos[2];
    float col[3];
};

static size_t align_up(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

int main(void) {
    printf("=== NVGLDriver Native OpenGL -> Mesa NIR/NAK -> NVGeForce.kext PoC (ZERO Metal) ===\n");

    // 1. Open live NVAccelerator directly via IOAccelerator.framework C API.
    NVGLDevice *dev = nvgl_device_create(IO_OBJECT_NULL);
    if (!dev) {
        fprintf(stderr, "FAIL: nvgl_device_create failed (is NVGeForce.kext loaded?)\n");
        return 1;
    }
    const NVAirDeviceDesc *air_desc = nvgl_device_get_air_desc(dev);
    const NVMTLDeviceInfo *hw = nvgl_device_get_hw_info(dev);
    printf("[1] Opened live GPU directly via IOAccelerator: %s (sm_%u, chipset=0x%x, 3D=0x%x, VRAM=%llu MiB)\n",
           nvgl_device_get_chip_name(dev),
           air_desc->sm,
           air_desc->chipset,
           air_desc->cls_eng3d,
           (unsigned long long)(air_desc->vram_bytes >> 20));

    // 2. Compile real Apple PPStream -> Mesa NIR -> Mesa NAK SASS!
    NVPPCompiler *ppc = nvpp_compiler_create(air_desc);
    if (!ppc) {
        fprintf(stderr, "FAIL: nvpp_compiler_create failed\n");
        nvgl_device_destroy(dev);
        return 1;
    }

    NVPPShaderResult *vs = nvpp_compile_ppstream(ppc, kApplePPStreamVS, 124, false, true);
    NVPPShaderResult *fs = nvpp_compile_ppstream(ppc, kApplePPStreamFS, 100, false, true);
    if (!vs || !vs->ok || !fs || !fs->ok) {
        fprintf(stderr, "FAIL: PPStream->NIR->NAK compile failed: vs=%s fs=%s\n",
                vs ? vs->error_msg : "null", fs ? fs->error_msg : "null");
        return 1;
    }
    printf("[2] Compiled Apple PPStream -> Mesa NIR -> Mesa NAK (sm_%u):\n", vs->sm);
    printf("    VS: %u instrs, %u bytes SASS, %u GPRs\n", vs->num_instrs, vs->code_size, vs->num_gprs);
    printf("    FS: %u instrs, %u bytes SASS, %u GPRs\n", fs->num_instrs, fs->code_size, fs->num_gprs);
    if (vs->asm_str) {
        printf("--- VS NAK SASS ---\n%s", vs->asm_str);
    }
    if (fs->asm_str) {
        printf("--- FS NAK SASS ---\n%s", fs->asm_str);
    }

    // 3. Allocate GPU buffers directly through NVGeForce.kext (sysmem CPU+GPU mapped).
    NVGLCommandQueue *q = nvgl_queue_create(dev);
    if (!q) {
        fprintf(stderr, "FAIL: nvgl_queue_create failed\n");
        return 1;
    }

    NVGLBuffer desc_buf {}, shader_buf {}, vb_buf {}, rt_buf {}, pb_buf {};
    const uint32_t W = 64u, H = 64u;
    const uint32_t rt_pitch = W * 4u;
    if (!nvgl_buffer_alloc(dev, 0x200000u, false, false, &desc_buf) ||
        !nvgl_buffer_alloc(dev, 0x10000u, false, false, &shader_buf) ||
        !nvgl_buffer_alloc(dev, 4096u, false, false, &vb_buf) ||
        !nvgl_buffer_alloc(dev, rt_pitch * H, false, false, &rt_buf) ||
        !nvgl_buffer_alloc(dev, 64u * 1024u, false, false, &pb_buf)) {
        fprintf(stderr, "FAIL: nvgl_buffer_alloc failed\n");
        return 1;
    }
    memset(desc_buf.cpu_ptr, 0, desc_buf.size);
    memset(shader_buf.cpu_ptr, 0, shader_buf.size);
    memset(rt_buf.cpu_ptr, 0xCD, rt_buf.size);

    // Upload VS (SPH + SASS) at offset 0 and FS (SPH + SASS) at 256-byte aligned offset.
    const size_t vs_total = sizeof(vs->sph) + vs->code_size;
    const size_t fs_off = align_up(vs_total, 256u);
    const size_t fs_total = sizeof(fs->sph) + fs->code_size;
    memcpy((uint8_t *)shader_buf.cpu_ptr, vs->sph, sizeof(vs->sph));
    memcpy((uint8_t *)shader_buf.cpu_ptr + sizeof(vs->sph), vs->code, vs->code_size);
    memcpy((uint8_t *)shader_buf.cpu_ptr + fs_off, fs->sph, sizeof(fs->sph));
    memcpy((uint8_t *)shader_buf.cpu_ptr + fs_off + sizeof(fs->sph), fs->code, fs->code_size);

    // Upload triangle vertices (GL clip-space [-1, 1]): Red (top), Green (bottom-left), Blue (bottom-right).
    const Vertex verts[3] = {
        {{0.0f, 0.8f}, {1.0f, 0.0f, 0.0f}},
        {{-0.8f, -0.8f}, {0.0f, 1.0f, 0.0f}},
        {{0.8f, -0.8f}, {0.0f, 0.0f, 1.0f}},
    };
    memcpy(vb_buf.cpu_ptr, verts, sizeof(verts));

    // Compute linear RGBA8 texture layout using Mesa NIL + nvmtl_formats.
    NVMTLTextureDesc tdesc {};
    tdesc.mtl_pixel_format = 70u; // MTLPixelFormatRGBA8Unorm
    tdesc.dim = NVMTL_TEX_DIM_2D;
    tdesc.width = W;
    tdesc.height = H;
    tdesc.depth = 1u;
    tdesc.array_len = 1u;
    tdesc.mip_levels = 1u;
    tdesc.sample_count = 1u;
    tdesc.linear = true;
    tdesc.explicit_row_stride_bytes = rt_pitch;
    NVMTLTextureLayout rt_layout {};
    if (!nvmtl_texture_layout_init(hw, &tdesc, &rt_layout)) {
        fprintf(stderr, "FAIL: nvmtl_texture_layout_init failed\n");
        return 1;
    }

    // 4. Encode Turing+ 3D channel init + clear + pipeline + draw pushbuffer!
    NVMTLPushBuf pb {};
    nvmtl_push_init(&pb, (uint32_t *)pb_buf.cpu_ptr, pb_buf.size / 4u, pb_buf.gpu_va);

    const uint64_t zero_va = desc_buf.gpu_va + 0x000000u;
    const uint64_t cb0_va = desc_buf.gpu_va + 0x001000u;
    const uint64_t tic_va = desc_buf.gpu_va + 0x002000u;
    const uint64_t tsc_va = desc_buf.gpu_va + 0x1E2000u;

    bool ok = true;
    ok &= nvmtl_emit_channel_init(hw, &pb, tic_va, 61440u, tsc_va, 3840u, zero_va, cb0_va, 0u, 0u);
    ok &= nvmtl_emit_cb_prologue(hw, &pb, true, true, true, true, true, true);

    NVMTLRenderPassDesc rp {};
    rp.render_width = W;
    rp.render_height = H;
    rp.layer_count = 1u;
    rp.sample_count = 1u;
    rp.color_count = 1u;
    rp.color[0].enabled = true;
    rp.color[0].layout = &rt_layout;
    rp.color[0].gpu_va = rt_buf.gpu_va;
    rp.color[0].load_action = NVMTL_LOAD_CLEAR;
    rp.color[0].clear_color[0] = 16.0 / 255.0;
    rp.color[0].clear_color[1] = 32.0 / 255.0;
    rp.color[0].clear_color[2] = 64.0 / 255.0;
    rp.color[0].clear_color[3] = 1.0;
    ok &= nvmtl_emit_render_pass_begin(hw, &pb, &rp);

    NVMTLRenderPipelineHW pipe {};
    pipe.vertex_shader.enabled = true;
    pipe.vertex_shader.hdr_gpu_va = shader_buf.gpu_va;
    pipe.vertex_shader.total_size = (uint32_t)vs_total;
    pipe.vertex_shader.num_gprs = vs->num_gprs;
    pipe.fragment_shader.enabled = true;
    pipe.fragment_shader.hdr_gpu_va = shader_buf.gpu_va + fs_off;
    pipe.fragment_shader.total_size = (uint32_t)fs_total;
    pipe.fragment_shader.num_gprs = fs->num_gprs;
    pipe.rasterization_enabled = true;
    pipe.opengl_mode = true;
    pipe.sample_count = 1u;
    pipe.color_count = 1u;
    pipe.blend[0].write_mask = 0xFu;
    pipe.num_vertex_attribs = 2u;
    pipe.vertex_attribs[0].enabled = true;
    pipe.vertex_attribs[0].buffer_index = 0u;
    pipe.vertex_attribs[0].offset = 0u;
    pipe.vertex_attribs[0].mtl_vertex_format = 29u; // Float2
    pipe.vertex_attribs[1].enabled = true;
    pipe.vertex_attribs[1].buffer_index = 0u;
    pipe.vertex_attribs[1].offset = 8u;
    pipe.vertex_attribs[1].mtl_vertex_format = 30u; // Float3
    pipe.vertex_streams[0].enabled = true;
    pipe.vertex_streams[0].stride = sizeof(Vertex);
    ok &= nvmtl_emit_render_pipeline(hw, &pb, &pipe);

    NVMTLViewport vp {0.0, 0.0, (double)W, (double)H, 0.0, 1.0, true};
    NVMTLScissorRect sc {0u, 0u, W, H};
    NVMTLRasterState rs {};
    rs.cull_mode = NVMTL_CULL_NONE;
    rs.front_face = NVMTL_WINDING_CCW;
    rs.fill_mode = NVMTL_FILL_SOLID;
    rs.depth_clip = true;
    rs.opengl_mode = true;
    rs.point_size = 1.0f;
    rs.line_width = 1.0f;
    NVMTLDepthStencilStateHW ds {};
    ds.depth_compare = NVMTL_CMP_ALWAYS;

    ok &= nvmtl_emit_viewport(hw, &pb, 0u, &vp);
    ok &= nvmtl_emit_scissor(hw, &pb, 0u, &sc);
    ok &= nvmtl_emit_raster_state(hw, &pb, &rs);
    ok &= nvmtl_emit_depth_stencil_state(hw, &pb, &ds, 0u, 0u, false, false);
    ok &= nvmtl_emit_vertex_buffer(hw, &pb, 0u, vb_buf.gpu_va, sizeof(verts), sizeof(Vertex), false, 0u);
    ok &= nvmtl_emit_draw_primitives(hw, &pb, NVMTL_PRIM_TRIANGLE, 0u, 3u, 1u, 0u);
    ok &= nvmtl_emit_barrier(hw, &pb);

    if (!ok || !nvmtl_push_validate(&pb)) {
        fprintf(stderr, "FAIL: pushbuffer encoding/validation failed (dwords=%zu)\n", nvmtl_push_dwords(&pb));
        return 1;
    }

    // 5. Submit pushbuffer directly to NVGeForce.kext via IOAccelCommandQueueSubmitCommandBuffers!
    NVMTLGpfifoWireEntry gpfifo {};
    gpfifo.gpu_va = pb_buf.gpu_va;
    gpfifo.dword_count = (uint32_t)nvmtl_push_dwords(&pb);
    gpfifo.flags = NVMTL_GPFIFO_FLAG_SYNC;

    const NVGLBuffer *reads[] = {&pb_buf, &desc_buf, &shader_buf, &vb_buf};
    const NVGLBuffer *writes[] = {&rt_buf};
    printf("[3] Submitting %u pushbuffer dwords directly to NVGeForce.kext (NO Metal)...\n", gpfifo.dword_count);
    if (!nvgl_queue_submit_and_wait(q, &gpfifo, 1u, reads, 4u, writes, 1u, 0u)) {
        fprintf(stderr, "FAIL: GPU submit/wait failed\n");
        return 1;
    }

    // 6. Inspect rendered RGBA8 pixels from RTX 2060!
    const uint8_t *px = (const uint8_t *)rt_buf.cpu_ptr;
    auto sample = [&](uint32_t x, uint32_t y) {
        const uint8_t *p = px + y * rt_pitch + x * 4u;
        printf("    pixel(%2u,%2u) = RGBA(%3u, %3u, %3u, %3u)\n", x, y, p[0], p[1], p[2], p[3]);
    };
    printf("[4] GPU finished! Readback from 64x64 RGBA8 framebuffer:\n");
    sample(2, 2);   // background (clear color ~ 16, 32, 64, 255)
    sample(32, 32); // inside triangle center (~ interpolated RGB)
    sample(32, 12); // near top vertex (reddish or greenish depending on Y orientation)
    sample(12, 52); // near bottom-left vertex
    sample(52, 52); // near bottom-right vertex

    // Also verify NVGLDriver.bundle gld* entry points via dlopen!
    void *bnd = dlopen("build/Release/NVGLDriver/NVGLDriver.bundle/Contents/MacOS/NVGLDriver", RTLD_NOW);
    if (bnd) {
        auto init_fn = (void (*)(const io_service_t *, uint32_t, uint32_t, void *, void *))dlsym(bnd, "gldInitializeLibrary");
        auto ver_fn = (int (*)(int *, int *, int *, int *))dlsym(bnd, "gldGetVersion");
        auto dev_fn = (int (*)(void **, uint32_t, void *))dlsym(bnd, "gldCreateDevice");
        auto str_fn = (const char *(*)(void *, uint32_t))dlsym(bnd, "gldGetDeviceString");
        auto ddev_fn = (void (*)(void *))dlsym(bnd, "gldDestroyDevice");
        io_service_t accels[1] = {IO_OBJECT_NULL};
        init_fn(accels, 0, 1, nullptr, nullptr);
        int maj = 0, min = 0, rev = 0, rid = 0;
        ver_fn(&maj, &min, &rev, &rid);
        void *gdev = nullptr;
        int rc = dev_fn(&gdev, 1, nullptr);
        printf("[5] NVGLDriver.bundle GLD check: ver=%d.%d.%d rid=0x%x rc=%d vendor=\"%s\" renderer=\"%s\" version=\"%s\"\n",
               maj, min, rev, rid, rc,
               gdev ? str_fn(gdev, 0x1F00) : "",
               gdev ? str_fn(gdev, 0x1F01) : "",
               gdev ? str_fn(gdev, 0x1F02) : "");
        if (gdev) {
            ddev_fn(gdev);
        }
        dlclose(bnd);
    }

    // Verify clear background and RGB triangle vertices/interior!
    auto px_at = [&](uint32_t x, uint32_t y) -> const uint8_t * { return px + y * rt_pitch + x * 4u; };
    const uint8_t *bg = px_at(2, 2);
    const uint8_t *top = px_at(32, 12);
    const uint8_t *bl = px_at(12, 52);
    const uint8_t *br = px_at(52, 52);
    const uint8_t *mid = px_at(32, 32);
    const bool pixels_ok =
        (bg[0] == 16 && bg[1] == 32 && bg[2] == 64 && bg[3] == 255) &&
        (top[0] > 200 && top[1] < 40 && top[2] < 40 && top[3] == 255) &&
        (bl[1] > 190 && bl[0] < 40 && bl[2] < 40 && bl[3] == 255) &&
        (br[2] > 190 && br[0] < 40 && br[1] < 40 && br[3] == 255) &&
        (mid[0] > 80 && mid[1] > 40 && mid[2] > 40 && mid[3] == 255);

    nvgl_buffer_free(&pb_buf);
    nvgl_buffer_free(&rt_buf);
    nvgl_buffer_free(&vb_buf);
    nvgl_buffer_free(&shader_buf);
    nvgl_buffer_free(&desc_buf);
    nvgl_queue_destroy(q);
    nvpp_shader_result_destroy(vs);
    nvpp_shader_result_destroy(fs);
    nvpp_compiler_destroy(ppc);
    nvgl_device_destroy(dev);

    printf("[6] Pixel verification: %s\n", pixels_ok ? "PASS" : "FAIL");
    return pixels_ok ? 0 : 1;
}
