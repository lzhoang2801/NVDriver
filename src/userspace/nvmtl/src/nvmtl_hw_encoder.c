//
// nvmtl_hw_encoder.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

#include <math.h>
#include <string.h>

#ifndef HAVE_FUNC_ATTRIBUTE_UNUSED
#define HAVE_FUNC_ATTRIBUTE_UNUSED 1
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#endif

#include "cl906f.h"
#include "clc86f.h"
#include "clc96f.h"
#include "cl9097.h"
#include "cl9297.h"
#include "cl90b5.h"
#include "cl90c0.h"
#include "clb197.h"
#include "clc1b5.h"
#include "clc397.h"
#include "clc3c0.h"
#include "clc597.h"
#include "clc5c0.h"
#include "clc6c0.h"
#include "clc797.h"
#include "clc997.h"
#include "clcab5.h"
#include "clcb97.h"
#include "clcbc0.h"
#include "clcd97.h"
#include "clce97.h"
#include "clcdc0.h"
#include "drf.h"
#include "nv_device_info.h"
#include "nv_push.h"
#include "nv_push_cl906f.h"
#include "nv_push_clc86f.h"
#include "nv_push_cl9097.h"
#include "nv_push_cl9297.h"
#include "nv_push_cla097.h"
#include "nv_push_cl90b5.h"
#include "nv_push_cl90c0.h"
#include "nv_push_cla0c0.h"
#include "nv_push_clb197.h"
#include "nv_push_clb1c0.h"
#include "nv_push_clc1b5.h"
#include "nv_push_clc397.h"
#include "nv_push_clc3c0.h"
#include "nv_push_clc597.h"
#include "nv_push_clc6c0.h"
#include "nv_push_clc797.h"
#include "nv_push_clcab5.h"
#include "nv_push_clcb97.h"
#include "nv_push_clcbc0.h"
#include "nv_push_clcd97.h"
#include "nv_push_clce97.h"
#include "nv_push_clcdc0.h"
#include "nil.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#ifndef SUBC_NVCDC0
#define SUBC_NVCDC0 SUBC_NV90C0
#endif
#ifndef SUBC_NVCBC0
#define SUBC_NVCBC0 SUBC_NV90C0
#endif

_Static_assert(NVMTL_MAX_OBJECT_SHARED_BYTES ==
                   DRF_MASK(NVC597_SET_MESH_INIT_SHADER_LOCAL_BUFFER_LINES) * NVMTL_MESH_SHARED_LINE_BYTES,
               "Object shared memory must fit SET_MESH_INIT_SHADER");

enum {
    NVMTL_ROOT_TABLE_COUNT = 8,
    NVMTL_PS_LOW_WARP_WATERMARK = 8,
    NVMTL_PS_LOW_WATERMARK = 128,
    NVMTL_PS_HIGH_WATERMARK = 4096,
    NVMTL_SUBTILE_REGISTER_FRACTION = 16,
    NVMTL_SUBTILE_OUTPUT_FRACTION = 64,
    NVMTL_SUBTILE_TRIANGLE_FRACTION = 22,
    NVMTL_SUBTILE_QUAD_FRACTION = 32,
    NVMTL_SUBTILE_PERF_KNOB_B = 32,
    NVMTL_SAMPLE_CENTER = 0x88,
};

static const uint64_t shared_window_base = UINT64_C(0xfe000000);
static const uint64_t local_window_base = UINT64_C(0xff000000);

static inline const struct nv_device_info *get_nv_dev(const NVMTLDeviceInfo *dev) {
    return (const struct nv_device_info *)(const void *)dev->nv_dev_raw;
}

static inline const struct nil_image *get_nil_image(const NVMTLTextureLayout *layout) {
    return (const struct nil_image *)(const void *)layout->nil_image_raw;
}

static inline const struct nil_image *get_nil_stencil_image(const NVMTLTextureLayout *layout) {
    return (const struct nil_image *)(const void *)layout->stencil_nil_image_raw;
}

static inline uint32_t float_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static bool push_begin(NVMTLPushBuf *pb, size_t need_dw, struct nv_push *out) {
    if (!pb || !pb->base || pb->overflowed) {
        return false;
    }
    size_t rem = (size_t)(pb->limit - pb->cur);
    if (rem < need_dw) {
        pb->overflowed = true;
        return false;
    }
    nv_push_init(out, pb->cur, rem, SUBC_MASK_ALL);
    return true;
}

static void push_end(NVMTLPushBuf *pb, struct nv_push *p) { pb->cur = p->end; }

void nvmtl_push_init(NVMTLPushBuf *pb, uint32_t *buf, size_t max_dwords, uint64_t gpu_va) {
    if (!pb) {
        return;
    }
    pb->base = buf;
    pb->cur = buf;
    pb->limit = buf ? (buf + max_dwords) : NULL;
    pb->gpu_va = gpu_va;
    pb->overflowed = false;
}

size_t nvmtl_push_dwords(const NVMTLPushBuf *pb) {
    if (!pb || !pb->base || pb->cur < pb->base) {
        return 0u;
    }
    return (size_t)(pb->cur - pb->base);
}

size_t nvmtl_push_bytes(const NVMTLPushBuf *pb) { return nvmtl_push_dwords(pb) * sizeof(uint32_t); }

bool nvmtl_push_validate(const NVMTLPushBuf *pb) {
    if (!pb || !pb->base || pb->overflowed || pb->cur < pb->base || pb->cur > pb->limit) {
        return false;
    }

    const uint32_t *cur = pb->base;
    while (cur < pb->cur) {
        uint32_t hdr = *cur++;
        uint32_t sec_op = NVVAL_GET(hdr, NV906F, DMA, SEC_OP);
        uint32_t subc = NVVAL_GET(hdr, NV906F, DMA, METHOD_SUBCHANNEL);
        if (subc > 4u) {
            return false;
        }
        if (sec_op == NV906F_DMA_SEC_OP_IMMD_DATA_METHOD) {
            continue;
        }
        if (sec_op != NV906F_DMA_SEC_OP_INC_METHOD &&
            sec_op != NV906F_DMA_SEC_OP_NON_INC_METHOD &&
            sec_op != NV906F_DMA_SEC_OP_ONE_INC) {
            return false;
        }
        uint32_t count = NVVAL_GET(hdr, NV906F, DMA, METHOD_COUNT);
        if (count == 0u || (size_t)(pb->cur - cur) < (size_t)count) {
            return false;
        }
        cur += count;
    }

#ifndef NDEBUG
    struct nv_push check;
    nv_push_init(&check, pb->base, (size_t)(pb->limit - pb->base), SUBC_MASK_ALL);
    check.end = pb->cur;
    nv_push_validate(&check);
#endif

    return cur == pb->cur;
}

enum {
    NVMTL_VOLTA_SM_DISP_CTRL = 0x419ba4,
    NVMTL_HOPPER_SM_DISP_CTRL = 0x4243a4,
    NVMTL_SM_DISP_CTRL_SKIP_HELPER_LOADS = BITFIELD_BIT(3),
};

#define NVMTL_MME_DRAW_INDIRECT 0u
#define NVMTL_MME_DRAW_INDEXED_INDIRECT 1u
#define NVMTL_MME_DRAW_MESH_INDIRECT 2u
#define NVMTL_MME_SET_PRIV_REG 3u
#define NVMTL_MME_VISIBILITY 4u

static const uint32_t kMmeDrawIndirect[45] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00140003u, 0x1d180455u, 0x31c10300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x00d40013u, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u, 0x00000003u, 0x1d280000u, 0x31c20300u,
    0x00d41403u, 0x1d380638u, 0x31c30300u, 0x20200003u, 0x03c00000u, 0x302c0300u, 0x10d411c3u, 0x18c00638u, 0xf06c0300u,
    0x6a200003u, 0x18c00543u, 0x707c0300u, 0x2c34543bu, 0x07c00511u, 0xb18c0300u, 0x10d40803u, 0x18c00426u, 0x305c0300u,
    0x20340003u, 0x04c00427u, 0x306c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u, 0x00000003u, 0x18c00000u, 0x318c0300u,
};

static const uint32_t kMmeDrawIndexedIndirect[45] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00140003u, 0x1d180455u, 0x31c10300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x00d40017u, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u, 0x00d41403u, 0x1d280638u, 0x31c20300u,
    0x00000003u, 0x1d380000u, 0x31c30300u, 0x20200003u, 0x03c00000u, 0x302c0300u, 0x20d411c3u, 0x07c00638u, 0xf1c40300u,
    0x2a200003u, 0x07c00543u, 0x708c0300u, 0x2c34543bu, 0x08c00511u, 0xb07c0300u, 0x10d40803u, 0x18c00426u, 0x305c0300u,
    0x20200003u, 0x04c00000u, 0x306c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u, 0x00000003u, 0x18c00000u, 0x318c0300u,
};

/* Validate Y/Z before forming their 32-bit product, then check both halves of (Y * Z) * X before any root write. */
static const uint32_t kMmeDrawMeshIndirect[] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00140003u, 0x1d180455u, 0x31c10300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x00000003u, 0x1d280000u, 0x31c20300u, 0x00d4000fu, 0x18c00456u, 0x31c30300u, 0x00000007u, 0x18c00400u, 0x359c1f00u,
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00000003u, 0x18c00000u, 0x31c38300u, 0x0003ffffu, 0x1b480000u, 0x0e143b00u,
    0x00000003u, 0x18c00400u, 0x128c7300u, 0x00000003u, 0x18c00000u, 0x0e151300u, 0x00000003u, 0x18614000u, 0x00a59b00u,
    0x00000003u, 0x18c00400u, 0x30cc7700u, 0x00000003u, 0x18c02400u, 0x30bc7700u, 0x00000003u, 0x18c00010u, 0x31b68300u,
    0x00000003u, 0x18c00400u, 0x1abc7300u, 0x20d41603u, 0x02c00638u, 0x08071300u, 0x6a201143u, 0x18c00638u, 0xf03c0300u,
    0x20200003u, 0x01c00000u, 0x300c0300u, 0x6a401103u, 0x07c00638u, 0xca179300u, 0x00400003u, 0x0ec00000u, 0x0c781300u,
    0x20200003u, 0x10c00000u, 0x30fc0300u, 0x00d44003u, 0x18c004dau, 0x718c0300u, 0x00d40003u, 0x18c00511u, 0xb18c0300u,
    0x00d43003u, 0x18c00426u, 0x318c0300u, 0x10d40003u, 0x18c00427u, 0x30bc0300u, 0x00000003u, 0x18c00000u, 0x318c0301u,
    0x00000003u, 0x18c00000u, 0x318c0300u,
};

/* NVK MME2 firmware handshake for a masked update of graphics context state. */
static const uint32_t kMmeSetPrivReg[] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00d40003u, 0x18c00411u, 0x31c10300u, 0x10d40003u, 0x18c00740u, 0x300c0300u,
    0x2a200003u, 0x02c00631u, 0x301c0300u, 0x00000003u, 0x18c00000u, 0x31818300u, 0x00000003u, 0x18c02000u, 0xf18c6300u,
    0x00000003u, 0x18c00340u, 0x3191db00u, 0x00d40003u, 0x18c00410u, 0x318c0300u, 0x00000007u, 0x18c007ffu, 0xb43c7700u,
    0x00000003u, 0x18c00000u, 0x318c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u, 0x00000003u, 0x18c00000u, 0x318c0300u,
};

/* MME2 reads the report and optional previous result, then releases two words without touching adjacent slots. */
static const uint32_t kMmeVisibility[] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00000003u, 0x1d180000u, 0x31c10300u, 0x00140003u, 0x1d280455u, 0x31c20300u,
    0x20200003u, 0x01c00000u, 0x300c0300u, 0x00d4000bu, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u,
    0x00000003u, 0x1d380000u, 0x31c30300u, 0x00000003u, 0x18c02002u, 0x705c7700u, 0x20340003u, 0x03c00455u, 0x302c0300u,
    0x00d4000bu, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u, 0x00000003u, 0x1d480000u, 0x31c40300u,
    0x00000003u, 0x18c02000u, 0xb04c7700u, 0x00000001u, 0x273b8000u, 0x10633b00u, 0x00000003u, 0x18c00000u, 0xb04c7700u,
    0x00000001u, 0x27384000u, 0x10630300u, 0x00000003u, 0x18c02001u, 0x304c7700u, 0x00000003u, 0x18c00000u, 0x0e633b00u,
    0x00000003u, 0x18c00000u, 0x0d834b00u, 0x00000003u, 0x18380000u, 0x72633300u, 0x20340003u, 0x03c005b0u, 0x302c0300u,
    0xa0200003u, 0x18c00400u, 0x306c0300u, 0x10585b03u, 0x02584001u, 0x32350300u, 0xa0200003u, 0x18c00400u, 0x307c0300u,
    0x00000003u, 0x18c00000u, 0x318c0301u, 0x00000003u, 0x18c00000u, 0x318c0300u,
};

static bool graphics_slm_size_fits(uint32_t cls, uint64_t size) {
    const uint64_t upper = size >> 32;
    if (cls >= BLACKWELL_B)
        return upper <= DRF_MASK(NVCE97_SET_SHADER_LOCAL_MEMORY_C_SIZE_UPPER);
    if (cls >= BLACKWELL_A)
        return upper <= DRF_MASK(NVCD97_SET_SHADER_LOCAL_MEMORY_C_SIZE_UPPER);
    return upper <= DRF_MASK(NV9097_SET_SHADER_LOCAL_MEMORY_C_SIZE_UPPER);
}

static void emit_graphics_slm(struct nv_push *p, uint32_t cls, uint64_t va, uint64_t size, uint32_t per_warp) {
    P_MTHD(p, NV9097, SET_SHADER_LOCAL_MEMORY_A);
    P_NV9097_SET_SHADER_LOCAL_MEMORY_A(p, (uint32_t)(va >> 32));
    P_NV9097_SET_SHADER_LOCAL_MEMORY_B(p, (uint32_t)va);
    if (cls >= BLACKWELL_B) {
        P_NVCE97_SET_SHADER_LOCAL_MEMORY_C(p, (uint32_t)(size >> 32));
    } else if (cls >= BLACKWELL_A) {
        P_NVCD97_SET_SHADER_LOCAL_MEMORY_C(p, (uint32_t)(size >> 32));
    } else {
        P_NV9097_SET_SHADER_LOCAL_MEMORY_C(p, (uint32_t)(size >> 32));
    }
    P_NV9097_SET_SHADER_LOCAL_MEMORY_D(p, (uint32_t)size);
    P_NV9097_SET_SHADER_LOCAL_MEMORY_E(p, per_warp);
}

bool nvmtl_emit_channel_init(const NVMTLDeviceInfo *dev,
                             NVMTLPushBuf *pb,
                             uint64_t tic_pool_va,
                             uint32_t tic_count,
                             uint64_t tsc_pool_va,
                             uint32_t tsc_count,
                             uint64_t zero_page_va,
                             uint64_t draw_cb0_va,
                             uint64_t slm_gpu_va,
                             uint64_t slm_size_bytes) {
    if (!dev ||
        !pb ||
        tic_count == 0u ||
        tsc_count == 0u ||
        (slm_gpu_va && !graphics_slm_size_fits(dev->cls_eng3d, slm_size_bytes))) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    struct nv_push p;
    if (!push_begin(pb, 732u + 5u + ARRAY_SIZE(kMmeVisibility), &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_OBJECT);
    P_NV9097_SET_OBJECT(&p,
                        {
                            .class_id = dev->cls_eng3d,
                            .engine_id = 0,
                        });

    P_MTHD(&p, NV90C0, SET_OBJECT);
    P_NV90C0_SET_OBJECT(&p,
                        {
                            .class_id = dev->cls_compute,
                            .engine_id = 0,
                        });

    if (dev->cls_copy != 0u) {
        /* GRCE copy engine binds on hardware subchannel 4 via SET_OBJECT (method 0). */
        __push_mthd_size(&p, SUBC_NV90B5, NV906F_SET_OBJECT, 1u);
        *p.end++ = (uint32_t)dev->cls_copy;
    }

    /* Hopper+ requires 4 GiB aligned shared memory window. */
    uint64_t smem_win = (dev->cls_compute >= HOPPER_COMPUTE_A) ? (1ull << 32) : shared_window_base;
    P_MTHD(&p, NVC3C0, SET_SHADER_SHARED_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A(&p, (uint32_t)(smem_win >> 32));
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B(&p, (uint32_t)smem_win);

    uint64_t lmem_win = local_window_base;
    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A(&p, (uint32_t)(lmem_win >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B(&p, (uint32_t)lmem_win);

    uint64_t init_per_warp = 0u;
    uint64_t init_per_tpc = 0u;
    uint64_t init_total = 0u;
    if (slm_gpu_va != 0u &&
        nvmtl_compute_slm_layout(dev, 0u, 0u, &init_per_warp, &init_per_tpc, &init_total) &&
        slm_size_bytes >= init_total) {
        if (dev->cls_compute >= BLACKWELL_COMPUTE_A) {
            P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
        } else {
            P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
        }

        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(init_per_tpc >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)init_per_tpc);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, UINT8_MAX);

        emit_graphics_slm(&p, dev->cls_eng3d, slm_gpu_va, slm_size_bytes, (uint32_t)init_per_warp);
    }

    P_MTHD(&p, NVC3C0, SET_TEX_HEADER_POOL_A);
    P_NVC3C0_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NVC3C0_SET_TEX_HEADER_POOL_B(&p, (uint32_t)tic_pool_va);
    P_NVC3C0_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NVC3C0, SET_TEX_SAMPLER_POOL_A);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)tsc_pool_va);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    P_MTHD(&p, NV9097, SET_TEX_HEADER_POOL_A);
    P_NV9097_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NV9097_SET_TEX_HEADER_POOL_B(&p, (uint32_t)tic_pool_va);
    P_NV9097_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NV9097, SET_TEX_SAMPLER_POOL_A);
    P_NV9097_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NV9097_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)tsc_pool_va);
    P_NV9097_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    if (dev->cls_eng3d >= TURING_A) {
        static const struct {
            const uint32_t *code;
            uint32_t words;
        } macros[] = {
            [NVMTL_MME_DRAW_INDIRECT] = {kMmeDrawIndirect, ARRAY_SIZE(kMmeDrawIndirect)},
            [NVMTL_MME_DRAW_INDEXED_INDIRECT] = {kMmeDrawIndexedIndirect, ARRAY_SIZE(kMmeDrawIndexedIndirect)},
            [NVMTL_MME_DRAW_MESH_INDIRECT] = {kMmeDrawMeshIndirect, ARRAY_SIZE(kMmeDrawMeshIndirect)},
            [NVMTL_MME_SET_PRIV_REG] = {kMmeSetPrivReg, ARRAY_SIZE(kMmeSetPrivReg)},
            [NVMTL_MME_VISIBILITY] = {kMmeVisibility, ARRAY_SIZE(kMmeVisibility)},
        };
        uint32_t mme_pos = 0u;
        for (uint32_t i = 0u; i < ARRAY_SIZE(macros); ++i) {
            P_MTHD(&p, NV9097, LOAD_MME_START_ADDRESS_RAM_POINTER);
            P_NV9097_LOAD_MME_START_ADDRESS_RAM_POINTER(&p, i);
            P_NV9097_LOAD_MME_START_ADDRESS_RAM(&p, mme_pos);
            P_1INC(&p, NV9097, LOAD_MME_INSTRUCTION_RAM_POINTER);
            P_NV9097_LOAD_MME_INSTRUCTION_RAM_POINTER(&p, mme_pos);
            P_INLINE_ARRAY(&p, macros[i].code, macros[i].words);
            mme_pos += macros[i].words;
        }
        if (dev->cls_eng3d < BLACKWELL_A)
            P_IMMD(&p, NVC597, SET_MME_DATA_FIFO_CONFIG, FIFO_SIZE_SIZE_4KB);

        /* Helpers need real loads for derivatives and uniform pointers on partially covered quads. */
        P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_SET_PRIV_REG));
        P_INLINE_DATA(&p, 0u);
        P_INLINE_DATA(&p, NVMTL_SM_DISP_CTRL_SKIP_HELPER_LOADS);
        P_INLINE_DATA(&p, dev->cls_eng3d >= HOPPER_A ? NVMTL_HOPPER_SM_DISP_CTRL : NVMTL_VOLTA_SM_DISP_CTRL);
    }
    if (dev->cls_eng3d >= HOPPER_A) {
        P_IMMD(&p, NVCB97, SET_TEXTURE_HEADER_VERSION, 1u);
    }
    if (dev->cls_compute >= HOPPER_COMPUTE_A) {
        P_IMMD(&p, NVCBC0, SET_TEXTURE_HEADER_VERSION, 1u);
    }

    P_IMMD(&p, NV9097, SET_RENDER_ENABLE_C, MODE_TRUE);
    P_IMMD(&p, NV9097, SET_Z_COMPRESSION, ENABLE_FALSE);
    P_IMMD(&p, NVB197, SET_STENCIL_COMPRESSION, ENABLE_FALSE);
    P_MTHD(&p, NV9097, SET_COLOR_COMPRESSION(0));
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        P_NV9097_SET_COLOR_COMPRESSION(&p, i, ENABLE_FALSE);
    }
    P_IMMD(&p, NV9097, SET_SHADER_LOCAL_MEMORY_WINDOW, (uint32_t)lmem_win);
    P_IMMD(&p, NV9097, SET_SHADER_CACHE_CONTROL, dev->cls_eng3d >= ADA_A);
    P_IMMD(&p, NV9097, SET_ALPHA_TEST, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_TWO_SIDED_LIGHT, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_COLOR_CLAMP, ENABLE_TRUE);
    P_IMMD(&p,
           NV9097,
           SET_PS_SATURATE,
           {
               .output0 = OUTPUT0_FALSE,
               .output1 = OUTPUT1_FALSE,
               .output2 = OUTPUT2_FALSE,
               .output3 = OUTPUT3_FALSE,
               .output4 = OUTPUT4_FALSE,
               .output5 = OUTPUT5_FALSE,
               .output6 = OUTPUT6_FALSE,
               .output7 = OUTPUT7_FALSE,
           });
    P_IMMD(&p, NV9097, SET_CT_MRT_ENABLE, V_TRUE);
    P_IMMD(&p, NV9097, SET_DA_OUTPUT, VERTEX_ID_USES_ARRAY_START_TRUE);
    P_IMMD(&p,
           NV9097,
           SET_ATTRIBUTE_DEFAULT,
           {
               .color_front_diffuse = COLOR_FRONT_DIFFUSE_VECTOR_0001,
               .color_front_specular = COLOR_FRONT_SPECULAR_VECTOR_0001,
               .generic_vector = GENERIC_VECTOR_VECTOR_0001,
               .fixed_fnc_texture = FIXED_FNC_TEXTURE_VECTOR_0001,
               .dx9_color0 = DX9_COLOR0_VECTOR_0001,
               .dx9_color1_to_color15 = DX9_COLOR1_TO_COLOR15_VECTOR_0000,
           });
    P_IMMD(&p,
           NV9097,
           SET_PS_OUTPUT_SAMPLE_MASK_USAGE,
           {
               .enable = ENABLE_TRUE,
               .qualify_by_anti_alias_enable = QUALIFY_BY_ANTI_ALIAS_ENABLE_ENABLE,
           });
    P_IMMD(&p, NVB197, SET_POST_PS_INITIAL_COVERAGE, true);
    P_IMMD(&p, NVB197, SET_OFFSET_RENDER_TARGET_INDEX, BY_VIEWPORT_INDEX_FALSE);
    P_IMMD(&p, NVB197, SET_FILL_VIA_TRIANGLE, MODE_DISABLED);
    P_IMMD(&p, NV9097, SET_BLEND_PER_FORMAT_ENABLE, SNORM8_UNORM16_SNORM16_TRUE);
    P_IMMD(&p, NV9097, SET_BLEND_OPT_CONTROL, ALLOW_FLOAT_PIXEL_KILLS_TRUE);
    P_IMMD(&p, NV9097, SET_BLEND_FLOAT_OPTION, ZERO_TIMES_ANYTHING_IS_ZERO_TRUE);
    P_IMMD(&p,
           NV9097,
           SET_L2_CACHE_CONTROL_FOR_VAF_REQUESTS,
           {
               .system_memory_volatile = false,
               .policy = POLICY_EVICT_NORMAL,
           });
    P_IMMD(&p, NV9097, SET_L2_CACHE_CONTROL_FOR_ROP_PREFETCH_READ_REQUESTS, POLICY_EVICT_NORMAL);
    P_IMMD(&p, NV9097, SET_L2_CACHE_CONTROL_FOR_ROP_NONINTERLOCKED_READ_REQUESTS, POLICY_EVICT_NORMAL);
    P_IMMD(&p, NV9097, SET_L2_CACHE_CONTROL_FOR_ROP_INTERLOCKED_READ_REQUESTS, POLICY_EVICT_NORMAL);
    P_IMMD(&p, NV9097, SET_L2_CACHE_CONTROL_FOR_ROP_NONINTERLOCKED_WRITE_REQUESTS, POLICY_EVICT_NORMAL);
    P_IMMD(&p, NV9097, SET_L2_CACHE_CONTROL_FOR_ROP_INTERLOCKED_WRITE_REQUESTS, POLICY_EVICT_NORMAL);
    P_IMMD(&p, NV9097, SET_VIEWPORT_PIXEL, CENTER_AT_HALF_INTEGERS);
    P_IMMD(&p,
           NV9097,
           SET_WINDOW_ORIGIN,
           {
               .mode = MODE_UPPER_LEFT,
               .flip_y = FLIP_Y_FALSE,
           });
    P_MTHD(&p, NV9097, SET_WINDOW_OFFSET_X);
    P_NV9097_SET_WINDOW_OFFSET_X(&p, 0u);
    P_NV9097_SET_WINDOW_OFFSET_Y(&p, 0u);
    P_IMMD(&p, NV9097, SET_WINDOW_CLIP_ENABLE, V_FALSE);
    P_IMMD(&p, NV9097, SET_CLIP_ID_TEST, ENABLE_FALSE);
    P_IMMD(&p,
           NV9097,
           SET_RT_LAYER,
           {
               .v = 0u,
               .control = CONTROL_V_SELECTS_LAYER,
           });
    P_IMMD(&p, NV9097, SET_VIEWPORT_SCALE_OFFSET, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_VIEWPORT_Z_CLIP, RANGE_ZERO_TO_POSITIVE_W);
    P_IMMD(&p, NV9097, SET_BLEND_SEPARATE_FOR_ALPHA, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_BLEND_STATE_PER_TARGET, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_SINGLE_CT_WRITE_CONTROL, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_SINGLE_ROP_CONTROL, ENABLE_FALSE);
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        P_IMMD(&p,
               NV9097,
               SET_CT_WRITE(i),
               {
                   .r_enable = true,
                   .g_enable = true,
                   .b_enable = true,
                   .a_enable = true,
               });
    }
    P_MTHD(&p, NV9097, SET_SAMPLE_MASK_X0_Y0);
    P_NV9097_SET_SAMPLE_MASK_X0_Y0(&p, UINT16_MAX);
    P_NV9097_SET_SAMPLE_MASK_X1_Y0(&p, UINT16_MAX);
    P_NV9097_SET_SAMPLE_MASK_X0_Y1(&p, UINT16_MAX);
    P_NV9097_SET_SAMPLE_MASK_X1_Y1(&p, UINT16_MAX);
    P_MTHD(&p, NVB197, SET_ANTI_ALIAS_SAMPLE_POSITIONS(0));
    for (uint32_t i = 0u; i < 4u; ++i) {
        P_NVB197_SET_ANTI_ALIAS_SAMPLE_POSITIONS(&p,
                                                 i,
                                                 {
                                                     .x0 = 8u,
                                                     .y0 = 8u,
                                                     .x1 = 8u,
                                                     .y1 = 8u,
                                                     .x2 = 8u,
                                                     .y2 = 8u,
                                                     .x3 = 8u,
                                                     .y3 = 8u,
                                                 });
    }
    P_IMMD(&p, NV9097, SET_TWO_SIDED_STENCIL_TEST, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_SHADE_MODE, V_OGL_SMOOTH);
    P_IMMD(&p, NV9097, SET_POINT_CENTER_MODE, V_OGL);
    P_IMMD(&p, NV9097, SET_EDGE_FLAG, V_TRUE);
    P_IMMD(&p, NV9097, SET_SAMPLER_BINDING, V_INDEPENDENTLY);
    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY_CONTROL, OVERRIDE_USE_SEPARATE_TOPOLOGY_STATE);
    P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_ALIASED_LINE_WIDTH_ENABLE, V_TRUE);

    if (dev->cls_eng3d >= TURING_A) {
        P_MTHD(&p, NVC597, SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(0));
        static const uint32_t sample_order[] = {0xa23eb139u,
                                                0xfb72ea61u,
                                                0xd950c843u,
                                                0x88fac4e5u,
                                                0x1ab3e1b6u,
                                                0xa98fedc2u,
                                                0x2107654bu,
                                                0xe0539773u,
                                                0x698badcfu,
                                                0x71032547u,
                                                0xdef05397u,
                                                0x56789abcu,
                                                0x1234u};
        for (unsigned i = 0; i < ARRAY_SIZE(sample_order); ++i)
            P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, i, sample_order[i]);
    }

    if (dev->cls_eng3d >= TURING_A) {
        P_MTHD(&p, NVC597, SET_ROOT_TABLE_VISIBILITY(0));
        for (uint32_t i = 0u; i < NVMTL_ROOT_TABLE_COUNT; ++i) {
            P_NVC597_SET_ROOT_TABLE_VISIBILITY(
                &p,
                i,
                {
                    .binding_group0_enable = DRF_MASK(NVC597_SET_ROOT_TABLE_VISIBILITY_BINDING_GROUP0_ENABLE),
                    .binding_group1_enable = DRF_MASK(NVC597_SET_ROOT_TABLE_VISIBILITY_BINDING_GROUP1_ENABLE),
                    .binding_group2_enable = DRF_MASK(NVC597_SET_ROOT_TABLE_VISIBILITY_BINDING_GROUP2_ENABLE),
                    .binding_group3_enable = DRF_MASK(NVC597_SET_ROOT_TABLE_VISIBILITY_BINDING_GROUP3_ENABLE),
                    .binding_group4_enable = DRF_MASK(NVC597_SET_ROOT_TABLE_VISIBILITY_BINDING_GROUP4_ENABLE),
                });
        }
    }
    if (dev->cls_eng3d >= AMPERE_B) {
        P_IMMD(&p, NVC797, SET_ROOT_TABLE_PREFETCH, DRF_MASK(NVC797_SET_ROOT_TABLE_PREFETCH_STAGE_ENABLES));
    }

    P_IMMD(&p,
           NV9097,
           SET_PS_WARP_WATERMARKS,
           {
               .low = NVMTL_PS_LOW_WARP_WATERMARK,
               .high = (uint32_t)(nvdev->max_warps_per_mp * nvdev->mp_per_tpc),
           });
    P_IMMD(&p,
           NV9097,
           SET_PS_REGISTER_WATERMARKS,
           {
               .low = NVMTL_PS_LOW_WATERMARK,
               .high = NVMTL_PS_HIGH_WATERMARK,
           });

    P_IMMD(&p, NV9097, SET_ACTIVE_ZCULL_REGION, DRF_MASK(NV9097_SET_ACTIVE_ZCULL_REGION_ID));
    P_IMMD(&p, NV9097, SET_OPPORTUNISTIC_EARLY_Z_HYSTERESIS, ACCUMULATED_PRIM_AREA_THRESHOLD__512);
    P_MTHD(&p, NVC397, SET_SUBTILING_PERF_KNOB_A);
    P_NV9097_SET_SUBTILING_PERF_KNOB_A(
        &p,
        {
            .fraction_of_spm_register_file_per_subtile = NVMTL_SUBTILE_REGISTER_FRACTION,
            .fraction_of_spm_pixel_output_buffer_per_subtile = NVMTL_SUBTILE_OUTPUT_FRACTION,
            .fraction_of_spm_triangle_ram_per_subtile = NVMTL_SUBTILE_TRIANGLE_FRACTION,
            .fraction_of_max_quads_per_subtile = NVMTL_SUBTILE_QUAD_FRACTION,
        });
    P_NV9097_SET_SUBTILING_PERF_KNOB_B(&p, NVMTL_SUBTILE_PERF_KNOB_B);

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_SUBSTITUTE_A);
    P_NV9097_SET_VERTEX_STREAM_SUBSTITUTE_A(&p, (uint32_t)(zero_page_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_SUBSTITUTE_B(&p, (uint32_t)zero_page_va);

    if (draw_cb0_va != 0u) {
        P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, NV_ROOT_CBUF_TOTAL_SIZE);
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, (uint32_t)(draw_cb0_va >> 32));
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)draw_cb0_va);

        for (uint32_t g = 0; g < 5u; ++g) {
            P_IMMD(&p,
                   NV9097,
                   BIND_GROUP_CONSTANT_BUFFER(g),
                   {
                       .valid = VALID_TRUE,
                       .shader_slot = NV_ROOT_CBUF_INDEX,
                   });
        }
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_channel_init(const NVMTLDeviceInfo *dev,
                                     NVMTLPushBuf *pb,
                                     uint64_t tic_pool_va,
                                     uint32_t tic_count,
                                     uint64_t tsc_pool_va,
                                     uint32_t tsc_count,
                                     uint64_t slm_gpu_va,
                                     uint64_t slm_size_bytes) {
    if (!dev || !pb || tic_count == 0u || tsc_count == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 96u, &p)) {
        return false;
    }

    P_MTHD(&p, NV90C0, SET_OBJECT);
    P_NV90C0_SET_OBJECT(&p,
                        {
                            .class_id = dev->cls_compute,
                            .engine_id = 0,
                        });

    if (dev->cls_copy != 0u) {
        __push_mthd_size(&p, SUBC_NV90B5, NV906F_SET_OBJECT, 1u);
        *p.end++ = (uint32_t)dev->cls_copy;
    }

    uint64_t smem_win = (dev->cls_compute >= HOPPER_COMPUTE_A) ? (1ull << 32) : shared_window_base;
    P_MTHD(&p, NVC3C0, SET_SHADER_SHARED_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A(&p, (uint32_t)(smem_win >> 32));
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B(&p, (uint32_t)smem_win);

    uint64_t lmem_win = local_window_base;
    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A(&p, (uint32_t)(lmem_win >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B(&p, (uint32_t)lmem_win);

    uint64_t init_per_warp = 0u;
    uint64_t init_per_tpc = 0u;
    uint64_t init_total = 0u;
    if (slm_gpu_va != 0u &&
        nvmtl_compute_slm_layout(dev, 0u, 0u, &init_per_warp, &init_per_tpc, &init_total) &&
        slm_size_bytes >= init_total) {
        if (dev->cls_compute >= BLACKWELL_COMPUTE_A) {
            P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
        } else {
            P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
        }
        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(init_per_tpc >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)init_per_tpc);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, UINT8_MAX);
    }

    P_MTHD(&p, NVC3C0, SET_TEX_HEADER_POOL_A);
    P_NVC3C0_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NVC3C0_SET_TEX_HEADER_POOL_B(&p, (uint32_t)tic_pool_va);
    P_NVC3C0_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NVC3C0, SET_TEX_SAMPLER_POOL_A);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)tsc_pool_va);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    if (dev->cls_compute >= HOPPER_COMPUTE_A) {
        P_IMMD(&p, NVCBC0, SET_TEXTURE_HEADER_VERSION, 1u);
    }

    push_end(pb, &p);
    return true;
}

static bool begin_graphics_slm(const NVMTLDeviceInfo *dev,
                               NVMTLPushBuf *pb,
                               uint64_t va,
                               uint64_t size,
                               uint32_t per_warp,
                               bool compute,
                               struct nv_push *p) {
    // Reserve two words per P_IMMD when the compiler cannot fold the payload.
    const size_t graphics_dw = 2u + 2u + 6u;
    const size_t compute_dw = 2u + 3u + 4u;
    if (!dev ||
        !va ||
        !size ||
        (va >> 32) > DRF_MASK(NV9097_SET_SHADER_LOCAL_MEMORY_A_ADDRESS_UPPER) ||
        !graphics_slm_size_fits(dev->cls_eng3d, size) ||
        per_warp > DRF_MASK(NV9097_SET_SHADER_LOCAL_MEMORY_E_DEFAULT_SIZE_PER_WARP) ||
        !push_begin(pb, graphics_dw + (compute ? compute_dw : 0u), p)) {
        return false;
    }

    if (compute) {
        P_IMMD(p, NVA0C0, WAIT_FOR_IDLE, 0u);
    }
    P_IMMD(p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_IMMD(p, NV9097, WAIT_FOR_IDLE, 0u);
    return true;
}

bool nvmtl_emit_slm_state_graphics(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t va, uint64_t size, uint32_t per_warp) {
    struct nv_push p;
    if (!begin_graphics_slm(dev, pb, va, size, per_warp, false, &p))
        return false;
    emit_graphics_slm(&p, dev->cls_eng3d, va, size, per_warp);
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_slm_state(const NVMTLDeviceInfo *dev,
                          NVMTLPushBuf *pb,
                          uint64_t slm_gpu_va,
                          uint64_t slm_size_bytes,
                          uint64_t slm_per_tpc,
                          uint32_t slm_per_warp) {
    struct nv_push p;
    if (!slm_per_tpc ||
        (slm_per_tpc >> 32) > DRF_MASK(NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A_SIZE_UPPER) ||
        !begin_graphics_slm(dev, pb, slm_gpu_va, slm_size_bytes, slm_per_warp, true, &p)) {
        return false;
    }

    if (dev->cls_compute >= BLACKWELL_COMPUTE_A) {
        P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
    } else {
        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
    }

    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(slm_per_tpc >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)slm_per_tpc);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, UINT8_MAX);

    emit_graphics_slm(&p, dev->cls_eng3d, slm_gpu_va, slm_size_bytes, slm_per_warp);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_slm_state_compute(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t slm_gpu_va, uint64_t slm_size_bytes, uint64_t slm_per_tpc) {
    if (!dev ||
        !pb ||
        slm_gpu_va == 0u ||
        slm_size_bytes == 0u ||
        slm_per_tpc == 0u ||
        (slm_gpu_va >> 32) > (dev->cls_compute >= BLACKWELL_COMPUTE_A
                                  ? DRF_MASK(NVCDC0_SET_SHADER_LOCAL_MEMORY_A_ADDRESS_UPPER)
                                  : DRF_MASK(NVC3C0_SET_SHADER_LOCAL_MEMORY_A_ADDRESS_UPPER)) ||
        (slm_per_tpc >> 32) > DRF_MASK(NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A_SIZE_UPPER)) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 24u, &p)) {
        return false;
    }

    P_IMMD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    if (dev->cls_compute >= BLACKWELL_COMPUTE_A) {
        P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
    } else {
        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)slm_gpu_va);
    }

    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(slm_per_tpc >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)slm_per_tpc);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, UINT8_MAX);

    push_end(pb, &p);
    return true;
}

static uint32_t to_hw_anti_alias(uint32_t sample_count) {
    switch (sample_count) {
    case 2:
        return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_2X1_D3D;
    case 4:
        return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_2X2;
    case 8:
        return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_4X2_D3D;
    default:
        return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_1X1;
    }
}

void nvmtl_pack_sample_positions(const NVMTLRenderPassDesc *rp, uint32_t words[4]) {
    static const uint8_t default2[] = {0x44, 0xcc};
    static const uint8_t default4[] = {0x26, 0x6e, 0xa2, 0xea};
    static const uint8_t default8[] = {0x59, 0xb7, 0x9d, 0x35, 0xd3, 0x71, 0xfb, 0x1f};
    const uint32_t count = rp->sample_count;
    const uint8_t *pattern = count == 8u ? default8 : count == 4u ? default4 : count == 2u ? default2 : NULL;
    // The raster grid repeats one byte per sample, X in the low nibble and Y in the high.
    for (uint32_t i = 0; i < NV_ROOT_CBUF_SAMPLE_LOCS_COUNT; ++i) {
        const uint32_t s = pattern ? i % count : 0u;
        uint8_t xy = pattern ? pattern[s] : NVMTL_SAMPLE_CENTER;
        if (rp->has_custom_sample_positions && (pattern || count == 1u)) {
            xy = (uint8_t)((rp->sample_pos_y[s] << NVMTL_SAMPLE_COORD_BITS) |
                           (rp->sample_pos_x[s] & (NVMTL_SAMPLE_GRID - 1u)));
        }
        ((uint8_t *)words)[i] = xy;
    }
}

static bool depth_stencil_format(const NVMTLDeviceInfo *dev, const NVMTLRenderPassDesc *rp, uint32_t *format) {
    const NVMTLDepthStencilAttachmentHW *ds = &rp->depth_stencil;
    const NVMTLTextureLayout *layout = ds->layout;
    const uint32_t layers = rp->layer_count ? rp->layer_count : 1u;
    const uint64_t end_slice = (uint64_t)ds->base_slice + (ds->slice_count ? ds->slice_count : layers);
    if (!layout ||
        !ds->gpu_va ||
        end_slice > layout->array_len ||
        ds->mip_level >= layout->mip_levels ||
        ds->mip_level >= get_nil_image(layout)->num_levels) {
        return false;
    }
    NVMTLFormatInfo info;
    if (!nvmtl_format_lookup_for_device(dev, layout->mtl_pixel_format, &info) ||
        !info.zs_format ||
        info.pipe_format != layout->pipe_format ||
        (ds->has_depth && !info.is_depth)) {
        return false;
    }
    const bool split = ds->stencil_layout && ds->stencil_gpu_va != ds->gpu_va;
    if (ds->has_stencil && !split && !info.is_stencil) {
        return false;
    }
    if (ds->stencil_layout) {
        const NVMTLTextureLayout *st = ds->stencil_layout;
        const struct nil_image *plane = st->has_separate_stencil ? get_nil_stencil_image(st) : get_nil_image(st);
        // Both planes share SET_ZT_LAYER. Packed views also share the selected mip.
        if (!ds->has_stencil ||
            !ds->stencil_gpu_va ||
            ds->stencil_mip_level >= st->mip_levels ||
            ds->stencil_mip_level >= plane->num_levels ||
            ds->stencil_base_slice != ds->base_slice ||
            end_slice > st->array_len ||
            (!split && (ds->stencil_mip_level != ds->mip_level || st->pipe_format != layout->pipe_format))) {
            return false;
        }
        if (split) {
            if (!ds->has_depth || dev->cls_eng3d < BLACKWELL_A || plane->format.p_format != PIPE_FORMAT_S8_UINT) {
                return false;
            }
            enum pipe_format combined = (enum pipe_format)info.pipe_format;
            if (combined == PIPE_FORMAT_Z32_FLOAT) {
                combined = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
            } else if (combined == PIPE_FORMAT_Z24X8_UNORM) {
                combined = PIPE_FORMAT_Z24_UNORM_S8_UINT;
            } else if (!info.is_stencil) {
                return false;
            }
            if (!nil_format_supports_depth_stencil(get_nv_dev(dev), combined)) {
                return false;
            }
            info.zs_format = nil_format_to_depth_stencil(combined);
        }
    }
    if (!split && layout->has_separate_stencil && ds->mip_level >= get_nil_stencil_image(layout)->num_levels) {
        return false;
    }
    *format = info.zs_format;
    return *format != 0u;
}

static bool validate_render_targets(const NVMTLDeviceInfo *dev,
                                    const NVMTLRenderPassDesc *rp,
                                    NVMTLFormatInfo formats[NVMTL_MAX_COLOR_TARGETS],
                                    uint32_t *zs_format) {
    if (!dev || !rp || rp->color_count > NVMTL_MAX_COLOR_TARGETS) {
        return false;
    }
    const NVMTLDepthStencilAttachmentHW *ds = &rp->depth_stencil;
    if ((ds->has_depth || ds->has_stencil) && !depth_stencil_format(dev, rp, zs_format)) {
        return false;
    }
    // The backing image owns the strides, but the view determines conversion and clear encoding.
    for (uint32_t i = 0; i < rp->color_count; ++i) {
        const NVMTLColorAttachmentHW *att = &rp->color[i];
        if (!att->enabled) {
            continue;
        }
        if (!att->layout ||
            !att->gpu_va ||
            att->mip_level >= att->layout->mip_levels ||
            att->mip_level >= get_nil_image(att->layout)->num_levels) {
            return false;
        }
        const uint32_t slices = att->slice_count ? att->slice_count : (rp->layer_count ? rp->layer_count : 1u);
        const uint32_t available = att->layout->dim == NVMTL_TEX_DIM_3D
                                       ? nil_image_level_extent_sa(get_nil_image(att->layout), att->mip_level).depth
                                       : att->layout->array_len;
        if ((uint64_t)att->base_slice + slices > available) {
            return false;
        }
        const uint64_t fmt = att->mtl_pixel_format ? att->mtl_pixel_format : att->layout->mtl_pixel_format;
        const enum pipe_format backing = get_nil_image(att->layout)->format.p_format;
        if (!nvmtl_format_lookup_for_device(dev, fmt, &formats[i]) ||
            !formats[i].rt_format ||
            formats[i].block_bytes != util_format_get_blocksize(backing) ||
            formats[i].block_width != util_format_get_blockwidth(backing) ||
            formats[i].block_height != util_format_get_blockheight(backing)) {
            return false;
        }
    }
    return true;
}

bool nvmtl_render_pass_needs_shadow(const NVMTLRenderPassDesc *rp) {
    // Pitched color targets require an entirely pitched, aligned color-only pass.
    const uint32_t alignment = 128u;
    bool linear = false;
    bool tiled = rp->depth_stencil.has_depth || rp->depth_stencil.has_stencil;
    for (uint32_t i = 0; i < rp->color_count; ++i) {
        const NVMTLColorAttachmentHW *att = &rp->color[i];
        if (!att->enabled)
            continue;
        const NVMTLTextureLayout *layout = att->layout;
        if (!layout->is_linear) {
            tiled = true;
            continue;
        }
        linear = true;
        const NVMTLTextureLevel *level = &layout->levels[att->mip_level];
        const uint64_t addr = att->gpu_va + level->offset_bytes + att->base_slice * layout->array_stride_bytes;
        if (addr % alignment ||
            level->row_stride_bytes % alignment ||
            (rp->layer_count > 1 && layout->array_stride_bytes % alignment))
            return true;
    }
    return linear && tiled;
}

bool nvmtl_render_pass_is_valid(const NVMTLDeviceInfo *dev, const NVMTLRenderPassDesc *rp) {
    NVMTLFormatInfo formats[NVMTL_MAX_COLOR_TARGETS];
    uint32_t zs_fmt = 0u;
    return validate_render_targets(dev, rp, formats, &zs_fmt);
}

bool nvmtl_emit_zcull_begin(
    NVMTLPushBuf *pb, const NVMTLZcullLayout *layout, uint64_t address, bool z32, bool reverse, bool load) {
    struct nv_push p;
    if (!nvmtl_zcull_address_valid(layout, address) ||
        !layout->count ||
        layout->count > NVMTL_ZCULL_MAX_SUBREGIONS ||
        !push_begin(pb, NVMTL_ZCULL_MAX_DWORDS, &p))
        return false;
    const uint64_t end = address + layout->size;
    P_IMMD(&p, NV9097, SET_ACTIVE_ZCULL_REGION, 0);
    P_MTHD(&p, NV9097, SET_ZCULL_REGION_LOCATION);
    P_NV9097_SET_ZCULL_REGION_LOCATION(&p, {.start_aliquot = 0, .aliquot_count = layout->aliquots});
    P_NV9097_SET_ZCULL_REGION_ALIQUOTS(&p, layout->aliquots);
    P_MTHD(&p, NV9097, SET_ZCULL_STORAGE_A);
    P_NV9097_SET_ZCULL_STORAGE_A(&p, address >> 32);
    P_NV9097_SET_ZCULL_STORAGE_B(&p, address & UINT32_MAX);
    P_NV9097_SET_ZCULL_STORAGE_C(&p, end >> 32);
    P_NV9097_SET_ZCULL_STORAGE_D(&p, end & UINT32_MAX);
    P_IMMD(&p, NV9097, SET_ZCULL_REGION_FORMAT, TYPE_Z_4X4);
    P_MTHD(&p, NV9097, SET_ZCULL_REGION_SIZE_A);
    P_NV9097_SET_ZCULL_REGION_SIZE_A(&p, layout->width);
    P_NV9097_SET_ZCULL_REGION_SIZE_B(&p, layout->height);
    P_NV9097_SET_ZCULL_REGION_SIZE_C(&p, 1);
    P_NV9097_SET_ZCULL_REGION_PIXEL_OFFSET_C(&p, 0);
    P_MTHD(&p, NV9097, SET_ZCULL_REGION_PIXEL_OFFSET_A);
    P_NV9097_SET_ZCULL_REGION_PIXEL_OFFSET_A(&p, 0);
    P_NV9097_SET_ZCULL_REGION_PIXEL_OFFSET_B(&p, 0);
    P_IMMD(&p, NV9297, SET_ZCULL_SUBREGION, {.enable = true, .normalized_aliquots = layout->normalized});
    P_IMMD(&p, NV9097, SET_ZCULL_CRITERION, {.sfunc = SFUNC_NEVER});
    const uint32_t direction =
        reverse ? NV9097_SET_ZCULL_DIR_FORMAT_ZDIR_GREATER : NV9097_SET_ZCULL_DIR_FORMAT_ZDIR_LESS;
    const uint32_t format = z32 ? NV9097_SET_ZCULL_DIR_FORMAT_ZFORMAT_ZF32_1 : NV9097_SET_ZCULL_DIR_FORMAT_ZFORMAT_FP;
    P_IMMD(&p, NV9097, SET_ZCULL_DIR_FORMAT, {.zdir = direction, .zformat = format});
    P_0INC(&p, NV9297, SET_ZCULL_SUBREGION_ALLOCATION);
    for (uint32_t i = 0; i < layout->count; ++i)
        nv_push_val(&p, NV9297_SET_ZCULL_SUBREGION_ALLOCATION, layout->subregions[i]);
    P_IMMD(&p, NV9297, ASSIGN_ZCULL_SUBREGIONS, layout->algorithm);
    P_IMMD(&p, NV9297, SET_ZCULL_SUBREGION_REPORT_TYPE, {.enable = true, .type = TYPE_DEPTH_TEST});
    P_IMMD(&p, NV9097, SET_ZCULL_STATS, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_ZCULL_BOUNDS, {.z_min_unbounded_enable = false, .z_max_unbounded_enable = false});
    P_IMMD(&p, NV9097, SET_ZCULL, {.z_enable = true, .stencil_enable = false});
    if (load) {
        P_IMMD(&p, NV9097, LOAD_ZCULL, 0);
    } else {
        P_IMMD(&p, NV9097, SET_Z_CLEAR_VALUE, float_bits(reverse ? 0.0f : 1.0f));
        P_IMMD(&p, NV9097, CLEAR_ZCULL_REGION, {.z_enable = true, .make_conservative = true});
    }
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_zcull_end(NVMTLPushBuf *pb, bool store) {
    struct nv_push p;
    if (!push_begin(pb, NVMTL_ZCULL_END_DWORDS, &p))
        return false;
    if (store)
        P_IMMD(&p, NV9097, STORE_ZCULL, 0);
    P_IMMD(&p, NV9097, SET_ACTIVE_ZCULL_REGION, DRF_MASK(NV9097_SET_ACTIVE_ZCULL_REGION_ID));
    push_end(pb, &p);
    return true;
}

static void emit_ct_select(struct nv_push *p, uint32_t count, const uint8_t *map) {
    P_IMMD(p,
           NV9097,
           SET_CT_SELECT,
           {
               .target_count = count ? count : 1u,
               .target0 = map[0],
               .target1 = map[1],
               .target2 = map[2],
               .target3 = map[3],
               .target4 = map[4],
               .target5 = map[5],
               .target6 = map[6],
               .target7 = map[7],
           });
}

bool nvmtl_emit_color_map(NVMTLPushBuf *pb, uint32_t count, const uint8_t *map) {
    struct nv_push p;
    if (!map || count > NVMTL_MAX_COLOR_TARGETS || !push_begin(pb, 2u, &p))
        return false;
    emit_ct_select(&p, count, map);
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_render_pass_begin(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPassDesc *rp) {
    NVMTLFormatInfo formats[NVMTL_MAX_COLOR_TARGETS];
    uint32_t zs_fmt = 0u;
    if (!pb || !validate_render_targets(dev, rp, formats, &zs_fmt) || nvmtl_render_pass_needs_shadow(rp)) {
        return false;
    }
    const uint32_t color_count = rp->color_count;
    uint32_t layer_count = rp->layer_count ? rp->layer_count : 1u;
    uint32_t sample_count = rp->sample_count ? rp->sample_count : 1u;

    struct nv_push p;
    if (!push_begin(pb, 296u + color_count * 24u, &p)) {
        return false;
    }

    P_IMMD(&p,
           NVA097,
           INVALIDATE_SHADER_CACHES_NO_WFI,
           {
               .global_data = GLOBAL_DATA_TRUE,
               .constant = CONSTANT_TRUE,
           });
    P_IMMD(&p, NV9097, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {.lines = LINES_ALL});

    P_MTHD(&p, NV9097, SET_SURFACE_CLIP_HORIZONTAL);
    P_NV9097_SET_SURFACE_CLIP_HORIZONTAL(&p,
                                         {
                                             .x = 0u,
                                             .width = rp->render_width,
                                         });
    P_NV9097_SET_SURFACE_CLIP_VERTICAL(&p,
                                       {
                                           .y = 0u,
                                           .height = rp->render_height,
                                       });

    P_IMMD(&p, NV9097, SET_ANTI_ALIAS, to_hw_anti_alias(sample_count));
    P_MTHD(&p, NVB197, SET_ANTI_ALIAS_SAMPLE_POSITIONS(0));
    uint32_t positions[4];
    nvmtl_pack_sample_positions(rp, positions);
    for (uint32_t i = 0; i < 4u; ++i) {
        P_INLINE_DATA(&p, positions[i]);
    }
    static const uint8_t identity[NVMTL_MAX_COLOR_TARGETS] = {0, 1, 2, 3, 4, 5, 6, 7};
    emit_ct_select(&p, color_count, identity);

    for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        const NVMTLColorAttachmentHW *att = &rp->color[i];
        if (i < color_count && att->enabled) {
            const struct nil_image *img = get_nil_image(att->layout);
            const uint32_t mip = att->mip_level;
            const struct nil_image_level *lvl = &img->levels[mip];
            struct nil_Extent4D_Samples ext_sa = nil_image_level_extent_sa(img, mip);

            uint64_t addr = att->gpu_va + lvl->offset_B;
            if (img->dim != NIL_IMAGE_DIM_3D) {
                addr += (uint64_t)att->base_slice * img->array_stride_B;
            }

            const uint32_t ct_fmt = formats[i].rt_format;
            const uint32_t bpp = formats[i].block_bytes;
            uint32_t slices = att->slice_count ? att->slice_count : layer_count;

            P_MTHD(&p, NV9097, SET_COLOR_TARGET_A(i));
            P_NV9097_SET_COLOR_TARGET_A(&p, i, (uint32_t)(addr >> 32));
            P_NV9097_SET_COLOR_TARGET_B(&p, i, (uint32_t)addr);

            if (lvl->tiling.gob_type != NIL_GOB_TYPE_LINEAR) {
                uint32_t row_stride_el = bpp ? (lvl->row_stride_B / bpp) : ext_sa.width;
                P_NV9097_SET_COLOR_TARGET_WIDTH(&p, i, row_stride_el);
                P_NV9097_SET_COLOR_TARGET_HEIGHT(&p, i, ext_sa.height);
                P_NV9097_SET_COLOR_TARGET_FORMAT(&p, i, ct_fmt);
                P_NV9097_SET_COLOR_TARGET_MEMORY(
                    &p,
                    i,
                    {
                        .block_width = BLOCK_WIDTH_ONE_GOB,
                        .block_height = lvl->tiling.y_log2,
                        .block_depth = lvl->tiling.z_log2,
                        .layout = LAYOUT_BLOCKLINEAR,
                        .third_dimension_control = (img->dim == NIL_IMAGE_DIM_3D)
                                                       ? THIRD_DIMENSION_CONTROL_THIRD_DIMENSION_DEFINES_DEPTH_SIZE
                                                       : THIRD_DIMENSION_CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
                    });
                if (img->dim == NIL_IMAGE_DIM_3D) {
                    P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, ext_sa.depth);
                    P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, 0u);
                    P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, att->base_slice);
                } else {
                    P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, slices);
                    P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, (uint32_t)(img->array_stride_B >> 2));
                    P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, 0u);
                }
            } else {
                P_NV9097_SET_COLOR_TARGET_WIDTH(&p, i, lvl->row_stride_B);
                P_NV9097_SET_COLOR_TARGET_HEIGHT(&p, i, ext_sa.height);
                P_NV9097_SET_COLOR_TARGET_FORMAT(&p, i, ct_fmt);
                P_NV9097_SET_COLOR_TARGET_MEMORY(
                    &p,
                    i,
                    {
                        .layout = LAYOUT_PITCH,
                        .third_dimension_control = THIRD_DIMENSION_CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
                    });
                P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, 1u);
                P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, 0u);
                P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, 0u);
            }
            P_IMMD(&p, NV9097, SET_COLOR_COMPRESSION(i), att->is_compressed ? ENABLE_TRUE : ENABLE_FALSE);
        } else {
            P_MTHD(&p, NV9097, SET_COLOR_TARGET_A(i));
            P_NV9097_SET_COLOR_TARGET_A(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_B(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_WIDTH(&p, i, 64u);
            P_NV9097_SET_COLOR_TARGET_HEIGHT(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_FORMAT(&p, i, V_DISABLED);
            P_NV9097_SET_COLOR_TARGET_MEMORY(&p, i, {.layout = LAYOUT_BLOCKLINEAR});
            P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, layer_count);
            P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, 0u);
            P_IMMD(&p, NV9097, SET_COLOR_COMPRESSION(i), ENABLE_FALSE);
        }
    }

    const NVMTLDepthStencilAttachmentHW *ds = &rp->depth_stencil;
    if (ds->has_depth || ds->has_stencil) {
        const bool separate_st_att = ds->stencil_layout && ds->stencil_gpu_va != ds->gpu_va;
        const struct nil_image *img = get_nil_image(ds->layout);
        const uint32_t mip = ds->mip_level;
        const struct nil_image_level *lvl = &img->levels[mip];
        struct nil_Extent4D_Samples ext_sa = nil_image_level_extent_sa(img, mip);
        uint64_t addr = ds->gpu_va + lvl->offset_B;
        const bool is_blackwell_separate_zs =
            (dev->cls_eng3d >= BLACKWELL_A) && (ds->layout->has_separate_stencil || separate_st_att);
        uint32_t bpp = util_format_get_blocksize(img->format.p_format);
        uint32_t row_stride_el = bpp ? (lvl->row_stride_B / bpp) : ext_sa.width;
        uint32_t slices = ds->slice_count ? ds->slice_count : layer_count;

        P_MTHD(&p, NV9097, SET_ZT_A);
        P_NV9097_SET_ZT_A(&p, (uint32_t)(addr >> 32));
        P_NV9097_SET_ZT_B(&p, (uint32_t)addr);

        if (dev->cls_eng3d >= BLACKWELL_A) {
            P_NVCD97_SET_ZT_FORMAT(&p,
                                   {
                                       .v = zs_fmt,
                                       .stencil_is_separate = is_blackwell_separate_zs,
                                   });
        } else {
            P_NV9097_SET_ZT_FORMAT(&p, zs_fmt);
        }

        P_NV9097_SET_ZT_BLOCK_SIZE(&p,
                                   {
                                       .width = WIDTH_ONE_GOB,
                                       .height = lvl->tiling.y_log2,
                                       .depth = DEPTH_ONE_GOB,
                                   });
        P_NV9097_SET_ZT_ARRAY_PITCH(&p, (uint32_t)(img->array_stride_B >> 2));

        P_IMMD(&p, NV9097, SET_ZT_SELECT, 1u);

        P_MTHD(&p, NV9097, SET_ZT_SIZE_A);
        P_NV9097_SET_ZT_SIZE_A(&p, row_stride_el);
        P_NV9097_SET_ZT_SIZE_B(&p, ext_sa.height);
        P_NV9097_SET_ZT_SIZE_C(&p,
                               {
                                   .third_dimension = ds->base_slice + slices,
                                   .control = CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
                               });
        P_IMMD(&p, NV9097, SET_ZT_LAYER, ds->base_slice);
        P_IMMD(&p, NV9097, SET_Z_COMPRESSION, ds->has_depth && ds->is_compressed ? ENABLE_TRUE : ENABLE_FALSE);
        P_IMMD(&p,
               NVB197,
               SET_STENCIL_COMPRESSION,
               ds->has_stencil && (separate_st_att ? ds->stencil_is_compressed : ds->is_compressed) ? ENABLE_TRUE
                                                                                                    : ENABLE_FALSE);
        P_IMMD(&p, NVC597, SET_ZT_SPARSE, {.enable = ENABLE_FALSE});

        if (dev->cls_eng3d >= BLACKWELL_A &&
            (is_blackwell_separate_zs || img->format.p_format == PIPE_FORMAT_S8_UINT)) {
            const struct nil_image *st_img = NULL;
            uint64_t st_base_va = 0u;
            uint32_t st_mip = mip;
            if (separate_st_att) {
                st_img = ds->stencil_layout->has_separate_stencil ? get_nil_stencil_image(ds->stencil_layout)
                                                                  : get_nil_image(ds->stencil_layout);
                st_base_va =
                    ds->stencil_gpu_va +
                    (ds->stencil_layout->has_separate_stencil ? ds->stencil_layout->stencil_offset_bytes : 0ull);
                st_mip = ds->stencil_mip_level;
            } else if (ds->layout->has_separate_stencil) {
                st_img = get_nil_stencil_image(ds->layout);
                st_base_va = ds->gpu_va + ds->layout->stencil_offset_bytes;
            } else {
                st_img = img;
                st_base_va = ds->gpu_va;
            }
            const struct nil_image_level *st_lvl = &st_img->levels[st_mip];
            struct nil_Extent4D_Samples st_ext_sa = nil_image_level_extent_sa(st_img, st_mip);
            uint64_t st_addr = st_base_va + st_lvl->offset_B;
            uint32_t st_bpp = util_format_get_blocksize(st_img->format.p_format);
            uint32_t st_stride_el = st_bpp ? (st_lvl->row_stride_B / st_bpp) : st_ext_sa.width;

            P_MTHD(&p, NVCD97, SET_ST_A);
            P_NVCD97_SET_ST_A(&p, (uint32_t)(st_addr >> 32));
            P_NVCD97_SET_ST_B(&p, (uint32_t)st_addr);

            P_MTHD(&p, NVCD97, SET_ST_BLOCK_SIZE);
            P_NVCD97_SET_ST_BLOCK_SIZE(&p,
                                       {
                                           .width = WIDTH_ONE_GOB,
                                           .height = st_lvl->tiling.y_log2,
                                           .depth = DEPTH_ONE_GOB,
                                       });
            P_NVCD97_SET_ST_ARRAY_PITCH(&p, (uint32_t)(st_img->array_stride_B >> 2));

            P_MTHD(&p, NVCD97, SET_ST_SIZE_A);
            P_NVCD97_SET_ST_SIZE_A(&p, st_stride_el);
            P_NVCD97_SET_ST_SIZE_B(&p, st_ext_sa.height);
        }
    } else {
        P_IMMD(&p, NV9097, SET_Z_COMPRESSION, ENABLE_FALSE);
        P_IMMD(&p, NVB197, SET_STENCIL_COMPRESSION, ENABLE_FALSE);
        P_IMMD(&p, NV9097, SET_ZT_SELECT, 0u);
    }

    bool any_clear = false;
    bool clear_z = (ds->has_depth && ds->depth_load_action == NVMTL_LOAD_CLEAR);
    bool clear_s = (ds->has_stencil && ds->stencil_load_action == NVMTL_LOAD_CLEAR);
    for (uint32_t i = 0; i < color_count; ++i) {
        if (rp->color[i].enabled && rp->color[i].load_action == NVMTL_LOAD_CLEAR) {
            any_clear = true;
            break;
        }
    }

    if (any_clear || clear_z || clear_s) {
        P_IMMD(&p,
               NV9097,
               SET_CLEAR_SURFACE_CONTROL,
               {
                   .respect_stencil_mask = RESPECT_STENCIL_MASK_FALSE,
                   .use_clear_rect = USE_CLEAR_RECT_TRUE,
                   .use_scissor0 = USE_SCISSOR0_FALSE,
                   .use_viewport_clip0 = USE_VIEWPORT_CLIP0_FALSE,
               });

        P_MTHD(&p, NV9097, SET_CLEAR_RECT_HORIZONTAL);
        P_NV9097_SET_CLEAR_RECT_HORIZONTAL(&p,
                                           {
                                               .xmin = 0u,
                                               .xmax = rp->render_width,
                                           });
        P_NV9097_SET_CLEAR_RECT_VERTICAL(&p,
                                         {
                                             .ymin = 0u,
                                             .ymax = rp->render_height,
                                         });

        if (clear_z) {
            P_IMMD(&p, NV9097, SET_Z_CLEAR_VALUE, float_bits(ds->clear_depth));
        }
        if (clear_s) {
            P_IMMD(&p, NV9097, SET_STENCIL_CLEAR_VALUE, ds->clear_stencil);
        }
        push_end(pb, &p);

        bool pending_zs = (clear_z || clear_s);
        for (uint32_t i = 0; i < color_count; ++i) {
            const NVMTLColorAttachmentHW *att = &rp->color[i];
            if (!att->enabled || att->load_action != NVMTL_LOAD_CLEAR) {
                continue;
            }
            if (!push_begin(pb, 6u, &p)) {
                return false;
            }
            const enum pipe_format pf = (enum pipe_format)formats[i].pipe_format;
            uint32_t clear_u32[4];
            if (pf != PIPE_FORMAT_NONE && util_format_is_pure_sint(pf)) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    clear_u32[c] = (uint32_t)(int32_t)att->clear_color[c];
                }
            } else if (pf != PIPE_FORMAT_NONE && util_format_is_pure_uint(pf)) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    clear_u32[c] = (uint32_t)att->clear_color[c];
                }
            } else {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    clear_u32[c] = float_bits((float)att->clear_color[c]);
                }
            }
            P_MTHD(&p, NV9097, SET_COLOR_CLEAR_VALUE(0));
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 0, clear_u32[0]);
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 1, clear_u32[1]);
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 2, clear_u32[2]);
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 3, clear_u32[3]);
            push_end(pb, &p);

            for (uint32_t layer = 0u; layer < layer_count; ++layer) {
                if (!push_begin(pb, 4u, &p)) {
                    return false;
                }
                P_IMMD(&p,
                       NV9097,
                       CLEAR_SURFACE,
                       {
                           .z_enable = pending_zs && clear_z,
                           .stencil_enable = pending_zs && clear_s,
                           .r_enable = true,
                           .g_enable = true,
                           .b_enable = true,
                           .a_enable = true,
                           .mrt_select = i,
                           .rt_array_index = layer,
                       });
                push_end(pb, &p);
            }
            pending_zs = false;
        }

        if (pending_zs) {
            for (uint32_t layer = 0u; layer < layer_count; ++layer) {
                if (!push_begin(pb, 4u, &p)) {
                    return false;
                }
                P_IMMD(&p,
                       NV9097,
                       CLEAR_SURFACE,
                       {
                           .z_enable = clear_z,
                           .stencil_enable = clear_s,
                           .r_enable = false,
                           .g_enable = false,
                           .b_enable = false,
                           .a_enable = false,
                           .mrt_select = 0u,
                           .rt_array_index = layer,
                       });
                push_end(pb, &p);
            }
        }
        return true;
    }

    push_end(pb, &p);
    return true;
}

static void emit_shader_stage(
    const NVMTLDeviceInfo *dev, struct nv_push *p, uint32_t hw_type, uint32_t bind_group, const NVMTLShaderBindHW *sh) {
    if (!sh || !sh->enabled || sh->hdr_gpu_va == 0u) {
        P_IMMD(p,
               NV9097,
               SET_PIPELINE_SHADER(hw_type),
               {
                   .enable = ENABLE_FALSE,
                   .type = hw_type,
               });
        return;
    }

    P_IMMD(p,
           NV9097,
           SET_PIPELINE_SHADER(hw_type),
           {
               .enable = ENABLE_TRUE,
               .type = hw_type,
           });

    P_MTHD(p, NVC397, SET_PIPELINE_PROGRAM_ADDRESS_A(hw_type));
    P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_A(p, hw_type, (uint32_t)(sh->hdr_gpu_va >> 32));
    P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_B(p, hw_type, (uint32_t)sh->hdr_gpu_va);

    if (dev->cls_eng3d >= AMPERE_B && sh->total_size > 0u) {
        enum { block_bytes = 256 };
        const uint32_t requested = 1u + (sh->total_size - 1u) / block_bytes;
        const uint32_t blocks = MIN2(requested, DRF_MASK(NVC797_SET_PIPELINE_PROGRAM_PREFETCH_SIZE_IN_BLOCKS));
        P_NVC797_SET_PIPELINE_PROGRAM_PREFETCH(p, hw_type, blocks);
    }

    P_MTHD(p, NVC397, SET_PIPELINE_REGISTER_COUNT(hw_type));
    P_NVC397_SET_PIPELINE_REGISTER_COUNT(p, hw_type, sh->num_gprs);
    P_NVC397_SET_PIPELINE_BINDING(p, hw_type, bind_group);
}

static uint32_t to_hw_blend_op(NVMTLBlendOp op) {
    switch (op) {
    case NVMTL_BLEND_OP_SUBTRACT:
        return NV9097_SET_BLEND_COLOR_OP_V_OGL_FUNC_SUBTRACT;
    case NVMTL_BLEND_OP_REVERSE_SUBTRACT:
        return NV9097_SET_BLEND_COLOR_OP_V_OGL_FUNC_REVERSE_SUBTRACT;
    case NVMTL_BLEND_OP_MIN:
        return NV9097_SET_BLEND_COLOR_OP_V_OGL_MIN;
    case NVMTL_BLEND_OP_MAX:
        return NV9097_SET_BLEND_COLOR_OP_V_OGL_MAX;
    case NVMTL_BLEND_OP_ADD:
    default:
        return NV9097_SET_BLEND_COLOR_OP_V_OGL_FUNC_ADD;
    }
}

static uint32_t to_hw_blend_factor(NVMTLBlendFactor f) {
    switch (f) {
    case NVMTL_BLEND_ZERO:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ZERO;
    case NVMTL_BLEND_ONE:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE;
    case NVMTL_BLEND_SRC_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC_COLOR;
    case NVMTL_BLEND_ONE_MINUS_SRC_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_SRC_COLOR;
    case NVMTL_BLEND_SRC_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC_ALPHA;
    case NVMTL_BLEND_ONE_MINUS_SRC_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_SRC_ALPHA;
    case NVMTL_BLEND_DST_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_DST_COLOR;
    case NVMTL_BLEND_ONE_MINUS_DST_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_DST_COLOR;
    case NVMTL_BLEND_DST_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_DST_ALPHA;
    case NVMTL_BLEND_ONE_MINUS_DST_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_DST_ALPHA;
    case NVMTL_BLEND_SRC_ALPHA_SATURATE:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC_ALPHA_SATURATE;
    case NVMTL_BLEND_BLEND_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_CONSTANT_COLOR;
    case NVMTL_BLEND_ONE_MINUS_BLEND_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_CONSTANT_COLOR;
    case NVMTL_BLEND_BLEND_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_CONSTANT_ALPHA;
    case NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_CONSTANT_ALPHA;
    case NVMTL_BLEND_SRC1_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC1COLOR;
    case NVMTL_BLEND_ONE_MINUS_SRC1_COLOR:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_INVSRC1COLOR;
    case NVMTL_BLEND_SRC1_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC1ALPHA;
    case NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_INVSRC1ALPHA;
    default:
        return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE;
    }
}

typedef struct VertexAttribFmt {
    uint32_t widths;
    uint32_t num_type;
    bool swap_rb;
} VertexAttribFmt;

// Metal headers require Objective-C. Keep these C values in sync with the SDK.
static VertexAttribFmt decode_mtl_vertex_format(uint32_t fmt) {
    VertexAttribFmt out = {
        NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32,
        NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT,
        false,
    };

    switch (fmt) {
    case NVMTLVertexFormatUChar2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUChar3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUChar4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatChar2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatChar3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatChar4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatUChar2Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatUChar3Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatUChar4Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatChar2Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatChar3Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatChar4Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatUShort2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUShort3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUShort4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatShort2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatShort3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatShort4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatUShort2Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatUShort3Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatUShort4Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatShort2Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatShort3Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatShort4Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatHalf2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatHalf3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatHalf4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatFloat:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatFloat2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatFloat3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatFloat4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case NVMTLVertexFormatInt:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatInt2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatInt3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatInt4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatUInt:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUInt2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUInt3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatUInt4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatInt1010102Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_A2B10G10R10;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatUInt1010102Normalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_A2B10G10R10;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatUChar4Normalized_BGRA:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        out.swap_rb = true;
        break;
    case NVMTLVertexFormatUChar:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatChar:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatUCharNormalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatCharNormalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatUShort:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case NVMTLVertexFormatShort:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case NVMTLVertexFormatUShortNormalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case NVMTLVertexFormatShortNormalized:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case NVMTLVertexFormatHalf:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    default:
        break;
    }
    return out;
}

enum { NVMTL_RENDER_PIPELINE_DWORDS = 274u };

bool nvmtl_emit_render_pipeline(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe) {
    if (!dev || !pb || !pipe || (pipe->fragment_shader.reads_interlock_ticket && !dev->fragment_interlock)) {
        return false;
    }

    const NVMTLTessellationHW *tess = &pipe->tessellation;
    if (tess->enabled && (pipe->mesh_shader.enabled ||
                          pipe->object_shader.enabled ||
                          !tess->vertex.enabled ||
                          !tess->control.enabled ||
                          !pipe->vertex_shader.enabled ||
                          !tess->vertex.hdr_gpu_va ||
                          !tess->control.hdr_gpu_va ||
                          !pipe->vertex_shader.hdr_gpu_va ||
                          tess->points > NVAIR_MAX_PATCH_POINTS ||
                          !tess->max_factor ||
                          tess->max_factor > NVAIR_MAX_TESS_FACTOR))
        return false;
    if (pipe->object_shader.enabled) {
        const NVMTLShaderBindHW *object = &pipe->object_shader;
        if (object->smem_size > NVMTL_MAX_OBJECT_SHARED_BYTES ||
            object->smem_size > dev->metal_shared_bytes ||
            object->payload_smem_size > object->smem_size ||
            (object->payload_smem_size & (NVAIR_PAYLOAD_ALIGNMENT - 1u)))
            return false;
    }

    uint32_t color_count = pipe->color_count;
    if (color_count > NVMTL_MAX_COLOR_TARGETS) {
        color_count = NVMTL_MAX_COLOR_TARGETS;
    }

    struct nv_push p;
    if (!push_begin(pb, NVMTL_RENDER_PIPELINE_DWORDS, &p)) {
        return false;
    }

    bool mesh_pipe = pipe->mesh_shader.enabled;
    bool has_object = pipe->object_shader.enabled;

    if (mesh_pipe) {
        P_IMMD(&p, NVC597, SET_MESH_CONTROL, ENABLE_TRUE);
        if (has_object) {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->object_shader);
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, &pipe->mesh_shader);
            uint32_t smem_lines =
                (pipe->object_shader.smem_size + NVMTL_MESH_SHARED_LINE_BYTES - 1u) / NVMTL_MESH_SHARED_LINE_BYTES;
            uint32_t payload_lines = (pipe->object_shader.payload_smem_size + NVMTL_MESH_SHARED_LINE_BYTES - 1u) /
                                     NVMTL_MESH_SHARED_LINE_BYTES;
            P_IMMD(&p,
                   NVC597,
                   SET_MESH_INIT_SHADER,
                   {
                       .thread_count = pipe->object_shader.local_size ? pipe->object_shader.local_size : 32u,
                       .local_buffer_lines = smem_lines,
                       .output_to_m_s_lines = payload_lines,
                   });
        } else {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->mesh_shader);
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, NULL);
        }

        uint32_t mesh_topo = pipe->mesh_shader.mesh_topology;
        uint32_t mesh_max_v = pipe->mesh_shader.max_vertices ? pipe->mesh_shader.max_vertices : 64u;
        uint32_t mesh_max_p = pipe->mesh_shader.max_primitives ? pipe->mesh_shader.max_primitives : 64u;
        uint32_t mesh_smem_lines =
            (pipe->mesh_shader.smem_size + NVMTL_MESH_SHARED_LINE_BYTES - 1u) / NVMTL_MESH_SHARED_LINE_BYTES;
        uint32_t mesh_threads = pipe->mesh_shader.local_size ? pipe->mesh_shader.local_size : 32u;

        // Disable shadow RAM filtering while updating mesh shader state so switching between
        // object+mesh and mesh-only pipelines always reprograms hardware stage routing.
        P_IMMD(&p, NV9097, SET_MME_SHADOW_RAM_CONTROL, MODE_METHOD_TRACK);
        P_MTHD(&p, NVC597, SET_MESH_SHADER_A);
        P_NVC597_SET_MESH_SHADER_A(&p,
                                   {
                                       .output_topology = mesh_topo,
                                       .max_vertex = mesh_max_v,
                                       .max_primitive = mesh_max_p,
                                   });
        P_NVC597_SET_MESH_SHADER_B(&p,
                                   {
                                       .shared_mem_lines = mesh_smem_lines,
                                       .thread_count = mesh_threads,
                                   });
        P_IMMD(&p, NV9097, SET_MME_SHADOW_RAM_CONTROL, MODE_METHOD_TRACK_WITH_FILTER);

        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION_INIT, 1u, NULL);
        if (pipe->mesh_shader.has_gs_sph && pipe->mesh_shader.gs_hdr_gpu_va != 0u) {
            P_IMMD(&p,
                   NV9097,
                   SET_PIPELINE_SHADER(NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY),
                   {
                       .enable = ENABLE_TRUE,
                       .type = TYPE_GEOMETRY,
                   });
            P_MTHD(&p, NVC397, SET_PIPELINE_PROGRAM_ADDRESS_A(NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY));
            P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_A(
                &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, (uint32_t)(pipe->mesh_shader.gs_hdr_gpu_va >> 32));
            P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_B(
                &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, (uint32_t)pipe->mesh_shader.gs_hdr_gpu_va);
            P_IMMD(&p, NVC397, SET_GS_MODE, TYPE_ANY);
        } else {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, 3u, NULL);
        }

        P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST);
        P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART, ENABLE_FALSE);
    } else {
        P_IMMD(&p, NVC597, SET_MESH_CONTROL, ENABLE_FALSE);
        if (tess->enabled) {
            // Metal winding in patch coordinates is reversed by the upper-left viewport transform.
            P_IMMD(&p, NV9097, SET_PATCH, 1u);
            P_IMMD(&p,
                   NV9097,
                   SET_TESSELLATION_PARAMETERS,
                   {
                       .domain_type = tess->quad ? DOMAIN_TYPE_QUAD : DOMAIN_TYPE_TRIANGLE,
                       .spacing = tess->fractional_odd    ? SPACING_FRACTIONAL_ODD
                                  : tess->fractional_even ? SPACING_FRACTIONAL_EVEN
                                                          : SPACING_INTEGER,
                       .output_primitives =
                           tess->counter_clockwise ? OUTPUT_PRIMITIVES_TRIANGLES_CW : OUTPUT_PRIMITIVES_TRIANGLES_CCW,
                   });
        }
        emit_shader_stage(
            dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, tess->enabled ? &tess->vertex : &pipe->vertex_shader);
        emit_shader_stage(
            dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION_INIT, 1u, tess->enabled ? &tess->control : NULL);
        emit_shader_stage(
            dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, tess->enabled ? &pipe->vertex_shader : NULL);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, 3u, NULL);
    }

    emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_PIXEL, 4u, &pipe->fragment_shader);

    const bool vtg_writes_layer = mesh_pipe ? pipe->mesh_shader.writes_layer : pipe->vertex_shader.writes_layer;
    const bool vtg_writes_psize =
        pipe->opengl_mode ? pipe->point_size_output_vs
                          : (pipe->point_size_output_vs ||
                             (mesh_pipe ? pipe->mesh_shader.writes_point_size : pipe->vertex_shader.writes_point_size));
    P_IMMD(&p,
           NV9097,
           SET_RT_LAYER,
           {
               .v = 0u,
               .control = vtg_writes_layer ? CONTROL_GEOMETRY_SHADER_SELECTS_LAYER : CONTROL_V_SELECTS_LAYER,
           });
    P_IMMD(&p,
           NV9097,
           SET_ATTRIBUTE_POINT_SIZE,
           {
               .enable = vtg_writes_psize ? ENABLE_TRUE : ENABLE_FALSE,
               .slot = 0u,
           });

    const uint8_t clip_enable = mesh_pipe ? pipe->mesh_shader.clip_enable : pipe->vertex_shader.clip_enable;
    const uint8_t cull_enable = mesh_pipe ? pipe->mesh_shader.cull_enable : pipe->vertex_shader.cull_enable;
    const uint8_t clip_or_cull = (uint8_t)(clip_enable | cull_enable);
    P_IMMD(&p,
           NV9097,
           SET_USER_CLIP_ENABLE,
           {
               .plane0 = (clip_or_cull >> 0) & 1u,
               .plane1 = (clip_or_cull >> 1) & 1u,
               .plane2 = (clip_or_cull >> 2) & 1u,
               .plane3 = (clip_or_cull >> 3) & 1u,
               .plane4 = (clip_or_cull >> 4) & 1u,
               .plane5 = (clip_or_cull >> 5) & 1u,
               .plane6 = (clip_or_cull >> 6) & 1u,
               .plane7 = (clip_or_cull >> 7) & 1u,
           });
    P_IMMD(&p,
           NV9097,
           SET_USER_CLIP_OP,
           {
               .plane0 = (cull_enable >> 0) & 1u,
               .plane1 = (cull_enable >> 1) & 1u,
               .plane2 = (cull_enable >> 2) & 1u,
               .plane3 = (cull_enable >> 3) & 1u,
               .plane4 = (cull_enable >> 4) & 1u,
               .plane5 = (cull_enable >> 5) & 1u,
               .plane6 = (cull_enable >> 6) & 1u,
               .plane7 = (cull_enable >> 7) & 1u,
           });

    if (pipe->fragment_shader.enabled) {
        P_IMMD(&p,
               NV9097,
               SET_API_MANDATED_EARLY_Z,
               pipe->fragment_shader.early_fragment_tests ? ENABLE_TRUE : ENABLE_FALSE);
    }

    P_IMMD(&p, NV9097, SET_RASTER_ENABLE, pipe->rasterization_enabled ? V_TRUE : V_FALSE);
    P_IMMD(&p, NV9097, SET_ANTI_ALIAS_ENABLE, (pipe->sample_count > 1u) ? V_TRUE : V_FALSE);
    const uint16_t sample_mask = (uint16_t)~pipe->disabled_samples;
    P_MTHD(&p, NV9097, SET_SAMPLE_MASK_X0_Y0);
    P_NV9097_SET_SAMPLE_MASK_X0_Y0(&p, sample_mask);
    P_NV9097_SET_SAMPLE_MASK_X1_Y0(&p, sample_mask);
    P_NV9097_SET_SAMPLE_MASK_X0_Y1(&p, sample_mask);
    P_NV9097_SET_SAMPLE_MASK_X1_Y1(&p, sample_mask);
    uint32_t aa_passes =
        (pipe->fragment_shader.enabled && pipe->fragment_shader.uses_sample_shading && pipe->sample_count > 1u)
            ? (pipe->sample_count > 8u ? 8u : pipe->sample_count)
            : 1u;
    if (dev->fragment_interlock) {
        P_IMMD_WORD(&p,
                    NVB197,
                    SET_PIXEL_SHADER_INTERLOCK_CONTROL,
                    {
                        .tile_coalescer_mode = !pipe->fragment_shader.reads_interlock_ticket
                                                   ? TILE_COALESCER_MODE_NO_CONFLICT_DETECT
                                               : aa_passes > 1u ? TILE_COALESCER_MODE_CONFLICT_DETECT_SAMPLE
                                                                : TILE_COALESCER_MODE_CONFLICT_DETECT_PIXEL,
                        .tile_coalescer_tile_size = TILE_COALESCER_TILE_SIZE_TC_TILE_SIZE_16X16,
                        .tile_coalescer_fragment_order = TILE_COALESCER_FRAGMENT_ORDER_TC_FRAGMENT_ORDERED,
                    });
    }
    P_IMMD(&p,
           NV9097,
           SET_HYBRID_ANTI_ALIAS_CONTROL,
           {
               .passes = aa_passes,
               .centroid = (aa_passes > 1u) ? CENTROID_PER_PASS : CENTROID_PER_FRAGMENT,
           });
    P_IMMD(&p,
           NV9097,
           SET_ANTI_ALIAS_ALPHA_CONTROL,
           {
               .alpha_to_coverage = pipe->alpha_to_coverage,
               .alpha_to_one = pipe->alpha_to_one,
           });
    P_IMMD(&p, NV9097, SET_LOGIC_OP, pipe->logic_op_enable ? ENABLE_TRUE : ENABLE_FALSE);
    if (pipe->logic_op_enable) {
        // clang-format off
        static const uint32_t kLogicOpTable[NVMTL_LOGIC_OP_MASK + 1] = {
            NV9097_SET_LOGIC_OP_FUNC_V_CLEAR,         // 0  Clear
            NV9097_SET_LOGIC_OP_FUNC_V_SET,           // 1  Set
            NV9097_SET_LOGIC_OP_FUNC_V_COPY,          // 2  Copy
            NV9097_SET_LOGIC_OP_FUNC_V_COPY_INVERTED, // 3  CopyInverted
            NV9097_SET_LOGIC_OP_FUNC_V_NOOP,          // 4  Noop
            NV9097_SET_LOGIC_OP_FUNC_V_INVERT,        // 5  Invert
            NV9097_SET_LOGIC_OP_FUNC_V_AND,           // 6  And
            NV9097_SET_LOGIC_OP_FUNC_V_NAND,          // 7  Nand
            NV9097_SET_LOGIC_OP_FUNC_V_OR,            // 8  Or
            NV9097_SET_LOGIC_OP_FUNC_V_NOR,           // 9  Nor
            NV9097_SET_LOGIC_OP_FUNC_V_XOR,           // 10 Xor
            NV9097_SET_LOGIC_OP_FUNC_V_EQUIV,         // 11 Equiv
            NV9097_SET_LOGIC_OP_FUNC_V_AND_REVERSE,   // 12 AndReverse
            NV9097_SET_LOGIC_OP_FUNC_V_AND_INVERTED,  // 13 AndInverted
            NV9097_SET_LOGIC_OP_FUNC_V_OR_REVERSE,    // 14 OrReverse
            NV9097_SET_LOGIC_OP_FUNC_V_OR_INVERTED,   // 15 OrInverted
        };
        // clang-format on
        P_IMMD(&p, NV9097, SET_LOGIC_OP_FUNC, kLogicOpTable[pipe->logic_op & NVMTL_LOGIC_OP_MASK]);
    }

    for (uint32_t a = 0; a < color_count; ++a) {
        const NVMTLBlendAttachmentHW *b = &pipe->blend[a];
        P_IMMD(&p, NV9097, SET_BLEND(a), b->blend_enable ? ENABLE_TRUE : ENABLE_FALSE);
        if (b->blend_enable) {
            P_MTHD(&p, NV9097, SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA(a));
            P_NV9097_SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA(&p, a, ENABLE_TRUE);
            P_NV9097_SET_BLEND_PER_TARGET_COLOR_OP(&p, a, to_hw_blend_op(b->rgb_op));
            P_NV9097_SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF(&p, a, to_hw_blend_factor(b->src_rgb));
            P_NV9097_SET_BLEND_PER_TARGET_COLOR_DEST_COEFF(&p, a, to_hw_blend_factor(b->dst_rgb));
            P_NV9097_SET_BLEND_PER_TARGET_ALPHA_OP(&p, a, to_hw_blend_op(b->alpha_op));
            P_NV9097_SET_BLEND_PER_TARGET_ALPHA_SOURCE_COEFF(&p, a, to_hw_blend_factor(b->src_alpha));
            P_NV9097_SET_BLEND_PER_TARGET_ALPHA_DEST_COEFF(&p, a, to_hw_blend_factor(b->dst_alpha));
        }

        P_IMMD(&p,
               NV9097,
               SET_CT_WRITE(a),
               {
                   .r_enable = (b->write_mask & NVMTL_WRITE_RED) != 0u,
                   .g_enable = (b->write_mask & NVMTL_WRITE_GREEN) != 0u,
                   .b_enable = (b->write_mask & NVMTL_WRITE_BLUE) != 0u,
                   .a_enable = (b->write_mask & NVMTL_WRITE_ALPHA) != 0u,
               });
    }

    if (!mesh_pipe) {
        uint32_t count = pipe->num_vertex_attribs;
        if (count > NVMTL_MAX_VERTEX_ATTRIBS) {
            count = NVMTL_MAX_VERTEX_ATTRIBS;
        }
        P_MTHD(&p, NV9097, SET_VERTEX_ATTRIBUTE_A(0));
        for (uint32_t i = 0; i < NVMTL_MAX_VERTEX_ATTRIBS; ++i) {
            const NVMTLVertexAttribHW *va = (i < count) ? &pipe->vertex_attribs[i] : NULL;
            if (va && va->enabled) {
                VertexAttribFmt vf = decode_mtl_vertex_format(va->mtl_vertex_format);
                P_NV9097_SET_VERTEX_ATTRIBUTE_A(&p,
                                                i,
                                                {
                                                    .stream = va->buffer_index,
                                                    .source = SOURCE_ACTIVE,
                                                    .offset = va->offset,
                                                    .component_bit_widths = vf.widths,
                                                    .numerical_type = vf.num_type,
                                                    .swap_r_and_b = vf.swap_rb,
                                                });
            } else {
                P_NV9097_SET_VERTEX_ATTRIBUTE_A(&p,
                                                i,
                                                {
                                                    .source = SOURCE_INACTIVE,
                                                    .component_bit_widths = COMPONENT_BIT_WIDTHS_R32_G32_B32_A32,
                                                    .numerical_type = NUMERICAL_TYPE_NUM_FLOAT,
                                                });
            }
        }
    }

    push_end(pb, &p);
    return true;
}

// Clipping uses the original span to avoid cancellation at fractional origins.
static void viewport_clip(double origin, double span, uint32_t *start, uint32_t *length) {
    const double low = span < 0 ? origin + span : origin;
    const double clipped = CLAMP(low, 0.0, UINT16_MAX);
    *start = (uint32_t)clipped;
    *length = (uint32_t)CLAMP(fabs(span) + MIN2(low, 0.0), 0.0, UINT16_MAX - clipped);
}

bool nvmtl_emit_viewport(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t index, const NVMTLViewport *vp) {
    (void)dev;
    if (!pb || !vp || index >= NVMTL_MAX_VIEWPORTS) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 20u, &p)) {
        return false;
    }

    float sx = (float)(0.5 * vp->width);
    float sy = (float)(-0.5 * vp->height);
    float sz = (float)(vp->zfar - vp->znear);
    float ox = (float)(vp->origin_x + 0.5 * vp->width);
    float oy = (float)(vp->origin_y + 0.5 * vp->height);
    float oz = (float)vp->znear;

    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz) || !isfinite(ox) || !isfinite(oy) || !isfinite(oz))
        return false;

    // OpenGL maps the full [-w, w] depth interval about znear.
    const float near_bound = (float)(vp->opengl_mode ? 2.0 * vp->znear - vp->zfar : vp->znear);
    const float far_bound = (float)vp->zfar;
    if (!isfinite(near_bound) || !isfinite(far_bound))
        return false;
    const float zmin = MIN2(near_bound, far_bound);
    const float zmax = MAX2(near_bound, far_bound);
    uint32_t xmin, ymin, width, height;
    viewport_clip(vp->origin_x, vp->width, &xmin, &width);
    viewport_clip(vp->origin_y, vp->height, &ymin, &height);

    P_MTHD(&p, NV9097, SET_VIEWPORT_SCALE_X(index));
    P_NV9097_SET_VIEWPORT_SCALE_X(&p, index, float_bits(sx));
    P_NV9097_SET_VIEWPORT_SCALE_Y(&p, index, float_bits(sy));
    P_NV9097_SET_VIEWPORT_SCALE_Z(&p, index, float_bits(sz));
    P_NV9097_SET_VIEWPORT_OFFSET_X(&p, index, float_bits(ox));
    P_NV9097_SET_VIEWPORT_OFFSET_Y(&p, index, float_bits(oy));
    P_NV9097_SET_VIEWPORT_OFFSET_Z(&p, index, float_bits(oz));

    P_MTHD(&p, NV9097, SET_VIEWPORT_CLIP_HORIZONTAL(index));
    P_NV9097_SET_VIEWPORT_CLIP_HORIZONTAL(&p,
                                          index,
                                          {
                                              .x0 = xmin,
                                              .width = width,
                                          });
    P_NV9097_SET_VIEWPORT_CLIP_VERTICAL(&p,
                                        index,
                                        {
                                            .y0 = ymin,
                                            .height = height,
                                        });
    P_NV9097_SET_VIEWPORT_CLIP_MIN_Z(&p, index, float_bits(zmin));
    P_NV9097_SET_VIEWPORT_CLIP_MAX_Z(&p, index, float_bits(zmax));

    P_IMMD(&p,
           NVB197,
           SET_VIEWPORT_COORDINATE_SWIZZLE(index),
           {
               .x = X_POS_X,
               .y = Y_POS_Y,
               .z = Z_POS_Z,
               .w = W_POS_W,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_scissor(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t index, const NVMTLScissorRect *sc) {
    (void)dev;
    if (!pb || !sc || index >= NVMTL_MAX_VIEWPORTS) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    const uint32_t xmin = MIN2(sc->x, UINT16_MAX);
    const uint32_t ymin = MIN2(sc->y, UINT16_MAX);
    const uint32_t xmax = xmin + MIN2(sc->width, UINT16_MAX - xmin);
    const uint32_t ymax = ymin + MIN2(sc->height, UINT16_MAX - ymin);

    P_MTHD(&p, NV9097, SET_SCISSOR_ENABLE(index));
    P_NV9097_SET_SCISSOR_ENABLE(&p, index, V_TRUE);
    P_NV9097_SET_SCISSOR_HORIZONTAL(&p,
                                    index,
                                    {
                                        .xmin = xmin,
                                        .xmax = xmax,
                                    });
    P_NV9097_SET_SCISSOR_VERTICAL(&p,
                                  index,
                                  {
                                      .ymin = ymin,
                                      .ymax = ymax,
                                  });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_raster_state(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRasterState *rs) {
    (void)dev;
    if (!pb || !rs) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 64u, &p)) {
        return false;
    }

    uint32_t poly_mode = NV9097_SET_FRONT_POLYGON_MODE_V_FILL;
    if (rs->fill_mode == NVMTL_FILL_LINES) {
        poly_mode = NV9097_SET_FRONT_POLYGON_MODE_V_LINE;
    } else if (rs->fill_mode == NVMTL_FILL_POINTS) {
        poly_mode = NV9097_SET_FRONT_POLYGON_MODE_V_POINT;
    }
    P_MTHD(&p, NV9097, SET_FRONT_POLYGON_MODE);
    P_NV9097_SET_FRONT_POLYGON_MODE(&p, poly_mode);
    P_NV9097_SET_BACK_POLYGON_MODE(&p, poly_mode);

    P_IMMD(&p, NV9097, OGL_SET_CULL, rs->cull_mode != NVMTL_CULL_NONE);
    if (rs->cull_mode != NVMTL_CULL_NONE) {
        uint32_t face =
            (rs->cull_mode == NVMTL_CULL_FRONT) ? NV9097_OGL_SET_CULL_FACE_V_FRONT : NV9097_OGL_SET_CULL_FACE_V_BACK;
        P_IMMD(&p, NV9097, OGL_SET_CULL_FACE, face);
    }

    // With SET_WINDOW_ORIGIN=(UPPER_LEFT, FLIP_Y_FALSE), winding is evaluated in window space.
    uint32_t front_face =
        (rs->front_face == NVMTL_WINDING_CCW) ? NV9097_OGL_SET_FRONT_FACE_V_CCW : NV9097_OGL_SET_FRONT_FACE_V_CW;
    P_IMMD(&p, NV9097, OGL_SET_FRONT_FACE, front_face);
    P_IMMD(&p, NV9097, SET_PROVOKING_VERTEX, rs->provoking_vertex_last ? V_LAST : V_FIRST);

    P_IMMD(&p, NV9097, SET_VIEWPORT_SCALE_OFFSET, rs->viewport_transform_disable ? ENABLE_FALSE : ENABLE_TRUE);
    P_IMMD(
        &p, NV9097, SET_VIEWPORT_Z_CLIP, rs->opengl_mode ? RANGE_NEGATIVE_W_TO_POSITIVE_W : RANGE_ZERO_TO_POSITIVE_W);
    P_IMMD(&p,
           NVC397,
           SET_VIEWPORT_CLIP_CONTROL,
           {
               .min_z_zero_max_z_one = MIN_Z_ZERO_MAX_Z_ONE_FALSE,
               .z_clip_range = rs->depth_clip ? Z_CLIP_RANGE_MINUS_INF_PLUS_INF : Z_CLIP_RANGE_MIN_Z_MAX_Z,
               .pixel_min_z = PIXEL_MIN_Z_CLAMP,
               .pixel_max_z = PIXEL_MAX_Z_CLAMP,
               .geometry_guardband = GEOMETRY_GUARDBAND_SCALE_256,
               .line_point_cull_guardband = LINE_POINT_CULL_GUARDBAND_SCALE_256,
               .geometry_clip = rs->depth_clip ? GEOMETRY_CLIP_FRUSTUM_XYZ_CLIP : GEOMETRY_CLIP_FRUSTUM_XY_CLIP,
               .geometry_guardband_z = rs->depth_clip ? GEOMETRY_GUARDBAND_Z_SCALE_1 : GEOMETRY_GUARDBAND_Z_SCALE_256,
           });
    P_IMMD(&p, NV9097, SET_POINT_SPRITE, ENABLE_TRUE);
    P_IMMD(&p,
           NV9097,
           SET_POINT_SPRITE_SELECT,
           {
               .rmode = RMODE_ZERO,
               .origin = rs->point_coord_lower_left ? ORIGIN_BOTTOM : ORIGIN_TOP,
           });
    P_MTHD(&p, NV9097, SET_POINT_SIZE);
    P_NV9097_SET_POINT_SIZE(&p, float_bits((rs->point_size > 0.0f) ? rs->point_size : 1.0f));
    P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART, rs->primitive_restart_enable ? ENABLE_TRUE : ENABLE_FALSE);
    if (rs->primitive_restart_enable) {
        P_MTHD(&p, NV9097, SET_DA_PRIMITIVE_RESTART_INDEX);
        P_NV9097_SET_DA_PRIMITIVE_RESTART_INDEX(&p, rs->primitive_restart_index);
    }

    bool bias_en = (rs->depth_bias != 0.0f || rs->depth_slope_scale != 0.0f);
    P_MTHD(&p, NV9097, SET_POLY_OFFSET_POINT);
    P_NV9097_SET_POLY_OFFSET_POINT(&p, bias_en);
    P_NV9097_SET_POLY_OFFSET_LINE(&p, bias_en);
    P_NV9097_SET_POLY_OFFSET_FILL(&p, bias_en);
    if (bias_en) {
        P_IMMD(&p, NV9097, SET_DEPTH_BIAS_CONTROL, DEPTH_FORMAT_DEPENDENT_TRUE);
        P_MTHD(&p, NV9097, SET_DEPTH_BIAS);
        P_NV9097_SET_DEPTH_BIAS(&p, float_bits(rs->depth_bias));
        P_MTHD(&p, NV9097, SET_SLOPE_SCALE_DEPTH_BIAS);
        P_NV9097_SET_SLOPE_SCALE_DEPTH_BIAS(&p, float_bits(rs->depth_slope_scale));
        P_MTHD(&p, NV9097, SET_DEPTH_BIAS_CLAMP);
        P_NV9097_SET_DEPTH_BIAS_CLAMP(&p, float_bits(rs->depth_bias_clamp));
    }

    P_IMMD(&p, NV9097, SET_DEPTH_BOUNDS_TEST, rs->depth_bounds_enable ? ENABLE_TRUE : ENABLE_FALSE);
    if (rs->depth_bounds_enable) {
        P_MTHD(&p, NV9097, SET_DEPTH_BOUNDS_MIN);
        P_NV9097_SET_DEPTH_BOUNDS_MIN(&p, float_bits(rs->depth_bounds_min));
        P_NV9097_SET_DEPTH_BOUNDS_MAX(&p, float_bits(rs->depth_bounds_max));
    }

    float lw = (rs->line_width > 0.0f) ? rs->line_width : 1.0f;
    P_MTHD(&p, NV9097, SET_LINE_WIDTH_FLOAT);
    P_NV9097_SET_LINE_WIDTH_FLOAT(&p, float_bits(lw));
    P_NV9097_SET_ALIASED_LINE_WIDTH_FLOAT(&p, float_bits(lw));

    P_MTHD(&p, NV9097, SET_BLEND_CONST_RED);
    P_NV9097_SET_BLEND_CONST_RED(&p, float_bits(rs->blend_color[0]));
    P_NV9097_SET_BLEND_CONST_GREEN(&p, float_bits(rs->blend_color[1]));
    P_NV9097_SET_BLEND_CONST_BLUE(&p, float_bits(rs->blend_color[2]));
    P_NV9097_SET_BLEND_CONST_ALPHA(&p, float_bits(rs->blend_color[3]));

    push_end(pb, &p);
    return true;
}

static uint32_t to_hw_depth_func(NVMTLCompareFunc fn) {
    switch (fn) {
    case NVMTL_CMP_NEVER:
        return NV9097_SET_DEPTH_FUNC_V_OGL_NEVER;
    case NVMTL_CMP_LESS:
        return NV9097_SET_DEPTH_FUNC_V_OGL_LESS;
    case NVMTL_CMP_EQUAL:
        return NV9097_SET_DEPTH_FUNC_V_OGL_EQUAL;
    case NVMTL_CMP_LESS_EQUAL:
        return NV9097_SET_DEPTH_FUNC_V_OGL_LEQUAL;
    case NVMTL_CMP_GREATER:
        return NV9097_SET_DEPTH_FUNC_V_OGL_GREATER;
    case NVMTL_CMP_NOT_EQUAL:
        return NV9097_SET_DEPTH_FUNC_V_OGL_NOTEQUAL;
    case NVMTL_CMP_GREATER_EQUAL:
        return NV9097_SET_DEPTH_FUNC_V_OGL_GEQUAL;
    case NVMTL_CMP_ALWAYS:
    default:
        return NV9097_SET_DEPTH_FUNC_V_OGL_ALWAYS;
    }
}

static uint32_t to_hw_stencil_op(NVMTLStencilOp op) {
    switch (op) {
    case NVMTL_STENCIL_ZERO:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_ZERO;
    case NVMTL_STENCIL_REPLACE:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_REPLACE;
    case NVMTL_STENCIL_INCR_CLAMP:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_INCRSAT;
    case NVMTL_STENCIL_DECR_CLAMP:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_DECRSAT;
    case NVMTL_STENCIL_INVERT:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_INVERT;
    case NVMTL_STENCIL_INCR_WRAP:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_INCR;
    case NVMTL_STENCIL_DECR_WRAP:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_DECR;
    case NVMTL_STENCIL_KEEP:
    default:
        return NV9097_SET_STENCIL_OP_FAIL_V_OGL_KEEP;
    }
}

static void emit_stencil_refs(struct nv_push *p, uint32_t front, uint32_t back) {
    P_IMMD_WORD(p, NV9097, SET_STENCIL_FUNC_REF, front & UINT8_MAX);
    P_IMMD_WORD(p, NV9097, SET_BACK_STENCIL_FUNC_REF, back & UINT8_MAX);
}

bool nvmtl_emit_depth_stencil_state(const NVMTLDeviceInfo *dev,
                                    NVMTLPushBuf *pb,
                                    const NVMTLDepthStencilStateHW *ds,
                                    uint32_t front_ref,
                                    uint32_t back_ref,
                                    bool has_depth,
                                    bool has_stencil) {
    (void)dev;
    if (!pb || !ds) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 32u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_DEPTH_TEST, (ds->depth_test_enable && has_depth) ? ENABLE_TRUE : ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_DEPTH_WRITE, (ds->depth_write_enable && has_depth) ? ENABLE_TRUE : ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_DEPTH_FUNC, to_hw_depth_func(ds->depth_compare));

    bool st_en = (ds->stencil_enable && has_stencil);
    P_IMMD(&p, NV9097, SET_STENCIL_TEST, st_en ? ENABLE_TRUE : ENABLE_FALSE);
    if (st_en) {
        P_MTHD(&p, NV9097, SET_STENCIL_OP_FAIL);
        P_NV9097_SET_STENCIL_OP_FAIL(&p, to_hw_stencil_op(ds->front.stencil_fail));
        P_NV9097_SET_STENCIL_OP_ZFAIL(&p, to_hw_stencil_op(ds->front.depth_fail));
        P_NV9097_SET_STENCIL_OP_ZPASS(&p, to_hw_stencil_op(ds->front.depth_pass));
        P_NV9097_SET_STENCIL_FUNC(&p, to_hw_depth_func(ds->front.compare));

        P_MTHD(&p, NV9097, SET_BACK_STENCIL_OP_FAIL);
        P_NV9097_SET_BACK_STENCIL_OP_FAIL(&p, to_hw_stencil_op(ds->back.stencil_fail));
        P_NV9097_SET_BACK_STENCIL_OP_ZFAIL(&p, to_hw_stencil_op(ds->back.depth_fail));
        P_NV9097_SET_BACK_STENCIL_OP_ZPASS(&p, to_hw_stencil_op(ds->back.depth_pass));
        P_NV9097_SET_BACK_STENCIL_FUNC(&p, to_hw_depth_func(ds->back.compare));

        P_IMMD(&p, NV9097, SET_STENCIL_FUNC_MASK, ds->front.read_mask);
        P_IMMD(&p, NV9097, SET_BACK_STENCIL_FUNC_MASK, ds->back.read_mask);
        P_IMMD(&p, NV9097, SET_STENCIL_MASK, ds->front.write_mask);
        P_IMMD(&p, NV9097, SET_BACK_STENCIL_MASK, ds->back.write_mask);
        emit_stencil_refs(&p, front_ref, back_ref);
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_render_template(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe) {
    _Static_assert(NVMTL_MAX_VERTEX_STREAMS == NV_ROOT_CBUF_MAX_BUFFERS, "Render stream count");
    _Static_assert(NVMTL_RENDER_PIPELINE_DWORDS + 4u * NVMTL_MAX_VERTEX_STREAMS + 2u <= NV_ICB_RENDER_TMPL_MAX_DWORDS,
                   "Render template capacity");
    if (!nvmtl_emit_render_pipeline(dev, pb, pipe) || !nvmtl_emit_vertex_stream_steps(pb, pipe))
        return false;
    if (pipe->stencil_reference.enabled) {
        struct nv_push p;
        if (!push_begin(pb, 2u, &p))
            return false;
        emit_stencil_refs(&p, pipe->stencil_reference.front, pipe->stencil_reference.back);
        push_end(pb, &p);
    }
    return true;
}

static void emit_vertex_step(struct nv_push *p, uint32_t stream, bool per_instance, uint32_t divisor) {
    P_IMMD(p, NV9097, SET_VERTEX_STREAM_INSTANCE_A(stream), per_instance);
    P_IMMD(p, NV9097, SET_VERTEX_STREAM_A_FREQUENCY(stream), divisor ? divisor : 1u);
}

bool nvmtl_emit_vertex_stream_steps(NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe) {
    struct nv_push p;
    if (!pipe || !push_begin(pb, 4u * NVMTL_MAX_VERTEX_STREAMS, &p))
        return false;
    for (uint32_t i = 0; i < NVMTL_MAX_VERTEX_STREAMS; ++i) {
        const NVMTLVertexStreamLayoutHW *stream = &pipe->vertex_streams[i];
        if (stream->enabled)
            emit_vertex_step(&p, i, stream->per_instance, stream->divisor);
    }
    push_end(pb, &p);
    return !pb->overflowed;
}

bool nvmtl_emit_vertex_buffer(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              uint32_t stream,
                              uint64_t gpu_va,
                              uint64_t size_bytes,
                              uint32_t stride,
                              bool per_instance,
                              uint32_t divisor) {
    (void)dev;
    if (!pb || stream >= NVMTL_MAX_VERTEX_STREAMS || stride > DRF_MASK(NV9097_SET_VERTEX_STREAM_A_FORMAT_STRIDE)) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 14u, &p)) {
        return false;
    }

    P_IMMD(&p,
           NV9097,
           SET_VERTEX_STREAM_A_FORMAT(stream),
           {
               .stride = stride,
               .enable = (gpu_va != 0u && size_bytes != 0u),
           });
    emit_vertex_step(&p, stream, per_instance, divisor);

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_A_LOCATION_A(stream));
    P_NV9097_SET_VERTEX_STREAM_A_LOCATION_A(&p, stream, (uint32_t)(gpu_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_A_LOCATION_B(&p, stream, (uint32_t)gpu_va);

    P_MTHD(&p, NVC597, SET_VERTEX_STREAM_SIZE_A(stream));
    P_NVC597_SET_VERTEX_STREAM_SIZE_A(&p, stream, (uint32_t)(size_bytes >> 32));
    P_NVC597_SET_VERTEX_STREAM_SIZE_B(&p, stream, (uint32_t)size_bytes);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_root_cbuf_graphics(const NVMTLDeviceInfo *dev,
                                   NVMTLPushBuf *pb,
                                   uint64_t cbuf_gpu_va,
                                   const NVMTLRootCbuf *cbuf,
                                   uint32_t stage_mask) {
    (void)dev;
    if (!pb || cbuf_gpu_va == 0u || !cbuf) {
        return false;
    }

    const uint32_t dwords = NV_ROOT_CBUF_TOTAL_SIZE / sizeof(uint32_t);
    struct nv_push p;
    if (!push_begin(pb, 28u + dwords, &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, NV_ROOT_CBUF_TOTAL_SIZE);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, (uint32_t)(cbuf_gpu_va >> 32));
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)cbuf_gpu_va);

    P_1INC(&p, NV9097, LOAD_CONSTANT_BUFFER_OFFSET);
    P_NV9097_LOAD_CONSTANT_BUFFER_OFFSET(&p, 0u);
    P_INLINE_ARRAY(&p, (const uint32_t *)(const void *)cbuf, dwords);

    if (stage_mask & (NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_OBJECT)) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(0),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = NV_ROOT_CBUF_INDEX,
               });
    }
    if (stage_mask & NVMTL_STAGE_BIT_TESSELLATION)
        P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(1), {.valid = VALID_TRUE, .shader_slot = NV_ROOT_CBUF_INDEX});
    if (stage_mask & (NVMTL_STAGE_BIT_MESH | NVMTL_STAGE_BIT_TESSELLATION)) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(2),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = NV_ROOT_CBUF_INDEX,
               });
    }
    if (stage_mask & NVMTL_STAGE_BIT_FRAGMENT) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(4),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = NV_ROOT_CBUF_INDEX,
               });
    }
    P_IMMD(&p,
           NVA097,
           INVALIDATE_SHADER_CACHES_NO_WFI,
           {
               .constant = CONSTANT_TRUE,
           });

    push_end(pb, &p);
    return true;
}

uint32_t nvmtl_cbuf_binding_size(const NVMTLDeviceInfo *dev, uint64_t gpu_va, uint32_t size) {
    const uint32_t alignment = dev && dev->cls_eng3d >= TURING_A ? 64u : 256u;
    if (!gpu_va || (gpu_va & (alignment - 1u)) != 0u) {
        return 0u;
    }
    if (size >= NV_HW_CBUF_MAX_BYTES) {
        return NV_HW_CBUF_MAX_BYTES;
    }
    return (size + alignment - 1u) & ~(alignment - 1u);
}

bool nvmtl_emit_bind_cbuf_graphics(const NVMTLDeviceInfo *dev,
                                   NVMTLPushBuf *pb,
                                   uint32_t cbuf_index,
                                   uint64_t cbuf_gpu_va,
                                   uint32_t cbuf_size,
                                   uint32_t stage_mask,
                                   bool invalidate_const) {
    const uint32_t binding_size = nvmtl_cbuf_binding_size(dev, cbuf_gpu_va, cbuf_size);
    if (!pb || !binding_size || stage_mask == 0u || cbuf_index > 7u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 16u, &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, binding_size);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, (uint32_t)(cbuf_gpu_va >> 32));
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)cbuf_gpu_va);

    if (stage_mask & (NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_OBJECT)) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(0),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = cbuf_index,
               });
    }
    if (stage_mask & NVMTL_STAGE_BIT_TESSELLATION)
        P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(1), {.valid = VALID_TRUE, .shader_slot = cbuf_index});
    if (stage_mask & (NVMTL_STAGE_BIT_MESH | NVMTL_STAGE_BIT_TESSELLATION)) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(2),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = cbuf_index,
               });
    }
    if (stage_mask & NVMTL_STAGE_BIT_FRAGMENT) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(4),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = cbuf_index,
               });
    }
    if (invalidate_const) {
        P_IMMD(&p,
               NVA097,
               INVALIDATE_SHADER_CACHES_NO_WFI,
               {
                   .constant = CONSTANT_TRUE,
               });
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_bind_root_cbuf_graphics(const NVMTLDeviceInfo *dev,
                                        NVMTLPushBuf *pb,
                                        uint64_t cbuf_gpu_va,
                                        uint32_t stage_mask) {
    return nvmtl_emit_bind_cbuf_graphics(
        dev, pb, NV_ROOT_CBUF_INDEX, cbuf_gpu_va, NV_ROOT_CBUF_TOTAL_SIZE, stage_mask, true);
}

static uint32_t to_hw_topology(NVMTLPrimitiveType pt) {
    switch (pt) {
    case NVMTL_PRIM_PATCH:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_PATCHLIST;
    case NVMTL_PRIM_POINT:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST;
    case NVMTL_PRIM_LINE:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LINELIST;
    case NVMTL_PRIM_LINE_STRIP:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LINESTRIP;
    case NVMTL_PRIM_TRIANGLE_STRIP:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_TRIANGLESTRIP;
    case NVMTL_PRIM_TRIANGLE:
    default:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_TRIANGLELIST;
    }
}

bool nvmtl_emit_draw_primitives(const NVMTLDeviceInfo *dev,
                                NVMTLPushBuf *pb,
                                NVMTLPrimitiveType prim_type,
                                uint32_t vertex_start,
                                uint32_t vertex_count,
                                uint32_t instance_count,
                                uint32_t base_instance) {
    (void)dev;
    if (!pb || vertex_count == 0u || instance_count == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 16u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_VERTEX_INDEX, 0u);
    P_IMMD(&p, NV9097, SET_VERTEX_ID_BASE, 0u);
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_INSTANCE_INDEX, base_instance);

    P_MTHD(&p, NVC597, SET_DRAW_CONTROL_A);
    P_NVC597_SET_DRAW_CONTROL_A(&p,
                                {
                                    .primitive_id = PRIMITIVE_ID_FIRST,
                                    .instance_id = INSTANCE_ID_FIRST,
                                    .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
                                    .instance_iterate_enable = true,
                                });
    P_NVC597_SET_DRAW_CONTROL_B(&p, instance_count);

    P_MTHD(&p, NVC597, DRAW_VERTEX_ARRAY_BEGIN_END_A);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_A(&p, vertex_start);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_B(&p, vertex_count);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_indexed(const NVMTLDeviceInfo *dev,
                             NVMTLPushBuf *pb,
                             NVMTLPrimitiveType prim_type,
                             uint64_t index_buf_va,
                             uint64_t index_buf_size,
                             NVMTLIndexType index_type,
                             uint32_t index_count,
                             uint32_t instance_count,
                             int32_t base_vertex,
                             uint32_t base_instance) {
    (void)dev;
    if (!pb || index_buf_va == 0u || index_buf_size == 0u || index_count == 0u || instance_count == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 24u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_VERTEX_INDEX, (uint32_t)base_vertex);
    P_IMMD(&p, NV9097, SET_VERTEX_ID_BASE, (uint32_t)base_vertex);
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_INSTANCE_INDEX, base_instance);

    P_MTHD(&p, NV9097, SET_INDEX_BUFFER_A);
    P_NV9097_SET_INDEX_BUFFER_A(&p, (uint32_t)(index_buf_va >> 32));
    P_NV9097_SET_INDEX_BUFFER_B(&p, (uint32_t)index_buf_va);

    P_MTHD(&p, NVC597, SET_INDEX_BUFFER_SIZE_A);
    P_NVC597_SET_INDEX_BUFFER_SIZE_A(&p, (uint32_t)(index_buf_size >> 32));
    P_NVC597_SET_INDEX_BUFFER_SIZE_B(&p, (uint32_t)index_buf_size);

    uint32_t hw_idx_size = (index_type == NVMTL_INDEX_UINT16) ? NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_TWO_BYTES
                                                              : NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_FOUR_BYTES;
    P_IMMD(&p, NV9097, SET_INDEX_BUFFER_E, hw_idx_size);

    P_MTHD(&p, NVC597, SET_DRAW_CONTROL_A);
    P_NVC597_SET_DRAW_CONTROL_A(&p,
                                {
                                    .primitive_id = PRIMITIVE_ID_FIRST,
                                    .instance_id = INSTANCE_ID_FIRST,
                                    .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
                                    .instance_iterate_enable = true,
                                });
    P_NVC597_SET_DRAW_CONTROL_B(&p, instance_count);
    P_NVC597_DRAW_INDEX_BUFFER_BEGIN_END_A(&p, 0u);
    P_NVC597_DRAW_INDEX_BUFFER_BEGIN_END_B(&p, index_count);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_indirect(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLPrimitiveType prim_type,
                              uint64_t indirect_va,
                              uint64_t vs_cb0_va) {
    if (!dev || !pb || indirect_va == 0u || vs_cb0_va == 0u || dev->cls_eng3d < TURING_A) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));
    P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_DRAW_INDIRECT));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)indirect_va);
    P_INLINE_DATA(&p, (uint32_t)(vs_cb0_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)vs_cb0_va);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_indexed_indirect(const NVMTLDeviceInfo *dev,
                                      NVMTLPushBuf *pb,
                                      NVMTLPrimitiveType prim_type,
                                      uint64_t index_buf_va,
                                      uint64_t index_buf_size,
                                      NVMTLIndexType index_type,
                                      uint64_t indirect_va,
                                      uint64_t vs_cb0_va) {
    if (!dev ||
        !pb ||
        index_buf_va == 0u ||
        index_buf_size == 0u ||
        indirect_va == 0u ||
        vs_cb0_va == 0u ||
        dev->cls_eng3d < TURING_A) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 18u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));

    P_MTHD(&p, NV9097, SET_INDEX_BUFFER_A);
    P_NV9097_SET_INDEX_BUFFER_A(&p, (uint32_t)(index_buf_va >> 32));
    P_NV9097_SET_INDEX_BUFFER_B(&p, (uint32_t)index_buf_va);

    P_MTHD(&p, NVC597, SET_INDEX_BUFFER_SIZE_A);
    P_NVC597_SET_INDEX_BUFFER_SIZE_A(&p, (uint32_t)(index_buf_size >> 32));
    P_NVC597_SET_INDEX_BUFFER_SIZE_B(&p, (uint32_t)index_buf_size);

    uint32_t hw_idx_size = (index_type == NVMTL_INDEX_UINT16) ? NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_TWO_BYTES
                                                              : NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_FOUR_BYTES;
    P_IMMD(&p, NV9097, SET_INDEX_BUFFER_E, hw_idx_size);

    P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_DRAW_INDEXED_INDIRECT));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)indirect_va);
    P_INLINE_DATA(&p, (uint32_t)(vs_cb0_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)vs_cb0_va);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_mesh(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    (void)dev;
    if (!pb || !nvmtl_valid_mesh_grid(groups_x, groups_y, groups_z))
        return false;

    const uint32_t total_tasks = groups_x * groups_y * groups_z;

    struct nv_push p;
    if (!push_begin(pb, 14u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST);
    P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_VERTEX_ID_BASE, 0u);
    P_IMMD(&p,
           NVC597,
           SET_DRAW_CONTROL_A,
           {
               .topology = TOPOLOGY_POINTS,
               .primitive_id = PRIMITIVE_ID_FIRST,
               .instance_id = INSTANCE_ID_FIRST,
               .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
               .instance_iterate_enable = false,
               .ignore_global_base_vertex_index = true,
               .ignore_global_base_instance_index = true,
           });
    P_MTHD(&p, NVC597, DRAW_VERTEX_ARRAY_BEGIN_END_A);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_A(&p, 0u);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_B(&p, (uint32_t)total_tasks);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_mesh_indirect(const NVMTLDeviceInfo *dev,
                                   NVMTLPushBuf *pb,
                                   uint64_t indirect_va,
                                   uint64_t first_stage_cb0_va,
                                   const uint32_t threads[3]) {
    if (!dev ||
        !pb ||
        indirect_va == 0u ||
        first_stage_cb0_va == 0u ||
        !threads ||
        !threads[0] ||
        !threads[1] ||
        !threads[2] ||
        dev->cls_eng3d < TURING_A) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST);
    P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART, ENABLE_FALSE);
    P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_DRAW_MESH_INDIRECT));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)indirect_va);
    P_INLINE_DATA(&p, (uint32_t)(first_stage_cb0_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)first_stage_cb0_va);
    for (unsigned axis = 0; axis < 3; ++axis)
        P_INLINE_DATA(&p, threads[axis]);

    push_end(pb, &p);
    return true;
}

static void emit_compute_pcas(struct nv_push *p, uint32_t cls_compute, uint64_t qmd_gpu_va) {
    P_MTHD(p, NVA0C0, SEND_PCAS_A);
    P_NVA0C0_SEND_PCAS_A(p, (uint32_t)(qmd_gpu_va / NVMTL_QMD_ALIGNMENT));
    if (cls_compute <= TURING_COMPUTE_A) {
        P_IMMD_WORD(p,
                    NVA0C0,
                    SEND_SIGNALING_PCAS_B,
                    {
                        .invalidate = INVALIDATE_TRUE,
                        .schedule = SCHEDULE_TRUE,
                    });
    } else {
        P_IMMD_WORD(p, NVC6C0, SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
    }
}

static bool valid_compute_qmd(const NVMTLDeviceInfo *dev, uint64_t qmd_gpu_va) {
    const size_t bytes = dev->cls_compute >= BLACKWELL_COMPUTE_A ? NVAIR_MAX_QMD_SIZE : NVMTL_QMD_ALIGNMENT;
    return nvmtl_qmd_range_valid(qmd_gpu_va, bytes);
}

bool nvmtl_fill_indirect_dispatch_words(const NVMTLDeviceInfo *dev, NVAirIndirectDispatchParams *params) {
    _Static_assert(ARRAY_SIZE(params->push) == NVMTL_COMPUTE_DISPATCH_DWORDS + 1, "Indirect PCAS and NOP");
    if (!dev || !params || !valid_compute_qmd(dev, params->qmd_va))
        return false;
    struct nv_push p;
    nv_push_init(&p, params->push, ARRAY_SIZE(params->push), SUBC_MASK_ALL);
    emit_compute_pcas(&p, dev->cls_compute, params->qmd_va);
    P_IMMD_WORD(&p, NVA0C0, NO_OPERATION, 0u);
    return true;
}

bool nvmtl_emit_compute_dispatch(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t qmd_gpu_va) {
    if (!dev || !pb || !valid_compute_qmd(dev, qmd_gpu_va))
        return false;
    struct nv_push p;
    if (!push_begin(pb, NVMTL_COMPUTE_DISPATCH_DWORDS, &p)) {
        return false;
    }
    emit_compute_pcas(&p, dev->cls_compute, qmd_gpu_va);
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_copy_buffer(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t src_va, uint64_t dst_va, uint64_t size_bytes) {
    (void)dev;
    if (!pb || src_va == 0u || dst_va == 0u) {
        return false;
    }

    // 2D pitch pipelined DMA (128 KiB line x up to 32768 lines = 4 GiB per launch).
    static const uint32_t kLineBytes = 1u << 17;
    static const uint32_t kMaxLines = 1u << 15;

    while (size_bytes > 0u) {
        uint32_t line_len = 0u;
        uint32_t line_cnt = 1u;
        if (size_bytes >= kLineBytes) {
            uint64_t full_lines = size_bytes / kLineBytes;
            if (full_lines > kMaxLines) {
                full_lines = kMaxLines;
            }
            line_len = kLineBytes;
            line_cnt = (uint32_t)full_lines;
        } else {
            line_len = (uint32_t)size_bytes;
            line_cnt = 1u;
        }
        uint64_t chunk = (uint64_t)line_len * (uint64_t)line_cnt;

        struct nv_push p;
        if (!push_begin(pb, 12u, &p)) {
            return false;
        }

        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_va >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)src_va);
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)dst_va);
        P_NV90B5_PITCH_IN(&p, line_len);
        P_NV90B5_PITCH_OUT(&p, line_len);
        P_NV90B5_LINE_LENGTH_IN(&p, line_len);
        P_NV90B5_LINE_COUNT(&p, line_cnt);

        P_IMMD(&p,
               NV90B5,
               LAUNCH_DMA,
               {
                   .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
                   .multi_line_enable = (line_cnt > 1u) ? MULTI_LINE_ENABLE_TRUE : MULTI_LINE_ENABLE_FALSE,
                   .flush_enable = FLUSH_ENABLE_TRUE,
                   .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                   .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
               });

        push_end(pb, &p);
        src_va += chunk;
        dst_va += chunk;
        size_bytes -= chunk;
    }

    return true;
}

static bool emit_fill_buffer_bytes(NVMTLPushBuf *pb, uint64_t dst_va, uint64_t size_bytes, uint32_t fill32) {
    static const uint32_t kLineBytes = 1u << 17;
    static const uint32_t kMaxLines = 1u << 15;
    while (size_bytes > 0u) {
        uint32_t line_len = (size_bytes >= kLineBytes) ? kLineBytes : (uint32_t)size_bytes;
        uint32_t line_cnt =
            (size_bytes >= kLineBytes)
                ? (uint32_t)((size_bytes / kLineBytes > kMaxLines) ? kMaxLines : (size_bytes / kLineBytes))
                : 1u;
        uint64_t chunk = (uint64_t)line_len * (uint64_t)line_cnt;
        struct nv_push p;
        if (!push_begin(pb, 16u, &p)) {
            return false;
        }
        P_MTHD(&p, NV90B5, SET_REMAP_CONST_A);
        P_NV90B5_SET_REMAP_CONST_A(&p, fill32);
        P_NV90B5_SET_REMAP_CONST_B(&p, fill32);
        P_NV90B5_SET_REMAP_COMPONENTS(&p,
                                      {
                                          .dst_x = DST_X_CONST_A,
                                          .dst_y = DST_Y_NO_WRITE,
                                          .dst_z = DST_Z_NO_WRITE,
                                          .dst_w = DST_W_NO_WRITE,
                                          .component_size = COMPONENT_SIZE_ONE,
                                          .num_src_components = NUM_SRC_COMPONENTS_ONE,
                                          .num_dst_components = NUM_DST_COMPONENTS_ONE,
                                      });
        P_MTHD(&p, NVC1B5, OFFSET_OUT_UPPER);
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)dst_va);
        P_NV90B5_PITCH_IN(&p, line_len);
        P_NV90B5_PITCH_OUT(&p, line_len);
        P_NV90B5_LINE_LENGTH_IN(&p, line_len);
        P_NV90B5_LINE_COUNT(&p, line_cnt);
        P_IMMD(&p,
               NV90B5,
               LAUNCH_DMA,
               {
                   .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
                   .multi_line_enable = (line_cnt > 1u) ? MULTI_LINE_ENABLE_TRUE : MULTI_LINE_ENABLE_FALSE,
                   .flush_enable = FLUSH_ENABLE_TRUE,
                   .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                   .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
                   .remap_enable = REMAP_ENABLE_TRUE,
               });
        push_end(pb, &p);
        dst_va += chunk;
        size_bytes -= chunk;
    }
    return true;
}

bool nvmtl_emit_fill_buffer(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t dst_va, uint64_t size_bytes, uint8_t value) {
    (void)dev;
    if (!pb || dst_va == 0u) {
        return false;
    }

    uint32_t fill32 = (uint32_t)value * (UINT32_MAX / UINT8_MAX);
    if ((dst_va & 3u) != 0u && size_bytes > 0u) {
        uint64_t head = 4u - (dst_va & 3u);
        if (head > size_bytes) {
            head = size_bytes;
        }
        if (!emit_fill_buffer_bytes(pb, dst_va, head, fill32)) {
            return false;
        }
        dst_va += head;
        size_bytes -= head;
    }

    static const uint32_t kMaxDim = 1u << 15;
    if (size_bytes >= 4u) {
        struct nv_push hdr;
        if (!push_begin(pb, 8u, &hdr)) {
            return false;
        }
        P_MTHD(&hdr, NV90B5, SET_REMAP_CONST_A);
        P_NV90B5_SET_REMAP_CONST_A(&hdr, fill32);
        P_NV90B5_SET_REMAP_CONST_B(&hdr, fill32);
        P_NV90B5_SET_REMAP_COMPONENTS(&hdr,
                                      {
                                          .dst_x = DST_X_CONST_A,
                                          .dst_y = DST_Y_CONST_A,
                                          .dst_z = DST_Z_CONST_A,
                                          .dst_w = DST_W_CONST_A,
                                          .component_size = COMPONENT_SIZE_FOUR,
                                          .num_src_components = NUM_SRC_COMPONENTS_ONE,
                                          .num_dst_components = NUM_DST_COMPONENTS_ONE,
                                      });
        P_MTHD(&hdr, NV90B5, PITCH_IN);
        P_NV90B5_PITCH_IN(&hdr, kMaxDim * 4u);
        P_NV90B5_PITCH_OUT(&hdr, kMaxDim * 4u);
        push_end(pb, &hdr);

        while (size_bytes >= 4u) {
            uint64_t width = 0u;
            uint64_t height = 1u;
            if (size_bytes >= (uint64_t)kMaxDim * (uint64_t)kMaxDim * 4u) {
                width = kMaxDim;
                height = kMaxDim;
            } else if (size_bytes >= (uint64_t)kMaxDim * 4u) {
                width = kMaxDim;
                height = size_bytes / ((uint64_t)kMaxDim * 4u);
            } else {
                width = size_bytes / 4u;
                height = 1u;
            }
            uint64_t dma_bytes = width * height * 4u;
            struct nv_push p;
            if (!push_begin(pb, 10u, &p)) {
                return false;
            }
            P_MTHD(&p, NVC1B5, OFFSET_OUT_UPPER);
            P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
            P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)dst_va);
            P_MTHD(&p, NV90B5, LINE_LENGTH_IN);
            P_NV90B5_LINE_LENGTH_IN(&p, (uint32_t)width);
            P_NV90B5_LINE_COUNT(&p, (uint32_t)height);
            P_IMMD(&p,
                   NV90B5,
                   LAUNCH_DMA,
                   {
                       .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
                       .multi_line_enable = (height > 1u) ? MULTI_LINE_ENABLE_TRUE : MULTI_LINE_ENABLE_FALSE,
                       .flush_enable = FLUSH_ENABLE_TRUE,
                       .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                       .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
                       .remap_enable = REMAP_ENABLE_TRUE,
                   });
            push_end(pb, &p);
            dst_va += dma_bytes;
            size_bytes -= dma_bytes;
        }
    }

    if (size_bytes > 0u) {
        return emit_fill_buffer_bytes(pb, dst_va, size_bytes, fill32);
    }
    return true;
}

static uint32_t to_blackwell_gob_kind(uint8_t gob_type) {
    switch ((enum nil_gob_type)gob_type) {
    case NIL_GOB_TYPE_BLACKWELL8_BIT:
        return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_8;
    case NIL_GOB_TYPE_BLACKWELL16_BIT:
        return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_16;
    case NIL_GOB_TYPE_BLACKWELL_Z24:
        return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_24;
    case NIL_GOB_TYPE_TURING_COLOR2_D:
    default:
        return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_32;
    }
}

// Remap (2), addresses and pitches (9), two tiled endpoints (9 each) and launch (up to 2).
enum { COPY_LAUNCH_DWORDS = 31 };

struct copy_remap {
    uint8_t src_bpp, dst_bpp, size;
    uint8_t lane[4];
    bool ordered;
};

static bool is_buffer_texture(const NVMTLCopySurface *s) {
    return !s->is_buffer && s->layout && s->layout->is_linear && s->layout->dim == NVMTL_TEX_DIM_1D;
}

static bool copy_axis_fits(uint32_t origin, uint32_t size, uint32_t extent, uint32_t block) {
    return block &&
           size <= extent &&
           origin <= extent - size &&
           origin % block == 0 &&
           (size % block == 0 || origin == extent - size);
}

static bool valid_copy_surface(const NVMTLCopySurface *s, uint32_t width, uint32_t height, uint32_t layers) {
    if (!s || !s->gpu_va)
        return false;
    if (s->is_buffer)
        return true;
    if (is_buffer_texture(s)) {
        const NVMTLTextureLayout *l = s->layout;
        return !s->aspect &&
               !s->mip_level &&
               !s->slice &&
               !s->y &&
               !s->z &&
               height == 1u &&
               layers == 1u &&
               width <= l->width &&
               s->x <= l->width - width;
    }
    if (!s->layout ||
        s->layout->sample_layout >= NIL_SAMPLE_LAYOUT_INVALID ||
        s->layout->sample_layout != get_nil_image(s->layout)->sample_layout ||
        s->mip_level >= get_nil_image(s->layout)->num_levels)
        return false;
    if (s->layout->has_separate_stencil) {
        const struct nil_image *stencil = get_nil_stencil_image(s->layout);
        if (s->mip_level >= stencil->num_levels || stencil->sample_layout != s->layout->sample_layout)
            return false;
    }
    const struct nil_Extent4D_Pixels ext = nil_image_level_extent_px(get_nil_image(s->layout), s->mip_level);
    const bool volume = s->layout->dim == NVMTL_TEX_DIM_3D;
    const uint32_t count = volume ? ext.depth : s->layout->array_len;
    const enum pipe_format format = get_nil_image(s->layout)->format.p_format;
    return layers <= count &&
           (volume ? s->z : s->slice) <= count - layers &&
           copy_axis_fits(s->x, width, ext.width, util_format_get_blockwidth(format)) &&
           copy_axis_fits(s->y, height, ext.height, util_format_get_blockheight(format));
}

bool nvmtl_copy_texture_requirements(const NVMTLDeviceInfo *dev,
                                     const NVMTLCopySurface *src,
                                     const NVMTLCopySurface *dst,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t layers,
                                     NVMTLCopyRequirements *out) {
    if (!dev ||
        dev->sm < NVMTL_MIN_SM ||
        !out ||
        !width ||
        !height ||
        !layers ||
        !valid_copy_surface(src, width, height, layers) ||
        !valid_copy_surface(dst, width, height, layers) ||
        (src->is_buffer && dst->is_buffer))
        return false;
    const NVMTLCopySurface *buf = src->is_buffer ? src : dst->is_buffer ? dst : NULL;
    const NVMTLTextureLayout *layout = src->is_buffer ? dst->layout : src->layout;
    const uint32_t aspect = src->aspect ? src->aspect : dst->aspect;
    if (aspect > NVMTL_COPY_ASPECT_STENCIL || (src->aspect && dst->aspect && src->aspect != dst->aspect))
        return false;
    *out = (NVMTLCopyRequirements) {.dwords = (size_t)layers * COPY_LAUNCH_DWORDS};
    if (is_buffer_texture(src) || is_buffer_texture(dst)) {
        const NVMTLCopySurface *tex = is_buffer_texture(src) ? src : dst;
        const NVMTLCopySurface *other = tex == src ? dst : src;
        NVMTLFormatInfo info;
        if (aspect ||
            !nvmtl_format_lookup_for_device(dev, tex->layout->mtl_pixel_format, &info) ||
            !info.block_bytes ||
            info.is_compressed ||
            info.is_depth ||
            info.is_stencil ||
            width > UINT32_MAX / info.block_bytes ||
            (!other->is_buffer &&
             (other->layout->pipe_format != tex->layout->pipe_format || other->layout->sample_count != 1u)))
            return false;
        out->linear_bpp = info.block_bytes;
        return true;
    }
    const bool packed =
        layout->pipe_format == PIPE_FORMAT_Z24_UNORM_S8_UINT || layout->pipe_format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
    if (aspect && !packed)
        return false;
    if (!buf) {
        const enum pipe_format a = src->layout->pipe_format;
        const enum pipe_format b = dst->layout->pipe_format;
        if (src->layout->sample_count != dst->layout->sample_count ||
            src->layout->sample_layout != dst->layout->sample_layout ||
            src->layout->has_separate_stencil != dst->layout->has_separate_stencil ||
            (a != b && (util_format_is_depth_or_stencil(a) ||
                        util_format_is_depth_or_stencil(b) ||
                        util_format_get_blocksize(a) != util_format_get_blocksize(b) ||
                        util_format_get_blockwidth(a) != util_format_get_blockwidth(b) ||
                        util_format_get_blockheight(a) != util_format_get_blockheight(b))))
            return false;
        if (layout->has_separate_stencil && !aspect)
            out->dwords *= 2u;
        return true;
    }
    if (layout->sample_count != 1u || (packed && !aspect))
        return false;
    if (!aspect)
        return true;
    const uint32_t bpp = aspect == NVMTL_COPY_ASPECT_STENCIL ? 1u : 4u;
    if (width > UINT32_MAX / bpp || (buf->row_stride_bytes && buf->row_stride_bytes < width * bpp))
        return false;
    if (aspect == NVMTL_COPY_ASPECT_STENCIL &&
        get_nil_image(layout)->format.p_format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
        // Bound the intermediate even for a full-size depth attachment.
        const uint32_t limit = 2u << 20;
        if (width > limit / 4u)
            return false;
        out->scratch_pitch = (width * 4u + 255u) & ~255u;
        out->scratch_rows = MIN2(height, limit / out->scratch_pitch);
        out->dwords *= 2ull * (1ull + (height - 1u) / out->scratch_rows);
    }
    return true;
}

static bool emit_copy_texture_plane(const NVMTLDeviceInfo *dev,
                                    NVMTLPushBuf *pb,
                                    const NVMTLCopySurface *src,
                                    const struct nil_image *src_img,
                                    uint64_t src_base_va,
                                    const NVMTLCopySurface *dst,
                                    const struct nil_image *dst_img,
                                    uint64_t dst_base_va,
                                    uint32_t width_px,
                                    uint32_t height_px,
                                    uint32_t depth_or_layers,
                                    const struct copy_remap *map) {
    const uint32_t bpp = src_img   ? util_format_get_blocksize(src_img->format.p_format)
                         : dst_img ? util_format_get_blocksize(dst_img->format.p_format)
                                   : src->bpp;
    const bool remap = map->size != 0u;
    const uint32_t src_bpp = remap ? map->src_bpp : bpp;
    const uint32_t dst_bpp = remap ? map->dst_bpp : bpp;
    if (!src_bpp || !dst_bpp)
        return false;
    const uint32_t src_mip = src->mip_level;
    const uint32_t dst_mip = dst->mip_level;

    const struct nil_image *ref_img = src_img ? src_img : dst_img;
    uint32_t copy_w_el = width_px;
    uint32_t copy_h_el = height_px;
    if (ref_img) {
        struct nil_Extent4D_Pixels cpx = {width_px, height_px, 1u, 1u};
        struct nil_Extent4D_Elements cel = nil_extent4d_px_to_el(cpx, ref_img->format, ref_img->sample_layout);
        copy_w_el = cel.width;
        copy_h_el = cel.height;
    }
    // Remapping changes line length, tiled width and X origin to elements. Pitches remain byte counts.
    const uint32_t length = copy_w_el * (remap ? 1u : bpp);

    uint32_t src_ox = src->x;
    uint32_t src_oy = src->y;
    if (src_img) {
        struct nil_Offset4D_Pixels opx = {src->x, src->y, 0u, 0u};
        struct nil_Offset4D_Elements oel = nil_offset4d_px_to_el(opx, src_img->format, src_img->sample_layout);
        src_ox = oel.x;
        src_oy = oel.y;
    }

    uint32_t dst_ox = dst->x;
    uint32_t dst_oy = dst->y;
    if (dst_img) {
        struct nil_Offset4D_Pixels opx = {dst->x, dst->y, 0u, 0u};
        struct nil_Offset4D_Elements oel = nil_offset4d_px_to_el(opx, dst_img->format, dst_img->sample_layout);
        dst_ox = oel.x;
        dst_oy = oel.y;
    }

    for (uint32_t z = 0u; z < depth_or_layers; ++z) {
        struct nv_push p;
        if (!push_begin(pb, COPY_LAUNCH_DWORDS, &p)) {
            return false;
        }

        uint64_t src_addr = src_base_va;
        uint32_t src_pitch = src->row_stride_bytes;
        bool src_tiled = false;
        struct nil_tiling src_tiling;
        memset(&src_tiling, 0, sizeof(src_tiling));
        struct nil_Extent4D_Elements src_ext_el = {copy_w_el, copy_h_el, 1u, 1u};

        if (src_img) {
            const struct nil_image_level *lvl = &src_img->levels[src_mip];
            src_addr += lvl->offset_B;
            if (src_img->dim != NIL_IMAGE_DIM_3D) {
                src_addr += (uint64_t)(src->slice + z) * src_img->array_stride_B;
            }
            src_pitch = lvl->row_stride_B;
            src_tiling = lvl->tiling;
            src_tiled = (lvl->tiling.gob_type != NIL_GOB_TYPE_LINEAR);
            struct nil_Extent4D_Pixels ext_px = nil_image_level_extent_px(src_img, src_mip);
            src_ext_el = nil_extent4d_px_to_el(ext_px, src_img->format, src_img->sample_layout);
            if (!src_tiled) {
                src_addr += (uint64_t)src_ox * src_bpp + (uint64_t)src_oy * src_pitch;
            }
        } else {
            if (src_pitch == 0u) {
                src_pitch = copy_w_el * src_bpp;
            }
            const uint64_t img_stride =
                src->image_stride_bytes ? src->image_stride_bytes : (uint64_t)src_pitch * copy_h_el;
            src_addr += (uint64_t)z * img_stride;
        }

        uint64_t dst_addr = dst_base_va;
        uint32_t dst_pitch = dst->row_stride_bytes;
        bool dst_tiled = false;
        struct nil_tiling dst_tiling;
        memset(&dst_tiling, 0, sizeof(dst_tiling));
        struct nil_Extent4D_Elements dst_ext_el = {copy_w_el, copy_h_el, 1u, 1u};

        if (dst_img) {
            const struct nil_image_level *lvl = &dst_img->levels[dst_mip];
            dst_addr += lvl->offset_B;
            if (dst_img->dim != NIL_IMAGE_DIM_3D) {
                dst_addr += (uint64_t)(dst->slice + z) * dst_img->array_stride_B;
            }
            dst_pitch = lvl->row_stride_B;
            dst_tiling = lvl->tiling;
            dst_tiled = (lvl->tiling.gob_type != NIL_GOB_TYPE_LINEAR);
            struct nil_Extent4D_Pixels ext_px = nil_image_level_extent_px(dst_img, dst_mip);
            dst_ext_el = nil_extent4d_px_to_el(ext_px, dst_img->format, dst_img->sample_layout);
            if (!dst_tiled) {
                dst_addr += (uint64_t)dst_ox * dst_bpp + (uint64_t)dst_oy * dst_pitch;
            }
        } else {
            if (dst_pitch == 0u) {
                dst_pitch = copy_w_el * dst_bpp;
            }
            const uint64_t img_stride =
                dst->image_stride_bytes ? dst->image_stride_bytes : (uint64_t)dst_pitch * copy_h_el;
            dst_addr += (uint64_t)z * img_stride;
        }

        if (remap) {
            P_IMMD(&p,
                   NV90B5,
                   SET_REMAP_COMPONENTS,
                   {
                       .dst_x = map->lane[0],
                       .dst_y = map->lane[1],
                       .dst_z = map->lane[2],
                       .dst_w = map->lane[3],
                       .component_size = map->size - 1u,
                       .num_src_components = src_bpp / map->size - 1u,
                       .num_dst_components = dst_bpp / map->size - 1u,
                   });
        }
        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_addr >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)src_addr);
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_addr >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)dst_addr);
        P_NV90B5_PITCH_IN(&p, src_pitch);
        P_NV90B5_PITCH_OUT(&p, dst_pitch);
        P_NV90B5_LINE_LENGTH_IN(&p, length);
        P_NV90B5_LINE_COUNT(&p, copy_h_el);

        if (src_tiled) {
            P_MTHD(&p, NV90B5, SET_SRC_BLOCK_SIZE);
            if (dev->cls_copy >= BLACKWELL_DMA_COPY_B) {
                P_NVCAB5_SET_SRC_BLOCK_SIZE(&p,
                                            {
                                                .width = 0u,
                                                .height = src_tiling.y_log2,
                                                .depth = src_tiling.z_log2,
                                                .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                                                .kind_bpp = to_blackwell_gob_kind(src_tiling.gob_type),
                                            });
            } else {
                P_NV90B5_SET_SRC_BLOCK_SIZE(&p,
                                            {
                                                .width = 0u,
                                                .height = src_tiling.y_log2,
                                                .depth = src_tiling.z_log2,
                                                .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                                            });
            }
            P_NV90B5_SET_SRC_WIDTH(&p, remap ? src_pitch / src_bpp : src_pitch);
            P_NV90B5_SET_SRC_HEIGHT(&p, src_ext_el.height);
            P_NV90B5_SET_SRC_DEPTH(&p, src_ext_el.depth);
            P_NV90B5_SET_SRC_LAYER(&p, (src_img && src_img->dim == NIL_IMAGE_DIM_3D) ? (src->z + z) : 0u);

            P_MTHD(&p, NVC1B5, SRC_ORIGIN_X);
            P_NVC1B5_SRC_ORIGIN_X(&p, remap ? src_ox : src_ox * src_bpp);
            P_NVC1B5_SRC_ORIGIN_Y(&p, src_oy);
        }

        if (dst_tiled) {
            P_MTHD(&p, NV90B5, SET_DST_BLOCK_SIZE);
            if (dev->cls_copy >= BLACKWELL_DMA_COPY_B) {
                P_NVCAB5_SET_DST_BLOCK_SIZE(&p,
                                            {
                                                .width = 0u,
                                                .height = dst_tiling.y_log2,
                                                .depth = dst_tiling.z_log2,
                                                .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                                                .kind_bpp = to_blackwell_gob_kind(dst_tiling.gob_type),
                                            });
            } else {
                P_NV90B5_SET_DST_BLOCK_SIZE(&p,
                                            {
                                                .width = 0u,
                                                .height = dst_tiling.y_log2,
                                                .depth = dst_tiling.z_log2,
                                                .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                                            });
            }
            P_NV90B5_SET_DST_WIDTH(&p, remap ? dst_pitch / dst_bpp : dst_pitch);
            P_NV90B5_SET_DST_HEIGHT(&p, dst_ext_el.height);
            P_NV90B5_SET_DST_DEPTH(&p, dst_ext_el.depth);
            P_NV90B5_SET_DST_LAYER(&p, (dst_img && dst_img->dim == NIL_IMAGE_DIM_3D) ? (dst->z + z) : 0u);

            P_MTHD(&p, NVC1B5, DST_ORIGIN_X);
            P_NVC1B5_DST_ORIGIN_X(&p, remap ? dst_ox : dst_ox * dst_bpp);
            P_NVC1B5_DST_ORIGIN_Y(&p, dst_oy);
        }

        P_IMMD(&p,
               NV90B5,
               LAUNCH_DMA,
               {
                   .data_transfer_type = map->ordered ? NV90B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED
                                                      : NV90B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED,
                   .multi_line_enable = MULTI_LINE_ENABLE_TRUE,
                   .flush_enable = FLUSH_ENABLE_TRUE,
                   .src_memory_layout = src_tiled ? NV90B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_BLOCKLINEAR
                                                  : NV90B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH,
                   .dst_memory_layout = dst_tiled ? NV90B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_BLOCKLINEAR
                                                  : NV90B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH,
                   .remap_enable = remap,
               });

        push_end(pb, &p);
    }

    return true;
}

bool nvmtl_emit_copy_texture(const NVMTLDeviceInfo *dev,
                             NVMTLPushBuf *pb,
                             const NVMTLCopySurface *src,
                             const NVMTLCopySurface *dst,
                             uint32_t width_px,
                             uint32_t height_px,
                             uint32_t depth_or_layers) {
    NVMTLCopyRequirements req;
    if (!dev ||
        !depth_or_layers ||
        !nvmtl_copy_texture_requirements(dev, src, dst, width_px, height_px, depth_or_layers, &req))
        return false;
    struct nv_push reserve;
    if (!push_begin(pb, req.dwords, &reserve))
        return false;

    if (req.linear_bpp) {
        // Buffer textures carry a pre-offset VA without a NIL image. Fold their X origins into pitch addresses.
        NVMTLCopySurface a = *src, b = *dst;
        if (is_buffer_texture(src))
            a.gpu_va += (uint64_t)a.x * req.linear_bpp;
        if (is_buffer_texture(dst))
            b.gpu_va += (uint64_t)b.x * req.linear_bpp;
        a.bpp = req.linear_bpp;
        const struct nil_image *in = a.is_buffer || is_buffer_texture(&a) ? NULL : get_nil_image(a.layout);
        const struct nil_image *out = b.is_buffer || is_buffer_texture(&b) ? NULL : get_nil_image(b.layout);
        const struct copy_remap identity = {0};
        return emit_copy_texture_plane(dev, pb, &a, in, a.gpu_va, &b, out, b.gpu_va, width_px, 1, 1, &identity);
    }
    const bool read = dst->is_buffer;
    const NVMTLCopySurface *buf = read ? dst : src;
    const uint32_t aspect = src->aspect ? src->aspect : dst->aspect;
    const uint8_t skip = NV90B5_SET_REMAP_COMPONENTS_DST_X_NO_WRITE;
    const struct nil_image *si = src->is_buffer ? NULL : get_nil_image(src->layout);
    const struct nil_image *di = dst->is_buffer ? NULL : get_nil_image(dst->layout);
    if (req.scratch_rows) {
        if (!buf->scratch_va || buf->scratch_bytes < req.scratch_rows * req.scratch_pitch)
            return false;
        const NVMTLCopySurface *tex = read ? src : dst;
        NVMTLCopySurface temp = {.is_buffer = true, .gpu_va = buf->scratch_va, .row_stride_bytes = req.scratch_pitch};
        // A four-lane remap reaches byte 4 via a halfword. Serialize both passes before reusing the same rows.
        const struct copy_remap byte = {read ? 4 : 1, read ? 1 : 4, 1, {0, skip, skip, skip}, true};
        const struct copy_remap half = {
            read ? 8 : 4, read ? 4 : 8, 2, {read ? 2 : skip, skip, read ? skip : 0, skip}, true};
        const uint32_t pitch = buf->row_stride_bytes ? buf->row_stride_bytes : width_px;
        const uint64_t stride = buf->image_stride_bytes ? buf->image_stride_bytes : (uint64_t)pitch * height_px;
        for (uint32_t z = 0; z < depth_or_layers; z++) {
            for (uint32_t y = 0; y < height_px;) {
                const uint32_t rows = MIN2(req.scratch_rows, height_px - y);
                NVMTLCopySurface t = *tex, b = *buf;
                t.y += y;
                if (t.layout->dim == NVMTL_TEX_DIM_3D)
                    t.z += z;
                else
                    t.slice += z;
                b.gpu_va += z * stride + (uint64_t)y * pitch;
                const NVMTLCopySurface *first = read ? &t : &b, *last = read ? &b : &t;
                if (!emit_copy_texture_plane(dev,
                                             pb,
                                             first,
                                             si,
                                             first->gpu_va,
                                             &temp,
                                             NULL,
                                             temp.gpu_va,
                                             width_px,
                                             rows,
                                             1,
                                             read ? &half : &byte) ||
                    !emit_copy_texture_plane(dev,
                                             pb,
                                             &temp,
                                             NULL,
                                             temp.gpu_va,
                                             last,
                                             di,
                                             last->gpu_va,
                                             width_px,
                                             rows,
                                             1,
                                             read ? &byte : &half))
                    return false;
                y += rows;
            }
        }
        return true;
    }

    struct copy_remap map = {0};
    const enum pipe_format fmt = (si ? si : di)->format.p_format;
    const bool stencil = aspect == NVMTL_COPY_ASPECT_STENCIL;
    if (aspect && fmt == PIPE_FORMAT_Z24_UNORM_S8_UINT) {
        if (stencil)
            map = (struct copy_remap) {
                si ? 4 : 1, di ? 4 : 1, 1, {di ? skip : 3, skip, skip, di ? (si ? 3 : 0) : skip}, false};
        else
            map = (struct copy_remap) {4, 4, 1, {0, 1, 2, skip}, false};
    } else if (aspect && fmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
        map = (struct copy_remap) {
            si ? 8 : 4, di ? 8 : 4, 4, {stencil ? skip : 0, stencil ? 1 : skip, skip, skip}, false};
    }
    const bool src_sep = si && src->layout->has_separate_stencil;
    const bool dst_sep = di && dst->layout->has_separate_stencil;
    if (!(stencil && (src_sep || dst_sep))) {
        if (!emit_copy_texture_plane(
                dev, pb, src, si, src->gpu_va, dst, di, dst->gpu_va, width_px, height_px, depth_or_layers, &map))
            return false;
        if (aspect || !src_sep || !dst_sep)
            return true;
    }
    return emit_copy_texture_plane(dev,
                                   pb,
                                   src,
                                   src_sep ? get_nil_stencil_image(src->layout) : NULL,
                                   src->gpu_va + (src_sep ? src->layout->stencil_offset_bytes : 0u),
                                   dst,
                                   dst_sep ? get_nil_stencil_image(dst->layout) : NULL,
                                   dst->gpu_va + (dst_sep ? dst->layout->stencil_offset_bytes : 0u),
                                   width_px,
                                   height_px,
                                   depth_or_layers,
                                   &map);
}

bool nvmtl_emit_cb_prologue(const NVMTLDeviceInfo *dev,
                            NVMTLPushBuf *pb,
                            bool inval_sked,
                            bool inval_data,
                            bool inval_const,
                            bool inval_icache,
                            bool inval_tic,
                            bool inval_tsc) {
    (void)dev;
    if (!pb) {
        return false;
    }
    if (!inval_sked && !inval_data && !inval_const && !inval_icache && !inval_tic && !inval_tsc) {
        return true;
    }

    struct nv_push p;
    if (!push_begin(pb, 9u, &p)) {
        return false;
    }

    if (inval_sked) {
        P_IMMD_WORD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);
    }
    if (inval_data || inval_const) {
        P_IMMD_WORD(&p,
                    NVA0C0,
                    INVALIDATE_SHADER_CACHES_NO_WFI,
                    {
                        .global_data = inval_data ? GLOBAL_DATA_TRUE : GLOBAL_DATA_FALSE,
                        .constant = (inval_data || inval_const) ? CONSTANT_TRUE : CONSTANT_FALSE,
                    });
    }
    if (inval_data) {
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {.lines = LINES_ALL});
    }

    if (inval_tic) {
        P_IMMD_WORD(&p, NV9097, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {.lines = LINES_ALL});
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_tsc) {
        P_IMMD_WORD(&p, NV9097, INVALIDATE_SAMPLER_CACHE_NO_WFI, {.lines = LINES_ALL});
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_icache) {
        P_IMMD_WORD(&p, NV9097, INVALIDATE_SHADER_CACHES, {.instruction = INSTRUCTION_TRUE});
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_SHADER_CACHES, {.instruction = INSTRUCTION_TRUE});
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_cb_prologue_compute(const NVMTLDeviceInfo *dev,
                                    NVMTLPushBuf *pb,
                                    bool inval_sked,
                                    bool inval_data,
                                    bool inval_const,
                                    bool inval_icache,
                                    bool inval_tic,
                                    bool inval_tsc) {
    (void)dev;
    if (!pb) {
        return false;
    }
    if (!inval_sked && !inval_data && !inval_const && !inval_icache && !inval_tic && !inval_tsc) {
        return true;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    if (inval_sked) {
        P_IMMD_WORD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);
    }
    if (inval_data || inval_const) {
        P_IMMD_WORD(&p,
                    NVA0C0,
                    INVALIDATE_SHADER_CACHES_NO_WFI,
                    {
                        .global_data = inval_data ? GLOBAL_DATA_TRUE : GLOBAL_DATA_FALSE,
                        .constant = (inval_data || inval_const) ? CONSTANT_TRUE : CONSTANT_FALSE,
                    });
    }
    if (inval_data) {
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_tic) {
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_tsc) {
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_icache) {
        P_IMMD_WORD(&p, NVA0C0, INVALIDATE_SHADER_CACHES, {.instruction = INSTRUCTION_TRUE});
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_invalidate_shader_caches(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    P_IMMD(&p,
           NV9097,
           INVALIDATE_SHADER_CACHES,
           {
               .instruction = INSTRUCTION_TRUE,
           });
    P_IMMD(&p,
           NVA0C0,
           INVALIDATE_SHADER_CACHES,
           {
               .instruction = INSTRUCTION_TRUE,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_cache_flush(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    P_IMMD(&p,
           NVA0C0,
           INVALIDATE_SHADER_CACHES,
           {
               .data = DATA_TRUE,
               .constant = CONSTANT_TRUE,
               .flush_data = FLUSH_DATA_TRUE,
           });
    P_IMMD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_wfi(NVMTLPushBuf *pb) {
    struct nv_push p;
    if (!push_begin(pb, 1u, &p))
        return false;
    P_IMMD_WORD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_barrier_scoped(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool flush_data, bool inv_data, bool inv_tex, bool inv_const) {
    (void)dev;
    if (!pb) {
        return false;
    }
    if (!flush_data && !inv_data && !inv_tex && !inv_const) {
        return true;
    }

    struct nv_push p;
    if (!push_begin(pb, 2u, &p)) {
        return false;
    }

    if (flush_data || inv_data || inv_const) {
        P_IMMD_WORD(&p,
                    NVA0C0,
                    INVALIDATE_SHADER_CACHES,
                    {
                        .data = inv_data ? DATA_TRUE : DATA_FALSE,
                        .constant = inv_const ? CONSTANT_TRUE : CONSTANT_FALSE,
                        .flush_data = flush_data ? FLUSH_DATA_TRUE : FLUSH_DATA_FALSE,
                    });
    }
    if (inv_tex) {
        P_IMMD_WORD(&p,
                    NVA0C0,
                    INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI,
                    {
                        .lines = LINES_ALL,
                    });
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    return nvmtl_emit_compute_barrier_scoped(dev, pb, true, true, true, true);
}

bool nvmtl_emit_copy_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 8u, &p)) {
        return false;
    }

    P_MTHD(&p, NV90B5, LINE_LENGTH_IN);
    P_NV90B5_LINE_LENGTH_IN(&p, 0u);
    P_NV90B5_LINE_COUNT(&p, 0u);
    P_IMMD(&p,
           NV90B5,
           LAUNCH_DMA,
           {
               .data_transfer_type = DATA_TRANSFER_TYPE_NON_PIPELINED,
               .multi_line_enable = MULTI_LINE_ENABLE_FALSE,
               .flush_enable = FLUSH_ENABLE_TRUE,
               .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
               .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
               .remap_enable = REMAP_ENABLE_TRUE,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    return nvmtl_emit_render_transition(pb, false);
}

bool nvmtl_emit_render_transition(NVMTLPushBuf *pb, bool pass_invalidates_texture) {

    struct nv_push p;
    if (!push_begin(pb, 14u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    P_IMMD(&p,
           NV9097,
           INVALIDATE_SHADER_CACHES,
           {
               .data = DATA_TRUE,
               .constant = CONSTANT_TRUE,
               .flush_data = FLUSH_DATA_TRUE,
           });
    P_IMMD(&p,
           NVA0C0,
           INVALIDATE_SHADER_CACHES,
           {
               .data = DATA_TRUE,
               .constant = CONSTANT_TRUE,
               .flush_data = FLUSH_DATA_TRUE,
           });
    if (!pass_invalidates_texture)
        P_IMMD(&p,
               NV9097,
               INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI,
               {
                   .lines = LINES_ALL,
               });
    P_IMMD(&p,
           NVA0C0,
           INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI,
           {
               .lines = LINES_ALL,
           });

    push_end(pb, &p);
    return true;
}

static void emit_mme_invalidate(const NVMTLDeviceInfo *dev, struct nv_push *p) {
    // MME DMA reads bypass the graphics pipeline and need host-side ordering.
    if (dev->cls_eng3d >= HOPPER_A) {
        P_IMMD_WORD(p, NVC86F, WFI, SCOPE_ALL);
        P_MTHD(p, NVC86F, MEM_OP_A);
        P_NVC86F_MEM_OP_A(p, {});
        P_NVC86F_MEM_OP_B(p, 0u);
        P_NVC86F_MEM_OP_C(p, {.membar_type = 0u});
        P_NVC86F_MEM_OP_D(p, {.operation = OPERATION_MEMBAR});
    } else {
        __push_immd(p, SUBC_NV9097, NV906F_SET_REFERENCE, 0u);
        P_IMMD(p, NVC597, MME_DMA_SYSMEMBAR, 0u);
    }
}

bool nvmtl_emit_render_queue_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    struct nv_push p;
    if (!dev || !nvmtl_emit_render_transition(pb, false) || !push_begin(pb, 6u, &p))
        return false;
    emit_mme_invalidate(dev, &p);
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_render_stage_barrier(const NVMTLDeviceInfo *dev,
                                     NVMTLPushBuf *pb,
                                     uint32_t after_stages,
                                     uint32_t before_stages) {
    (void)dev;
    (void)before_stages;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    if ((after_stages & NVMTL_STAGE_BIT_FRAGMENT) != 0u || after_stages == 0u) {
        P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    }
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    P_IMMD(&p,
           NV9097,
           INVALIDATE_SHADER_CACHES,
           {
               .data = DATA_TRUE,
               .constant = CONSTANT_TRUE,
               .flush_data = FLUSH_DATA_TRUE,
           });
    P_IMMD(&p,
           NV9097,
           INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI,
           {
               .lines = LINES_ALL,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_fence_release(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLFenceEngine engine,
                              uint32_t stage_mask,
                              uint64_t sem_va,
                              uint32_t value,
                              uint32_t **out_payload) {
    if (out_payload)
        *out_payload = NULL;
    if (!dev || !pb || sem_va == 0u) {
        return false;
    }

    uint32_t *payload;
    struct nv_push p;
    if (!push_begin(pb, 14u, &p)) {
        return false;
    }

    if (engine == NVMTL_FENCE_ENGINE_GRAPHICS) {
        uint32_t loc = NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_ALL;
        if (stage_mask == NVMTL_STAGE_BIT_VERTEX) {
            loc = NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_VERTEX_SHADER;
        }
        P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
        P_MTHD(&p, NV9097, SET_REPORT_SEMAPHORE_A);
        P_NV9097_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(sem_va >> 32));
        P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)sem_va);
        payload = p.end;
        P_NV9097_SET_REPORT_SEMAPHORE_C(&p, value);
        P_NV9097_SET_REPORT_SEMAPHORE_D(&p,
                                        {
                                            .operation = OPERATION_RELEASE,
                                            .release = RELEASE_AFTER_ALL_PRECEEDING_WRITES_COMPLETE,
                                            .pipeline_location = loc,
                                            .structure_size = STRUCTURE_SIZE_ONE_WORD,
                                        });
    } else if (engine == NVMTL_FENCE_ENGINE_COMPUTE) {
        P_IMMD(&p,
               NVA0C0,
               INVALIDATE_SHADER_CACHES,
               {
                   .data = DATA_FALSE,
                   .constant = CONSTANT_FALSE,
                   .flush_data = FLUSH_DATA_TRUE,
               });
        P_MTHD(&p, NV90C0, SET_REPORT_SEMAPHORE_A);
        P_NV90C0_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(sem_va >> 32));
        P_NV90C0_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)sem_va);
        payload = p.end;
        P_NV90C0_SET_REPORT_SEMAPHORE_C(&p, value);
        P_NV90C0_SET_REPORT_SEMAPHORE_D(&p,
                                        {
                                            .operation = OPERATION_RELEASE,
                                            .structure_size = STRUCTURE_SIZE_ONE_WORD,
                                        });
    } else {
        P_MTHD(&p, NV90B5, SET_SEMAPHORE_A);
        P_NV90B5_SET_SEMAPHORE_A(&p, (uint32_t)(sem_va >> 32));
        P_NV90B5_SET_SEMAPHORE_B(&p, (uint32_t)sem_va);
        payload = p.end;
        P_NV90B5_SET_SEMAPHORE_PAYLOAD(&p, value);
        P_IMMD(&p,
               NV90B5,
               LAUNCH_DMA,
               {
                   .data_transfer_type = DATA_TRANSFER_TYPE_NONE,
                   .semaphore_type = SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE,
                   .flush_enable = FLUSH_ENABLE_TRUE,
               });
    }

    push_end(pb, &p);
    if (out_payload)
        *out_payload = payload;
    return true;
}

bool nvmtl_emit_fence_acquire(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLFenceEngine engine,
                              uint64_t sem_va,
                              uint32_t value,
                              uint32_t **out_payload) {
    if (out_payload)
        *out_payload = NULL;
    if (!dev || !pb || sem_va == 0u) {
        return false;
    }

    uint32_t *payload;
    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    const int subc = (engine == NVMTL_FENCE_ENGINE_GRAPHICS)  ? SUBC_NV9097
                     : (engine == NVMTL_FENCE_ENGINE_COMPUTE) ? SUBC_NV90C0
                                                              : SUBC_NV90B5;
    if (dev->cls_gpfifo >= HOPPER_CHANNEL_GPFIFO_A) {
        __push_mthd(&p, subc, NVC86F_SEM_ADDR_LO);
        P_NVC86F_SEM_ADDR_LO(&p, (uint32_t)((sem_va & UINT32_MAX) >> 2));
        P_NVC86F_SEM_ADDR_HI(&p, (uint32_t)(sem_va >> 32));
        payload = p.end;
        P_NVC86F_SEM_PAYLOAD_LO(&p, value);
        P_NVC86F_SEM_PAYLOAD_HI(&p, 0u);
        P_NVC86F_SEM_EXECUTE(&p,
                             {
                                 .operation = OPERATION_ACQ_CIRC_GEQ,
                                 .acquire_switch_tsg = ACQUIRE_SWITCH_TSG_EN,
                                 .payload_size = PAYLOAD_SIZE_32BIT,
                             });
    } else {
        __push_mthd_size(&p, subc, NV906F_SEMAPHOREA, 4u);
        *p.end++ = (uint32_t)(sem_va >> 32);
        *p.end++ = (uint32_t)(sem_va & ~(uint32_t)(sizeof(uint32_t) - 1u));
        payload = p.end;
        *p.end++ = value;
        uint32_t sem_d = 0u;
        V_NV906F_SEMAPHORED(sem_d,
                            {
                                .operation = OPERATION_ACQ_GEQ,
                                .acquire_switch = ACQUIRE_SWITCH_ENABLED,
                                .release_size = RELEASE_SIZE_4BYTE,
                            });
        *p.end++ = sem_d;
    }

    push_end(pb, &p);
    if (out_payload)
        *out_payload = payload;
    return true;
}

bool nvmtl_emit_occlusion_begin(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 8u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, CLEAR_REPORT_VALUE, TYPE_ZPASS_PIXEL_CNT);
    P_IMMD(&p, NV9097, SET_ZPASS_PIXEL_COUNT, ENABLE_TRUE);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_occlusion_end(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t scratch_va, uint64_t dst_va, bool boolean, bool accumulate) {
    if (!dev || !pb || !scratch_va || !dst_va || (dst_va & (sizeof(uint64_t) - 1u))) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 24u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_ZPASS_PIXEL_COUNT, ENABLE_FALSE);
    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_MTHD(&p, NV9097, SET_REPORT_SEMAPHORE_A);
    P_NV9097_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(scratch_va >> 32));
    P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)scratch_va);
    P_NV9097_SET_REPORT_SEMAPHORE_C(&p, 0u);
    P_NV9097_SET_REPORT_SEMAPHORE_D(&p,
                                    {
                                        .operation = OPERATION_REPORT_ONLY,
                                        .pipeline_location = PIPELINE_LOCATION_ALL,
                                        .report = REPORT_ZPASS_PIXEL_CNT64,
                                        .structure_size = STRUCTURE_SIZE_FOUR_WORDS,
                                        .flush_disable = FLUSH_DISABLE_FALSE,
                                    });
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);

    emit_mme_invalidate(dev, &p);
    P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_VISIBILITY));
    P_INLINE_DATA(&p, (uint32_t)(scratch_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)scratch_va);
    P_INLINE_DATA(&p, (uint32_t)(dst_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)dst_va);
    P_INLINE_DATA(&p, boolean);
    P_INLINE_DATA(&p, accumulate);
    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_timestamp_3d(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier) {
    (void)dev;
    if (!pb || report_va == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    if (barrier) {
        P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    }
    P_MTHD(&p, NV9097, SET_REPORT_SEMAPHORE_A);
    P_NV9097_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(report_va >> 32));
    P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)report_va);
    P_NV9097_SET_REPORT_SEMAPHORE_C(&p, 1u);
    P_NV9097_SET_REPORT_SEMAPHORE_D(&p,
                                    {
                                        .operation = OPERATION_RELEASE,
                                        .release = RELEASE_AFTER_ALL_PRECEEDING_WRITES_COMPLETE,
                                        .pipeline_location = PIPELINE_LOCATION_ALL,
                                        .structure_size = STRUCTURE_SIZE_FOUR_WORDS,
                                    });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_timestamp_compute(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier) {
    (void)dev;
    if (!pb || report_va == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    if (barrier) {
        P_IMMD(&p, NV90C0, WAIT_FOR_IDLE, 0u);
    }
    P_MTHD(&p, NV90C0, SET_REPORT_SEMAPHORE_A);
    P_NV90C0_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(report_va >> 32));
    P_NV90C0_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)report_va);
    P_NV90C0_SET_REPORT_SEMAPHORE_C(&p, 1u);
    P_NV90C0_SET_REPORT_SEMAPHORE_D(&p,
                                    {
                                        .operation = OPERATION_RELEASE,
                                        .structure_size = STRUCTURE_SIZE_FOUR_WORDS,
                                    });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_timestamp_copy(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier) {
    (void)dev;
    if (!pb || report_va == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_MTHD(&p, NV90B5, SET_SEMAPHORE_A);
    P_NV90B5_SET_SEMAPHORE_A(&p, (uint32_t)(report_va >> 32));
    P_NV90B5_SET_SEMAPHORE_B(&p, (uint32_t)report_va);
    P_NV90B5_SET_SEMAPHORE_PAYLOAD(&p, 1u);
    if (barrier) {
        P_MTHD(&p, NV90B5, LINE_LENGTH_IN);
        P_NV90B5_LINE_LENGTH_IN(&p, 0u);
        P_NV90B5_LINE_COUNT(&p, 0u);
    }
    P_IMMD(&p,
           NV90B5,
           LAUNCH_DMA,
           {
               .data_transfer_type = barrier ? DATA_TRANSFER_TYPE_NON_PIPELINED : DATA_TRANSFER_TYPE_NONE,
               .semaphore_type = SEMAPHORE_TYPE_RELEASE_FOUR_WORD_SEMAPHORE,
               .flush_enable = FLUSH_ENABLE_TRUE,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_resolve_timestamps(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t src_records_va, uint64_t dst_u64_va, uint32_t count) {
    (void)dev;
    if (!pb || src_records_va == 0u || dst_u64_va == 0u || count == 0u) {
        return false;
    }

    uint64_t src_va = src_records_va + 8ull;
    uint64_t dst_va = dst_u64_va;
    uint32_t rem = count;
    while (rem > 0u) {
        uint32_t chunk = (rem > UINT16_MAX) ? UINT16_MAX : rem;
        struct nv_push p;
        if (!push_begin(pb, 16u, &p)) {
            return false;
        }

        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_va >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)src_va);
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)dst_va);
        P_NV90B5_PITCH_IN(&p, 16u);
        P_NV90B5_PITCH_OUT(&p, 8u);
        P_NV90B5_LINE_LENGTH_IN(&p, 8u);
        P_NV90B5_LINE_COUNT(&p, chunk);
        P_IMMD(&p,
               NV90B5,
               LAUNCH_DMA,
               {
                   .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
                   .multi_line_enable = (chunk > 1u) ? MULTI_LINE_ENABLE_TRUE : MULTI_LINE_ENABLE_FALSE,
                   .flush_enable = FLUSH_ENABLE_TRUE,
                   .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
                   .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
                   .remap_enable = REMAP_ENABLE_FALSE,
               });

        push_end(pb, &p);
        src_va += (uint64_t)chunk * 16ull;
        dst_va += (uint64_t)chunk * 8ull;
        rem -= chunk;
    }
    return true;
}

bool nvmtl_emit_indirect_push_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    if (!dev || !pb) {
        return false;
    }

    const bool has_hopper_gpfifo = dev->cls_gpfifo >= HOPPER_CHANNEL_GPFIFO_A;
    // Two invalidates, the engine wait and two MEM_OP packets. P_IMMD can take two dwords.
    const size_t max_dw = 4u + (has_hopper_gpfifo ? 1u : 3u) + 2u * 5u;
    struct nv_push p;
    if (!push_begin(pb, max_dw, &p)) {
        return false;
    }

    P_IMMD(&p,
           NVA0C0,
           INVALIDATE_SHADER_CACHES,
           {
               .data = DATA_TRUE,
               .constant = CONSTANT_TRUE,
               .flush_data = FLUSH_DATA_TRUE,
           });
    P_IMMD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);

    if (has_hopper_gpfifo) {
        P_IMMD_WORD(&p, NVC86F, WFI, SCOPE_ALL);
    } else {
        P_IMMD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
        __push_immd(&p, SUBC_NV9097, NV906F_SET_REFERENCE, 0u);
    }

    // Flush dirty L2 lines with the full MEM_OP_A..D sequence required by host PFIFO.
    P_MTHD(&p, NVC86F, MEM_OP_A);
    P_NVC86F_MEM_OP_A(&p, {});
    P_NVC86F_MEM_OP_B(&p, 0u);
    P_NVC86F_MEM_OP_C(&p, {.membar_type = 0u});
    P_NVC86F_MEM_OP_D(&p, {.operation = NVC86F_MEM_OP_D_OPERATION_L2_FLUSH_DIRTY});

    // The host fetch must observe writes to generated pushbuffers in system memory.
    P_MTHD(&p, NVC86F, MEM_OP_A);
    P_NVC86F_MEM_OP_A(&p, {});
    P_NVC86F_MEM_OP_B(&p, 0u);
    P_NVC86F_MEM_OP_C(&p, {.membar_type = 0u});
    P_NVC86F_MEM_OP_D(&p, {.operation = OPERATION_MEMBAR});

    push_end(pb, &p);
    return true;
}

void nvmtl_icb_fill_compute_hw_words(const NVMTLDeviceInfo *dev, NVAirIcbComputePrepParams *params) {
    if (!dev || !params) {
        return;
    }

    uint32_t scratch[3u + NVMTL_COMPUTE_DISPATCH_DWORDS];
    struct nv_push p;
    nv_push_init(&p, scratch, ARRAY_SIZE(scratch), SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NVA0C0, NO_OPERATION, 0u);
    P_IMMD_WORD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    P_IMMD_WORD(&p,
                NVA0C0,
                INVALIDATE_SHADER_CACHES,
                {
                    .data = DATA_TRUE,
                    .constant = CONSTANT_TRUE,
                });
    // The ICB prep shader supplies the QMD address between these two method words.
    emit_compute_pcas(&p, dev->cls_compute, 0u);
    params->hw_nop = scratch[0];
    params->hw_wfi = scratch[1];
    params->hw_inv_cache = scratch[2];
    params->hw_pcas_a_hdr = scratch[3];
    params->hw_pcas_b_immd = scratch[5];
}

void nvmtl_icb_render_draw_state(uint32_t words[4]) {
    struct nv_push p;
    uint32_t scratch[8];
    nv_push_init(&p, scratch, 8u, SUBC_MASK_ALL);
    P_MTHD(&p, NV9097, SET_VERTEX_ID_BASE);
    P_NV9097_SET_VERTEX_ID_BASE(&p, 0u);
    words[0] = scratch[0];
    nv_push_init(&p, scratch, 8u, SUBC_MASK_ALL);
    P_MTHD(&p, NV9097, SET_DA_PRIMITIVE_RESTART);
    P_NV9097_SET_DA_PRIMITIVE_RESTART(&p, ENABLE_TRUE);
    P_NV9097_SET_DA_PRIMITIVE_RESTART_INDEX(&p, 0u);
    words[1] = scratch[0];
}

void nvmtl_icb_fill_render_hw_words(NVAirIcbRenderPrepParams *params, uint32_t front_ref, uint32_t back_ref) {
    if (!params) {
        return;
    }

    uint32_t scratch[16] = {};
    struct nv_push p;

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    emit_stencil_refs(&p, front_ref, back_ref);
    params->hw_stencil_front = scratch[0];
    params->hw_stencil_back = scratch[1];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NV9097, NO_OPERATION, 0u);
    params->hw_nop = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    params->hw_wfi = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p,
                NV9097,
                INVALIDATE_SHADER_CACHES,
                {
                    .data = DATA_TRUE,
                    .constant = CONSTANT_TRUE,
                });
    params->hw_inv_cache = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, NV_ROOT_CBUF_TOTAL_SIZE);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, 0u);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, 0u);
    params->hw_cb_sel_hdr = scratch[0];
    params->hw_cb_size = NV_ROOT_CBUF_TOTAL_SIZE;

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p,
                NV9097,
                BIND_GROUP_CONSTANT_BUFFER(0),
                {
                    .valid = VALID_TRUE,
                    .shader_slot = NV_ROOT_CBUF_INDEX,
                });
    params->hw_cb_bind_vs = scratch[0];
    P_IMMD_WORD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(1), {.valid = VALID_TRUE, .shader_slot = NV_ROOT_CBUF_INDEX});
    params->hw_cb_bind_tcs = scratch[1];
    P_IMMD_WORD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(2), {.valid = VALID_TRUE, .shader_slot = NV_ROOT_CBUF_INDEX});
    params->hw_cb_bind_tes = scratch[2];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p,
                NV9097,
                BIND_GROUP_CONSTANT_BUFFER(4),
                {
                    .valid = VALID_TRUE,
                    .shader_slot = NV_ROOT_CBUF_INDEX,
                });
    params->hw_cb_bind_fs = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p,
                NVA097,
                INVALIDATE_SHADER_CACHES_NO_WFI,
                {
                    .constant = CONSTANT_TRUE,
                });
    params->hw_cb_inv_nowfi = scratch[0];

    static const NVMTLPrimitiveType kPrims[] = {
        NVMTL_PRIM_POINT,
        NVMTL_PRIM_LINE,
        NVMTL_PRIM_LINE_STRIP,
        NVMTL_PRIM_TRIANGLE,
        NVMTL_PRIM_TRIANGLE_STRIP,
        NVMTL_PRIM_PATCH,
    };
    _Static_assert(sizeof(kPrims) == sizeof(params->hw_topo), "ICB topologies");
    for (uint32_t i = 0u; i < ARRAY_SIZE(kPrims); ++i) {
        nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
        P_IMMD_WORD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(kPrims[i]));
        params->hw_topo[i] = scratch[0];
    }

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NV9097, SET_GLOBAL_BASE_VERTEX_INDEX);
    P_NV9097_SET_GLOBAL_BASE_VERTEX_INDEX(&p, 0u);
    params->hw_base_vtx_hdr = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NV9097, SET_GLOBAL_BASE_INSTANCE_INDEX);
    P_NV9097_SET_GLOBAL_BASE_INSTANCE_INDEX(&p, 0u);
    params->hw_base_inst_hdr = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NV9097, SET_INDEX_BUFFER_A);
    P_NV9097_SET_INDEX_BUFFER_A(&p, 0u);
    P_NV9097_SET_INDEX_BUFFER_B(&p, 0u);
    params->hw_idx_va_hdr = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NVC597, SET_INDEX_BUFFER_SIZE_A);
    P_NVC597_SET_INDEX_BUFFER_SIZE_A(&p, 0u);
    P_NVC597_SET_INDEX_BUFFER_SIZE_B(&p, 0u);
    params->hw_idx_sz_hdr = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NV9097, SET_INDEX_BUFFER_E, NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_TWO_BYTES);
    params->hw_idx_u16 = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NV9097, SET_INDEX_BUFFER_E, NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_FOUR_BYTES);
    params->hw_idx_u32 = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NVC597, SET_DRAW_CONTROL_A);
    P_NVC597_SET_DRAW_CONTROL_A(&p,
                                {
                                    .primitive_id = PRIMITIVE_ID_FIRST,
                                    .instance_id = INSTANCE_ID_FIRST,
                                    .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
                                    .instance_iterate_enable = true,
                                });
    P_NVC597_SET_DRAW_CONTROL_B(&p, 1u);
    params->hw_draw_ctrl_hdr = scratch[0];
    params->hw_draw_ctrl_a = scratch[1];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NVC597, DRAW_VERTEX_ARRAY_BEGIN_END_A);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_A(&p, 0u);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_B(&p, 0u);
    params->hw_draw_vtx_be_hdr = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NVC597, DRAW_INDEX_BUFFER_BEGIN_END_A);
    P_NVC597_DRAW_INDEX_BUFFER_BEGIN_END_A(&p, 0u);
    P_NVC597_DRAW_INDEX_BUFFER_BEGIN_END_B(&p, 0u);
    params->hw_draw_idx_be_hdr = scratch[0];

    for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_STREAMS; ++i) {
        nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
        P_MTHD(&p, NV9097, SET_VERTEX_STREAM_A_FORMAT(i));
        P_NV9097_SET_VERTEX_STREAM_A_FORMAT(&p, i, {.stride = 0u, .enable = ENABLE_TRUE});
        params->hw_vs_fmt_hdr[i] = scratch[0];

        nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
        P_MTHD(&p, NV9097, SET_VERTEX_STREAM_A_LOCATION_A(i));
        P_NV9097_SET_VERTEX_STREAM_A_LOCATION_A(&p, i, 0u);
        P_NV9097_SET_VERTEX_STREAM_A_LOCATION_B(&p, i, 0u);
        params->hw_vs_loc_hdr[i] = scratch[0];

        nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
        P_MTHD(&p, NVC597, SET_VERTEX_STREAM_SIZE_A(i));
        P_NVC597_SET_VERTEX_STREAM_SIZE_A(&p, i, 0u);
        P_NVC597_SET_VERTEX_STREAM_SIZE_B(&p, i, 0u);
        params->hw_vs_lim_hdr[i] = scratch[0];
    }
}

size_t nvmtl_encode_gpfifo_kernel_cmd_flags(
    void *dst, size_t dst_cap, const NVMTLGpfifoWireEntry *entries, uint32_t entry_count, uint32_t submit_flags) {
    if (!entries || entry_count == 0u) {
        return 0u;
    }
    size_t total = 16u + (size_t)entry_count * sizeof(NVMTLGpfifoWireEntry);
    if (!dst || dst_cap < total) {
        return 0u;
    }

    uint8_t *out = (uint8_t *)dst;
    NVMTLKernelCmdHeader hdr = {
        NVMTL_KERNEL_CMD_GPFIFO_SUBMIT,
        (uint32_t)total,
    };
    uint32_t counts[2] = {entry_count, submit_flags};
    memcpy(out, &hdr, sizeof(hdr));
    memcpy(out + 8u, counts, sizeof(counts));
    memcpy(out + 16u, entries, (size_t)entry_count * sizeof(NVMTLGpfifoWireEntry));
    return total;
}

size_t nvmtl_encode_gpfifo_kernel_cmd(void *dst,
                                      size_t dst_cap,
                                      const NVMTLGpfifoWireEntry *entries,
                                      uint32_t entry_count) {
    return nvmtl_encode_gpfifo_kernel_cmd_flags(dst, dst_cap, entries, entry_count, 0u);
}

size_t nvmtl_encode_stamp_kernel_cmd(void *dst, size_t dst_cap, int32_t stamp_index, uint32_t stamp_value) {
    const size_t total = 16u;
    if (!dst || dst_cap < total) {
        return 0u;
    }

    uint8_t *out = (uint8_t *)dst;
    NVMTLKernelCmdHeader hdr = {
        NVMTL_KERNEL_CMD_STAMP_RELEASE,
        (uint32_t)total,
    };
    memcpy(out, &hdr, sizeof(hdr));
    memcpy(out + 8u, &stamp_index, sizeof(stamp_index));
    memcpy(out + 12u, &stamp_value, sizeof(stamp_value));
    return total;
}

size_t nvmtl_encode_sync_resource_kernel_cmd(void *dst,
                                             size_t dst_cap,
                                             uint32_t resource_id,
                                             uint32_t op,
                                             uint32_t flags,
                                             uint32_t slice,
                                             uint32_t level,
                                             uint64_t offset,
                                             uint64_t length) {
    const size_t total = 48u;
    if (!dst || dst_cap < total || resource_id == 0u) {
        return 0u;
    }

    uint8_t *out = (uint8_t *)dst;
    NVMTLKernelCmdHeader hdr = {
        NVMTL_KERNEL_CMD_SYNC_RESOURCE,
        (uint32_t)total,
    };
    uint32_t words[6] = {resource_id, op, flags, slice, level, 0u};
    memcpy(out + 0u, &hdr, sizeof(hdr));
    memcpy(out + 8u, words, sizeof(words));
    memcpy(out + 32u, &offset, sizeof(offset));
    memcpy(out + 40u, &length, sizeof(length));
    return total;
}

uint8_t nvmtl_texture_level_bw_gob_kind(const NVMTLTextureLayout *layout, uint32_t mip_level) {
    if (!layout) {
        return 0u;
    }
    const struct nil_image *img = get_nil_image(layout);
    if (!img || mip_level >= img->num_levels) {
        return 0u;
    }
    return (uint8_t)to_blackwell_gob_kind(img->levels[mip_level].tiling.gob_type);
}
