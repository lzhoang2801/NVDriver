//
// nvmtl_hw_encoder.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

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
#include "cl9097.h"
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
#include "clcab5.h"
#include "clcb97.h"
#include "clcbc0.h"
#include "clcd97.h"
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
#ifndef SUBC_NV9297
#define SUBC_NV9297 SUBC_NV9097
#endif

static bool nvmtl_pipe_format_to_zcull_format(enum pipe_format pf, uint32_t *out_fmt) {
    switch (pf) {
    case PIPE_FORMAT_Z32_FLOAT:
    case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
        *out_fmt = NV9097_SET_ZCULL_DIR_FORMAT_ZFORMAT_ZF32_1;
        return true;
    case PIPE_FORMAT_Z16_UNORM:
    case PIPE_FORMAT_Z24_UNORM_S8_UINT:
    case PIPE_FORMAT_Z24X8_UNORM:
    case PIPE_FORMAT_X8Z24_UNORM:
    case PIPE_FORMAT_S8_UINT_Z24_UNORM:
        *out_fmt = NV9097_SET_ZCULL_DIR_FORMAT_ZFORMAT_FP;
        return true;
    default:
        return false;
    }
}

#define NVMTL_CLS_TURING_3D 0xc597u
#define NVMTL_CLS_AMPERE_B_3D 0xc797u
#define NVMTL_CLS_ADA_3D 0xc997u
#define NVMTL_CLS_HOPPER_3D 0xcb97u
#define NVMTL_CLS_BLACKWELL_3D 0xcd97u
#define NVMTL_CLS_TURING_COMP 0xc5c0u
#define NVMTL_CLS_ADA_COMP 0xc9c0u
#define NVMTL_CLS_HOPPER_COMP 0xcbc0u
#define NVMTL_CLS_BLACKWELL_COMP 0xcdc0u
#define NVMTL_CLS_BLACKWELL_COPY 0xcab5u
#define NVMTL_CLS_HOPPER_GPFIFO 0xc86fu
#define NVMTL_CLS_BLACKWELL_GPFIFO 0xc96fu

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

/* Turing+ MME2 macros shared across SM75..SM120 for indirect draws & priv regs. */
#define NVMTL_MME_DRAW_INDIRECT 0u
#define NVMTL_MME_DRAW_INDEXED_INDIRECT 1u
#define NVMTL_MME_DRAW_MESH_INDIRECT 2u
#define NVMTL_MME_SET_PRIV_REG 3u

static const uint32_t kMmeDrawIndirect[48] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00140003u, 0x1d180455u, 0x31c10300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x00d40013u, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u, 0x00000003u, 0x1d080000u, 0x31c00300u,
    0x00d41403u, 0x1d280638u, 0x31c20300u, 0x20200003u, 0x03c00000u, 0x302c0300u, 0x10d411c3u, 0x18c00638u, 0xf04c0300u,
    0x6a200003u, 0x18c00543u, 0x705c0300u, 0x00d40003u, 0x18c00511u, 0xb18c0300u, 0x0c344263u, 0x18c00543u, 0xb05c0300u,
    0x10a00003u, 0x18c00080u, 0x301c0300u, 0x20340003u, 0x00c00427u, 0x304c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u,
    0x00000003u, 0x18c00000u, 0x318c0300u,
};

static const uint32_t kMmeDrawIndexedIndirect[48] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00140003u, 0x1d180455u, 0x31c10300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x00d40017u, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u, 0x00000003u, 0x1d080000u, 0x31c00300u,
    0x00000003u, 0x1d280000u, 0x31c20300u, 0x20d41403u, 0x02c00638u, 0x31c30300u, 0x6a2011c3u, 0x18c00638u, 0xf03c0300u,
    0x20200003u, 0x06c00000u, 0x305c0300u, 0x2c34511bu, 0x05c00543u, 0x705c0300u, 0x0c344263u, 0x18c00543u, 0xb06c0300u,
    0x10a00003u, 0x18c00080u, 0x301c0300u, 0x20200003u, 0x00c00000u, 0x304c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u,
    0x00000003u, 0x18c00000u, 0x318c0300u,
};

static const uint32_t kMmeDrawMeshIndirect[45] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00140003u, 0x1d180455u, 0x31c10300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x00d4000fu, 0x18c00456u, 0x318c0300u, 0x00000007u, 0x18c00400u, 0x359c1f00u, 0x00000003u, 0x1d080000u, 0x31c00300u,
    0x20d41403u, 0x02c00638u, 0x31c20300u, 0x6a201143u, 0x18c00638u, 0xf03c0300u, 0x20200003u, 0x01c00000u, 0x300c0300u,
    0x6a204000u, 0x201104dau, 0x704c0300u, 0x00d40003u, 0x18c00511u, 0x88219300u, 0x00d43003u, 0x18c00426u, 0x318c0300u,
    0x10d40003u, 0x18c00427u, 0x303c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u, 0x00000003u, 0x18c00000u, 0x318c0300u,
};

/* Turing+ MME2 macro matching Mesa NVK nvk_mme_set_priv_reg (WFI + FALCON04 masked priv reg RMW). */
static const uint32_t kMmeSetPrivReg[36] = {
    0x00000003u, 0x1d080000u, 0x31c00300u, 0x00d40003u, 0x18c00411u, 0x31c10300u, 0x10d40003u, 0x18c00740u, 0x300c0300u,
    0x2a200003u, 0x02c00631u, 0x301c0300u, 0x00000003u, 0x18c00000u, 0x31818300u, 0x00000003u, 0x18c02000u, 0xf18c6300u,
    0x00000003u, 0x18c00340u, 0x3191db00u, 0x00d40003u, 0x18c00410u, 0x318c0300u, 0x00000007u, 0x18c007ffu, 0xb43c7700u,
    0x00000003u, 0x18c00000u, 0x318c0300u, 0x00000003u, 0x18c00000u, 0x318c0301u, 0x00000003u, 0x18c00000u, 0x318c0300u,
};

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
    if (!dev || !pb || tic_count == 0u || tsc_count == 0u) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    struct nv_push p;
    if (!push_begin(pb, 800u, &p)) {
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
        __push_mthd_size(&p, SUBC_NV90B5, 0x0000u, 1u);
        *p.end++ = (uint32_t)dev->cls_copy;
    }

    /* Hopper+ requires 4 GiB aligned shared memory window. */
    uint64_t smem_win = (dev->cls_compute >= NVMTL_CLS_HOPPER_COMP) ? (1ull << 32) : (0xfeull << 24);
    P_MTHD(&p, NVC3C0, SET_SHADER_SHARED_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A(&p, (uint32_t)(smem_win >> 32));
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B(&p, (uint32_t)(smem_win & 0xffffffffu));

    uint64_t lmem_win = 0xffull << 24;
    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A(&p, (uint32_t)(lmem_win >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B(&p, (uint32_t)(lmem_win & 0xffffffffu));

    uint64_t init_per_warp = 0u;
    uint64_t init_per_tpc = 0u;
    uint64_t init_total = 0u;
    if (slm_gpu_va != 0u &&
        nvmtl_compute_slm_layout(dev, 0u, 0u, &init_per_warp, &init_per_tpc, &init_total) &&
        slm_size_bytes >= init_total) {
        if (dev->cls_compute >= NVMTL_CLS_BLACKWELL_COMP) {
            P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
        } else {
            P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
        }

        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(init_per_tpc >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)(init_per_tpc & 0xffffffffu));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, 0xffu);

        P_MTHD(&p, NV9097, SET_SHADER_LOCAL_MEMORY_A);
        P_NV9097_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NV9097_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
        P_NV9097_SET_SHADER_LOCAL_MEMORY_C(&p, (uint32_t)(slm_size_bytes >> 32));
        P_NV9097_SET_SHADER_LOCAL_MEMORY_D(&p, (uint32_t)(slm_size_bytes & 0xffffffffu));
        P_NV9097_SET_SHADER_LOCAL_MEMORY_E(&p, (uint32_t)init_per_warp);
    }

    P_MTHD(&p, NVC3C0, SET_TEX_HEADER_POOL_A);
    P_NVC3C0_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NVC3C0_SET_TEX_HEADER_POOL_B(&p, (uint32_t)(tic_pool_va & 0xffffffffu));
    P_NVC3C0_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NVC3C0, SET_TEX_SAMPLER_POOL_A);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)(tsc_pool_va & 0xffffffffu));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    P_MTHD(&p, NV9097, SET_TEX_HEADER_POOL_A);
    P_NV9097_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NV9097_SET_TEX_HEADER_POOL_B(&p, (uint32_t)(tic_pool_va & 0xffffffffu));
    P_NV9097_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NV9097, SET_TEX_SAMPLER_POOL_A);
    P_NV9097_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NV9097_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)(tsc_pool_va & 0xffffffffu));
    P_NV9097_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    if (dev->cls_eng3d >= NVMTL_CLS_TURING_3D) {
        uint32_t mme_pos = 0u;
        P_MTHD(&p, NV9097, LOAD_MME_START_ADDRESS_RAM_POINTER);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM_POINTER(&p, NVMTL_MME_DRAW_INDIRECT);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM(&p, mme_pos);
        P_1INC(&p, NV9097, LOAD_MME_INSTRUCTION_RAM_POINTER);
        P_NV9097_LOAD_MME_INSTRUCTION_RAM_POINTER(&p, mme_pos);
        P_INLINE_ARRAY(&p, kMmeDrawIndirect, (uint32_t)(sizeof(kMmeDrawIndirect) / sizeof(uint32_t)));
        mme_pos += (uint32_t)(sizeof(kMmeDrawIndirect) / sizeof(uint32_t));

        P_MTHD(&p, NV9097, LOAD_MME_START_ADDRESS_RAM_POINTER);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM_POINTER(&p, NVMTL_MME_DRAW_INDEXED_INDIRECT);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM(&p, mme_pos);
        P_1INC(&p, NV9097, LOAD_MME_INSTRUCTION_RAM_POINTER);
        P_NV9097_LOAD_MME_INSTRUCTION_RAM_POINTER(&p, mme_pos);
        P_INLINE_ARRAY(&p, kMmeDrawIndexedIndirect, (uint32_t)(sizeof(kMmeDrawIndexedIndirect) / sizeof(uint32_t)));
        mme_pos += (uint32_t)(sizeof(kMmeDrawIndexedIndirect) / sizeof(uint32_t));

        P_MTHD(&p, NV9097, LOAD_MME_START_ADDRESS_RAM_POINTER);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM_POINTER(&p, NVMTL_MME_DRAW_MESH_INDIRECT);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM(&p, mme_pos);
        P_1INC(&p, NV9097, LOAD_MME_INSTRUCTION_RAM_POINTER);
        P_NV9097_LOAD_MME_INSTRUCTION_RAM_POINTER(&p, mme_pos);
        P_INLINE_ARRAY(&p, kMmeDrawMeshIndirect, (uint32_t)(sizeof(kMmeDrawMeshIndirect) / sizeof(uint32_t)));
        mme_pos += (uint32_t)(sizeof(kMmeDrawMeshIndirect) / sizeof(uint32_t));

        P_MTHD(&p, NV9097, LOAD_MME_START_ADDRESS_RAM_POINTER);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM_POINTER(&p, NVMTL_MME_SET_PRIV_REG);
        P_NV9097_LOAD_MME_START_ADDRESS_RAM(&p, mme_pos);
        P_1INC(&p, NV9097, LOAD_MME_INSTRUCTION_RAM_POINTER);
        P_NV9097_LOAD_MME_INSTRUCTION_RAM_POINTER(&p, mme_pos);
        P_INLINE_ARRAY(&p, kMmeSetPrivReg, (uint32_t)(sizeof(kMmeSetPrivReg) / sizeof(uint32_t)));
    }
    if (dev->cls_eng3d >= NVMTL_CLS_TURING_3D && dev->cls_eng3d < NVMTL_CLS_BLACKWELL_3D) {
        P_IMMD(&p, NVC597, SET_MME_DATA_FIFO_CONFIG, FIFO_SIZE_SIZE_4KB);
    }
    if (dev->cls_eng3d >= NVMTL_CLS_TURING_3D) {
        /* Enable fragment helper invocation global memory loads (clear bit 3 of
         * gr_gpcs_tpcs_sm_disp_ctrl) so uniform promotion (R2UR) on partial-mask
         * pixel warps along triangle edges never reads 0 from a helper lane. */
        const uint32_t sm_disp_ctrl_reg =
            (dev->cls_eng3d >= NVMTL_CLS_HOPPER_3D) ? 0x4243a4u : 0x419ba4u;
        P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_SET_PRIV_REG));
        P_INLINE_DATA(&p, 0u);
        P_INLINE_DATA(&p, 1u << 3);
        P_INLINE_DATA(&p, sm_disp_ctrl_reg);

        /* Disable Out Of Range Address warp exceptions on unused cross-stage outputs
         * (clear bit 14 of gr_gpcs_tpcs_sms_hww_warp_esr_report_mask), matching NVK. */
        const uint32_t warp_esr_mask_reg =
            (dev->cls_eng3d >= NVMTL_CLS_HOPPER_3D) ? 0x4246a8u : 0x419ea8u;
        P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_SET_PRIV_REG));
        P_INLINE_DATA(&p, 0u);
        P_INLINE_DATA(&p, 1u << 14);
        P_INLINE_DATA(&p, warp_esr_mask_reg);
    }
    if (dev->cls_eng3d >= NVMTL_CLS_HOPPER_3D) {
        P_IMMD(&p, NVCB97, SET_TEXTURE_HEADER_VERSION, 1u);
    }
    if (dev->cls_compute >= NVMTL_CLS_HOPPER_COMP) {
        P_IMMD(&p, NVCBC0, SET_TEXTURE_HEADER_VERSION, 1u);
    }
    if (dev->cls_compute != 0u) {
        P_IMMD(&p, NV90C0, SET_SHADER_CACHE_CONTROL, dev->cls_compute >= NVMTL_CLS_ADA_COMP);
    }

    P_IMMD(&p, NV9097, SET_RENDER_ENABLE_C, MODE_TRUE);
    P_IMMD(&p, NV9097, SET_Z_COMPRESSION, ENABLE_TRUE);
    P_IMMD(&p, NVB197, SET_STENCIL_COMPRESSION, ENABLE_TRUE);
    P_MTHD(&p, NV9097, SET_COLOR_COMPRESSION(0));
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        P_NV9097_SET_COLOR_COMPRESSION(&p, i, ENABLE_TRUE);
    }
    P_IMMD(&p, NV9097, SET_SHADER_LOCAL_MEMORY_WINDOW, (uint32_t)lmem_win);
    P_IMMD(&p, NV9097, SET_SHADER_CACHE_CONTROL, dev->cls_eng3d >= NVMTL_CLS_ADA_3D);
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
    P_NV9097_SET_SAMPLE_MASK_X0_Y0(&p, 0xffffu);
    P_NV9097_SET_SAMPLE_MASK_X1_Y0(&p, 0xffffu);
    P_NV9097_SET_SAMPLE_MASK_X0_Y1(&p, 0xffffu);
    P_NV9097_SET_SAMPLE_MASK_X1_Y1(&p, 0xffffu);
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

    if (dev->cls_eng3d >= NVMTL_CLS_TURING_3D) {
        P_MTHD(&p, NVC597, SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(0));
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 0, 0xa23eb139u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 1, 0xfb72ea61u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 2, 0xd950c843u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 3, 0x88fac4e5u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 4, 0x1ab3e1b6u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 5, 0xa98fedc2u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 6, 0x2107654bu);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 7, 0xe0539773u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 8, 0x698badcfu);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 9, 0x71032547u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 10, 0xdef05397u);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 11, 0x56789abcu);
        P_NVC597_SET_VARIABLE_PIXEL_RATE_SAMPLE_ORDER(&p, 12, 0x1234u);
    }

    if (dev->cls_eng3d >= NVMTL_CLS_TURING_3D) {
        P_MTHD(&p, NVC597, SET_ROOT_TABLE_VISIBILITY(0));
        for (uint32_t i = 0u; i < 8u; ++i) {
            P_NVC597_SET_ROOT_TABLE_VISIBILITY(&p,
                                               i,
                                               {
                                                   .binding_group0_enable = 0x3u,
                                                   .binding_group1_enable = 0x3u,
                                                   .binding_group2_enable = 0x3u,
                                                   .binding_group3_enable = 0x3u,
                                                   .binding_group4_enable = 0x3u,
                                               });
        }
    }
    if (dev->cls_eng3d >= NVMTL_CLS_AMPERE_B_3D) {
        P_IMMD(&p, NVC797, SET_ROOT_TABLE_PREFETCH, 0x3fu);
    }

    P_IMMD(&p,
           NV9097,
           SET_PS_WARP_WATERMARKS,
           {
               .low = 0x8u,
               .high = (uint32_t)(nvdev->max_warps_per_mp * nvdev->mp_per_tpc),
           });
    P_IMMD(&p,
           NV9097,
           SET_PS_REGISTER_WATERMARKS,
           {
               .low = 0x80u,
               .high = 0x1000u,
           });

    P_IMMD(&p, NV9097, SET_ZCULL_STATS, ENABLE_TRUE);
    P_IMMD(&p,
           NV9097,
           SET_ZCULL_BOUNDS,
           {
               .z_min_unbounded_enable = false,
               .z_max_unbounded_enable = false,
           });
    P_IMMD(&p,
           NV9097,
           SET_ZCULL,
           {
               .z_enable = true,
               .stencil_enable = false,
           });
    P_IMMD(&p, NV9097, SET_OPPORTUNISTIC_EARLY_Z_HYSTERESIS, ACCUMULATED_PRIM_AREA_THRESHOLD__512);
    P_MTHD(&p, NVC397, SET_SUBTILING_PERF_KNOB_A);
    P_NV9097_SET_SUBTILING_PERF_KNOB_A(&p,
                                       {
                                           .fraction_of_spm_register_file_per_subtile = 0x10u,
                                           .fraction_of_spm_pixel_output_buffer_per_subtile = 0x40u,
                                           .fraction_of_spm_triangle_ram_per_subtile = 0x16u,
                                           .fraction_of_max_quads_per_subtile = 0x20u,
                                       });
    P_NV9097_SET_SUBTILING_PERF_KNOB_B(&p, 0x20u);

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_SUBSTITUTE_A);
    P_NV9097_SET_VERTEX_STREAM_SUBSTITUTE_A(&p, (uint32_t)(zero_page_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_SUBSTITUTE_B(&p, (uint32_t)(zero_page_va & 0xffffffffu));

    if (draw_cb0_va != 0u) {
        P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, NV_ROOT_CBUF_TOTAL_SIZE);
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, (uint32_t)(draw_cb0_va >> 32));
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)(draw_cb0_va & 0xffffffffu));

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
        __push_mthd_size(&p, SUBC_NV90B5, 0x0000u, 1u);
        *p.end++ = (uint32_t)dev->cls_copy;
    }

    uint64_t smem_win = (dev->cls_compute >= NVMTL_CLS_HOPPER_COMP) ? (1ull << 32) : (0xfeull << 24);
    P_MTHD(&p, NVC3C0, SET_SHADER_SHARED_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A(&p, (uint32_t)(smem_win >> 32));
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B(&p, (uint32_t)(smem_win & 0xffffffffu));

    uint64_t lmem_win = 0xffull << 24;
    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A(&p, (uint32_t)(lmem_win >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B(&p, (uint32_t)(lmem_win & 0xffffffffu));

    uint64_t init_per_warp = 0u;
    uint64_t init_per_tpc = 0u;
    uint64_t init_total = 0u;
    if (slm_gpu_va != 0u &&
        nvmtl_compute_slm_layout(dev, 0u, 0u, &init_per_warp, &init_per_tpc, &init_total) &&
        slm_size_bytes >= init_total) {
        if (dev->cls_compute >= NVMTL_CLS_BLACKWELL_COMP) {
            P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
        } else {
            P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
            P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
        }
        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(init_per_tpc >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)(init_per_tpc & 0xffffffffu));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, 0xffu);
    }

    P_MTHD(&p, NVC3C0, SET_TEX_HEADER_POOL_A);
    P_NVC3C0_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NVC3C0_SET_TEX_HEADER_POOL_B(&p, (uint32_t)(tic_pool_va & 0xffffffffu));
    P_NVC3C0_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NVC3C0, SET_TEX_SAMPLER_POOL_A);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)(tsc_pool_va & 0xffffffffu));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    if (dev->cls_compute >= NVMTL_CLS_HOPPER_COMP) {
        P_IMMD(&p, NVCBC0, SET_TEXTURE_HEADER_VERSION, 1u);
    }
    P_IMMD(&p, NV90C0, SET_SHADER_CACHE_CONTROL, dev->cls_compute >= NVMTL_CLS_ADA_COMP);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_slm_state(const NVMTLDeviceInfo *dev,
                          NVMTLPushBuf *pb,
                          uint64_t slm_gpu_va,
                          uint64_t slm_size_bytes,
                          uint64_t slm_per_tpc,
                          uint32_t slm_per_warp) {
    if (!dev || !pb || slm_gpu_va == 0u || slm_size_bytes == 0u || slm_per_tpc == 0u || slm_per_warp > 0x03ffffffu) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 32u, &p)) {
        return false;
    }

    P_IMMD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);

    if (dev->cls_compute >= NVMTL_CLS_BLACKWELL_COMP) {
        P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
    } else {
        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
    }

    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(slm_per_tpc >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)(slm_per_tpc & 0xffffffffu));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, 0xffu);

    P_MTHD(&p, NV9097, SET_SHADER_LOCAL_MEMORY_A);
    P_NV9097_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
    P_NV9097_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
    P_NV9097_SET_SHADER_LOCAL_MEMORY_C(&p, (uint32_t)(slm_size_bytes >> 32));
    P_NV9097_SET_SHADER_LOCAL_MEMORY_D(&p, (uint32_t)(slm_size_bytes & 0xffffffffu));
    P_NV9097_SET_SHADER_LOCAL_MEMORY_E(&p, slm_per_warp);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_slm_state_compute(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t slm_gpu_va, uint64_t slm_size_bytes, uint64_t slm_per_tpc) {
    if (!dev || !pb || slm_gpu_va == 0u || slm_size_bytes == 0u || slm_per_tpc == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 24u, &p)) {
        return false;
    }

    P_IMMD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    if (dev->cls_compute >= NVMTL_CLS_BLACKWELL_COMP) {
        P_MTHD(&p, NVCDC0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVCDC0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
    } else {
        P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_A);
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_A(&p, (uint32_t)(slm_gpu_va >> 32));
        P_NVC3C0_SET_SHADER_LOCAL_MEMORY_B(&p, (uint32_t)(slm_gpu_va & 0xffffffffu));
    }

    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A(&p, (uint32_t)(slm_per_tpc >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B(&p, (uint32_t)(slm_per_tpc & 0xffffffffu));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C(&p, 0xffu);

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

bool nvmtl_emit_render_pass_begin(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPassDesc *rp) {
    if (!dev || !pb || !rp) {
        return false;
    }

    uint32_t color_count = rp->color_count;
    if (color_count > NVMTL_MAX_COLOR_TARGETS) {
        color_count = NVMTL_MAX_COLOR_TARGETS;
    }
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
    {
        // Maxwell B+ SET_ANTI_ALIAS_SAMPLE_POSITIONS(0..3) holds 16 locations spanning
        // a 2x2 pixel quad: loc[n] corresponds to pixel (n / sc) and sample (n % sc).
        // Repeat the per-pixel sample pattern across all 16 entries so every pixel in
        // the 2x2 quad receives proper MSAA sample coverage (matching Mesa NVK).
        static const uint8_t kStd2X[2] = {4u, 12u};
        static const uint8_t kStd2Y[2] = {4u, 12u};
        static const uint8_t kStd4X[4] = {6u, 14u, 2u, 10u};
        static const uint8_t kStd4Y[4] = {2u, 6u, 10u, 14u};
        static const uint8_t kStd8X[8] = {9u, 7u, 13u, 5u, 3u, 1u, 11u, 15u};
        static const uint8_t kStd8Y[8] = {5u, 11u, 9u, 3u, 13u, 7u, 15u, 1u};

        uint32_t eff_sc = (sample_count == 2u || sample_count == 4u || sample_count == 8u) ? sample_count : 1u;
        uint8_t base_x[8];
        uint8_t base_y[8];
        if (rp->has_custom_sample_positions) {
            for (uint32_t si = 0u; si < eff_sc; ++si) {
                base_x[si] = rp->sample_pos_x[si] & 0xFu;
                base_y[si] = rp->sample_pos_y[si] & 0xFu;
            }
        } else if (eff_sc == 2u) {
            for (uint32_t si = 0u; si < 2u; ++si) {
                base_x[si] = kStd2X[si];
                base_y[si] = kStd2Y[si];
            }
        } else if (eff_sc == 4u) {
            for (uint32_t si = 0u; si < 4u; ++si) {
                base_x[si] = kStd4X[si];
                base_y[si] = kStd4Y[si];
            }
        } else if (eff_sc == 8u) {
            for (uint32_t si = 0u; si < 8u; ++si) {
                base_x[si] = kStd8X[si];
                base_y[si] = kStd8Y[si];
            }
        } else {
            base_x[0] = 8u;
            base_y[0] = 8u;
        }

        uint8_t px[16];
        uint8_t py[16];
        for (uint32_t si = 0u; si < 16u; ++si) {
            uint32_t s = si % eff_sc;
            px[si] = base_x[s];
            py[si] = base_y[s];
        }
        for (uint32_t sp = 0u; sp < 4u; ++sp) {
            uint32_t b = sp * 4u;
            P_NVB197_SET_ANTI_ALIAS_SAMPLE_POSITIONS(&p,
                                                     sp,
                                                     {
                                                         .x0 = px[b + 0u],
                                                         .y0 = py[b + 0u],
                                                         .x1 = px[b + 1u],
                                                         .y1 = py[b + 1u],
                                                         .x2 = px[b + 2u],
                                                         .y2 = py[b + 2u],
                                                         .x3 = px[b + 3u],
                                                         .y3 = py[b + 3u],
                                                     });
        }
    }
    P_IMMD(&p,
           NV9097,
           SET_CT_SELECT,
           {
               .target_count = color_count ? color_count : 1u,
               .target0 = 0,
               .target1 = 1,
               .target2 = 2,
               .target3 = 3,
               .target4 = 4,
               .target5 = 5,
               .target6 = 6,
               .target7 = 7,
           });

    for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        const NVMTLColorAttachmentHW *att = &rp->color[i];
        if (i < color_count && att->enabled && att->layout && att->gpu_va != 0u) {
            const struct nil_image *img = get_nil_image(att->layout);
            uint32_t mip = att->mip_level < img->num_levels ? att->mip_level : 0u;
            const struct nil_image_level *lvl = &img->levels[mip];
            struct nil_Extent4D_Samples ext_sa = nil_image_level_extent_sa(img, mip);

            uint64_t addr = att->gpu_va + lvl->offset_B;
            if (img->dim != NIL_IMAGE_DIM_3D) {
                addr += (uint64_t)att->base_slice * img->array_stride_B;
            }

            enum pipe_format rt_pf = (att->layout->pipe_format != PIPE_FORMAT_NONE)
                                         ? (enum pipe_format)att->layout->pipe_format
                                         : img->format.p_format;
            uint32_t ct_fmt = nil_format_to_color_target(rt_pf);
            uint32_t bpp = util_format_get_blocksize(img->format.p_format);
            uint32_t slices = att->slice_count ? att->slice_count : layer_count;

            P_MTHD(&p, NV9097, SET_COLOR_TARGET_A(i));
            P_NV9097_SET_COLOR_TARGET_A(&p, i, (uint32_t)(addr >> 32));
            P_NV9097_SET_COLOR_TARGET_B(&p, i, (uint32_t)(addr & 0xffffffffu));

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
            P_IMMD(&p, NV9097, SET_COLOR_COMPRESSION(i), ENABLE_TRUE);
        }
    }

    const NVMTLDepthStencilAttachmentHW *ds = &rp->depth_stencil;
    bool zcull_separate_st = false;
    if ((ds->has_depth || ds->has_stencil) && ds->layout && ds->gpu_va != 0u) {
        const struct nil_image *img = get_nil_image(ds->layout);
        uint32_t mip = ds->mip_level < img->num_levels ? ds->mip_level : 0u;
        const struct nil_image_level *lvl = &img->levels[mip];
        struct nil_Extent4D_Samples ext_sa = nil_image_level_extent_sa(img, mip);
        uint64_t addr = ds->gpu_va + lvl->offset_B;
        const bool same_zs_diff_view =
            (ds->stencil_layout != NULL && ds->stencil_gpu_va != 0u && ds->stencil_gpu_va == ds->gpu_va &&
             ds->layout->has_separate_stencil &&
             (ds->stencil_mip_level != ds->mip_level || ds->stencil_base_slice != ds->base_slice));
        const bool separate_st_att =
            (ds->stencil_layout != NULL && ds->stencil_gpu_va != 0u &&
             (ds->stencil_gpu_va != ds->gpu_va || same_zs_diff_view));
        zcull_separate_st = separate_st_att;
        const bool is_blackwell_separate_zs =
            (dev->cls_eng3d >= NVMTL_CLS_BLACKWELL_3D) && (ds->layout->has_separate_stencil || separate_st_att);
        const uint32_t st_slice = separate_st_att ? ds->stencil_base_slice : ds->base_slice;
        const bool fold_zs_slice = is_blackwell_separate_zs && (st_slice != ds->base_slice);
        if (fold_zs_slice) {
            addr += (uint64_t)ds->base_slice * img->array_stride_B;
        }
        enum pipe_format zt_pipe_fmt = (enum pipe_format)ds->layout->pipe_format;
        if (separate_st_att && ds->has_depth && ds->has_stencil) {
            if (zt_pipe_fmt == PIPE_FORMAT_Z32_FLOAT) {
                zt_pipe_fmt = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
            } else if (zt_pipe_fmt == PIPE_FORMAT_Z24X8_UNORM) {
                zt_pipe_fmt = PIPE_FORMAT_Z24_UNORM_S8_UINT;
            }
        }
        uint32_t zs_fmt = nil_format_to_depth_stencil(zt_pipe_fmt);
        uint32_t bpp = util_format_get_blocksize(img->format.p_format);
        uint32_t row_stride_el = bpp ? (lvl->row_stride_B / bpp) : ext_sa.width;
        uint32_t slices = ds->slice_count ? ds->slice_count : layer_count;

        P_MTHD(&p, NV9097, SET_ZT_A);
        P_NV9097_SET_ZT_A(&p, (uint32_t)(addr >> 32));
        P_NV9097_SET_ZT_B(&p, (uint32_t)(addr & 0xffffffffu));

        if (dev->cls_eng3d >= NVMTL_CLS_BLACKWELL_3D) {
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
                                   .third_dimension = fold_zs_slice ? slices : (ds->base_slice + slices),
                                   .control = CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
                               });
        P_IMMD(&p, NV9097, SET_ZT_LAYER, fold_zs_slice ? 0u : ds->base_slice);
        P_IMMD(&p, NV9097, SET_Z_COMPRESSION, ds->is_compressed ? ENABLE_TRUE : ENABLE_FALSE);
        P_IMMD(&p,
               NVB197,
               SET_STENCIL_COMPRESSION,
               (separate_st_att ? ds->stencil_is_compressed : ds->is_compressed) ? ENABLE_TRUE : ENABLE_FALSE);
        P_IMMD(&p, NVC597, SET_ZT_SPARSE, {.enable = ENABLE_FALSE});

        if (dev->cls_eng3d >= NVMTL_CLS_BLACKWELL_3D &&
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
                st_mip = ds->stencil_mip_level < st_img->num_levels ? ds->stencil_mip_level : 0u;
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
            if (fold_zs_slice) {
                st_addr += (uint64_t)st_slice * st_img->array_stride_B;
            }
            uint32_t st_bpp = util_format_get_blocksize(st_img->format.p_format);
            uint32_t st_stride_el = st_bpp ? (st_lvl->row_stride_B / st_bpp) : st_ext_sa.width;

            P_MTHD(&p, NVCD97, SET_ST_A);
            P_NVCD97_SET_ST_A(&p, (uint32_t)(st_addr >> 32));
            P_NVCD97_SET_ST_B(&p, (uint32_t)(st_addr & 0xffffffffu));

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
        P_IMMD(&p, NV9097, SET_ZT_SELECT, 0u);
    }

    if (dev->has_zcull_info) {
        push_end(pb, &p);
        if (!push_begin(pb, 64u, &p)) {
            return false;
        }
        uint32_t zcull_zfmt = 0u;
        const uint32_t zc_w = ds->clear_width ? ds->clear_width : rp->render_width;
        const uint32_t zc_h = ds->clear_height ? ds->clear_height : rp->render_height;
        // Depth-only ZCULL (TYPE_Z_4X4, stencil_enable=false, SFUNC_NEVER) is also valid on
        // combined depth-stencil formats (D24S8 / D32FS8), matching Mesa NVK; hardware keeps
        // stencil ops (including dpfail != KEEP) exact in ZROP. Keep Blackwell split-plane
        // stencil conservative until verified on SM100+.
        const bool stencil_ok_for_zcull =
            !ds->has_stencil ||
            (!zcull_separate_st && ds->layout &&
             !(dev->cls_eng3d >= NVMTL_CLS_BLACKWELL_3D && ds->layout->has_separate_stencil));
        bool emit_zcull = (ds->has_depth && stencil_ok_for_zcull && ds->layout && ds->gpu_va != 0u &&
                           ds->depth_load_action == NVMTL_LOAD_CLEAR && layer_count == 1u && rp->sample_count <= 1u &&
                           zc_w > 0u && zc_h > 0u &&
                           nvmtl_pipe_format_to_zcull_format((enum pipe_format)ds->layout->pipe_format, &zcull_zfmt));
        struct nil_zcull zc;
        memset(&zc, 0, sizeof(zc));
        if (emit_zcull) {
            struct nv_zcull_device_info zdev;
            memcpy(&zdev, dev->zcull_info, sizeof(zdev));
            zc = nil_zcull_new(&zdev, 0u, 0u, zc_w, zc_h);
            if (zc.aliquot_count == 0u || zc.subregion_count == 0u || zc.subregion_count > 16u) {
                emit_zcull = false;
            }
        }
        if (emit_zcull) {
            P_IMMD(&p, NV9097, SET_ACTIVE_ZCULL_REGION, 0u);
            P_MTHD(&p, NV9097, SET_ZCULL_REGION_LOCATION);
            P_NV9097_SET_ZCULL_REGION_LOCATION(&p, {.start_aliquot = 0u, .aliquot_count = zc.aliquot_count});
            P_NV9097_SET_ZCULL_REGION_ALIQUOTS(&p, zc.aliquot_count);

            // Clear-only single-pass ZCULL: never LOAD/STORE backing storage.
            P_MTHD(&p, NV9097, SET_ZCULL_STORAGE_A);
            P_NV9097_SET_ZCULL_STORAGE_A(&p, 0u);
            P_NV9097_SET_ZCULL_STORAGE_B(&p, 0u);
            P_NV9097_SET_ZCULL_STORAGE_C(&p, 0u);
            P_NV9097_SET_ZCULL_STORAGE_D(&p, 0u);

            P_IMMD(&p, NV9097, SET_ZCULL_REGION_FORMAT, TYPE_Z_4X4);

            P_MTHD(&p, NV9097, SET_ZCULL_REGION_SIZE_A);
            P_NV9097_SET_ZCULL_REGION_SIZE_A(&p, zc.width);
            P_NV9097_SET_ZCULL_REGION_SIZE_B(&p, zc.height);
            P_NV9097_SET_ZCULL_REGION_SIZE_C(&p, 1u);
            P_NV9097_SET_ZCULL_REGION_PIXEL_OFFSET_C(&p, 0u);

            P_MTHD(&p, NV9097, SET_ZCULL_REGION_PIXEL_OFFSET_A);
            P_NV9097_SET_ZCULL_REGION_PIXEL_OFFSET_A(&p, zc.x);
            P_NV9097_SET_ZCULL_REGION_PIXEL_OFFSET_B(&p, zc.y);

            P_IMMD(&p,
                   NV9297,
                   SET_ZCULL_SUBREGION,
                   {.enable = true, .normalized_aliquots = zc.normalized_aliquots});

            P_IMMD(&p,
                   NV9097,
                   SET_ZCULL_CRITERION,
                   {.sfunc = SFUNC_NEVER, .no_invalidate = false, .force_match = false, .sref = 0u, .smask = 0u});

            const bool reverse_z = (ds->clear_depth == 0.0f);
            P_IMMD(&p,
                   NV9097,
                   SET_ZCULL_DIR_FORMAT,
                   {.zdir = reverse_z ? ZDIR_GREATER : ZDIR_LESS, .zformat = zcull_zfmt});

            P_0INC(&p, NV9297, SET_ZCULL_SUBREGION_ALLOCATION);
            for (uint32_t i = 0u; i < zc.subregion_count; ++i) {
                nv_push_val(&p, NV9297_SET_ZCULL_SUBREGION_ALLOCATION, zc.subregions[i]);
            }

            P_IMMD(&p, NV9297, ASSIGN_ZCULL_SUBREGIONS, zc.subregion_algorithm);
            P_IMMD(&p, NV9297, SET_ZCULL_SUBREGION_REPORT_TYPE, {.enable = true, .type = TYPE_DEPTH_TEST});

            P_IMMD(&p, NV9097, SET_Z_CLEAR_VALUE, float_bits(ds->clear_depth));
            P_IMMD(&p,
                   NV9097,
                   CLEAR_ZCULL_REGION,
                   {
                       .z_enable = true,
                       .stencil_enable = false,
                       .use_clear_rect = false,
                       .use_rt_array_index = false,
                       .make_conservative = true,
                   });
        } else {
            P_IMMD(&p, NV9097, SET_ACTIVE_ZCULL_REGION, 0x3fu);
        }
        push_end(pb, &p);
        if (!push_begin(pb, 24u, &p)) {
            return false;
        }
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

        uint32_t cur_clip_w = rp->render_width;
        uint32_t cur_clip_h = rp->render_height;
        P_MTHD(&p, NV9097, SET_CLEAR_RECT_HORIZONTAL);
        P_NV9097_SET_CLEAR_RECT_HORIZONTAL(&p,
                                           {
                                               .xmin = 0u,
                                               .xmax = cur_clip_w,
                                           });
        P_NV9097_SET_CLEAR_RECT_VERTICAL(&p,
                                         {
                                             .ymin = 0u,
                                             .ymax = cur_clip_h,
                                         });

        if (clear_z) {
            P_IMMD(&p, NV9097, SET_Z_CLEAR_VALUE, float_bits(ds->clear_depth));
        }
        if (clear_s) {
            P_IMMD(&p, NV9097, SET_STENCIL_CLEAR_VALUE, ds->clear_stencil);
        }
        push_end(pb, &p);

        // Metal clears the full attachment mip extent even when renderTargetWidth/Height is smaller
        // (e.g. CoreAnimation partial-extent passes on oversized Liquid Glass blur/SDF buffers),
        // while keeping each attachment bounded to its own mip extent in mixed-size MRT passes.
        const uint32_t ds_cw = ds->clear_width ? ds->clear_width : rp->render_width;
        const uint32_t ds_ch = ds->clear_height ? ds->clear_height : rp->render_height;
        bool pending_zs = (clear_z || clear_s);
        for (uint32_t i = 0; i < color_count; ++i) {
            const NVMTLColorAttachmentHW *att = &rp->color[i];
            if (!att->enabled || att->load_action != NVMTL_LOAD_CLEAR) {
                continue;
            }
            const uint32_t cw = att->clear_width ? att->clear_width : rp->render_width;
            const uint32_t ch = att->clear_height ? att->clear_height : rp->render_height;
            const bool combine_zs = (pending_zs && cw == ds_cw && ch == ds_ch);
            if (!push_begin(pb, 24u, &p)) {
                return false;
            }
            if (cw != cur_clip_w || ch != cur_clip_h) {
                P_MTHD(&p, NV9097, SET_SURFACE_CLIP_HORIZONTAL);
                P_NV9097_SET_SURFACE_CLIP_HORIZONTAL(&p, {.x = 0u, .width = cw});
                P_NV9097_SET_SURFACE_CLIP_VERTICAL(&p, {.y = 0u, .height = ch});
                P_MTHD(&p, NV9097, SET_CLEAR_RECT_HORIZONTAL);
                P_NV9097_SET_CLEAR_RECT_HORIZONTAL(&p, {.xmin = 0u, .xmax = cw});
                P_NV9097_SET_CLEAR_RECT_VERTICAL(&p, {.ymin = 0u, .ymax = ch});
                cur_clip_w = cw;
                cur_clip_h = ch;
            }
            const enum pipe_format pf = att->layout ? (enum pipe_format)att->layout->pipe_format : PIPE_FORMAT_NONE;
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
            // Ensure CLEAR_SURFACE is never masked off by a prior stencil-only or partial writeMask pipeline.
            P_IMMD(&p,
                   NV9097,
                   SET_CT_WRITE(i),
                   {
                       .r_enable = true,
                       .g_enable = true,
                       .b_enable = true,
                       .a_enable = true,
                   });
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
                           .z_enable = combine_zs && clear_z,
                           .stencil_enable = combine_zs && clear_s,
                           .r_enable = true,
                           .g_enable = true,
                           .b_enable = true,
                           .a_enable = true,
                           .mrt_select = i,
                           .rt_array_index = layer,
                       });
                push_end(pb, &p);
            }
            if (combine_zs) {
                pending_zs = false;
            }
        }

        if (pending_zs) {
            if (ds_cw != cur_clip_w || ds_ch != cur_clip_h) {
                if (!push_begin(pb, 12u, &p)) {
                    return false;
                }
                P_MTHD(&p, NV9097, SET_SURFACE_CLIP_HORIZONTAL);
                P_NV9097_SET_SURFACE_CLIP_HORIZONTAL(&p, {.x = 0u, .width = ds_cw});
                P_NV9097_SET_SURFACE_CLIP_VERTICAL(&p, {.y = 0u, .height = ds_ch});
                P_MTHD(&p, NV9097, SET_CLEAR_RECT_HORIZONTAL);
                P_NV9097_SET_CLEAR_RECT_HORIZONTAL(&p, {.xmin = 0u, .xmax = ds_cw});
                P_NV9097_SET_CLEAR_RECT_VERTICAL(&p, {.ymin = 0u, .ymax = ds_ch});
                cur_clip_w = ds_cw;
                cur_clip_h = ds_ch;
                push_end(pb, &p);
            }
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

        if (cur_clip_w != rp->render_width || cur_clip_h != rp->render_height) {
            if (!push_begin(pb, 8u, &p)) {
                return false;
            }
            P_MTHD(&p, NV9097, SET_SURFACE_CLIP_HORIZONTAL);
            P_NV9097_SET_SURFACE_CLIP_HORIZONTAL(&p, {.x = 0u, .width = rp->render_width});
            P_NV9097_SET_SURFACE_CLIP_VERTICAL(&p, {.y = 0u, .height = rp->render_height});
            push_end(pb, &p);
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
    P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_B(p, hw_type, (uint32_t)(sh->hdr_gpu_va & 0xffffffffu));

    if (dev->cls_eng3d >= NVMTL_CLS_AMPERE_B_3D && sh->total_size > 0u) {
        uint32_t blocks = (sh->total_size + 255u) / 256u;
        if (blocks > 127u) {
            blocks = 127u;
        }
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

static VertexAttribFmt decode_mtl_vertex_format(uint32_t fmt) {
    VertexAttribFmt out = {
        NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32,
        NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT,
        false,
    };

    switch (fmt) {
    case 1:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 2:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 3:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 4:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 5:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 6:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 7:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 8:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 9:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 10:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 11:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 12:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 13:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 14:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 15:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 16:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 17:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 18:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 19:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 20:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 21:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 22:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 23:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 24:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 25:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 26:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 27:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 28:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 29:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 30:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 31:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    case 32:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 33:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 34:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 35:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 36:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 37:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 38:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 39:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 40:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_A2B10G10R10;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 41:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_A2B10G10R10;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 42:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        out.swap_rb = true;
        break;
    case 45:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 46:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 47:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 48:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 49:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT;
        break;
    case 50:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT;
        break;
    case 51:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM;
        break;
    case 52:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM;
        break;
    case 53:
        out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16;
        out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT;
        break;
    default:
        break;
    }
    return out;
}

bool nvmtl_emit_render_pipeline(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRenderPipelineHW *pipe) {
    if (!dev || !pb || !pipe) {
        return false;
    }

    uint32_t color_count = pipe->color_count;
    if (color_count > NVMTL_MAX_COLOR_TARGETS) {
        color_count = NVMTL_MAX_COLOR_TARGETS;
    }

    struct nv_push p;
    if (!push_begin(pb, 304u, &p)) {
        return false;
    }

    bool mesh_pipe = pipe->mesh_shader.enabled;
    bool has_object = pipe->object_shader.enabled;

    if (mesh_pipe) {
        P_IMMD(&p, NVC597, SET_MESH_CONTROL, ENABLE_TRUE);
        if (has_object) {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->object_shader);
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, &pipe->mesh_shader);
            uint32_t smem_lines = (pipe->object_shader.smem_size + 127u) / 128u;
            uint32_t payload_lines = (pipe->object_shader.payload_smem_size + 127u) / 128u;
            if (payload_lines > smem_lines) {
                smem_lines = payload_lines;
            }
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
        uint32_t mesh_smem_lines = (pipe->mesh_shader.smem_size + 127u) / 128u;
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
            P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_B(&p,
                                                    NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY,
                                                    (uint32_t)(pipe->mesh_shader.gs_hdr_gpu_va & 0xffffffffu));
            P_IMMD(&p, NVC397, SET_GS_MODE, TYPE_ANY);
        } else {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, 3u, NULL);
        }

        P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST);
        P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART, ENABLE_FALSE);
    } else {
        P_IMMD(&p, NVC597, SET_MESH_CONTROL, ENABLE_FALSE);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->vertex_shader);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION_INIT, 1u, NULL);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, NULL);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, 3u, NULL);
    }

    emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_PIXEL, 4u, &pipe->fragment_shader);

    const bool vtg_writes_layer = mesh_pipe ? pipe->mesh_shader.writes_layer : pipe->vertex_shader.writes_layer;
    const bool vtg_writes_psize =
        pipe->point_size_output_vs ||
        (mesh_pipe ? pipe->mesh_shader.writes_point_size : pipe->vertex_shader.writes_point_size);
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
        P_IMMD(&p,
               NV9097,
               SET_ZCULL_BOUNDS,
               {
                   .z_min_unbounded_enable = pipe->fragment_shader.writes_depth && !pipe->fragment_shader.z_min_bounded,
                   .z_max_unbounded_enable = pipe->fragment_shader.writes_depth && !pipe->fragment_shader.z_max_bounded,
               });
    }

    P_IMMD(&p, NV9097, SET_RASTER_ENABLE, pipe->rasterization_enabled ? V_TRUE : V_FALSE);
    // Keep SET_ANTI_ALIAS_ENABLE true even at 1x (matching Mesa NVK) so [[sample_mask]]
    // and alpha-to-coverage remain active on single-sample targets.
    P_IMMD(&p, NV9097, SET_ANTI_ALIAS_ENABLE, V_TRUE);
    uint32_t aa_passes =
        (pipe->fragment_shader.enabled && pipe->fragment_shader.uses_sample_shading && pipe->sample_count > 1u)
            ? (pipe->sample_count > 8u ? 8u : pipe->sample_count)
            : 1u;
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
        static const uint32_t kLogicOpTable[16] = {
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
        P_IMMD(&p, NV9097, SET_LOGIC_OP_FUNC, kLogicOpTable[pipe->logic_op & 0xfu]);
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
                   .r_enable = (b->write_mask & 0x1u) != 0u,
                   .g_enable = (b->write_mask & 0x2u) != 0u,
                   .b_enable = (b->write_mask & 0x4u) != 0u,
                   .a_enable = (b->write_mask & 0x8u) != 0u,
               });
    }
    for (uint32_t a = color_count; a < NVMTL_MAX_COLOR_TARGETS; ++a) {
        P_IMMD(&p, NV9097, SET_BLEND(a), ENABLE_FALSE);
        P_IMMD(&p,
               NV9097,
               SET_CT_WRITE(a),
               {
                   .r_enable = false,
                   .g_enable = false,
                   .b_enable = false,
                   .a_enable = false,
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

bool nvmtl_emit_viewport(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t index, const NVMTLViewport *vp) {
    (void)dev;
    if (!pb || !vp || index >= 16u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 20u, &p)) {
        return false;
    }

    float sx = (float)(0.5 * vp->width);
    float sy = (float)(-0.5 * vp->height);
    float sz = vp->opengl_mode ? (float)(0.5 * (vp->zfar - vp->znear)) : (float)(vp->zfar - vp->znear);
    float ox = (float)(vp->origin_x + 0.5 * vp->width);
    float oy = (float)(vp->origin_y + 0.5 * vp->height);
    float oz = vp->opengl_mode ? (float)(0.5 * (vp->znear + vp->zfar)) : (float)vp->znear;

    P_MTHD(&p, NV9097, SET_VIEWPORT_SCALE_X(index));
    P_NV9097_SET_VIEWPORT_SCALE_X(&p, index, float_bits(sx));
    P_NV9097_SET_VIEWPORT_SCALE_Y(&p, index, float_bits(sy));
    P_NV9097_SET_VIEWPORT_SCALE_Z(&p, index, float_bits(sz));
    P_NV9097_SET_VIEWPORT_OFFSET_X(&p, index, float_bits(ox));
    P_NV9097_SET_VIEWPORT_OFFSET_Y(&p, index, float_bits(oy));
    P_NV9097_SET_VIEWPORT_OFFSET_Z(&p, index, float_bits(oz));

    double xmin_d = vp->width >= 0.0 ? vp->origin_x : (vp->origin_x + vp->width);
    double xmax_d = vp->width >= 0.0 ? (vp->origin_x + vp->width) : vp->origin_x;
    double ymin_d = vp->height >= 0.0 ? vp->origin_y : (vp->origin_y + vp->height);
    double ymax_d = vp->height >= 0.0 ? (vp->origin_y + vp->height) : vp->origin_y;
    if (xmin_d < 0.0)
        xmin_d = 0.0;
    if (xmax_d < 0.0)
        xmax_d = 0.0;
    if (ymin_d < 0.0)
        ymin_d = 0.0;
    if (ymax_d < 0.0)
        ymax_d = 0.0;
    if (xmin_d > 65535.0)
        xmin_d = 65535.0;
    if (xmax_d > 65535.0)
        xmax_d = 65535.0;
    if (ymin_d > 65535.0)
        ymin_d = 65535.0;
    if (ymax_d > 65535.0)
        ymax_d = 65535.0;
    uint32_t x0 = (uint32_t)xmin_d;
    uint32_t y0 = (uint32_t)ymin_d;
    uint32_t xmax_i = (uint32_t)xmax_d;
    if (xmax_d > (double)xmax_i && xmax_i < 65535u) {
        ++xmax_i;
    }
    uint32_t ymax_i = (uint32_t)ymax_d;
    if (ymax_d > (double)ymax_i && ymax_i < 65535u) {
        ++ymax_i;
    }
    uint32_t w = xmax_i > x0 ? (xmax_i - x0) : 0u;
    uint32_t h = ymax_i > y0 ? (ymax_i - y0) : 0u;

    /* AppleMetalOpenGLRenderer passes raw glDepthRange(znear, zfar) with openGLModeEnabled=YES;
     * clip Z in [-w, +w] maps linearly to [znear, zfar] via sz=0.5*(f-n), oz=0.5*(n+f). */
    double z0_d = vp->znear;
    double z1_d = vp->zfar;
    float zmin = (float)(z0_d < z1_d ? z0_d : z1_d);
    float zmax = (float)(z0_d < z1_d ? z1_d : z0_d);

    P_MTHD(&p, NV9097, SET_VIEWPORT_CLIP_HORIZONTAL(index));
    P_NV9097_SET_VIEWPORT_CLIP_HORIZONTAL(&p,
                                          index,
                                          {
                                              .x0 = x0,
                                              .width = w,
                                          });
    P_NV9097_SET_VIEWPORT_CLIP_VERTICAL(&p,
                                        index,
                                        {
                                            .y0 = y0,
                                            .height = h,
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
    if (!pb || !sc || index >= 16u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    uint32_t xmin = sc->x > 0xffffu ? 0xffffu : sc->x;
    uint32_t ymin = sc->y > 0xffffu ? 0xffffu : sc->y;
    uint64_t xmax64 = (uint64_t)sc->x + (uint64_t)sc->width;
    uint64_t ymax64 = (uint64_t)sc->y + (uint64_t)sc->height;
    uint32_t xmax = xmax64 > 0xffffull ? 0xffffu : (uint32_t)xmax64;
    uint32_t ymax = ymax64 > 0xffffull ? 0xffffu : (uint32_t)ymax64;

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

bool nvmtl_emit_scissor_disable(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t index) {
    (void)dev;
    if (!pb || index >= 16u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 2u, &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_SCISSOR_ENABLE(index));
    P_NV9097_SET_SCISSOR_ENABLE(&p, index, V_FALSE);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_raster_state_masked(const NVMTLDeviceInfo *dev,
                                    NVMTLPushBuf *pb,
                                    const NVMTLRasterState *rs,
                                    uint32_t dirty_mask) {
    (void)dev;
    if (!pb || !rs) {
        return false;
    }
    const uint32_t mask = dirty_mask & NVMTL_RASTER_ALL;
    if (mask == 0u) {
        return true;
    }

    struct nv_push p;
    if (!push_begin(pb, 72u, &p)) {
        return false;
    }

    if (mask & NVMTL_RASTER_BIT_FILL_MODE) {
        uint32_t poly_mode = NV9097_SET_FRONT_POLYGON_MODE_V_FILL;
        if (rs->fill_mode == NVMTL_FILL_LINES) {
            poly_mode = NV9097_SET_FRONT_POLYGON_MODE_V_LINE;
        } else if (rs->fill_mode == NVMTL_FILL_POINTS) {
            poly_mode = NV9097_SET_FRONT_POLYGON_MODE_V_POINT;
        }
        P_MTHD(&p, NV9097, SET_FRONT_POLYGON_MODE);
        P_NV9097_SET_FRONT_POLYGON_MODE(&p, poly_mode);
        P_NV9097_SET_BACK_POLYGON_MODE(&p, poly_mode);
    }

    if (mask & NVMTL_RASTER_BIT_CULL_MODE) {
        P_IMMD(&p, NV9097, OGL_SET_CULL, rs->cull_mode != NVMTL_CULL_NONE);
        if (rs->cull_mode != NVMTL_CULL_NONE) {
            uint32_t face = (rs->cull_mode == NVMTL_CULL_FRONT) ? NV9097_OGL_SET_CULL_FACE_V_FRONT
                                                                : NV9097_OGL_SET_CULL_FACE_V_BACK;
            P_IMMD(&p, NV9097, OGL_SET_CULL_FACE, face);
        }
    }

    if (mask & NVMTL_RASTER_BIT_FRONT_FACE) {
        // With SET_WINDOW_ORIGIN=(UPPER_LEFT, FLIP_Y_FALSE), winding is evaluated in window space.
        uint32_t front_face =
            (rs->front_face == NVMTL_WINDING_CCW) ? NV9097_OGL_SET_FRONT_FACE_V_CCW : NV9097_OGL_SET_FRONT_FACE_V_CW;
        P_IMMD(&p, NV9097, OGL_SET_FRONT_FACE, front_face);
    }
    if (mask & NVMTL_RASTER_BIT_PROVOKING_VERTEX) {
        P_IMMD(&p, NV9097, SET_PROVOKING_VERTEX, rs->provoking_vertex_last ? V_LAST : V_FIRST);
    }

    if (mask & NVMTL_RASTER_BIT_VIEWPORT_XFORM) {
        P_IMMD(&p, NV9097, SET_VIEWPORT_SCALE_OFFSET, rs->viewport_transform_disable ? ENABLE_FALSE : ENABLE_TRUE);
    }
    if (mask & NVMTL_RASTER_BIT_OPENGL_MODE) {
        P_IMMD(
            &p, NV9097, SET_VIEWPORT_Z_CLIP, rs->opengl_mode ? RANGE_NEGATIVE_W_TO_POSITIVE_W : RANGE_ZERO_TO_POSITIVE_W);
    }
    if (mask & (NVMTL_RASTER_BIT_DEPTH_CLIP | NVMTL_RASTER_BIT_VIEWPORT_XFORM)) {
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
                   .geometry_clip = rs->viewport_transform_disable
                                        ? GEOMETRY_CLIP_PASSTHRU
                                        : (rs->depth_clip ? GEOMETRY_CLIP_FRUSTUM_XYZ_CLIP : GEOMETRY_CLIP_FRUSTUM_XY_CLIP),
                   .geometry_guardband_z = rs->depth_clip ? GEOMETRY_GUARDBAND_Z_SCALE_1 : GEOMETRY_GUARDBAND_Z_SCALE_256,
               });
    }
    if (mask & NVMTL_RASTER_BIT_POINT_COORD) {
        P_IMMD(&p, NV9097, SET_POINT_SPRITE, ENABLE_TRUE);
        P_IMMD(&p,
               NV9097,
               SET_POINT_SPRITE_SELECT,
               {
                   .rmode = RMODE_ZERO,
                   .origin = rs->point_coord_lower_left ? ORIGIN_BOTTOM : ORIGIN_TOP,
               });
    }
    if (mask & NVMTL_RASTER_BIT_POINT_SIZE) {
        P_MTHD(&p, NV9097, SET_POINT_SIZE);
        P_NV9097_SET_POINT_SIZE(&p, float_bits((rs->point_size > 0.0f) ? rs->point_size : 1.0f));
    }
    if (mask & NVMTL_RASTER_BIT_PRIM_RESTART) {
        P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART, rs->primitive_restart_enable ? ENABLE_TRUE : ENABLE_FALSE);
        if (rs->primitive_restart_enable) {
            P_MTHD(&p, NV9097, SET_DA_PRIMITIVE_RESTART_INDEX);
            P_NV9097_SET_DA_PRIMITIVE_RESTART_INDEX(&p, rs->primitive_restart_index);
        }
    }

    if (mask & NVMTL_RASTER_BIT_DEPTH_BIAS) {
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
    }

    if (mask & NVMTL_RASTER_BIT_DEPTH_BOUNDS) {
        P_IMMD(&p, NV9097, SET_DEPTH_BOUNDS_TEST, rs->depth_bounds_enable ? ENABLE_TRUE : ENABLE_FALSE);
        if (rs->depth_bounds_enable) {
            P_MTHD(&p, NV9097, SET_DEPTH_BOUNDS_MIN);
            P_NV9097_SET_DEPTH_BOUNDS_MIN(&p, float_bits(rs->depth_bounds_min));
            P_NV9097_SET_DEPTH_BOUNDS_MAX(&p, float_bits(rs->depth_bounds_max));
        }
    }

    if (mask & NVMTL_RASTER_BIT_LINE_WIDTH) {
        float lw = (rs->line_width > 0.0f) ? rs->line_width : 1.0f;
        P_MTHD(&p, NV9097, SET_LINE_WIDTH_FLOAT);
        P_NV9097_SET_LINE_WIDTH_FLOAT(&p, float_bits(lw));
        P_NV9097_SET_ALIASED_LINE_WIDTH_FLOAT(&p, float_bits(lw));
    }

    if (mask & NVMTL_RASTER_BIT_BLEND_COLOR) {
        P_MTHD(&p, NV9097, SET_BLEND_CONST_RED);
        P_NV9097_SET_BLEND_CONST_RED(&p, float_bits(rs->blend_color[0]));
        P_NV9097_SET_BLEND_CONST_GREEN(&p, float_bits(rs->blend_color[1]));
        P_NV9097_SET_BLEND_CONST_BLUE(&p, float_bits(rs->blend_color[2]));
        P_NV9097_SET_BLEND_CONST_ALPHA(&p, float_bits(rs->blend_color[3]));
    }

    if ((mask & NVMTL_RASTER_BIT_LOGIC_OP) && rs->dynamic_logic_op_override) {
        P_IMMD(&p, NV9097, SET_LOGIC_OP, rs->dynamic_logic_op_enable ? ENABLE_TRUE : ENABLE_FALSE);
        if (rs->dynamic_logic_op_enable) {
            static const uint32_t kDynLogicOpTable[16] = {
                NV9097_SET_LOGIC_OP_FUNC_V_CLEAR,
                NV9097_SET_LOGIC_OP_FUNC_V_SET,
                NV9097_SET_LOGIC_OP_FUNC_V_COPY,
                NV9097_SET_LOGIC_OP_FUNC_V_COPY_INVERTED,
                NV9097_SET_LOGIC_OP_FUNC_V_NOOP,
                NV9097_SET_LOGIC_OP_FUNC_V_INVERT,
                NV9097_SET_LOGIC_OP_FUNC_V_AND,
                NV9097_SET_LOGIC_OP_FUNC_V_NAND,
                NV9097_SET_LOGIC_OP_FUNC_V_OR,
                NV9097_SET_LOGIC_OP_FUNC_V_NOR,
                NV9097_SET_LOGIC_OP_FUNC_V_XOR,
                NV9097_SET_LOGIC_OP_FUNC_V_EQUIV,
                NV9097_SET_LOGIC_OP_FUNC_V_AND_REVERSE,
                NV9097_SET_LOGIC_OP_FUNC_V_AND_INVERTED,
                NV9097_SET_LOGIC_OP_FUNC_V_OR_REVERSE,
                NV9097_SET_LOGIC_OP_FUNC_V_OR_INVERTED,
            };
            P_IMMD(&p, NV9097, SET_LOGIC_OP_FUNC, kDynLogicOpTable[rs->dynamic_logic_op & 0xfu]);
        }
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_raster_state(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, const NVMTLRasterState *rs) {
    return nvmtl_emit_raster_state_masked(dev, pb, rs, NVMTL_RASTER_ALL);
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
        P_IMMD(&p, NV9097, SET_STENCIL_FUNC_REF, front_ref & 0xffu);
        P_IMMD(&p, NV9097, SET_BACK_STENCIL_FUNC_REF, back_ref & 0xffu);
    }

    push_end(pb, &p);
    return true;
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
    if (!pb || stream >= NVMTL_MAX_VERTEX_STREAMS) {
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
               .stride = stride & 0xfffu,
               .enable = (gpu_va != 0u && size_bytes != 0u),
           });
    P_IMMD(&p, NV9097, SET_VERTEX_STREAM_INSTANCE_A(stream), per_instance);
    P_IMMD(&p, NV9097, SET_VERTEX_STREAM_A_FREQUENCY(stream), divisor ? divisor : 1u);

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_A_LOCATION_A(stream));
    P_NV9097_SET_VERTEX_STREAM_A_LOCATION_A(&p, stream, (uint32_t)(gpu_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_A_LOCATION_B(&p, stream, (uint32_t)(gpu_va & 0xffffffffu));

    P_MTHD(&p, NVC597, SET_VERTEX_STREAM_SIZE_A(stream));
    P_NVC597_SET_VERTEX_STREAM_SIZE_A(&p, stream, (uint32_t)(size_bytes >> 32));
    P_NVC597_SET_VERTEX_STREAM_SIZE_B(&p, stream, (uint32_t)(size_bytes & 0xffffffffu));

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
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)(cbuf_gpu_va & 0xffffffffu));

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
    if (stage_mask & NVMTL_STAGE_BIT_MESH) {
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
    const uint32_t alignment = dev && dev->cls_eng3d >= NVMTL_CLS_TURING_3D ? 64u : 256u;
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
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)(cbuf_gpu_va & 0xffffffffu));

    if (stage_mask & (NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_OBJECT)) {
        P_IMMD(&p,
               NV9097,
               BIND_GROUP_CONSTANT_BUFFER(0),
               {
                   .valid = VALID_TRUE,
                   .shader_slot = cbuf_index,
               });
    }
    if (stage_mask & NVMTL_STAGE_BIT_MESH) {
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

bool nvmtl_emit_invalidate_const_graphics(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    if (!pb) {
        return false;
    }
    struct nv_push p;
    if (!push_begin(pb, 2u, &p)) {
        return false;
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

bool nvmtl_emit_bind_root_cbuf_graphics(const NVMTLDeviceInfo *dev,
                                        NVMTLPushBuf *pb,
                                        uint64_t cbuf_gpu_va,
                                        uint32_t stage_mask) {
    // Root constant buffers are monotonically bump-allocated from transient slabs unique to this CB;
    // the CB prologue already sync-invalidates the constant cache before any draw executes.
    return nvmtl_emit_bind_cbuf_graphics(
        dev, pb, NV_ROOT_CBUF_INDEX, cbuf_gpu_va, NV_ROOT_CBUF_TOTAL_SIZE, stage_mask, false);
}

static uint32_t to_hw_topology(NVMTLPrimitiveType pt) {
    switch (pt) {
    case NVMTL_PRIM_POINT:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST;
    case NVMTL_PRIM_LINE:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LINELIST;
    case NVMTL_PRIM_LINE_STRIP:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LINESTRIP;
    case NVMTL_PRIM_TRIANGLE_STRIP:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_TRIANGLESTRIP;
    case NVMTL_PRIM_TRIANGLE_FAN:
        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LEGACY_TRIANGLEFAN;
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
    P_NV9097_SET_INDEX_BUFFER_B(&p, (uint32_t)(index_buf_va & 0xffffffffu));

    P_MTHD(&p, NVC597, SET_INDEX_BUFFER_SIZE_A);
    P_NVC597_SET_INDEX_BUFFER_SIZE_A(&p, (uint32_t)(index_buf_size >> 32));
    P_NVC597_SET_INDEX_BUFFER_SIZE_B(&p, (uint32_t)(index_buf_size & 0xffffffffu));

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
    if (!dev || !pb || indirect_va == 0u || vs_cb0_va == 0u || dev->cls_eng3d < NVMTL_CLS_TURING_3D) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));
    P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_DRAW_INDIRECT));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va & 0xffffffffu));
    P_INLINE_DATA(&p, (uint32_t)(vs_cb0_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)(vs_cb0_va & 0xffffffffu));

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
        dev->cls_eng3d < NVMTL_CLS_TURING_3D) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 18u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));

    P_MTHD(&p, NV9097, SET_INDEX_BUFFER_A);
    P_NV9097_SET_INDEX_BUFFER_A(&p, (uint32_t)(index_buf_va >> 32));
    P_NV9097_SET_INDEX_BUFFER_B(&p, (uint32_t)(index_buf_va & 0xffffffffu));

    P_MTHD(&p, NVC597, SET_INDEX_BUFFER_SIZE_A);
    P_NVC597_SET_INDEX_BUFFER_SIZE_A(&p, (uint32_t)(index_buf_size >> 32));
    P_NVC597_SET_INDEX_BUFFER_SIZE_B(&p, (uint32_t)(index_buf_size & 0xffffffffu));

    uint32_t hw_idx_size = (index_type == NVMTL_INDEX_UINT16) ? NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_TWO_BYTES
                                                              : NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_FOUR_BYTES;
    P_IMMD(&p, NV9097, SET_INDEX_BUFFER_E, hw_idx_size);

    P_1INC(&p, NV9097, CALL_MME_MACRO(NVMTL_MME_DRAW_INDEXED_INDIRECT));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)(indirect_va & 0xffffffffu));
    P_INLINE_DATA(&p, (uint32_t)(vs_cb0_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)(vs_cb0_va & 0xffffffffu));

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_mesh(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    (void)dev;
    if (!pb || groups_x == 0u || groups_y == 0u || groups_z == 0u) {
        return false;
    }

    uint64_t total_tasks = (uint64_t)groups_x * (uint64_t)groups_y * (uint64_t)groups_z;
    if (total_tasks > 0xffffffffull) {
        return false;
    }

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
                                   uint64_t first_stage_cb0_va) {
    if (!dev || !pb || indirect_va == 0u || first_stage_cb0_va == 0u || dev->cls_eng3d < NVMTL_CLS_TURING_3D) {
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
    P_INLINE_DATA(&p, (uint32_t)(indirect_va & 0xffffffffu));
    P_INLINE_DATA(&p, (uint32_t)(first_stage_cb0_va >> 32));
    P_INLINE_DATA(&p, (uint32_t)(first_stage_cb0_va & 0xffffffffu));

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_dispatch(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t qmd_gpu_va) {
    if (!dev || !pb || qmd_gpu_va == 0u || (qmd_gpu_va & 0xffu) != 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_MTHD(&p, NVA0C0, SEND_PCAS_A);
    P_NVA0C0_SEND_PCAS_A(&p, (uint32_t)(qmd_gpu_va >> 8));

    if (dev->cls_compute <= NVMTL_CLS_TURING_COMP) {
        P_IMMD(&p,
               NVA0C0,
               SEND_SIGNALING_PCAS_B,
               {
                   .invalidate = INVALIDATE_TRUE,
                   .schedule = SCHEDULE_TRUE,
               });
    } else {
        P_IMMD(&p, NVC6C0, SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_compute_pcas_words(const NVMTLDeviceInfo *dev, uint32_t *out_pcas_a_hdr, uint32_t *out_pcas_b_immd) {
    if (!dev || !out_pcas_a_hdr || !out_pcas_b_immd || dev->cls_compute <= NVMTL_CLS_TURING_COMP) {
        return false;
    }
    uint32_t scratch[16] = {};
    struct nv_push p;
    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NVA0C0, SEND_PCAS_A);
    P_NVA0C0_SEND_PCAS_A(&p, 0u);
    P_IMMD(&p, NVC6C0, SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
    if (nv_push_dw_count(&p) != 3u) {
        return false;
    }
    *out_pcas_a_hdr = scratch[0];
    *out_pcas_b_immd = scratch[2];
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
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)(src_va & 0xffffffffu));
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_va & 0xffffffffu));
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
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_va & 0xffffffffu));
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

    uint32_t fill32 = (uint32_t)value * 0x01010101u;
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
            P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_va & 0xffffffffu));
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
                                    uint32_t depth_or_layers) {
    if (src_img && dst_img) {
        const uint32_t src_bpp = util_format_get_blocksize(src_img->format.p_format);
        const uint32_t dst_bpp = util_format_get_blocksize(dst_img->format.p_format);
        if (src_bpp != 0u && dst_bpp != 0u && src_bpp != dst_bpp) {
            return false;
        }
    }
    uint32_t bpp = src->bpp;
    if (bpp == 0u && src_img)
        bpp = util_format_get_blocksize(src_img->format.p_format);
    if (bpp == 0u && dst_img)
        bpp = util_format_get_blocksize(dst_img->format.p_format);
    if (bpp == 0u)
        bpp = dst->bpp;
    if (bpp == 0u) {
        return false;
    }

    uint32_t src_mip = (src_img && src->mip_level < src_img->num_levels) ? src->mip_level : 0u;
    uint32_t dst_mip = (dst_img && dst->mip_level < dst_img->num_levels) ? dst->mip_level : 0u;

    const struct nil_image *ref_img = src_img ? src_img : dst_img;
    uint32_t copy_w_el = width_px;
    uint32_t copy_h_el = height_px;
    if (ref_img) {
        struct nil_Extent4D_Pixels cpx = {width_px, height_px, 1u, 1u};
        struct nil_Extent4D_Elements cel = nil_extent4d_px_to_el(cpx, ref_img->format, ref_img->sample_layout);
        copy_w_el = cel.width;
        copy_h_el = cel.height;
    }
    uint32_t line_bytes = copy_w_el * bpp;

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
        if (!push_begin(pb, 40u, &p)) {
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
                src_addr += (uint64_t)src_ox * bpp + (uint64_t)src_oy * src_pitch;
            }
        } else {
            if (src_pitch == 0u) {
                src_pitch = line_bytes;
            }
            uint32_t img_stride = src->image_stride_bytes ? src->image_stride_bytes : (src_pitch * copy_h_el);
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
                dst_addr += (uint64_t)dst_ox * bpp + (uint64_t)dst_oy * dst_pitch;
            }
        } else {
            if (dst_pitch == 0u) {
                dst_pitch = line_bytes;
            }
            uint32_t img_stride = dst->image_stride_bytes ? dst->image_stride_bytes : (dst_pitch * copy_h_el);
            dst_addr += (uint64_t)z * img_stride;
        }

        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_addr >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)(src_addr & 0xffffffffu));
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_addr >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_addr & 0xffffffffu));
        P_NV90B5_PITCH_IN(&p, src_pitch);
        P_NV90B5_PITCH_OUT(&p, dst_pitch);
        P_NV90B5_LINE_LENGTH_IN(&p, line_bytes);
        P_NV90B5_LINE_COUNT(&p, copy_h_el);

        if (src_tiled) {
            P_MTHD(&p, NV90B5, SET_SRC_BLOCK_SIZE);
            if (dev->cls_copy >= NVMTL_CLS_BLACKWELL_COPY) {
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
            P_NV90B5_SET_SRC_WIDTH(&p, src_pitch);
            P_NV90B5_SET_SRC_HEIGHT(&p, src_ext_el.height);
            P_NV90B5_SET_SRC_DEPTH(&p, src_ext_el.depth);
            P_NV90B5_SET_SRC_LAYER(&p, (src_img && src_img->dim == NIL_IMAGE_DIM_3D) ? (src->z + z) : 0u);

            P_MTHD(&p, NVC1B5, SRC_ORIGIN_X);
            P_NVC1B5_SRC_ORIGIN_X(&p, src_ox * bpp);
            P_NVC1B5_SRC_ORIGIN_Y(&p, src_oy);
        }

        if (dst_tiled) {
            P_MTHD(&p, NV90B5, SET_DST_BLOCK_SIZE);
            if (dev->cls_copy >= NVMTL_CLS_BLACKWELL_COPY) {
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
            P_NV90B5_SET_DST_WIDTH(&p, dst_pitch);
            P_NV90B5_SET_DST_HEIGHT(&p, dst_ext_el.height);
            P_NV90B5_SET_DST_DEPTH(&p, dst_ext_el.depth);
            P_NV90B5_SET_DST_LAYER(&p, (dst_img && dst_img->dim == NIL_IMAGE_DIM_3D) ? (dst->z + z) : 0u);

            P_MTHD(&p, NVC1B5, DST_ORIGIN_X);
            P_NVC1B5_DST_ORIGIN_X(&p, dst_ox * bpp);
            P_NVC1B5_DST_ORIGIN_Y(&p, dst_oy);
        }

        P_IMMD(&p,
               NV90B5,
               LAUNCH_DMA,
               {
                   .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
                   .multi_line_enable = MULTI_LINE_ENABLE_TRUE,
                   .flush_enable = FLUSH_ENABLE_TRUE,
                   .src_memory_layout = src_tiled ? NV90B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_BLOCKLINEAR
                                                  : NV90B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH,
                   .dst_memory_layout = dst_tiled ? NV90B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_BLOCKLINEAR
                                                  : NV90B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH,
                   .remap_enable = REMAP_ENABLE_FALSE,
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
    if (!dev || !pb || !src || !dst || width_px == 0u || height_px == 0u || depth_or_layers == 0u) {
        return false;
    }

    const bool src_sep_zs = (!src->is_buffer && src->layout && src->layout->has_separate_stencil);
    const bool dst_sep_zs = (!dst->is_buffer && dst->layout && dst->layout->has_separate_stencil);
    const uint32_t eff_aspect = (src->aspect != NVMTL_COPY_ASPECT_ALL) ? src->aspect : dst->aspect;

    if (eff_aspect == NVMTL_COPY_ASPECT_STENCIL) {
        const struct nil_image *s_img =
            (!src->is_buffer && src->layout)
                ? (src_sep_zs ? get_nil_stencil_image(src->layout) : get_nil_image(src->layout))
                : NULL;
        const struct nil_image *d_img =
            (!dst->is_buffer && dst->layout)
                ? (dst_sep_zs ? get_nil_stencil_image(dst->layout) : get_nil_image(dst->layout))
                : NULL;
        uint64_t s_va = src->gpu_va + (src_sep_zs ? src->layout->stencil_offset_bytes : 0ull);
        uint64_t d_va = dst->gpu_va + (dst_sep_zs ? dst->layout->stencil_offset_bytes : 0ull);
        return emit_copy_texture_plane(
            dev, pb, src, s_img, s_va, dst, d_img, d_va, width_px, height_px, depth_or_layers);
    }

    const struct nil_image *src_img = (!src->is_buffer && src->layout) ? get_nil_image(src->layout) : NULL;
    const struct nil_image *dst_img = (!dst->is_buffer && dst->layout) ? get_nil_image(dst->layout) : NULL;
    if (!emit_copy_texture_plane(
            dev, pb, src, src_img, src->gpu_va, dst, dst_img, dst->gpu_va, width_px, height_px, depth_or_layers)) {
        return false;
    }
    if (eff_aspect == NVMTL_COPY_ASPECT_ALL && src_sep_zs && dst_sep_zs) {
        if (!emit_copy_texture_plane(dev,
                                     pb,
                                     src,
                                     get_nil_stencil_image(src->layout),
                                     src->gpu_va + src->layout->stencil_offset_bytes,
                                     dst,
                                     get_nil_stencil_image(dst->layout),
                                     dst->gpu_va + dst->layout->stencil_offset_bytes,
                                     width_px,
                                     height_px,
                                     depth_or_layers)) {
            return false;
        }
    }
    return true;
}

bool nvmtl_emit_cb_prologue_scoped(const NVMTLDeviceInfo *dev,
                                   NVMTLPushBuf *pb,
                                   bool inval_sked,
                                   bool inval_data,
                                   bool inval_const,
                                   bool inval_icache,
                                   bool inval_tic,
                                   bool inval_tsc,
                                   bool inval_compute) {
    (void)dev;
    if (!pb) {
        return false;
    }
    if (!inval_sked && !inval_data && !inval_const && !inval_icache && !inval_tic && !inval_tsc) {
        return true;
    }

    struct nv_push p;
    if (!push_begin(pb, 32u, &p)) {
        return false;
    }

    if (inval_compute && inval_sked) {
        P_IMMD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);
    }
    if (inval_data || inval_const) {
        P_IMMD(&p,
               NVA097,
               INVALIDATE_SHADER_CACHES_NO_WFI,
               {
                   .global_data = inval_data ? GLOBAL_DATA_TRUE : GLOBAL_DATA_FALSE,
                   .constant = inval_const ? CONSTANT_TRUE : CONSTANT_FALSE,
               });
        if (inval_compute) {
            P_IMMD(&p,
                   NVA0C0,
                   INVALIDATE_SHADER_CACHES_NO_WFI,
                   {
                       .global_data = inval_data ? GLOBAL_DATA_TRUE : GLOBAL_DATA_FALSE,
                       .constant = inval_const ? CONSTANT_TRUE : CONSTANT_FALSE,
                   });
        }
    }
    if (inval_data) {
        P_IMMD(&p, NV9097, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {.lines = LINES_ALL});
        if (inval_compute) {
            P_IMMD(&p, NVA0C0, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {.lines = LINES_ALL});
        }
    }

    // Always invalidate both 3D and compute descriptor/instruction caches when generations advance
    // so a subsequent compute CB on the same queue does not observe stale TIC/TSC/ICACHE entries.
    if (inval_tic) {
        P_IMMD(&p, NV9097, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {.lines = LINES_ALL});
        P_IMMD(&p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_tsc) {
        P_IMMD(&p, NV9097, INVALIDATE_SAMPLER_CACHE_NO_WFI, {.lines = LINES_ALL});
        P_IMMD(&p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_icache) {
        P_IMMD(&p, NV9097, INVALIDATE_SHADER_CACHES, {.instruction = INSTRUCTION_TRUE});
        P_IMMD(&p, NVA0C0, INVALIDATE_SHADER_CACHES, {.instruction = INSTRUCTION_TRUE});
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_cb_prologue(const NVMTLDeviceInfo *dev,
                            NVMTLPushBuf *pb,
                            bool inval_sked,
                            bool inval_data,
                            bool inval_const,
                            bool inval_icache,
                            bool inval_tic,
                            bool inval_tsc) {
    return nvmtl_emit_cb_prologue_scoped(
        dev, pb, inval_sked, inval_data, inval_const, inval_icache, inval_tic, inval_tsc, true);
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
    if (!push_begin(pb, 20u, &p)) {
        return false;
    }

    if (inval_sked) {
        P_IMMD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);
    }
    if (inval_data || inval_const) {
        P_IMMD(&p,
               NVA0C0,
               INVALIDATE_SHADER_CACHES_NO_WFI,
               {
                   .global_data = inval_data ? GLOBAL_DATA_TRUE : GLOBAL_DATA_FALSE,
                   .constant = inval_const ? CONSTANT_TRUE : CONSTANT_FALSE,
               });
    }
    if (inval_data) {
        P_IMMD(&p, NVA0C0, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_tic) {
        P_IMMD(&p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_tsc) {
        P_IMMD(&p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {.lines = LINES_ALL});
    }
    if (inval_icache) {
        P_IMMD(&p, NVA0C0, INVALIDATE_SHADER_CACHES, {.instruction = INSTRUCTION_TRUE});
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
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    if (flush_data || inv_data || inv_const) {
        P_IMMD(&p,
               NVA0C0,
               INVALIDATE_SHADER_CACHES,
               {
                   .data = inv_data ? DATA_TRUE : DATA_FALSE,
                   .constant = inv_const ? CONSTANT_TRUE : CONSTANT_FALSE,
                   .flush_data = flush_data ? FLUSH_DATA_TRUE : FLUSH_DATA_FALSE,
               });
    }
    if (inv_tex) {
        P_IMMD(&p,
               NVA0C0,
               INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI,
               {
                   .lines = LINES_ALL,
               });
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_wfi(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool inv_const) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 4u, &p)) {
        return false;
    }

    P_IMMD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    if (inv_const) {
        P_IMMD(&p,
               NVA0C0,
               INVALIDATE_SHADER_CACHES_NO_WFI,
               {
                   .global_data = GLOBAL_DATA_FALSE,
                   .constant = CONSTANT_TRUE,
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
    if (!pb) {
        return false;
    }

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

bool nvmtl_emit_render_to_copy_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool flush_shader_data) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 8u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    if (flush_shader_data) {
        P_IMMD(&p,
               NV9097,
               INVALIDATE_SHADER_CACHES,
               {
                   .data = DATA_TRUE,
                   .flush_data = FLUSH_DATA_TRUE,
               });
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_render_to_render_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool flush_shader_data) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    if (flush_shader_data) {
        P_IMMD(&p,
               NV9097,
               INVALIDATE_SHADER_CACHES,
               {
                   .data = DATA_TRUE,
                   .constant = CONSTANT_TRUE,
                   .flush_data = FLUSH_DATA_TRUE,
               });
    }
    P_IMMD(&p,
           NV9097,
           INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI,
           {
               .lines = LINES_ALL,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_render_to_compute_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool flush_shader_data) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    if (flush_shader_data) {
        P_IMMD(&p,
               NV9097,
               INVALIDATE_SHADER_CACHES,
               {
                   .data = DATA_TRUE,
                   .flush_data = FLUSH_DATA_TRUE,
               });
    }
    P_IMMD(&p,
           NVA0C0,
           INVALIDATE_SHADER_CACHES_NO_WFI,
           {
               .global_data = GLOBAL_DATA_TRUE,
               .constant = CONSTANT_TRUE,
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

bool nvmtl_emit_copy_to_render_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool inval_const) {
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
               .data = DATA_TRUE,
               .constant = inval_const ? CONSTANT_TRUE : CONSTANT_FALSE,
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

bool nvmtl_emit_cbuf_copy_sync(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    P_IMMD(&p,
           NV9097,
           INVALIDATE_SHADER_CACHES,
           {
               .constant = CONSTANT_TRUE,
           });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_render_epilogue_flush(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool flush_shader_data) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    if (flush_shader_data) {
        P_IMMD(&p,
               NV9097,
               INVALIDATE_SHADER_CACHES,
               {
                   .data = DATA_TRUE,
                   .flush_data = FLUSH_DATA_TRUE,
               });
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_fence_release(const NVMTLDeviceInfo *dev,
                              NVMTLPushBuf *pb,
                              NVMTLFenceEngine engine,
                              uint32_t stage_mask,
                              uint64_t sem_va,
                              uint32_t value) {
    if (!dev || !pb || sem_va == 0u) {
        return false;
    }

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
        P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(sem_va & 0xffffffffu));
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
        P_NV90C0_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(sem_va & 0xffffffffu));
        P_NV90C0_SET_REPORT_SEMAPHORE_C(&p, value);
        P_NV90C0_SET_REPORT_SEMAPHORE_D(&p,
                                        {
                                            .operation = OPERATION_RELEASE,
                                            .structure_size = STRUCTURE_SIZE_ONE_WORD,
                                        });
    } else {
        P_MTHD(&p, NV90B5, SET_SEMAPHORE_A);
        P_NV90B5_SET_SEMAPHORE_A(&p, (uint32_t)(sem_va >> 32));
        P_NV90B5_SET_SEMAPHORE_B(&p, (uint32_t)(sem_va & 0xffffffffu));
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
    return true;
}

bool nvmtl_emit_fence_acquire(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, NVMTLFenceEngine engine, uint64_t sem_va, uint32_t value) {
    if (!dev || !pb || sem_va == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    const int subc = (engine == NVMTL_FENCE_ENGINE_GRAPHICS)  ? SUBC_NV9097
                     : (engine == NVMTL_FENCE_ENGINE_COMPUTE) ? SUBC_NV90C0
                                                              : SUBC_NV90B5;
    const bool has_hopper_gpfifo = (dev->cls_gpfifo >= NVMTL_CLS_HOPPER_GPFIFO) ||
                                   (dev->cls_gpfifo == 0u && dev->cls_eng3d >= NVMTL_CLS_HOPPER_3D);

    if (has_hopper_gpfifo) {
        __push_mthd(&p, subc, NVC86F_SEM_ADDR_LO);
        P_NVC86F_SEM_ADDR_LO(&p, (uint32_t)((sem_va & 0xffffffffu) >> 2));
        P_NVC86F_SEM_ADDR_HI(&p, (uint32_t)(sem_va >> 32));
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
        *p.end++ = (uint32_t)(sem_va & 0xfffffffcu);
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

bool nvmtl_emit_occlusion_end(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t scratch_va, uint64_t dst_va) {
    if (!dev || !pb || scratch_va == 0u || dst_va == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_ZPASS_PIXEL_COUNT, ENABLE_FALSE);
    P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    P_MTHD(&p, NV9097, SET_REPORT_SEMAPHORE_A);
    P_NV9097_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(scratch_va >> 32));
    P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(scratch_va & 0xffffffffu));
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
    push_end(pb, &p);

    // Copy only the 8-byte 64-bit pixel count so adjacent 8-byte query slots stay intact.
    return nvmtl_emit_copy_buffer(dev, pb, scratch_va, dst_va, 8u);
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
    P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(report_va & 0xffffffffu));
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
    P_NV90C0_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(report_va & 0xffffffffu));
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
    P_NV90B5_SET_SEMAPHORE_B(&p, (uint32_t)(report_va & 0xffffffffu));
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
        uint32_t chunk = (rem > 65535u) ? 65535u : rem;
        struct nv_push p;
        if (!push_begin(pb, 16u, &p)) {
            return false;
        }

        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_va >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)(src_va & 0xffffffffu));
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_va & 0xffffffffu));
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

bool nvmtl_emit_statistics_enable_3d(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, bool enable) {
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 4u, &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_STATISTICS_COUNTER);
    P_NV9097_SET_STATISTICS_COUNTER(
        &p,
        {
            .vs_invocations_enable =
                enable ? VS_INVOCATIONS_ENABLE_TRUE : VS_INVOCATIONS_ENABLE_FALSE,
            .clipper_invocations_enable =
                enable ? CLIPPER_INVOCATIONS_ENABLE_TRUE : CLIPPER_INVOCATIONS_ENABLE_FALSE,
            .clipper_primitives_generated_enable =
                enable ? CLIPPER_PRIMITIVES_GENERATED_ENABLE_TRUE : CLIPPER_PRIMITIVES_GENERATED_ENABLE_FALSE,
            .ps_invocations_enable =
                enable ? PS_INVOCATIONS_ENABLE_TRUE : PS_INVOCATIONS_ENABLE_FALSE,
            .ti_invocations_enable =
                enable ? TI_INVOCATIONS_ENABLE_TRUE : TI_INVOCATIONS_ENABLE_FALSE,
            .ts_invocations_enable =
                enable ? TS_INVOCATIONS_ENABLE_TRUE : TS_INVOCATIONS_ENABLE_FALSE,
        });

    push_end(pb, &p);
    return true;
}

// 128-byte sample record layout for MTLCommonCounterSetStatistic:
//   +0..+15:  TI invocations (tessellationInputPatches)
//   +16..+31: VS invocations (vertexInvocations)
//   +32..+47: TS invocations (postTessellationVertexInvocations)
//   +48..+63: Clipper invocations (clipperInvocations)
//   +64..+79: Clipper primitives out (clipperPrimitivesOut)
//   +80..+95: PS invocations (fragmentInvocations)
//   +96..+111: Release sentinel (payload=1u) marking sample valid
//   +112..+127: Untouched 0xFF bytes (MTLCounterErrorValue for unsupported fields)
bool nvmtl_emit_statistics_3d(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t report_va, bool barrier) {
    (void)dev;
    if (!pb || report_va == 0u) {
        return false;
    }

    static const struct {
        uint32_t loc;
        uint32_t report;
    } kStatSlots[6] = {
        {NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_TESSELATION_INIT_SHADER,
         NV9097_SET_REPORT_SEMAPHORE_D_REPORT_TI_INVOCATIONS},
        {NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_VERTEX_SHADER,
         NV9097_SET_REPORT_SEMAPHORE_D_REPORT_VS_INVOCATIONS},
        {NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_TESSELATION_SHADER,
         NV9097_SET_REPORT_SEMAPHORE_D_REPORT_TS_INVOCATIONS},
        {NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_VPC,
         NV9097_SET_REPORT_SEMAPHORE_D_REPORT_CLIPPER_INVOCATIONS},
        {NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_VPC,
         NV9097_SET_REPORT_SEMAPHORE_D_REPORT_CLIPPER_PRIMITIVES_GENERATED},
        {NV9097_SET_REPORT_SEMAPHORE_D_PIPELINE_LOCATION_PIXEL_SHADER,
         NV9097_SET_REPORT_SEMAPHORE_D_REPORT_PS_INVOCATIONS},
    };

    struct nv_push p;
    if (!push_begin(pb, 44u, &p)) {
        return false;
    }

    // Ensure hardware pipeline statistics counting is enabled on this 3D channel without clearing counters.
    P_MTHD(&p, NV9097, SET_STATISTICS_COUNTER);
    P_NV9097_SET_STATISTICS_COUNTER(&p,
                                    {
                                        .vs_invocations_enable = VS_INVOCATIONS_ENABLE_TRUE,
                                        .clipper_invocations_enable = CLIPPER_INVOCATIONS_ENABLE_TRUE,
                                        .clipper_primitives_generated_enable = CLIPPER_PRIMITIVES_GENERATED_ENABLE_TRUE,
                                        .ps_invocations_enable = PS_INVOCATIONS_ENABLE_TRUE,
                                        .ti_invocations_enable = TI_INVOCATIONS_ENABLE_TRUE,
                                        .ts_invocations_enable = TS_INVOCATIONS_ENABLE_TRUE,
                                    });

    if (barrier) {
        P_IMMD(&p, NV9097, FLUSH_PENDING_WRITES, 0u);
    }

    for (uint32_t i = 0u; i < 6u; ++i) {
        const uint64_t slot_va = report_va + (uint64_t)i * 16ull;
        P_MTHD(&p, NV9097, SET_REPORT_SEMAPHORE_A);
        P_NV9097_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(slot_va >> 32));
        P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(slot_va & 0xffffffffu));
        P_NV9097_SET_REPORT_SEMAPHORE_C(&p, 0u);
        P_NV9097_SET_REPORT_SEMAPHORE_D(&p,
                                        {
                                            .operation = OPERATION_REPORT_ONLY,
                                            .pipeline_location = kStatSlots[i].loc,
                                            .report = kStatSlots[i].report,
                                            .structure_size = STRUCTURE_SIZE_FOUR_WORDS,
                                            .flush_disable = FLUSH_DISABLE_FALSE,
                                        });
    }

    const uint64_t valid_va = report_va + 96ull;
    P_MTHD(&p, NV9097, SET_REPORT_SEMAPHORE_A);
    P_NV9097_SET_REPORT_SEMAPHORE_A(&p, (uint32_t)(valid_va >> 32));
    P_NV9097_SET_REPORT_SEMAPHORE_B(&p, (uint32_t)(valid_va & 0xffffffffu));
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

bool nvmtl_emit_resolve_statistics(
    const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb, uint64_t src_records_va, uint64_t dst_stats_va, uint32_t count) {
    (void)dev;
    if (!pb || src_records_va == 0u || dst_stats_va == 0u || count == 0u) {
        return false;
    }

    uint64_t src_base = src_records_va;
    uint64_t dst_base = dst_stats_va;
    uint32_t rem = count;
    while (rem > 0u) {
        const uint32_t chunk = (rem > 65535u) ? 65535u : rem;
        struct nv_push p;
        if (!push_begin(pb, 112u, &p)) {
            return false;
        }
        // Copy 6 hardware 64-bit counters (offsets 0..80 step 16 -> dst offsets 0..40 step 8)
        // plus 16-byte 0xFF error sentinel (offset 112 -> dst offset 48..63 for unsupported fields).
        for (uint32_t f = 0u; f < 7u; ++f) {
            const uint64_t s_va = src_base + ((f < 6u) ? ((uint64_t)f * 16ull) : 112ull);
            const uint64_t d_va = dst_base + (uint64_t)f * 8ull;
            const uint32_t len_bytes = (f < 6u) ? 8u : 16u;
            P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
            P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(s_va >> 32));
            P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)(s_va & 0xffffffffu));
            P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(d_va >> 32));
            P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(d_va & 0xffffffffu));
            P_NV90B5_PITCH_IN(&p, 128u);
            P_NV90B5_PITCH_OUT(&p, 64u);
            P_NV90B5_LINE_LENGTH_IN(&p, len_bytes);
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
        }
        push_end(pb, &p);
        src_base += (uint64_t)chunk * 128ull;
        dst_base += (uint64_t)chunk * 64ull;
        rem -= chunk;
    }
    return true;
}

bool nvmtl_emit_indirect_push_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb) {
    if (!dev || !pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 36u, &p)) {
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

    const bool has_hopper_gpfifo = (dev->cls_gpfifo >= NVMTL_CLS_HOPPER_GPFIFO) ||
                                   (dev->cls_gpfifo == 0u && dev->cls_eng3d >= NVMTL_CLS_HOPPER_3D);
    const bool has_blackwell_gpfifo = (dev->cls_gpfifo >= NVMTL_CLS_BLACKWELL_GPFIFO) ||
                                      (dev->cls_gpfifo == 0u && dev->cls_eng3d >= NVMTL_CLS_BLACKWELL_3D);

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
    if (!has_blackwell_gpfifo) {
        P_MTHD(&p, NVC86F, MEM_OP_A);
        P_NVC86F_MEM_OP_A(&p, {});
        P_NVC86F_MEM_OP_B(&p, 0u);
        P_NVC86F_MEM_OP_C(&p, {.membar_type = 0u});
        P_NVC86F_MEM_OP_D(&p, {.operation = OPERATION_MEMBAR});
    }

    push_end(pb, &p);
    return true;
}

void nvmtl_icb_fill_compute_hw_words(const NVMTLDeviceInfo *dev, NVAirIcbComputePrepParams *params) {
    if (!dev || !params) {
        return;
    }

    uint32_t scratch[16] = {};
    struct nv_push p;

    // Use P_IMMD_WORD so single-dword immediate methods never expand to 2-dword INC headers in -O0.
    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NVA0C0, NO_OPERATION, 0u);
    params->hw_nop = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p, NVA0C0, WAIT_FOR_IDLE, 0u);
    params->hw_wfi = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_IMMD_WORD(&p,
                NVA0C0,
                INVALIDATE_SHADER_CACHES,
                {
                    .data = DATA_TRUE,
                    .constant = CONSTANT_TRUE,
                });
    params->hw_inv_cache = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    P_MTHD(&p, NVA0C0, SEND_PCAS_A);
    P_NVA0C0_SEND_PCAS_A(&p, 0u);
    params->hw_pcas_a_hdr = scratch[0];

    nv_push_init(&p, scratch, 16u, SUBC_MASK_ALL);
    if (dev->cls_compute <= NVMTL_CLS_TURING_COMP) {
        P_IMMD_WORD(&p,
                    NVA0C0,
                    SEND_SIGNALING_PCAS_B,
                    {
                        .invalidate = INVALIDATE_TRUE,
                        .schedule = SCHEDULE_TRUE,
                    });
    } else {
        P_IMMD_WORD(&p, NVC6C0, SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
    }
    params->hw_pcas_b_immd = scratch[0];
}

void nvmtl_icb_fill_render_hw_words(const NVMTLDeviceInfo *dev, NVAirIcbRenderPrepParams *params) {
    (void)dev;
    if (!params) {
        return;
    }

    uint32_t scratch[16] = {};
    struct nv_push p;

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

    static const NVMTLPrimitiveType kPrims[5] = {
        NVMTL_PRIM_POINT,
        NVMTL_PRIM_LINE,
        NVMTL_PRIM_LINE_STRIP,
        NVMTL_PRIM_TRIANGLE,
        NVMTL_PRIM_TRIANGLE_STRIP,
    };
    for (uint32_t i = 0u; i < 5u; ++i) {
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

    for (uint32_t i = 0u; i < 16u; ++i) {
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
