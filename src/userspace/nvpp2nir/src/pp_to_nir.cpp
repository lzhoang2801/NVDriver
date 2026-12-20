//
// pp_to_nir.cpp
// NVPP2Nak - Full Apple OpenGL PPStream -> Mesa NIR -> Mesa NAK compiler (GLSL 4.10 + GL 2.1)
// Directly targets NVIDIA Turing+ hardware via Mesa NAK (ZERO Metal)
//

#include "nvpp2nir/nvpp2nir.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "nouveau/compiler/nak.h"
#include "nouveau/compiler/nak_private.h"
#include "nv_device_profile.h"
#include "util/ralloc.h"

namespace {

// Apple OpenGL PPStream target identifiers (Token 0 word 0).
static constexpr uint32_t kPPTargetVertex = 0x8B31u;     // GL_VERTEX_SHADER
static constexpr uint32_t kPPTargetFragment = 0x8B30u;   // GL_FRAGMENT_SHADER
static constexpr uint32_t kPPTargetVertexARB = 0x8620u;  // GL_VERTEX_PROGRAM_ARB (GL 2.1 fixed-function / ARB)
static constexpr uint32_t kPPTargetFragmentARB = 0x8804u;// GL_FRAGMENT_PROGRAM_ARB (GL 2.1 fixed-function / ARB)

// Apple PPStream section directory indices (Tokens 4..17, each 64-bit: {count, token_offset}).
static constexpr uint32_t kPPSecTemp = 4u;
static constexpr uint32_t kPPSecAddr = 5u;
static constexpr uint32_t kPPSecAttrib = 6u;
static constexpr uint32_t kPPSecParam = 7u;
static constexpr uint32_t kPPSecOutput = 8u;
static constexpr uint32_t kPPSecParamArray = 9u;
static constexpr uint32_t kPPSecTempArray = 10u;
static constexpr uint32_t kPPSecOption = 12u;
static constexpr uint32_t kPPSecOperation = 13u;
static constexpr uint32_t kPPSecConstant = 17u;

// Complete Apple PPStream opcode table decoded from (op_w0 >> 6) & 0xFF.
enum PPOpcode : uint32_t {
    kPPOpMov = 0x00u,
    kPPOpLit = 0x01u,
    kPPOpAbs = 0x02u,
    kPPOpCei = 0x03u,
    kPPOpFrc = 0x04u,
    kPPOpFlr = 0x05u,
    kPPOpFwd = 0x06u,
    kPPOpSsg = 0x07u,
    kPPOpAny = 0x08u,
    kPPOpAll = 0x09u,
    kPPOpNot = 0x0Au,
    kPPOpSqt = 0x0Cu,
    kPPOpRsq = 0x0Du,
    kPPOpRcp = 0x0Eu,
    kPPOpRcc = 0x0Fu,
    kPPOpEx2 = 0x10u,
    kPPOpExp = 0x11u,
    kPPOpLen = 0x12u,
    kPPOpLg2 = 0x13u,
    kPPOpLog = 0x14u,
    kPPOpNrm = 0x15u,
    kPPOpRad = 0x16u,
    kPPOpDeg = 0x17u,
    kPPOpScs = 0x18u,
    kPPOpSin = 0x19u,
    kPPOpCos = 0x1Au,
    kPPOpTan = 0x1Bu,
    kPPOpAsn = 0x1Cu,
    kPPOpAcs = 0x1Du,
    kPPOpAtn = 0x1Eu,
    kPPOpAdd = 0x1Fu,
    kPPOpSub = 0x20u,
    kPPOpMod = 0x21u,
    kPPOpMul = 0x22u,
    kPPOpMlc = 0x23u,
    kPPOpAnl = 0x24u,
    kPPOpOrl = 0x25u,
    kPPOpXrl = 0x26u,
    kPPOpDot = 0x27u,
    kPPOpDp3 = 0x28u,
    kPPOpDp4 = 0x29u,
    kPPOpDph = 0x2Au,
    kPPOpDst = 0x2Bu,
    kPPOpMin = 0x2Cu,
    kPPOpMax = 0x2Du,
    kPPOpXpd = 0x2Eu,
    kPPOpRfl = 0x2Fu,
    kPPOpStr = 0x30u,
    kPPOpSeq = 0x31u,
    kPPOpSge = 0x32u,
    kPPOpSgt = 0x33u,
    kPPOpSle = 0x34u,
    kPPOpSlt = 0x35u,
    kPPOpSne = 0x36u,
    kPPOpSfl = 0x37u,
    kPPOpPow = 0x38u,
    kPPOpSel = 0x39u,
    kPPOpDiv = 0x3Au,
    kPPOpLrp = 0x3Cu,
    kPPOpClm = 0x3Du,
    kPPOpCmp = 0x3Eu,
    kPPOpMad = 0x3Fu,
    kPPOpSms = 0x40u,
    kPPOpSwz = 0x41u,
    kPPOpTex = 0x42u,
    kPPOpTxp = 0x43u,
    kPPOpTxb = 0x44u,
    kPPOpTxpb = 0x45u,
    kPPOpTxl = 0x46u,
    kPPOpTxpl = 0x47u,
    kPPOpArl = 0x48u,
    kPPOpCal = 0x4Cu,
    kPPOpRet = 0x4Du,
    kPPOpKil = 0x4Fu,
    kPPOpDdx = 0x50u,
    kPPOpDdy = 0x51u,
    kPPOpDp2 = 0x52u,
    kPPOpDp2a = 0x53u,
    kPPOpBrk = 0x54u,
    kPPOpIf = 0x55u,
    kPPOpLoop = 0x56u,
    kPPOpRep = 0x57u,
    kPPOpElse = 0x58u,
    kPPOpEndif = 0x59u,
    kPPOpEndloop = 0x5Au,
    kPPOpEndrep = 0x5Bu,
    kPPOpTxd = 0x62u,
    kPPOpTxpd = 0x63u,
    kPPOpRfr = 0x69u,
    kPPOpCont = 0x6Au,
    kPPOpWhile = 0x6Bu,
    kPPOpEndwhile = 0x6Cu,
    kPPOpMtc = 0x6Du,
    kPPOpNoop = 0x6Fu,
    kPPOpExpe = 0x70u,
    kPPOpLoge = 0x71u,
    kPPOpTargbra = 0x72u,
    kPPOpTargcont = 0x73u,
    kPPOpTargbrk = 0x74u,
    kPPOpRound = 0x7Bu,
    kPPOpTruncate = 0x7Cu,
    kPPOpAnd = 0x7Du,
    kPPOpOr = 0x7Eu,
    kPPOpXor = 0x7Fu,
    kPPOpShl = 0x80u,
    kPPOpShr = 0x81u,
    kPPOpTexelFetch = 0x82u,
    kPPOpTextureSize = 0x83u,
    kPPOpComp = 0x84u,
    kPPOpDistance = 0x85u,
    kPPOpInverseSqrt = 0x86u,
    kPPOpFuncStart = 0x87u,
    kPPOpFuncEnd = 0x88u,
    kPPOpRoundEven = 0x89u,
    kPPOpIsNan = 0x8Au,
    kPPOpIsInf = 0x8Bu,
    kPPOpSwitch = 0x8Cu,
    kPPOpCase = 0x8Du,
    kPPOpDefault = 0x8Eu,
    kPPOpEndSwitch = 0x8Fu,
    kPPOpSinh = 0x90u,
    kPPOpCosh = 0x91u,
    kPPOpTanh = 0x92u,
    kPPOpAsinh = 0x93u,
    kPPOpAcosh = 0x94u,
    kPPOpAtanh = 0x95u,
    kPPOpToBits = 0x96u,
    kPPOpFromBits = 0x97u,
    kPPOpLoad = 0x98u,
    kPPOpBitfieldReverse = 0xA0u,
    kPPOpBitCount = 0xA1u,
    kPPOpFindLsb = 0xA2u,
    kPPOpFindMsb = 0xA3u,
    kPPOpTextureGather = 0xA5u,
};

// Source operand register types in (src_w0 >> 6) & 0x7.
static constexpr uint32_t kPPSrcRegAttrib = 0u;
static constexpr uint32_t kPPSrcRegTemp = 1u;
static constexpr uint32_t kPPSrcRegParam = 2u;

// Destination operand register types in (dst_w0 >> 12) & 0x7.
static constexpr uint32_t kPPDstRegTemp = 1u;
static constexpr uint32_t kPPDstRegOutput = 3u;
static constexpr uint32_t kPPDstRegAddr = 4u;

enum class PPDataType : uint8_t {
    Float = 0,
    Int = 1,
    UInt = 2,
    Bool = 3,
};

struct PPSection {
    uint32_t count;
    uint32_t offset;
};

struct PPConstVec4 {
    uint32_t raw[4];
};

enum class PPParamKind : uint8_t {
    Const = 0,
    Uniform = 1,
    BindableUBO = 2,
};

struct PPParamDesc {
    PPParamKind kind = PPParamKind::Const;
    PPDataType dtype = PPDataType::Float;
    uint32_t uniform_vec4_idx = 0; // for Uniform (cbuf 1, byte offset = idx * 16)
    uint32_t ubo_slot = 0;         // for BindableUBO (root cbuf 0 buffers[slot])
    uint32_t const_raw[4] = {0, 0, 0, 0x3f800000u};
};

enum class PPAttribKind : uint8_t {
    Var = 0,
    VertexID = 1,
    InstanceID = 2,
    FragCoord = 3,
    FrontFacing = 4,
    PointCoord = 5,
};

struct PPAttribDesc {
    PPAttribKind kind = PPAttribKind::Var;
    PPDataType dtype = PPDataType::Float;
    nir_variable *var = nullptr;
};

struct NVPPResultHolder {
    NVPPShaderResult pub {};
    std::vector<uint8_t> code;
    std::string asm_str;
    std::string nir_str;
};

static std::mutex g_pp_glsl_mutex;
static uint32_t g_pp_glsl_refs = 0u;

static void acquire_glsl_types() {
    std::lock_guard<std::mutex> lock(g_pp_glsl_mutex);
    if (g_pp_glsl_refs == 0u) {
        glsl_type_singleton_init_or_ref();
    }
    ++g_pp_glsl_refs;
}

static void release_glsl_types() {
    std::lock_guard<std::mutex> lock(g_pp_glsl_mutex);
    if (g_pp_glsl_refs > 0u) {
        --g_pp_glsl_refs;
        if (g_pp_glsl_refs == 0u) {
            glsl_type_singleton_decref();
        }
    }
}

static bool build_nv_device_info(const NVAirDeviceDesc *desc, struct nv_device_info *dev) {
    if (!desc || !dev) {
        return false;
    }
    uint8_t matrix_k = 0u;
    return nv_build_device_info(desc, dev, &matrix_k);
}

static NVPPShaderResult *make_error(uint8_t sm, const std::string &msg) {
    auto *h = new NVPPResultHolder();
    h->pub.ok = false;
    h->pub.sm = sm;
    std::snprintf(h->pub.error_msg, sizeof(h->pub.error_msg), "%s", msg.c_str());
    return &h->pub;
}

static PPDataType decl_dtype_from_w0(uint32_t w0) {
    uint32_t bits = (w0 >> 3) & 0x7u;
    if (bits == 0x2u) return PPDataType::Int;
    if (bits == 0x1u) return PPDataType::Bool;
    if (bits == 0x4u || bits == 0x3u) return PPDataType::UInt;
    return PPDataType::Float;
}

static PPDataType op_dtype_from_w1(uint32_t w1) {
    // Verified on macOS 26.7.3 libGLProgrammability:
    //   bit 7 (0x80) = signed int (I), bit 6 (0x40) = bool (B), bit 8 (0x100) = uint (U), else float (F)
    if (w1 & 0x100u) return PPDataType::UInt;
    if (w1 & 0x80u) return PPDataType::Int;
    if (w1 & 0x40u) return PPDataType::Bool;
    return PPDataType::Float;
}

static const glsl_type *vec_glsl_type(PPDataType dt, uint32_t comps) {
    if (comps < 1u) comps = 1u;
    if (comps > 4u) comps = 4u;
    if (dt == PPDataType::Int) {
        return glsl_vector_type(GLSL_TYPE_INT, comps);
    }
    if (dt == PPDataType::UInt || dt == PPDataType::Bool) {
        return glsl_vector_type(GLSL_TYPE_UINT, comps);
    }
    return glsl_vector_type(GLSL_TYPE_FLOAT, comps);
}

static nir_def *pad_to_vec4_raw(nir_builder *b, nir_def *val, PPDataType dt) {
    if (val->num_components == 4u) {
        return val;
    }
    nir_def *zero = nir_imm_int(b, 0);
    nir_def *wdef = (dt == PPDataType::Float) ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 0);
    nir_def *c[4] = {
        (val->num_components > 0u) ? nir_channel(b, val, 0) : zero,
        (val->num_components > 1u) ? nir_channel(b, val, 1) : zero,
        (val->num_components > 2u) ? nir_channel(b, val, 2) : zero,
        (val->num_components > 3u) ? nir_channel(b, val, 3) : wdef,
    };
    return nir_vec(b, c, 4);
}

static nir_def *splat4(nir_builder *b, nir_def *scalar) {
    return nir_vec4(b, scalar, scalar, scalar, scalar);
}

static nir_def *bool1_to_u32(nir_builder *b, nir_def *bval) {
    // Apple PPStream encodes boolean true as 1u (matching GLSL bool constants in CONSTANT section)
    return nir_bcsel(b, bval, nir_imm_int(b, 1), nir_imm_int(b, 0));
}

static nir_def *u32_to_bool1(nir_builder *b, nir_def *uval) {
    return nir_ine_imm(b, uval, 0);
}

static nir_def *emit_dot_n(nir_builder *b, nir_def *a, nir_def *c, uint32_t n) {
    nir_def *acc = nir_fmul(b, nir_channel(b, a, 0), nir_channel(b, c, 0));
    for (uint32_t i = 1; i < n; ++i) {
        acc = nir_ffma(b, nir_channel(b, a, i), nir_channel(b, c, i), acc);
    }
    return acc;
}

static std::string dump_nir_to_string(nir_shader *nir) {
    char *buf = nullptr;
    size_t len = 0;
    FILE *fp = open_memstream(&buf, &len);
    if (!fp) {
        return {};
    }
    nir_print_shader(nir, fp);
    fclose(fp);
    std::string out;
    if (buf) {
        out.assign(buf, len);
        free(buf);
    }
    return out;
}

static void decode_tex_target(uint32_t target_code, glsl_sampler_dim *dim, bool *is_array, uint32_t *coord_comps) {
    *is_array = false;
    // Verified live against macOS 26.7.3 libGLProgrammability PPStream target tokens:
    // 0=CUBE, 1=3D, 2=RECT, 3=2D, 4=1D, 9=ARRAY1D, 10=ARRAY2D, 11=ARRAYCUBE, 13=BUFFER, 14=MS2D, 15=MS2D_ARRAY
    switch (target_code & 0xFu) {
        case 0u: *dim = GLSL_SAMPLER_DIM_CUBE; *coord_comps = 3u; break;
        case 1u: *dim = GLSL_SAMPLER_DIM_3D; *coord_comps = 3u; break;
        case 2u: *dim = GLSL_SAMPLER_DIM_2D; *coord_comps = 2u; break; // RECT uses 2D in NAK + unnormalized TSC
        case 3u: *dim = GLSL_SAMPLER_DIM_2D; *coord_comps = 2u; break;
        case 4u: *dim = GLSL_SAMPLER_DIM_1D; *coord_comps = 1u; break;
        case 9u: *dim = GLSL_SAMPLER_DIM_1D; *is_array = true; *coord_comps = 2u; break;
        case 10u: *dim = GLSL_SAMPLER_DIM_2D; *is_array = true; *coord_comps = 3u; break;
        case 11u: *dim = GLSL_SAMPLER_DIM_CUBE; *is_array = true; *coord_comps = 4u; break;
        case 13u: *dim = GLSL_SAMPLER_DIM_BUF; *coord_comps = 1u; break;
        case 14u: *dim = GLSL_SAMPLER_DIM_MS; *coord_comps = 2u; break;
        case 15u: *dim = GLSL_SAMPLER_DIM_MS; *is_array = true; *coord_comps = 3u; break;
        default: *dim = GLSL_SAMPLER_DIM_2D; *coord_comps = 2u; break;
    }
}

static nir_def *emit_atan_poly_factor(nir_builder *b, nir_def *u2) {
    // Remez minimax degree-7 odd polynomial factor P(u^2) on [0, 1] (max error < 8.2e-5 rad).
    nir_def *p = nir_ffma(b, u2, nir_imm_float(b, -0.0389929f), nir_imm_float(b, 0.1462766f));
    p = nir_ffma(b, p, u2, nir_imm_float(b, -0.3211819f));
    return nir_ffma(b, p, u2, nir_imm_float(b, 0.9992150f));
}

static nir_def *emit_atan1_fast(nir_builder *b, nir_def *x) {
    nir_def *ax = nir_fabs(b, x);
    nir_def *gt1 = nir_fgt_imm(b, ax, 1.0f);
    nir_def *u = nir_bcsel(b, gt1, nir_frcp(b, ax), ax);
    nir_def *p = emit_atan_poly_factor(b, nir_fmul(b, u, u));
    nir_def *us = nir_bcsel(b, gt1, nir_fneg(b, u), u);
    nir_def *bias = nir_bcsel(b, gt1, nir_imm_float(b, 1.5707963267948966f), nir_imm_float(b, 0.0f));
    return nir_copysign(b, nir_ffma(b, us, p, bias), x);
}

static nir_def *emit_atan2_fast(nir_builder *b, nir_def *y, nir_def *x) {
    // Single-reciprocal GPU-native atan2(y, x):
    // Reduce to u = min(|x|,|y|)/max(|x|,|y|) in [0,1], then fuse quadrant sign + bias into final FFMA.
    nir_def *ax = nir_fabs(b, x);
    nir_def *ay = nir_fabs(b, y);
    nir_def *mn = nir_fmin(b, ax, ay);
    nir_def *mx = nir_fmax(b, ax, ay);
    nir_def *u = nir_fmul(b, mn, nir_frcp(b, nir_fmax(b, mx, nir_imm_float(b, 1e-30f))));
    nir_def *p = emit_atan_poly_factor(b, nir_fmul(b, u, u));
    nir_def *swap = nir_flt(b, ax, ay);
    nir_def *xneg = nir_flt_imm(b, x, 0.0f);
    nir_def *bias = nir_bcsel(b, swap, nir_imm_float(b, 1.5707963267948966f),
                              nir_bcsel(b, xneg, nir_imm_float(b, 3.1415926535897932f), nir_imm_float(b, 0.0f)));
    nir_def *us = nir_bcsel(b, nir_ixor(b, swap, xneg), nir_fneg(b, u), u);
    return nir_copysign(b, nir_ffma(b, us, p, bias), y);
}

static nir_def *emit_acos_fast(nir_builder *b, nir_def *x) {
    // Direct Abramowitz & Stegun 4.4.45 without fsign overhead (max error < 6.8e-5 rad).
    // Negate polynomial and pick PI/0 bias in parallel with mufu.sqrt, then fuse into final FFMA.
    nir_def *ax = nir_fmin(b, nir_fabs(b, x), nir_imm_float(b, 1.0f));
    nir_def *sq = nir_fsqrt(b, nir_fsub(b, nir_imm_float(b, 1.0f), ax));
    nir_def *p = nir_ffma(b, ax, nir_imm_float(b, -0.0187293f), nir_imm_float(b, 0.0742610f));
    p = nir_ffma(b, p, ax, nir_imm_float(b, -0.2121144f));
    p = nir_ffma(b, p, ax, nir_imm_float(b, 1.5707288f));
    nir_def *xneg = nir_flt_imm(b, x, 0.0f);
    nir_def *ps = nir_bcsel(b, xneg, nir_fneg(b, p), p);
    nir_def *bias = nir_bcsel(b, xneg, nir_imm_float(b, 3.1415926535897932f), nir_imm_float(b, 0.0f));
    return nir_ffma(b, sq, ps, bias);
}

static nir_def *emit_asin_fast(nir_builder *b, nir_def *x) {
    // asin(x) = PI/2 - acos(x)
    return nir_fsub(b, nir_imm_float(b, 1.5707963267948966f), emit_acos_fast(b, x));
}

} // namespace

extern "C" {

__attribute__((weak)) const struct nak_constant_offset_info nak_const_offsets_base {
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
    NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
};

__attribute__((weak)) const struct nak_constant_offset_info nak_const_offsets_turing_graphics {
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
    NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
};

} // extern "C"

struct NVPPCompiler {
    struct nv_device_info dev {};
    struct nak_compiler *nak = nullptr;
};

NVPPCompiler *nvpp_compiler_create(const NVAirDeviceDesc *desc) {
    struct nv_device_info dev {};
    if (!build_nv_device_info(desc, &dev)) {
        return nullptr;
    }
    acquire_glsl_types();
    struct nak_compiler *nak = nak_compiler_create(&dev);
    if (!nak) {
        release_glsl_types();
        return nullptr;
    }
    auto *c = new NVPPCompiler();
    c->dev = dev;
    c->nak = nak;
    return c;
}

void nvpp_compiler_destroy(NVPPCompiler *compiler) {
    if (!compiler) {
        return;
    }
    if (compiler->nak) {
        nak_compiler_destroy(compiler->nak);
    }
    delete compiler;
    release_glsl_types();
}

NVPPShaderResult *nvpp_compile_ppstream(NVPPCompiler *compiler,
                                        const uint32_t *ppstream_words,
                                        size_t word_count,
                                        bool dump_nir,
                                        bool dump_asm) {
    if (!compiler || !compiler->nak || !ppstream_words || word_count < 36u) {
        return make_error(compiler ? compiler->dev.sm : 0u, "invalid PPStream input");
    }

    const uint32_t target = ppstream_words[0];
    mesa_shader_stage mesa_stage;
    NVPPStage out_stage;
    if (target == kPPTargetVertex || target == kPPTargetVertexARB) {
        mesa_stage = MESA_SHADER_VERTEX;
        out_stage = NVPP_STAGE_VERTEX;
    } else if (target == kPPTargetFragment || target == kPPTargetFragmentARB) {
        mesa_stage = MESA_SHADER_FRAGMENT;
        out_stage = NVPP_STAGE_FRAGMENT;
    } else {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "unsupported PPStream target 0x%x", target);
        return make_error(compiler->dev.sm, msg);
    }

    const uint32_t total_tokens = ppstream_words[6];
    if (total_tokens < 18u || static_cast<size_t>(total_tokens) * 2u > word_count) {
        return make_error(compiler->dev.sm, "truncated PPStream token buffer");
    }

    auto tok_w0 = [&](uint32_t t) -> uint32_t { return ppstream_words[t * 2u]; };
    auto tok_w1 = [&](uint32_t t) -> uint32_t { return ppstream_words[t * 2u + 1u]; };
    auto get_sec = [&](uint32_t idx) -> PPSection { return PPSection {tok_w0(idx), tok_w1(idx)}; };

    const PPSection sec_temp = get_sec(kPPSecTemp);
    const PPSection sec_addr = get_sec(kPPSecAddr);
    const PPSection sec_attrib = get_sec(kPPSecAttrib);
    const PPSection sec_param = get_sec(kPPSecParam);
    const PPSection sec_output = get_sec(kPPSecOutput);
    const PPSection sec_param_arr = get_sec(kPPSecParamArray);
    const PPSection sec_temp_arr = get_sec(kPPSecTempArray);
    const PPSection sec_op = get_sec(kPPSecOperation);
    const PPSection sec_const = get_sec(kPPSecConstant);

    const nir_shader_compiler_options *nir_opts = nak_nir_options(compiler->nak);
    nir_builder b = nir_builder_init_simple_shader(mesa_stage, nir_opts, "ppstream_main");
    nir_shader *nir = b.shader;

    // Helpers for NVIDIA cbuf (ldc_nv) and global UBO loads
    auto ldc_cbuf_dyn = [&](uint32_t cbuf_idx, unsigned comps, unsigned bits, nir_def *byte_off, uint32_t align_mul = 4u, uint32_t align_off = 0u) -> nir_def * {
        nir_intrinsic_instr *ldc = nir_intrinsic_instr_create(nir, nir_intrinsic_ldc_nv);
        ldc->src[0] = nir_src_for_ssa(nir_imm_int(&b, (int)cbuf_idx));
        ldc->src[1] = nir_src_for_ssa(byte_off);
        ldc->num_components = comps;
        nir_intrinsic_set_align(ldc, align_mul, align_off);
        nir_def_init(&ldc->instr, &ldc->def, comps, bits);
        nir_builder_instr_insert(&b, &ldc->instr);
        return &ldc->def;
    };

    auto ldc_cbuf_imm = [&](uint32_t cbuf_idx, unsigned comps, unsigned bits, uint32_t byte_off) -> nir_def * {
        uint32_t align_mul = (bits == 64u) ? 8u : (comps == 4u ? 16u : 4u);
        return ldc_cbuf_dyn(cbuf_idx, comps, bits, nir_imm_int(&b, (int)byte_off), align_mul, byte_off & (align_mul - 1u));
    };

    auto load_global_raw = [&](unsigned comps, unsigned bits, nir_def *addr, uint32_t align) -> nir_def * {
        nir_intrinsic_instr *ld = nir_intrinsic_instr_create(nir, nir_intrinsic_load_global);
        ld->src[0] = nir_src_for_ssa(addr);
        ld->num_components = comps;
        nir_intrinsic_set_align(ld, align, 0);
        nir_intrinsic_set_access(ld, static_cast<gl_access_qualifier>(ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE));
        nir_def_init(&ld->instr, &ld->def, comps, bits);
        nir_builder_instr_insert(&b, &ld->instr);
        return &ld->def;
    };

    // 1. Parse CONST section (each constant entry is 2 tokens = 4 x 32-bit raw words).
    std::vector<PPConstVec4> consts(sec_const.count);
    for (uint32_t i = 0; i < sec_const.count; ++i) {
        const uint32_t t = sec_const.offset + i * 2u;
        if (t + 1u >= total_tokens) {
            ralloc_free(nir);
            return make_error(compiler->dev.sm, "CONST section out of bounds");
        }
        consts[i].raw[0] = tok_w0(t);
        consts[i].raw[1] = tok_w1(t);
        consts[i].raw[2] = tok_w0(t + 1u);
        consts[i].raw[3] = tok_w1(t + 1u);
    }

    // 2. Declare TEMP registers as 4x32-bit locals (preserving exact raw float/int/bool bits).
    std::vector<nir_variable *> temps(sec_temp.count, nullptr);
    std::vector<PPDataType> temp_types(sec_temp.count, PPDataType::Float);
    for (uint32_t i = 0; i < sec_temp.count; ++i) {
        const uint32_t t = sec_temp.offset + i;
        if (t < total_tokens) {
            temp_types[i] = decl_dtype_from_w0(tok_w0(t));
        }
        char name[32];
        std::snprintf(name, sizeof(name), "tmp%u", i);
        temps[i] = nir_local_variable_create(b.impl, glsl_uvec4_type(), name);
        nir_store_var(&b, temps[i], nir_imm_ivec4(&b, 0, 0, 0, 0), 0xFu);
    }

    // 2b. Declare ADDRESS registers (used by ARL + indirect param/temp array indexing)
    uint32_t addr_count = sec_addr.count ? sec_addr.count : 1u;
    std::vector<nir_variable *> addrs(addr_count, nullptr);
    for (uint32_t i = 0; i < addr_count; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "adr%u", i);
        addrs[i] = nir_local_variable_create(b.impl, glsl_uvec4_type(), name);
        nir_store_var(&b, addrs[i], nir_imm_ivec4(&b, 0, 0, 0, 0), 0xFu);
    }

    // 2c. Parse PARAM and TEMP array bounds (Sections 9 and 10: {start<<16, end<<16})
    struct PPArrayRange {
        uint32_t start;
        uint32_t end;
    };
    std::vector<PPArrayRange> param_arrays;
    for (uint32_t i = 0; i < sec_param_arr.count; ++i) {
        uint32_t t = sec_param_arr.offset + i;
        if (t < total_tokens) {
            uint32_t st = (tok_w0(t) >> 16) & 0xFFFFu;
            uint32_t en = (tok_w1(t) >> 16) & 0xFFFFu;
            if (en >= st) param_arrays.push_back({st, en});
        }
    }
    std::vector<PPArrayRange> temp_arrays;
    for (uint32_t i = 0; i < sec_temp_arr.count; ++i) {
        uint32_t t = sec_temp_arr.offset + i;
        if (t < total_tokens) {
            uint32_t st = (tok_w0(t) >> 16) & 0xFFFFu;
            uint32_t en = (tok_w1(t) >> 16) & 0xFFFFu;
            if (en >= st) temp_arrays.push_back({st, en});
        }
    }
    auto find_array_end = [](const std::vector<PPArrayRange> &arrs, uint32_t base, uint32_t limit) -> uint32_t {
        for (const auto &r : arrs) {
            if (base >= r.start && base <= r.end) {
                return std::min(r.end, limit - 1u);
            }
        }
        return std::min(base, limit - 1u);
    };

    // 3. Declare ATTRIB inputs (including system values: gl_VertexID, gl_InstanceID, gl_FragCoord, gl_FrontFacing, gl_PointCoord).
    std::vector<PPAttribDesc> attribs(sec_attrib.count);
    for (uint32_t i = 0; i < sec_attrib.count; ++i) {
        const uint32_t t = sec_attrib.offset + i;
        if (t >= total_tokens) {
            ralloc_free(nir);
            return make_error(compiler->dev.sm, "ATTRIB section out of bounds");
        }
        const uint32_t w0 = tok_w0(t);
        const uint32_t w1 = tok_w1(t);
        const uint32_t comps = ((w0 >> 6) & 3u) + 1u;
        const uint32_t kind_byte = (w0 >> 8) & 0xFFu;
        const PPDataType dt = decl_dtype_from_w0(w0);
        attribs[i].dtype = dt;

        if (mesa_stage == MESA_SHADER_VERTEX && kind_byte == 0x44u) {
            attribs[i].kind = PPAttribKind::VertexID;
            continue;
        }
        if (mesa_stage == MESA_SHADER_VERTEX && kind_byte == 0x48u) {
            attribs[i].kind = PPAttribKind::InstanceID;
            continue;
        }
        if (mesa_stage == MESA_SHADER_FRAGMENT && kind_byte == 0x04u) {
            attribs[i].kind = PPAttribKind::FragCoord;
            nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "gl_FragCoord");
            v->data.location = VARYING_SLOT_POS;
            v->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
            nir->info.inputs_read |= BITFIELD64_BIT(v->data.location);
            attribs[i].var = v;
            continue;
        }
        if (mesa_stage == MESA_SHADER_FRAGMENT && kind_byte == 0x0Cu) {
            attribs[i].kind = PPAttribKind::FrontFacing;
            continue;
        }
        if (mesa_stage == MESA_SHADER_FRAGMENT && target != kPPTargetFragmentARB && kind_byte == 0x08u) {
            attribs[i].kind = PPAttribKind::PointCoord;
            nir_variable *v = nir_variable_create(nir, nir_var_shader_in, glsl_vec2_type(), "gl_PointCoord");
            v->data.location = VARYING_SLOT_PNTC;
            v->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
            nir->info.inputs_read |= BITFIELD64_BIT(v->data.location);
            attribs[i].var = v;
            continue;
        }

        char name[32];
        std::snprintf(name, sizeof(name), "att%u", i);
        nir_variable *v = nir_variable_create(nir, nir_var_shader_in, vec_glsl_type(dt, comps), name);
        if (mesa_stage == MESA_SHADER_VERTEX) {
            const uint32_t attr_idx = ((w1 >= 0x10u) ? (w1 - 0x10u) : w1) & 0x1Fu;
            v->data.location = VERT_ATTRIB_GENERIC0 + static_cast<int>(attr_idx);
        } else {
            uint32_t var_idx = 0u;
            if (target == kPPTargetFragmentARB) {
                // GL 2.1 ARB fragment inputs: w1 encodes legacy varying index (e.g. color=0/1, texcoord0=8..15, etc.)
                var_idx = w1 & 0x1Fu;
            } else {
                const uint32_t gen_idx = (w1 >= 0x100u) ? (w1 - 0x100u) : w1;
                var_idx = gen_idx & 0x1Fu;
            }
            v->data.location = VARYING_SLOT_VAR0 + static_cast<int>(var_idx);
            bool is_flat = ((w0 & 0x8000u) != 0u) || (dt == PPDataType::Int) || (dt == PPDataType::UInt) ||
                           (dt == PPDataType::Bool);
            v->data.interpolation = is_flat ? INTERP_MODE_FLAT : INTERP_MODE_SMOOTH;
        }
        if (dump_nir) {
            std::fprintf(stderr, "[NVPP] target=0x%x ATTRIB[%u] w0=0x%08x w1=0x%08x -> loc=%d\n",
                         target, i, w0, w1, v->data.location);
        }
        nir->info.inputs_read |= BITFIELD64_BIT(v->data.location);
        attribs[i].kind = PPAttribKind::Var;
        attribs[i].var = v;
    }

    // 4. Parse PARAM bindings (constants, default uniforms in cbuf 1, UBOs in root cbuf 0).
    std::vector<PPParamDesc> params(sec_param.count);
    for (uint32_t i = 0; i < sec_param.count; ++i) {
        const uint32_t t = sec_param.offset + i;
        if (t >= total_tokens) {
            ralloc_free(nir);
            return make_error(compiler->dev.sm, "PARAM section out of bounds");
        }
        const uint32_t w0 = tok_w0(t);
        const uint32_t w1 = tok_w1(t);
        const uint32_t pkind = (w0 >> 8) & 0xFu;
        params[i].dtype = decl_dtype_from_w0(w0);

        if (pkind == 0x6u && w1 < consts.size()) {
            params[i].kind = PPParamKind::Const;
            std::memcpy(params[i].const_raw, consts[w1].raw, sizeof(params[i].const_raw));
        } else if (pkind == 0x2u) {
            // program.uniform[w1 & 0x3fff] (note samplers encode flags in upper bits of w1, low bits = uniform index)
            params[i].kind = PPParamKind::Uniform;
            params[i].uniform_vec4_idx = w1 & 0x3FFFu;
        } else if (pkind == 0xEu) {
            // GL 2.1 fixed-function state.generic[idx] -> packed into cbuf[1] at vec4 index (w0 >> 16)
            params[i].kind = PPParamKind::Uniform;
            params[i].uniform_vec4_idx = (w0 >> 16) & 0x3FFFu;
        } else if (pkind == 0x4u) {
            // program.bindable[slot][size]
            params[i].kind = PPParamKind::BindableUBO;
            params[i].ubo_slot = w1 & 0xFFu;
        } else {
            params[i].kind = PPParamKind::Const;
            params[i].const_raw[0] = 0u;
            params[i].const_raw[1] = 0u;
            params[i].const_raw[2] = 0u;
            params[i].const_raw[3] = 0x3f800000u;
        }
    }

    // 5. Declare OUTPUT variables (backed by 4x32-bit shadow temps written out at shader exit).
    struct OutputBinding {
        nir_variable *out_var = nullptr;
        nir_variable *shadow_tmp = nullptr;
        uint32_t comps = 4u;
        PPDataType dtype = PPDataType::Float;
    };
    std::vector<OutputBinding> outputs(sec_output.count);
    for (uint32_t i = 0; i < sec_output.count; ++i) {
        const uint32_t t = sec_output.offset + i;
        if (t >= total_tokens) {
            ralloc_free(nir);
            return make_error(compiler->dev.sm, "OUTPUT section out of bounds");
        }
        const uint32_t w0 = tok_w0(t);
        const uint32_t w1 = tok_w1(t);
        const uint32_t comps = ((w0 >> 6) & 3u) + 1u;
        const uint32_t kind = (w0 >> 8) & 0xFFu;
        const PPDataType dt = decl_dtype_from_w0(w0);
        char name[32];
        std::snprintf(name, sizeof(name), "res%u", i);
        nir_variable *v = nir_variable_create(nir, nir_var_shader_out, vec_glsl_type(dt, comps), name);
        if (mesa_stage == MESA_SHADER_VERTEX) {
            if (kind == 0x01u) {
                v->data.location = VARYING_SLOT_POS;
            } else if (kind == 0x02u) {
                v->data.location = VARYING_SLOT_PSIZ;
            } else {
                uint32_t var_idx = 0u;
                if (target == kPPTargetVertexARB) {
                    var_idx = w1 & 0x1Fu;
                } else {
                    const uint32_t gen_idx = (w1 >= 0x40u) ? (w1 - 0x40u) : w1;
                    var_idx = gen_idx & 0x1Fu;
                }
                v->data.location = VARYING_SLOT_VAR0 + static_cast<int>(var_idx);
                if ((w0 & 0x20000u) != 0u || dt == PPDataType::Int || dt == PPDataType::UInt) {
                    v->data.interpolation = INTERP_MODE_FLAT;
                }
            }
        } else {
            if (kind == 0x02u || kind == 0x07u) {
                v->data.location = FRAG_RESULT_DEPTH;
            } else {
                // Apple PPStream encodes fragment output color attachment index in (w1 >> 1) & 0x7
                // and dual-source blend index (index=0/1) in bit 0 (w1 & 1).
                const uint32_t color_idx = (w1 >> 1) & 0x7u;
                const uint32_t dual_idx = w1 & 0x1u;
                v->data.location = FRAG_RESULT_DATA0 + static_cast<int>(color_idx);
                v->data.index = static_cast<int>(dual_idx);
            }
        }
        if (dump_nir) {
            std::fprintf(stderr, "[NVPP] target=0x%x OUTPUT[%u] w0=0x%08x w1=0x%08x kind=0x%x -> loc=%d\n",
                         target, i, w0, w1, kind, v->data.location);
        }
        nir->info.outputs_written |= BITFIELD64_BIT(v->data.location);

        char sname[32];
        std::snprintf(sname, sizeof(sname), "res_shadow%u", i);
        nir_variable *shadow = nir_local_variable_create(b.impl, glsl_uvec4_type(), sname);
        nir_store_var(&b, shadow, nir_imm_ivec4(&b, 0, 0, 0, 0x3f800000), 0xFu);
        outputs[i] = OutputBinding {v, shadow, comps, dt};
    }

    // Helper: query declared source data type of an operand token
    auto src_dtype = [&](uint32_t tok) -> PPDataType {
        const uint32_t w0 = tok_w0(tok);
        const uint32_t w1 = tok_w1(tok);
        const uint32_t reg_type = (w0 >> 6) & 0x7u;
        const uint32_t reg_idx = (w1 >> 16) & 0xFFFFu;
        if (reg_type == kPPSrcRegAttrib && reg_idx < attribs.size()) return attribs[reg_idx].dtype;
        if (reg_type == kPPSrcRegTemp && reg_idx < temp_types.size()) return temp_types[reg_idx];
        if (reg_type == kPPSrcRegParam && reg_idx < params.size()) return params[reg_idx].dtype;
        return PPDataType::Float;
    };

    // Helper: read a PPStream source operand token as a swizzled vec4 32-bit NIR value.
    auto load_src = [&](uint32_t tok, PPDataType op_dt = PPDataType::Float) -> nir_def * {
        const uint32_t w0 = tok_w0(tok);
        const uint32_t w1 = tok_w1(tok);
        const uint32_t reg_type = (w0 >> 6) & 0x7u;
        const uint32_t reg_idx = (w1 >> 16) & 0xFFFFu;
        const PPDataType reg_dt = src_dtype(tok);

        nir_def *base = nir_imm_ivec4(&b, 0, 0, 0, 0x3f800000);
        if (reg_type == kPPSrcRegAttrib && reg_idx < attribs.size()) {
            const auto &at = attribs[reg_idx];
            if (at.kind == PPAttribKind::VertexID) {
                base = pad_to_vec4_raw(&b, nir_load_vertex_id(&b), PPDataType::Int);
            } else if (at.kind == PPAttribKind::InstanceID) {
                base = pad_to_vec4_raw(&b, nir_load_instance_id(&b), PPDataType::Int);
            } else if (at.kind == PPAttribKind::FrontFacing) {
                base = pad_to_vec4_raw(&b, bool1_to_u32(&b, nir_load_front_face(&b, 1)), PPDataType::Bool);
            } else if (at.var) {
                base = pad_to_vec4_raw(&b, nir_load_var(&b, at.var), at.dtype);
            }
        } else if (reg_type == kPPSrcRegTemp && reg_idx < temps.size()) {
            if ((w0 & 1u) != 0u) {
                uint32_t adr_idx = (w0 >> 3) & 0x1u;
                uint32_t adr_comp = (w0 >> 1) & 0x3u;
                nir_def *idx = (adr_idx < addrs.size())
                                   ? nir_channel(&b, nir_load_var(&b, addrs[adr_idx]), adr_comp)
                                   : nir_imm_int(&b, 0);
                uint32_t end_idx = find_array_end(temp_arrays, reg_idx, (uint32_t)temps.size());
                base = nir_load_var(&b, temps[reg_idx]);
                for (uint32_t k = 1u; reg_idx + k <= end_idx; ++k) {
                    nir_def *val_k = nir_load_var(&b, temps[reg_idx + k]);
                    base = nir_bcsel(&b, nir_ieq_imm(&b, idx, (int)k), val_k, base);
                }
            } else {
                base = nir_load_var(&b, temps[reg_idx]);
            }
        } else if (reg_type == kPPSrcRegParam && reg_idx < params.size()) {
            const auto &p = params[reg_idx];
            if ((w0 & 1u) != 0u) {
                uint32_t adr_idx = (w0 >> 3) & 0x1u;
                uint32_t adr_comp = (w0 >> 1) & 0x3u;
                nir_def *idx = (adr_idx < addrs.size())
                                   ? nir_channel(&b, nir_load_var(&b, addrs[adr_idx]), adr_comp)
                                   : nir_imm_int(&b, 0);
                if (p.kind == PPParamKind::Uniform) {
                    nir_def *vec4_idx = nir_iadd_imm(&b, idx, (int)p.uniform_vec4_idx);
                    base = ldc_cbuf_dyn(1u, 4u, 32u, nir_ishl_imm(&b, vec4_idx, 4), 16u, 0u);
                } else if (p.kind == PPParamKind::Const) {
                    uint32_t end_idx = find_array_end(param_arrays, reg_idx, (uint32_t)params.size());
                    base = nir_imm_ivec4(&b,
                                         (int)p.const_raw[0],
                                         (int)p.const_raw[1],
                                         (int)p.const_raw[2],
                                         (int)p.const_raw[3]);
                    for (uint32_t k = 1u; reg_idx + k <= end_idx; ++k) {
                        const auto &pk = params[reg_idx + k];
                        nir_def *vk = nir_imm_ivec4(&b,
                                                    (int)pk.const_raw[0],
                                                    (int)pk.const_raw[1],
                                                    (int)pk.const_raw[2],
                                                    (int)pk.const_raw[3]);
                        base = nir_bcsel(&b, nir_ieq_imm(&b, idx, (int)k), vk, base);
                    }
                }
            } else if (p.kind == PPParamKind::Uniform) {
                base = ldc_cbuf_imm(1u, 4u, 32u, p.uniform_vec4_idx * 16u);
            } else if (p.kind == PPParamKind::Const) {
                base = nir_imm_ivec4(&b,
                                     (int)p.const_raw[0],
                                     (int)p.const_raw[1],
                                     (int)p.const_raw[2],
                                     (int)p.const_raw[3]);
            }
        }

        unsigned swiz[4] = {
            (w0 >> 9) & 3u,
            (w0 >> 11) & 3u,
            (w0 >> 13) & 3u,
            (w0 >> 15) & 3u,
        };
        nir_def *swizzled = nir_swizzle(&b, base, swiz, 4);

        // Apple PPStream source modifiers (verified on macOS 26.7.3 libGLProgrammability):
        // bit 4 (0x10) = negate (-src); bit 5 (0x20) = abs (|src|)
        const bool is_int = (op_dt == PPDataType::Int || op_dt == PPDataType::UInt) ||
                            (reg_dt == PPDataType::Int || reg_dt == PPDataType::UInt);
        if ((w0 & 0x20u) != 0u) {
            swizzled = is_int ? nir_iabs(&b, swizzled) : nir_fabs(&b, swizzled);
        }
        if ((w0 & 0x10u) != 0u) {
            swizzled = is_int ? nir_ineg(&b, swizzled) : nir_fneg(&b, swizzled);
        }
        return swizzled;
    };

    // Helper: store a packed result into a PPStream dest operand with XYZW mask.
    auto store_dst = [&](uint32_t tok, nir_def *rhs, bool saturate = false) {
        const uint32_t w0 = tok_w0(tok);
        const uint32_t w1 = tok_w1(tok);
        const uint32_t dst_type = (w0 >> 12) & 0x7u;
        const uint32_t dst_idx = (w1 >> 16) & 0xFFFFu;

        if (saturate) {
            rhs = nir_fsat(&b, rhs);
        }

        // Apple PPStream dest writemask: bit 18=X, 17=Y, 16=Z, 15=W.
        // Dest source-lane swizzle: bits 24..23=X, 26..25=Y, 28..27=Z, 30..29=W (e.g. tmp10._yyx -> Y=1, Z=1, W=0).
        const uint32_t mask_x = (w0 >> 18) & 1u;
        const uint32_t mask_y = (w0 >> 17) & 1u;
        const uint32_t mask_z = (w0 >> 16) & 1u;
        const uint32_t mask_w = (w0 >> 15) & 1u;
        const uint32_t nir_mask = (mask_x << 0) | (mask_y << 1) | (mask_z << 2) | (mask_w << 3);
        if (nir_mask == 0u) {
            return;
        }

        auto write_var = [&](nir_variable *var, nir_def *cond) {
            nir_def *cur = nir_load_var(&b, var);
            nir_def *lanes[4];
            for (uint32_t c = 0; c < 4u; ++c) {
                if ((nir_mask & (1u << c)) != 0u) {
                    uint32_t swz = (w0 >> (23u + c * 2u)) & 3u;
                    uint32_t src_ch = (swz < rhs->num_components) ? swz : (rhs->num_components - 1u);
                    lanes[c] = nir_channel(&b, rhs, src_ch);
                } else {
                    lanes[c] = nir_channel(&b, cur, c);
                }
            }
            nir_def *merged = nir_vec(&b, lanes, 4);
            if (cond) {
                merged = nir_bcsel(&b, cond, merged, cur);
            }
            nir_store_var(&b, var, merged, 0xFu);
        };

        if (dst_type == kPPDstRegTemp && dst_idx < temps.size()) {
            if ((w1 & 1u) != 0u) {
                uint32_t adr_idx = (w1 >> 3) & 0x7u;
                uint32_t adr_comp = (w1 >> 1) & 0x3u;
                nir_def *idx = (adr_idx < addrs.size())
                                   ? nir_channel(&b, nir_load_var(&b, addrs[adr_idx]), adr_comp)
                                   : nir_imm_int(&b, 0);
                uint32_t end_idx = find_array_end(temp_arrays, dst_idx, (uint32_t)temps.size());
                for (uint32_t k = 0u; dst_idx + k <= end_idx; ++k) {
                    write_var(temps[dst_idx + k], nir_ieq_imm(&b, idx, (int)k));
                }
            } else {
                write_var(temps[dst_idx], nullptr);
            }
        } else if (dst_type == kPPDstRegOutput && dst_idx < outputs.size()) {
            write_var(outputs[dst_idx].shadow_tmp, nullptr);
        } else if (dst_type == kPPDstRegAddr && dst_idx < addrs.size()) {
            write_var(addrs[dst_idx], nullptr);
        }
    };

    // Helper: emit texture sample / fetch / size using bindless TIC/TSC handles from root cbuf[0]
    auto emit_texture_op = [&](uint32_t opcode, uint32_t src0_tok, uint32_t src_count, PPDataType op_dt) -> nir_def * {
        if (src_count < 2u) {
            return nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
        }
        const uint32_t target_tok = src0_tok + src_count - 1u;
        const uint32_t unit_tok = src0_tok + src_count - 2u;
        const uint32_t target_code = tok_w0(target_tok);

        glsl_sampler_dim sdim = GLSL_SAMPLER_DIM_2D;
        bool is_array = false;
        uint32_t coord_comps = 2u;
        decode_tex_target(target_code, &sdim, &is_array, &coord_comps);

        // Read sampler unit integer -> index into root cbuf[0].textures/samplers
        // ARBfp1.0 TEX has 2 source tokens: [coord, target_tok{target, unit}];
        // GLSL texture() has >=3 source tokens: [coord, ..., unit_tok, target_tok].
        // GLSL textureSize(samplerBuffer / sampler2DMS) has 2 source tokens: [unit_tok, target_tok] (no LOD).
        nir_def *unit_i = nullptr;
        if (src_count == 2u && opcode != kPPOpTextureSize) {
            uint32_t const_unit = tok_w1(target_tok) & (NV_ROOT_CBUF_MAX_TEXTURES - 1u);
            unit_i = nir_imm_int(&b, (int)const_unit);
        } else {
            nir_def *unit_vec = load_src(unit_tok, PPDataType::Int);
            unit_i = nir_iand_imm(&b, nir_channel(&b, unit_vec, 0), NV_ROOT_CBUF_MAX_TEXTURES - 1u);
        }
        nir_def *unit_byte_off = nir_ishl_imm(&b, unit_i, 2);

        nir_def *tex_h = nir_iand_imm(
            &b,
            ldc_cbuf_dyn(NV_ROOT_CBUF_INDEX, 1u, 32u, nir_iadd_imm(&b, unit_byte_off, NV_ROOT_CBUF_TEXTURES_OFFSET)),
            NV_TEXTURE_HANDLE_TIC_MASK);
        nir_def *samp_h = ldc_cbuf_dyn(
            NV_ROOT_CBUF_INDEX, 1u, 32u, nir_iadd_imm(&b, unit_byte_off, NV_ROOT_CBUF_SAMPLERS_OFFSET));

        if (opcode == kPPOpTextureSize) {
            bool has_lod = (sdim != GLSL_SAMPLER_DIM_BUF && sdim != GLSL_SAMPLER_DIM_MS);
            nir_tex_instr *txs = nir_tex_instr_create(nir, has_lod ? 2u : 1u);
            txs->op = nir_texop_txs;
            txs->sampler_dim = sdim;
            txs->is_array = is_array;
            txs->dest_type = nir_type_int32;
            txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
            if (has_lod) {
                nir_def *lod = nir_channel(&b, load_src(src0_tok, PPDataType::Int), 0);
                txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
            }
            unsigned res_comps = coord_comps;
            if (sdim == GLSL_SAMPLER_DIM_CUBE) res_comps = is_array ? 3u : 2u;
            nir_def_init(&txs->instr, &txs->def, res_comps, 32);
            nir_builder_instr_insert(&b, &txs->instr);
            return pad_to_vec4_raw(&b, &txs->def, PPDataType::Int);
        }

        nir_def *coord_full = load_src(src0_tok, (opcode == kPPOpTexelFetch) ? PPDataType::Int : PPDataType::Float);
        if (opcode == kPPOpTxp || opcode == kPPOpTxpb || opcode == kPPOpTxpl || opcode == kPPOpTxpd) {
            nir_def *inv_w = nir_frcp(&b, nir_channel(&b, coord_full, 3));
            coord_full = nir_fmul(&b, coord_full, splat4(&b, inv_w));
        }
        nir_def *coord = nir_trim_vector(&b, coord_full, coord_comps);

        std::vector<nir_tex_src> tsrcs;
        tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h));
        if (opcode != kPPOpTexelFetch) {
            tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h));
        }
        tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, coord));

        nir_texop top = nir_texop_tex;
        if (opcode == kPPOpTxl || opcode == kPPOpTxpl) {
            top = nir_texop_txl;
            nir_def *lod = (src_count >= 4u) ? nir_channel(&b, load_src(src0_tok + 1u), 0) : nir_imm_float(&b, 0.0f);
            tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, lod));
        } else if (opcode == kPPOpTxb || opcode == kPPOpTxpb) {
            top = nir_texop_txb;
            nir_def *bias = (src_count >= 4u) ? nir_channel(&b, load_src(src0_tok + 1u), 0) : nir_imm_float(&b, 0.0f);
            tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_bias, bias));
        } else if (opcode == kPPOpTxd || opcode == kPPOpTxpd) {
            top = nir_texop_txd;
            if (src_count >= 5u) {
                tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddx, nir_trim_vector(&b, load_src(src0_tok + 1u), coord_comps)));
                tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ddy, nir_trim_vector(&b, load_src(src0_tok + 2u), coord_comps)));
            }
        } else if (opcode == kPPOpTexelFetch) {
            top = nir_texop_txf;
            if (sdim != GLSL_SAMPLER_DIM_BUF) {
                nir_def *lod = (src_count >= 4u) ? nir_channel(&b, load_src(src0_tok + 1u, PPDataType::Int), 0) : nir_imm_int(&b, 0);
                tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, lod));
            }
        } else if (opcode == kPPOpTextureGather) {
            top = nir_texop_tg4;
        } else if (mesa_stage != MESA_SHADER_FRAGMENT) {
            // Vertex/non-fragment texture() uses explicit LOD 0
            top = nir_texop_txl;
            tsrcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f)));
        }

        nir_tex_instr *tex = nir_tex_instr_create(nir, (unsigned)tsrcs.size());
        tex->op = top;
        tex->sampler_dim = sdim;
        tex->is_array = is_array;
        tex->coord_components = coord_comps;
        if (op_dt == PPDataType::Int) tex->dest_type = nir_type_int32;
        else if (op_dt == PPDataType::UInt) tex->dest_type = nir_type_uint32;
        else tex->dest_type = nir_type_float32;
        for (size_t i = 0; i < tsrcs.size(); ++i) {
            tex->src[i] = tsrcs[i];
        }
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);
        return &tex->def;
    };

    // 6. Pre-index all operations in OPERATION section so main: entry point (tok[14]) and CAL targets resolve cleanly.
    std::vector<uint32_t> op_toks;
    op_toks.reserve(sec_op.count);
    {
        uint32_t t = sec_op.offset;
        for (uint32_t i = 0; i < sec_op.count && t < total_tokens; ++i) {
            op_toks.push_back(t);
            uint32_t sc = tok_w0(t) & 0x7u;
            t += 2u + sc;
        }
    }

    // Header token 14 stores {main_op_idx, main_tok_offset}.
    uint32_t main_op_idx = tok_w0(14u);
    if (main_op_idx >= op_toks.size()) {
        main_op_idx = 0u;
    }

    std::string decode_error;
    auto emit_function = [&](auto &&self, uint32_t start_op, int call_depth) -> bool {
        if (call_depth > 32) {
            decode_error = "PPStream CAL recursion depth exceeded";
            return false;
        }
        if (start_op >= op_toks.size()) {
            return true;
        }

        // Scan function body to check if it has any early RET inside an IF/LOOP/SWITCH.
        bool has_early_ret = false;
        int scan_depth = 0;
        for (uint32_t i = start_op; i < op_toks.size(); ++i) {
            uint32_t ow0 = tok_w0(op_toks[i]);
            uint32_t op = (ow0 >> 6) & 0xFFu;
            if (op == kPPOpFuncEnd) break;
            if (op == kPPOpIf || op == kPPOpWhile || op == kPPOpLoop || op == kPPOpRep || op == kPPOpSwitch) {
                ++scan_depth;
            } else if (op == kPPOpEndif || op == kPPOpEndwhile || op == kPPOpEndloop || op == kPPOpEndrep ||
                       op == kPPOpEndSwitch) {
                if (scan_depth > 0) --scan_depth;
            } else if (op == kPPOpRet && scan_depth > 0) {
                has_early_ret = true;
            }
        }

        nir_loop *fn_loop = nullptr;
        nir_variable *fn_ret_flag = nullptr;
        if (has_early_ret) {
            fn_ret_flag = nir_local_variable_create(b.impl, glsl_bool_type(), "fn_ret");
            nir_store_var(&b, fn_ret_flag, nir_imm_false(&b), 1u);
            fn_loop = nir_push_loop(&b);
        }

        struct PPSwitchState {
            nir_loop *loop;
            nir_variable *val_var;
            nir_variable *fall_var;
            nir_if *cur_case_if;
        };
        std::vector<nir_if *> if_stack;
        std::vector<nir_loop *> loop_stack;
        std::vector<PPSwitchState> switch_stack;

        for (uint32_t op_i = start_op; op_i < op_toks.size(); ++op_i) {
            const uint32_t cur_tok = op_toks[op_i];
            const uint32_t w0 = tok_w0(cur_tok);
            const uint32_t w1 = tok_w1(cur_tok);
            const uint32_t src_count = w0 & 0x7u;
            const uint32_t opcode = (w0 >> 6) & 0xFFu;
            const PPDataType op_dt = op_dtype_from_w1(w1);
            const bool is_int_op = (op_dt == PPDataType::Int);
            const bool is_uint_op = (op_dt == PPDataType::UInt);
            const bool is_bool_op = (op_dt == PPDataType::Bool);
            const bool is_any_int = is_int_op || is_uint_op;
            const uint32_t op_comps = ((w1 >> 4) & 3u) + 1u;

            if (opcode == kPPOpFuncEnd) {
                break;
            }
            if (opcode == kPPOpFuncStart || opcode == kPPOpNoop || opcode == kPPOpTargcont ||
                opcode == kPPOpTargbrk || opcode == kPPOpTargbra) {
                continue;
            }
            if (opcode == kPPOpCal) {
                uint32_t target_op = (w1 >> 14);
                if (!self(self, target_op, call_depth + 1)) {
                    return false;
                }
                continue;
            }
            if (opcode == kPPOpRet) {
                if (if_stack.empty() && loop_stack.empty()) {
                    break;
                }
                if (fn_loop) {
                    if (loop_stack.empty()) {
                        nir_jump(&b, nir_jump_break);
                    } else {
                        nir_store_var(&b, fn_ret_flag, nir_imm_true(&b), 1u);
                        nir_jump(&b, nir_jump_break);
                    }
                }
                continue;
            }

            const uint32_t dst_tok = cur_tok + 1u;
            const uint32_t src0_tok = cur_tok + 2u;
            if (cur_tok + 2u + src_count > total_tokens) {
                decode_error = "PPStream operation truncated";
                return false;
            }

            // Control flow operations
            if (opcode == kPPOpIf) {
                nir_def *cond_v = (src_count >= 1u) ? nir_channel(&b, load_src(src0_tok, PPDataType::Bool), 0)
                                                    : nir_imm_int(&b, 1);
                nir_if *nif = nir_push_if(&b, u32_to_bool1(&b, cond_v));
                if_stack.push_back(nif);
                continue;
            }
            if (opcode == kPPOpElse) {
                if (!if_stack.empty()) {
                    nir_push_else(&b, if_stack.back());
                }
                continue;
            }
            if (opcode == kPPOpEndif) {
                if (!if_stack.empty()) {
                    nir_pop_if(&b, if_stack.back());
                    if_stack.pop_back();
                }
                continue;
            }
            if (opcode == kPPOpWhile || opcode == kPPOpLoop || opcode == kPPOpRep) {
                nir_loop *nl = nir_push_loop(&b);
                loop_stack.push_back(nl);
                continue;
            }
            if (opcode == kPPOpEndwhile || opcode == kPPOpEndloop || opcode == kPPOpEndrep) {
                if (!loop_stack.empty()) {
                    nir_pop_loop(&b, loop_stack.back());
                    loop_stack.pop_back();
                    if (fn_loop && fn_ret_flag) {
                        nir_if *rif = nir_push_if(&b, nir_load_var(&b, fn_ret_flag));
                        nir_jump(&b, nir_jump_break);
                        nir_pop_if(&b, rif);
                    }
                }
                continue;
            }
            if (opcode == kPPOpSwitch) {
                nir_def *sel = (src_count >= 1u) ? nir_channel(&b, load_src(src0_tok, op_dt), 0)
                                                 : nir_imm_int(&b, 0);
                nir_variable *val_var = nir_local_variable_create(b.impl, glsl_uint_type(), "sw_val");
                nir_variable *fall_var = nir_local_variable_create(b.impl, glsl_bool_type(), "sw_fall");
                nir_store_var(&b, val_var, sel, 1u);
                nir_store_var(&b, fall_var, nir_imm_false(&b), 1u);
                nir_loop *sl = nir_push_loop(&b);
                loop_stack.push_back(sl);
                switch_stack.push_back(PPSwitchState{sl, val_var, fall_var, nullptr});
                continue;
            }
            if (opcode == kPPOpCase) {
                if (!switch_stack.empty()) {
                    auto &sw = switch_stack.back();
                    if (sw.cur_case_if) {
                        nir_pop_if(&b, sw.cur_case_if);
                        sw.cur_case_if = nullptr;
                    }
                    nir_def *cval = (src_count >= 1u) ? nir_channel(&b, load_src(src0_tok, op_dt), 0)
                                                      : nir_imm_int(&b, 0);
                    nir_def *matched = nir_ior(&b,
                                               nir_load_var(&b, sw.fall_var),
                                               nir_ieq(&b, nir_load_var(&b, sw.val_var), cval));
                    sw.cur_case_if = nir_push_if(&b, matched);
                    nir_store_var(&b, sw.fall_var, nir_imm_true(&b), 1u);
                }
                continue;
            }
            if (opcode == kPPOpDefault) {
                if (!switch_stack.empty()) {
                    auto &sw = switch_stack.back();
                    if (sw.cur_case_if) {
                        nir_pop_if(&b, sw.cur_case_if);
                        sw.cur_case_if = nullptr;
                    }
                    sw.cur_case_if = nir_push_if(&b, nir_imm_true(&b));
                    nir_store_var(&b, sw.fall_var, nir_imm_true(&b), 1u);
                }
                continue;
            }
            if (opcode == kPPOpEndSwitch) {
                if (!switch_stack.empty()) {
                    auto sw = switch_stack.back();
                    switch_stack.pop_back();
                    if (sw.cur_case_if) {
                        nir_pop_if(&b, sw.cur_case_if);
                    }
                    nir_jump(&b, nir_jump_break);
                    if (!loop_stack.empty() && loop_stack.back() == sw.loop) {
                        nir_pop_loop(&b, sw.loop);
                        loop_stack.pop_back();
                    }
                    if (fn_loop && fn_ret_flag) {
                        nir_if *rif = nir_push_if(&b, nir_load_var(&b, fn_ret_flag));
                        nir_jump(&b, nir_jump_break);
                        nir_pop_if(&b, rif);
                    }
                }
                continue;
            }
            if (opcode == kPPOpBrk) {
                if (!loop_stack.empty()) {
                    nir_jump(&b, nir_jump_break);
                }
                continue;
            }
            if (opcode == kPPOpCont) {
                if (!loop_stack.empty()) {
                    nir_jump(&b, nir_jump_continue);
                }
                continue;
            }
            if (opcode == kPPOpKil) {
                if (mesa_stage == MESA_SHADER_FRAGMENT) {
                    if (src_count >= 1u) {
                        nir_def *c = load_src(src0_tok);
                        nir_def *lt0 = nir_flt_imm(&b, c, 0.0f);
                        nir_def *any_lt = nir_ior(&b,
                                                  nir_ior(&b, nir_channel(&b, lt0, 0), nir_channel(&b, lt0, 1)),
                                                  nir_ior(&b, nir_channel(&b, lt0, 2), nir_channel(&b, lt0, 3)));
                        nir_discard_if(&b, any_lt);
                    } else {
                        nir_discard(&b);
                    }
                    nir->info.fs.uses_discard = true;
                }
                continue;
            }

            // Value-producing ALU / Texture / Memory operations
            nir_def *res = nullptr;
            auto s0 = [&]() { return load_src(src0_tok, op_dt); };
            auto s1 = [&]() { return load_src(src0_tok + 1u, op_dt); };
            auto s2 = [&]() { return load_src(src0_tok + 2u, op_dt); };

            switch (opcode) {
        case kPPOpMov:
        case kPPOpSwz:
        case kPPOpToBits:
        case kPPOpFromBits:
            res = s0();
            break;

        case kPPOpArl:
            // Address Register Load: integer passes through, float floors to int32
            res = is_any_int ? s0() : nir_f2i32(&b, nir_ffloor(&b, s0()));
            break;

        case kPPOpMtc: {
            // Move-Type-Convert: src declared type -> op_dt
            PPDataType sdt = src_dtype(src0_tok);
            nir_def *v = load_src(src0_tok, sdt);
            if (sdt == op_dt) {
                res = v;
            } else if (sdt == PPDataType::Float && op_dt == PPDataType::Int) {
                res = nir_f2i32(&b, v);
            } else if (sdt == PPDataType::Float && op_dt == PPDataType::UInt) {
                res = nir_f2u32(&b, v);
            } else if (sdt == PPDataType::Float && op_dt == PPDataType::Bool) {
                res = bool1_to_u32(&b, nir_fneu_imm(&b, v, 0.0f));
            } else if (sdt == PPDataType::Int && op_dt == PPDataType::Float) {
                res = nir_i2f32(&b, v);
            } else if (sdt == PPDataType::UInt && op_dt == PPDataType::Float) {
                res = nir_u2f32(&b, v);
            } else if ((sdt == PPDataType::Int || sdt == PPDataType::UInt) && op_dt == PPDataType::Bool) {
                res = bool1_to_u32(&b, nir_ine_imm(&b, v, 0));
            } else if (sdt == PPDataType::Bool && op_dt == PPDataType::Float) {
                res = nir_bcsel(&b, u32_to_bool1(&b, v), nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f));
            } else if (sdt == PPDataType::Bool && (op_dt == PPDataType::Int || op_dt == PPDataType::UInt)) {
                res = nir_bcsel(&b, u32_to_bool1(&b, v), nir_imm_int(&b, 1), nir_imm_int(&b, 0));
            } else {
                res = v;
            }
            break;
        }

        case kPPOpLoad: {
            // LOAD dst, byte_offset, comps, bindable[slot]
            nir_def *byte_off = nir_channel(&b, load_src(src0_tok, PPDataType::Int), 0);
            uint32_t ubo_slot = 0;
            if (src_count >= 3u) {
                uint32_t p_tok = src0_tok + 2u;
                uint32_t p_idx = (tok_w1(p_tok) >> 16) & 0xFFFFu;
                if (p_idx < params.size() && params[p_idx].kind == PPParamKind::BindableUBO) {
                    ubo_slot = params[p_idx].ubo_slot;
                }
            }
            if (ubo_slot < 6u) {
                // BindableUBO slots 0..5 map directly to hardware constant buffers c[2..7]
                // (2-cycle Turing constant cache / ULDC / direct c[idx][off] instruction operands).
                res = pad_to_vec4_raw(&b, ldc_cbuf_dyn(2u + ubo_slot, op_comps, 32u, byte_off, 4u, 0u), op_dt);
            } else {
                nir_def *base_va = ldc_cbuf_imm(NV_ROOT_CBUF_INDEX, 1u, 64u, NV_ROOT_CBUF_BUFFERS_OFFSET + ubo_slot * 8u);
                nir_def *addr = nir_iadd(&b, base_va, nir_u2u64(&b, byte_off));
                res = pad_to_vec4_raw(&b, load_global_raw(op_comps, 32u, addr, 4u), op_dt);
            }
            break;
        }

        // Unary math
        case kPPOpAbs:
            res = is_any_int ? nir_iabs(&b, s0()) : nir_fabs(&b, s0());
            break;
        case kPPOpCei: res = nir_fceil(&b, s0()); break;
        case kPPOpFrc: res = nir_ffract(&b, s0()); break;
        case kPPOpFlr: res = nir_ffloor(&b, s0()); break;
        case kPPOpRound:
        case kPPOpRoundEven:
            res = nir_fround_even(&b, s0());
            break;
        case kPPOpTruncate: res = nir_ftrunc(&b, s0()); break;
        case kPPOpSsg: res = is_int_op ? nir_isign(&b, s0()) : nir_fsign(&b, s0()); break;
        case kPPOpSqt: res = nir_fsqrt(&b, s0()); break;
        case kPPOpRsq:
        case kPPOpInverseSqrt:
            res = nir_frsq(&b, nir_fabs(&b, s0()));
            break;
        case kPPOpRcp:
        case kPPOpRcc:
            res = nir_frcp(&b, s0());
            break;
        case kPPOpEx2:
        case kPPOpExp:
            res = nir_fexp2(&b, s0());
            break;
        case kPPOpExpe:
            res = nir_fexp2(&b, nir_fmul_imm(&b, s0(), 1.4426950408889634f));
            break;
        case kPPOpLg2:
        case kPPOpLog:
            res = nir_flog2(&b, s0());
            break;
        case kPPOpLoge:
            res = nir_fmul_imm(&b, nir_flog2(&b, s0()), 0.6931471805599453f);
            break;
        case kPPOpSin: res = nir_fsin(&b, s0()); break;
        case kPPOpCos: res = nir_fcos(&b, s0()); break;
        case kPPOpTan: {
            nir_def *x = s0();
            res = nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x));
            break;
        }
        case kPPOpAsn: {
            res = emit_asin_fast(&b, s0());
            break;
        }
        case kPPOpAcs: {
            res = emit_acos_fast(&b, s0());
            break;
        }
        case kPPOpAtn: {
            if (src_count >= 2u) {
                res = emit_atan2_fast(&b, s0(), s1());
            } else {
                res = emit_atan1_fast(&b, s0());
            }
            break;
        }
        case kPPOpScs: {
            nir_def *a = nir_channel(&b, s0(), 0);
            res = nir_vec4(&b, nir_fcos(&b, a), nir_fsin(&b, a), nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
            break;
        }
        case kPPOpRad: res = nir_fmul_imm(&b, s0(), 0.017453292519943295f); break;
        case kPPOpDeg: res = nir_fmul_imm(&b, s0(), 57.29577951308232f); break;
        case kPPOpLen: {
            nir_def *v = s0();
            nir_def *d = emit_dot_n(&b, v, v, op_comps);
            res = splat4(&b, nir_fsqrt(&b, d));
            break;
        }
        case kPPOpNrm: {
            nir_def *v = s0();
            nir_def *inv_l = nir_frsq(&b, emit_dot_n(&b, v, v, op_comps));
            res = nir_fmul(&b, v, splat4(&b, inv_l));
            break;
        }
        case kPPOpDistance: {
            nir_def *diff = nir_fsub(&b, s0(), s1());
            res = splat4(&b, nir_fsqrt(&b, emit_dot_n(&b, diff, diff, op_comps)));
            break;
        }
        case kPPOpSinh: {
            nir_def *x = s0();
            nir_def *ep = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634f));
            nir_def *em = nir_fexp2(&b, nir_fmul_imm(&b, nir_fneg(&b, x), 1.4426950408889634f));
            res = nir_fmul_imm(&b, nir_fsub(&b, ep, em), 0.5f);
            break;
        }
        case kPPOpCosh: {
            nir_def *x = s0();
            nir_def *ep = nir_fexp2(&b, nir_fmul_imm(&b, x, 1.4426950408889634f));
            nir_def *em = nir_fexp2(&b, nir_fmul_imm(&b, nir_fneg(&b, x), 1.4426950408889634f));
            res = nir_fmul_imm(&b, nir_fadd(&b, ep, em), 0.5f);
            break;
        }
        case kPPOpTanh: {
            res = nir_tanh_emulated(&b, s0());
            break;
        }
        case kPPOpAsinh: {
            nir_def *x = s0();
            nir_def *ax = nir_fabs(&b, x);
            nir_def *arg = nir_fadd(&b, ax, nir_fsqrt(&b, nir_ffma(&b, ax, ax, nir_imm_float(&b, 1.0f))));
            res = nir_copysign(&b, nir_flog(&b, arg), x);
            break;
        }
        case kPPOpAcosh: {
            nir_def *x = nir_fmax(&b, s0(), nir_imm_float(&b, 1.0f));
            nir_def *arg = nir_fadd(&b, x, nir_fsqrt(&b, nir_fmax(&b, nir_ffma(&b, x, x, nir_imm_float(&b, -1.0f)), nir_imm_float(&b, 0.0f))));
            res = nir_flog(&b, arg);
            break;
        }
        case kPPOpAtanh: {
            nir_def *x = s0();
            nir_def *ratio = nir_fdiv(&b, nir_fadd_imm(&b, x, 1.0f), nir_fsub(&b, nir_imm_float(&b, 1.0f), x));
            res = nir_fmul_imm(&b, nir_flog(&b, ratio), 0.5f);
            break;
        }
        case kPPOpIsNan: {
            nir_def *x = s0();
            res = bool1_to_u32(&b, nir_fneu(&b, x, x));
            break;
        }
        case kPPOpIsInf: {
            nir_def *ax = nir_fabs(&b, s0());
            res = bool1_to_u32(&b, nir_feq_imm(&b, ax, INFINITY));
            break;
        }

        // Binary / Ternary arithmetic
        case kPPOpAdd:
            res = is_any_int ? nir_iadd(&b, s0(), s1()) : nir_fadd(&b, s0(), s1());
            break;
        case kPPOpSub:
            res = is_any_int ? nir_isub(&b, s0(), s1()) : nir_fsub(&b, s0(), s1());
            break;
        case kPPOpMul:
        case kPPOpMlc:
            res = is_any_int ? nir_imul(&b, s0(), s1()) : nir_fmul(&b, s0(), s1());
            break;
        case kPPOpDiv:
            if (is_int_op) res = nir_idiv(&b, s0(), s1());
            else if (is_uint_op) res = nir_udiv(&b, s0(), s1());
            else res = nir_fdiv(&b, s0(), s1());
            break;
        case kPPOpMod:
            if (is_int_op) res = nir_irem(&b, s0(), s1());
            else if (is_uint_op) res = nir_umod(&b, s0(), s1());
            else {
                nir_def *a = s0(), *c = s1();
                res = nir_fsub(&b, a, nir_fmul(&b, c, nir_ffloor(&b, nir_fdiv(&b, a, c))));
            }
            break;
        case kPPOpMad:
            res = is_any_int ? nir_iadd(&b, nir_imul(&b, s0(), s1()), s2())
                             : nir_ffma(&b, s0(), s1(), s2());
            break;
        case kPPOpMin:
            if (is_int_op) res = nir_imin(&b, s0(), s1());
            else if (is_uint_op) res = nir_umin(&b, s0(), s1());
            else res = nir_fmin(&b, s0(), s1());
            break;
        case kPPOpMax:
            if (is_int_op) res = nir_imax(&b, s0(), s1());
            else if (is_uint_op) res = nir_umax(&b, s0(), s1());
            else res = nir_fmax(&b, s0(), s1());
            break;
        case kPPOpClm: {
            nir_def *x = s0(), *lo = s1(), *hi = s2();
            if (is_int_op) res = nir_imin(&b, nir_imax(&b, x, lo), hi);
            else if (is_uint_op) res = nir_umin(&b, nir_umax(&b, x, lo), hi);
            else res = nir_fmin(&b, nir_fmax(&b, x, lo), hi);
            break;
        }
        case kPPOpLrp: {
            // Verified: LRP dst, alpha (s0), y (s1), x (s2) -> mix(x, y, alpha).
            // GLSL mix(x, y, bvec) compiles to LRP with a Bool selector (0xffffffff / 0x00000000);
            // interpreting 0xffffffff as float produces NaN, so select via nir_bcsel when s0 is Bool!
            if (src_dtype(src0_tok) == PPDataType::Bool) {
                nir_def *cond = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
                res = nir_bcsel(&b, cond, s1(), s2());
            } else {
                nir_def *a = s0(), *y = s1(), *x = s2();
                res = nir_ffma(&b, a, nir_fsub(&b, y, x), x);
            }
            break;
        }
        case kPPOpSms: {
            // smoothstep(edge0, edge1, x)
            nir_def *e0 = s0(), *e1 = s1(), *x = s2();
            nir_def *t = nir_fsat(&b, nir_fdiv(&b, nir_fsub(&b, x, e0), nir_fsub(&b, e1, e0)));
            res = nir_fmul(&b, nir_fmul(&b, t, t), nir_fsub(&b, nir_imm_float(&b, 3.0f), nir_fmul_imm(&b, t, 2.0f)));
            break;
        }
        case kPPOpCmp: {
            // CMP dst, cond(s0), if_lt0(s1), if_ge0(s2)
            res = nir_bcsel(&b, nir_flt_imm(&b, s0(), 0.0f), s1(), s2());
            break;
        }
        case kPPOpSel: {
            // SEL dst, cond(s0), if_true(s1), if_false(s2)
            nir_def *cond = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
            res = nir_bcsel(&b, cond, s1(), s2());
            break;
        }
        case kPPOpPow:
            res = nir_fpow(&b, s0(), s1());
            break;
        case kPPOpDp2:
            res = splat4(&b, emit_dot_n(&b, s0(), s1(), 2u));
            break;
        case kPPOpDp2a: {
            nir_def *d = emit_dot_n(&b, s0(), s1(), 2u);
            res = splat4(&b, nir_fadd(&b, d, nir_channel(&b, s2(), 0)));
            break;
        }
        case kPPOpDp3:
            res = splat4(&b, emit_dot_n(&b, s0(), s1(), 3u));
            break;
        case kPPOpDp4:
            res = splat4(&b, emit_dot_n(&b, s0(), s1(), 4u));
            break;
        case kPPOpDot:
            res = splat4(&b, emit_dot_n(&b, s0(), s1(), op_comps));
            break;
        case kPPOpDph: {
            nir_def *a = s0(), *c = s1();
            nir_def *d = emit_dot_n(&b, a, c, 3u);
            res = splat4(&b, nir_fadd(&b, d, nir_channel(&b, c, 3)));
            break;
        }
        case kPPOpXpd: {
            nir_def *a = s0(), *c = s1();
            nir_def *x = nir_fsub(&b, nir_fmul(&b, nir_channel(&b, a, 1), nir_channel(&b, c, 2)),
                                      nir_fmul(&b, nir_channel(&b, a, 2), nir_channel(&b, c, 1)));
            nir_def *y = nir_fsub(&b, nir_fmul(&b, nir_channel(&b, a, 2), nir_channel(&b, c, 0)),
                                      nir_fmul(&b, nir_channel(&b, a, 0), nir_channel(&b, c, 2)));
            nir_def *z = nir_fsub(&b, nir_fmul(&b, nir_channel(&b, a, 0), nir_channel(&b, c, 1)),
                                      nir_fmul(&b, nir_channel(&b, a, 1), nir_channel(&b, c, 0)));
            res = nir_vec4(&b, x, y, z, nir_imm_float(&b, 1.0f));
            break;
        }
        case kPPOpRfl: {
            // reflect(I, N) = I - 2 * dot(N, I) * N
            nir_def *I = s0(), *N = s1();
            nir_def *d = nir_fmul_imm(&b, emit_dot_n(&b, N, I, op_comps), 2.0f);
            res = nir_fsub(&b, I, nir_fmul(&b, splat4(&b, d), N));
            break;
        }
        case kPPOpRfr: {
            // refract(I, N, eta)
            nir_def *I = s0(), *N = s1(), *eta = nir_channel(&b, s2(), 0);
            nir_def *ndi = emit_dot_n(&b, N, I, op_comps);
            nir_def *k = nir_fsub(&b, nir_imm_float(&b, 1.0f),
                                  nir_fmul(&b, nir_fmul(&b, eta, eta),
                                           nir_fsub(&b, nir_imm_float(&b, 1.0f), nir_fmul(&b, ndi, ndi))));
            nir_def *k_pos = nir_fge_imm(&b, k, 0.0f);
            nir_def *fac = nir_fadd(&b, nir_fmul(&b, eta, ndi), nir_fsqrt(&b, nir_fmax(&b, k, nir_imm_float(&b, 0.0f))));
            nir_def *r = nir_fsub(&b, nir_fmul(&b, splat4(&b, eta), I), nir_fmul(&b, splat4(&b, fac), N));
            res = nir_bcsel(&b, k_pos, r, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f));
            break;
        }
        case kPPOpDst: {
            nir_def *a = s0(), *c = s1();
            res = nir_vec4(&b,
                           nir_imm_float(&b, 1.0f),
                           nir_fmul(&b, nir_channel(&b, a, 1), nir_channel(&b, c, 1)),
                           nir_channel(&b, a, 2),
                           nir_channel(&b, c, 3));
            break;
        }
        case kPPOpLit: {
            nir_def *v = s0();
            nir_def *ndotl = nir_fmax(&b, nir_channel(&b, v, 0), nir_imm_float(&b, 0.0f));
            nir_def *ndoth = nir_fmax(&b, nir_channel(&b, v, 1), nir_imm_float(&b, 0.0f));
            nir_def *m = nir_fmin(&b, nir_fmax(&b, nir_channel(&b, v, 3), nir_imm_float(&b, -128.0f)),
                                  nir_imm_float(&b, 128.0f));
            nir_def *spec = nir_bcsel(&b, nir_fgt_imm(&b, ndotl, 0.0f), nir_fpow(&b, ndoth, m), nir_imm_float(&b, 0.0f));
            res = nir_vec4(&b, nir_imm_float(&b, 1.0f), ndotl, spec, nir_imm_float(&b, 1.0f));
            break;
        }

        // Comparisons (output bool 1/0 if op_dt==Bool, else 1.0/0.0 float!)
        case kPPOpSeq:
        case kPPOpSne:
        case kPPOpSlt:
        case kPPOpSle:
        case kPPOpSgt:
        case kPPOpSge: {
            PPDataType cdt = src_dtype(src0_tok);
            nir_def *a = load_src(src0_tok, cdt);
            nir_def *c = load_src(src0_tok + 1u, cdt);
            nir_def *cmp = nullptr;
            if (cdt == PPDataType::Bool) {
                nir_def *ba = u32_to_bool1(&b, a);
                nir_def *bc = u32_to_bool1(&b, c);
                if (opcode == kPPOpSeq) cmp = nir_ieq(&b, ba, bc);
                else if (opcode == kPPOpSne) cmp = nir_ine(&b, ba, bc);
                else if (opcode == kPPOpSlt) cmp = nir_ult(&b, a, c);
                else if (opcode == kPPOpSle) cmp = nir_uge(&b, c, a);
                else if (opcode == kPPOpSgt) cmp = nir_ult(&b, c, a);
                else cmp = nir_uge(&b, a, c);
            } else if (cdt == PPDataType::Int) {
                if (opcode == kPPOpSeq) cmp = nir_ieq(&b, a, c);
                else if (opcode == kPPOpSne) cmp = nir_ine(&b, a, c);
                else if (opcode == kPPOpSlt) cmp = nir_ilt(&b, a, c);
                else if (opcode == kPPOpSle) cmp = nir_ige(&b, c, a);
                else if (opcode == kPPOpSgt) cmp = nir_ilt(&b, c, a);
                else cmp = nir_ige(&b, a, c);
            } else if (cdt == PPDataType::UInt) {
                if (opcode == kPPOpSeq) cmp = nir_ieq(&b, a, c);
                else if (opcode == kPPOpSne) cmp = nir_ine(&b, a, c);
                else if (opcode == kPPOpSlt) cmp = nir_ult(&b, a, c);
                else if (opcode == kPPOpSle) cmp = nir_uge(&b, c, a);
                else if (opcode == kPPOpSgt) cmp = nir_ult(&b, c, a);
                else cmp = nir_uge(&b, a, c);
            } else {
                if (opcode == kPPOpSeq) cmp = nir_feq(&b, a, c);
                else if (opcode == kPPOpSne) cmp = nir_fneu(&b, a, c);
                else if (opcode == kPPOpSlt) cmp = nir_flt(&b, a, c);
                else if (opcode == kPPOpSle) cmp = nir_fge(&b, c, a);
                else if (opcode == kPPOpSgt) cmp = nir_flt(&b, c, a);
                else cmp = nir_fge(&b, a, c);
            }
            // GLSL vector == / != produces a scalar bool (op_comps == 1) while src0 encodes vector length in bits [19..20]:
            //   vecN == vecN -> AND across lanes 0..src_comps-1
            //   vecN != vecN -> OR  across lanes 0..src_comps-1
            uint32_t src_comps = ((tok_w0(src0_tok) >> 19) & 3u) + 1u;
            if ((opcode == kPPOpSeq || opcode == kPPOpSne) && op_comps == 1u && src_comps > 1u) {
                nir_def *acc = nir_channel(&b, cmp, 0);
                for (uint32_t ch = 1u; ch < src_comps; ++ch) {
                    acc = (opcode == kPPOpSeq) ? nir_iand(&b, acc, nir_channel(&b, cmp, ch))
                                               : nir_ior(&b, acc, nir_channel(&b, cmp, ch));
                }
                nir_def *scalar_res = is_bool_op ? bool1_to_u32(&b, acc)
                                                 : nir_bcsel(&b, acc, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f));
                res = splat4(&b, scalar_res);
            } else {
                res = is_bool_op ? bool1_to_u32(&b, cmp)
                                 : nir_bcsel(&b, cmp, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f));
            }
            break;
        }
        case kPPOpStr:
            res = is_bool_op ? nir_imm_ivec4(&b, 1, 1, 1, 1) : nir_imm_vec4(&b, 1.0f, 1.0f, 1.0f, 1.0f);
            break;
        case kPPOpSfl:
            res = nir_imm_ivec4(&b, 0, 0, 0, 0);
            break;
        case kPPOpNot: {
            nir_def *v = load_src(src0_tok, PPDataType::Bool);
            res = bool1_to_u32(&b, nir_ieq_imm(&b, v, 0));
            break;
        }
        case kPPOpAnl: {
            nir_def *a = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
            nir_def *c = u32_to_bool1(&b, load_src(src0_tok + 1u, PPDataType::Bool));
            res = bool1_to_u32(&b, nir_iand(&b, a, c));
            break;
        }
        case kPPOpOrl: {
            nir_def *a = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
            nir_def *c = u32_to_bool1(&b, load_src(src0_tok + 1u, PPDataType::Bool));
            res = bool1_to_u32(&b, nir_ior(&b, a, c));
            break;
        }
        case kPPOpXrl: {
            nir_def *a = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
            nir_def *c = u32_to_bool1(&b, load_src(src0_tok + 1u, PPDataType::Bool));
            res = bool1_to_u32(&b, nir_ixor(&b, a, c));
            break;
        }
        case kPPOpAny: {
            nir_def *v = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
            nir_def *acc = nir_channel(&b, v, 0);
            for (uint32_t c = 1; c < op_comps; ++c) acc = nir_ior(&b, acc, nir_channel(&b, v, c));
            res = splat4(&b, bool1_to_u32(&b, acc));
            break;
        }
        case kPPOpAll: {
            nir_def *v = u32_to_bool1(&b, load_src(src0_tok, PPDataType::Bool));
            nir_def *acc = nir_channel(&b, v, 0);
            for (uint32_t c = 1; c < op_comps; ++c) acc = nir_iand(&b, acc, nir_channel(&b, v, c));
            res = splat4(&b, bool1_to_u32(&b, acc));
            break;
        }

        // Bitwise / Integer ops
        case kPPOpAnd: res = nir_iand(&b, s0(), s1()); break;
        case kPPOpOr:  res = nir_ior(&b, s0(), s1()); break;
        case kPPOpXor: res = nir_ixor(&b, s0(), s1()); break;
        case kPPOpComp: res = nir_inot(&b, s0()); break;
        case kPPOpShl: res = nir_ishl(&b, s0(), s1()); break;
        case kPPOpShr: res = is_uint_op ? nir_ushr(&b, s0(), s1()) : nir_ishr(&b, s0(), s1()); break;
        case kPPOpBitfieldReverse: res = nir_bitfield_reverse(&b, s0()); break;
        case kPPOpBitCount: res = nir_bit_count(&b, s0()); break;
        case kPPOpFindLsb: res = nir_find_lsb(&b, s0()); break;
        case kPPOpFindMsb: res = is_uint_op ? nir_ufind_msb(&b, s0()) : nir_ifind_msb(&b, s0()); break;

        // Derivatives
        case kPPOpDdx: res = nir_ddx(&b, s0()); break;
        case kPPOpDdy: res = nir_ddy(&b, s0()); break;
        case kPPOpFwd: {
            nir_def *x = s0();
            res = nir_fadd(&b, nir_fabs(&b, nir_ddx(&b, x)), nir_fabs(&b, nir_ddy(&b, x)));
            break;
        }

        // Texture sampling / fetch / size
        case kPPOpTex:
        case kPPOpTxp:
        case kPPOpTxb:
        case kPPOpTxpb:
        case kPPOpTxl:
        case kPPOpTxpl:
        case kPPOpTxd:
        case kPPOpTxpd:
        case kPPOpTexelFetch:
        case kPPOpTextureSize:
        case kPPOpTextureGather:
            res = emit_texture_op(opcode, src0_tok, src_count, op_dt);
            break;

            default: {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "unsupported PPStream opcode 0x%02x (w0=0x%08x w1=0x%08x)", opcode, w0, w1);
                decode_error = msg;
                return false;
            }
            }

            if (res) {
                bool sat = ((w0 & (1u << 14)) != 0u) && !is_any_int && !is_bool_op;
                store_dst(dst_tok, res, sat);
            }
        }

        // Close any unclosed control-flow blocks defensively
        while (!if_stack.empty()) {
            nir_pop_if(&b, if_stack.back());
            if_stack.pop_back();
        }
        while (!switch_stack.empty()) {
            auto sw = switch_stack.back();
            switch_stack.pop_back();
            if (sw.cur_case_if) {
                nir_pop_if(&b, sw.cur_case_if);
            }
            nir_jump(&b, nir_jump_break);
            if (!loop_stack.empty() && loop_stack.back() == sw.loop) {
                nir_pop_loop(&b, sw.loop);
                loop_stack.pop_back();
            }
        }
        while (!loop_stack.empty()) {
            nir_pop_loop(&b, loop_stack.back());
            loop_stack.pop_back();
        }
        if (fn_loop) {
            nir_jump(&b, nir_jump_break);
            nir_pop_loop(&b, fn_loop);
        }
        return true;
    };

    if (!emit_function(emit_function, main_op_idx, 0)) {
        ralloc_free(nir);
        return make_error(compiler->dev.sm, decode_error.empty() ? "PPStream decode failed" : decode_error);
    }

    // 7. Flush shadow output temps into actual shader output variables.
    for (const auto &ob : outputs) {
        nir_def *v = nir_load_var(&b, ob.shadow_tmp);
        if (ob.comps < 4u) {
            v = nir_trim_vector(&b, v, ob.comps);
        }
        nir_store_var(&b, ob.out_var, v, (1u << ob.comps) - 1u);
    }

    // 8. Lower NIR -> optimize -> fold constant ldc_nv offsets into base -> NAK compile!
    nir_lower_vars_to_ssa(nir);
    nir_opt_copy_prop(nir);
    nir_opt_constant_folding(nir);
    nir_opt_dce(nir);
    nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);

    // Fold constant byte offsets in nir_intrinsic_ldc_nv into nir_intrinsic_base + zero offset
    // so NAK turns c[0..7] constant UBO/uniform reads into direct c[idx][off] operands / ULDC!
    nir_foreach_block(blk, b.impl) {
        nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_ldc_nv) continue;
            if (nir_src_is_const(intr->src[1])) {
                uint32_t off = nir_src_as_uint(intr->src[1]);
                uint32_t cur_base = (uint32_t)nir_intrinsic_base(intr);
                if (off != 0u && cur_base + off < 0x10000u) {
                    nir_builder cb = nir_builder_at(nir_before_instr(instr));
                    nir_intrinsic_set_base(intr, (int)(cur_base + off));
                    nir_src_rewrite(&intr->src[1], nir_imm_int(&cb, 0));
                }
            }
        }
    }

    nak_preprocess_nir(nir, compiler->nak);
    nak_lower_nir_before_linking(nir, compiler->nak);
    nir->info.io_lowered = true;

    std::string nir_dump;
    if (dump_nir) {
        nir_dump = dump_nir_to_string(nir);
    }

    const bool fs_writes_depth =
        (mesa_stage == MESA_SHADER_FRAGMENT) && ((nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)) != 0);

    struct nak_fs_key fs_key {};
    struct nak_shader_bin *bin = nak_compile_shader(nir,
                                                    dump_asm,
                                                    compiler->nak,
                                                    static_cast<nir_variable_mode>(0),
                                                    (mesa_stage == MESA_SHADER_FRAGMENT) ? &fs_key : nullptr,
                                                    false);
    ralloc_free(nir);

    if (!bin) {
        return make_error(compiler->dev.sm, "NAK backend failed to compile PPStream NIR");
    }

    auto *h = new NVPPResultHolder();
    h->pub.ok = true;
    h->pub.stage = out_stage;
    h->pub.sm = bin->info.sm;
    h->pub.num_gprs = bin->info.num_gprs;
    h->pub.num_instrs = bin->info.num_instrs;
    h->pub.slm_size = bin->info.slm_size;
    h->pub.writes_depth = fs_writes_depth;
    std::memcpy(h->pub.sph, bin->info.hdr, sizeof(h->pub.sph));
    h->code.resize(bin->code_size);
    if (bin->code_size > 0u) {
        std::memcpy(h->code.data(), bin->code, bin->code_size);
    }
    h->pub.code = h->code.empty() ? nullptr : h->code.data();
    h->pub.code_size = bin->code_size;
    if (bin->asm_str) {
        h->asm_str = bin->asm_str;
        h->pub.asm_str = h->asm_str.c_str();
    }
    if (!nir_dump.empty()) {
        h->nir_str = std::move(nir_dump);
        h->pub.nir_str = h->nir_str.c_str();
    }

    nak_shader_bin_destroy(bin);
    return &h->pub;
}

void nvpp_shader_result_destroy(NVPPShaderResult *result) {
    if (!result) {
        return;
    }
    auto *h = reinterpret_cast<NVPPResultHolder *>(result);
    delete h;
}

bool nvpp_compile_blit_shaders(NVPPCompiler *compiler,
                               NVPPShaderResult **out_vs,
                               NVPPShaderResult **out_fs) {
    if (!compiler || !compiler->nak || !out_vs || !out_fs) {
        return false;
    }
    *out_vs = nullptr;
    *out_fs = nullptr;

    const nir_shader_compiler_options *nir_opts = nak_nir_options(compiler->nak);

    auto compile_stage = [&](nir_shader *nir, NVPPStage stage, bool is_fs) -> NVPPShaderResult * {
        nir_lower_vars_to_ssa(nir);
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_dce(nir);
        nak_preprocess_nir(nir, compiler->nak);
        nak_lower_nir_before_linking(nir, compiler->nak);
        nir->info.io_lowered = true;

        struct nak_fs_key fs_key {};
        struct nak_shader_bin *bin = nak_compile_shader(nir,
                                                        false,
                                                        compiler->nak,
                                                        static_cast<nir_variable_mode>(0),
                                                        is_fs ? &fs_key : nullptr,
                                                        false);
        ralloc_free(nir);
        if (!bin) return nullptr;

        auto *h = new NVPPResultHolder();
        h->pub.ok = true;
        h->pub.stage = stage;
        h->pub.sm = bin->info.sm;
        h->pub.num_gprs = bin->info.num_gprs;
        h->pub.num_instrs = bin->info.num_instrs;
        h->pub.slm_size = bin->info.slm_size;
        std::memcpy(h->pub.sph, bin->info.hdr, sizeof(h->pub.sph));
        h->code.resize(bin->code_size);
        if (bin->code_size > 0u) {
            std::memcpy(h->code.data(), bin->code, bin->code_size);
        }
        h->pub.code = h->code.empty() ? nullptr : h->code.data();
        h->pub.code_size = bin->code_size;
        nak_shader_bin_destroy(bin);
        return &h->pub;
    };

    // Fullscreen triangle VS: vid 0=(-1,-1), 1=(3,-1), 2=(-1,3); uv = rect.xy + t * rect.zw (cbuf[1] offset 0)
    {
        nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, nir_opts, "nvgl_blit_vs");
        nir_shader *nir = b.shader;

        nir_variable *out_pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
        out_pos->data.location = VARYING_SLOT_POS;
        nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_POS);

        nir_variable *out_uv = nir_variable_create(nir, nir_var_shader_out, glsl_vec2_type(), "v_uv");
        out_uv->data.location = VARYING_SLOT_VAR0;
        nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_VAR0);

        nir_def *vid = nir_load_vertex_id(&b);
        nir_def *is1 = nir_ieq_imm(&b, vid, 1);
        nir_def *is2 = nir_ieq_imm(&b, vid, 2);
        nir_def *px = nir_bcsel(&b, is1, nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
        nir_def *py = nir_bcsel(&b, is2, nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
        nir_def *tx = nir_bcsel(&b, is1, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));
        nir_def *ty = nir_bcsel(&b, is2, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));

        nir_intrinsic_instr *ldc = nir_intrinsic_instr_create(nir, nir_intrinsic_ldc_nv);
        ldc->src[0] = nir_src_for_ssa(nir_imm_int(&b, 1));
        ldc->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
        ldc->num_components = 4;
        nir_intrinsic_set_align(ldc, 16, 0);
        nir_def_init(&ldc->instr, &ldc->def, 4, 32);
        nir_builder_instr_insert(&b, &ldc->instr);
        nir_def *rect = &ldc->def;

        nir_def *u = nir_ffma(&b, tx, nir_channel(&b, rect, 2), nir_channel(&b, rect, 0));
        nir_def *v = nir_ffma(&b, ty, nir_channel(&b, rect, 3), nir_channel(&b, rect, 1));

        nir_store_var(&b, out_pos, nir_vec4(&b, px, py, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)), 0xFu);
        nir_store_var(&b, out_uv, nir_vec2(&b, u, v), 0x3u);

        *out_vs = compile_stage(nir, NVPP_STAGE_VERTEX, false);
        if (!*out_vs) return false;
    }

    // Fullscreen triangle FS: sample root_cb.textures[0] / samplers[0] at v_uv -> FRAG_RESULT_DATA0
    {
        nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_opts, "nvgl_blit_fs");
        nir_shader *nir = b.shader;

        nir_variable *in_uv = nir_variable_create(nir, nir_var_shader_in, glsl_vec2_type(), "v_uv");
        in_uv->data.location = VARYING_SLOT_VAR0;
        in_uv->data.interpolation = INTERP_MODE_SMOOTH;
        nir->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_VAR0);

        nir_variable *out_col = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "o_col");
        out_col->data.location = FRAG_RESULT_DATA0;
        nir->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

        nir_intrinsic_instr *ld_tex = nir_intrinsic_instr_create(nir, nir_intrinsic_ldc_nv);
        ld_tex->src[0] = nir_src_for_ssa(nir_imm_int(&b, NV_ROOT_CBUF_INDEX));
        ld_tex->src[1] = nir_src_for_ssa(nir_imm_int(&b, NV_ROOT_CBUF_TEXTURES_OFFSET));
        ld_tex->num_components = 1;
        nir_intrinsic_set_align(ld_tex, 4, 0);
        nir_def_init(&ld_tex->instr, &ld_tex->def, 1, 32);
        nir_builder_instr_insert(&b, &ld_tex->instr);
        nir_def *tex_h = nir_iand_imm(&b, &ld_tex->def, NV_TEXTURE_HANDLE_TIC_MASK);

        nir_intrinsic_instr *ld_samp = nir_intrinsic_instr_create(nir, nir_intrinsic_ldc_nv);
        ld_samp->src[0] = nir_src_for_ssa(nir_imm_int(&b, NV_ROOT_CBUF_INDEX));
        ld_samp->src[1] = nir_src_for_ssa(nir_imm_int(&b, NV_ROOT_CBUF_SAMPLERS_OFFSET));
        ld_samp->num_components = 1;
        nir_intrinsic_set_align(ld_samp, 4, 0);
        nir_def_init(&ld_samp->instr, &ld_samp->def, 1, 32);
        nir_builder_instr_insert(&b, &ld_samp->instr);

        nir_tex_instr *tex = nir_tex_instr_create(nir, 3);
        tex->op = nir_texop_tex;
        tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
        tex->is_array = false;
        tex->coord_components = 2;
        tex->dest_type = nir_type_float32;
        tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
        tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, &ld_samp->def);
        tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_var(&b, in_uv));
        nir_def_init(&tex->instr, &tex->def, 4, 32);
        nir_builder_instr_insert(&b, &tex->instr);

        nir_store_var(&b, out_col, &tex->def, 0xFu);

        *out_fs = compile_stage(nir, NVPP_STAGE_FRAGMENT, true);
        if (!*out_fs) {
            nvpp_shader_result_destroy(*out_vs);
            *out_vs = nullptr;
            return false;
        }
    }

    return true;
}
